import datetime
import os
import pprint
import shutil
import time
import threading
import torch as th
from types import SimpleNamespace as SN
from utils.logging import Logger
from utils.timehelper import time_left, time_str
from os.path import dirname, abspath

from learners import REGISTRY as le_REGISTRY
from runners import REGISTRY as r_REGISTRY
from controllers import REGISTRY as mac_REGISTRY
from components.episode_buffer import ReplayBuffer
from components.transforms import OneHot

def run(_run, _config, _log):

    _config = args_sanity_check(_config, _log)

    args = SN(**_config)
    args.device = "cuda" if args.use_cuda else "cpu"

    logger = Logger(_log)

    _log.info("Experiment Parameters:")
    experiment_params = pprint.pformat(_config,
                                       indent=4,
                                       width=1)
    _log.info("\n\n" + experiment_params + "\n")

    unique_token = "{}_{}".format(args.name + '_seed{}'.format(args.seed), datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    args.unique_token = unique_token
    if args.use_tensorboard:
        tb_logs_direc = os.path.join(dirname(dirname(abspath(__file__))), "../results", "tb_logs", args.local_results_path)
        tb_exp_direc = os.path.join(tb_logs_direc, "{}").format(unique_token)
        logger.setup_tb(tb_exp_direc)

    logger.setup_sacred(_run)

    run_sequential(args=args, logger=logger)

    print("Exiting Main")

    print("Stopping all threads")
    for t in threading.enumerate():
        if t.name != "MainThread":
            print("Thread {} is alive! Is daemon: {}".format(t.name, t.daemon))
            t.join(timeout=1)
            print("Thread joined")

    print("Exiting script")

    os._exit(os.EX_OK)


def evaluate_sequential(args, runner):

    save_replay = getattr(args, 'save_replay', False)
    save_animation = getattr(args, 'save_animation', False)
    is_smac = getattr(args, 'env', None) in {'sc2_v1', 'sc2_v2'}

    # Evaluate all episodes to find the best one.
    args.save_animation = False
    best_ep, best_ret = 0, -float('inf')
    best_battle_won = False
    best_replay_data = None
    for ep in range(args.test_nepisode):
        runner.run(test_mode=True)
        ret = float(runner.batch["true_reward"].sum())
        runner.logger.log_stat("test_episode_return", ret, runner.t_env)
        battle_won = bool(runner.last_env_info.get("battle_won", False))
        if is_smac:
            runner.logger.log_stat("test_battle_won", float(battle_won), runner.t_env)
        if ret > best_ret:
            best_ret, best_ep = ret, ep
            best_battle_won = battle_won
            if save_replay and is_smac:
                best_replay_data = runner.get_replay_data()
        if save_replay and is_smac and ep + 1 < args.test_nepisode:
            runner.restart_env()

    if save_replay:
        runner.save_replay(best_replay_data)
        if is_smac:
            runner.logger.console_logger.info(
                f"Saved best SMAC replay (ep {best_ep}, return {best_ret:.2f}, "
                f"battle_won={int(best_battle_won)})")
    elif save_animation:
        # Replay the best episode with animation.
        try:
            runner.env.seed(getattr(args, 'env_args', {}).get("seed", getattr(args, 'seed', None)))
        except Exception:
            pass
        for _ in range(best_ep):
            runner.run(test_mode=True)
        args.save_animation = True
        runner.run(test_mode=True)
        ckpt_name = os.path.basename(os.path.normpath(getattr(args, 'checkpoint_path', '')))
        ckpt_name = '' if ckpt_name == '.' else ckpt_name
        save_path = os.path.join(
            dirname(dirname(abspath(__file__))), "../results", "replay",
            args.local_results_path, ckpt_name if ckpt_name else args.unique_token)
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        runner.save_animation(save_path)
        runner.logger.console_logger.info(
            f"Best episode (ep {best_ep}, return {best_ret:.2f}) -> {os.path.join(save_path, 'episode.mp4')}")

    runner.close_env()

def run_sequential(args, logger):

    runner = r_REGISTRY[args.runner](args=args, logger=logger)

    env_info = runner.get_env_info()
    args.n_agents = env_info["n_agents"]
    args.n_actions = env_info["n_actions"]
    args.state_shape = env_info["state_shape"]
    args.accumulated_episodes = getattr(args, "accumulated_episodes", None)

    scheme = {
        "state": {"vshape": env_info["state_shape"]},
        "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "alive_agents": {"vshape": (1,), "group": "agents", "dtype": th.int},
        "avail_actions": {"vshape": (env_info["n_actions"],), "group": "agents", "dtype": th.int},
        "probs": {"vshape": (env_info["n_actions"],), "group": "agents", "dtype": th.float},
        "true_reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }
    groups = {
        "agents": args.n_agents
    }
    preprocess = {
        "actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])
    }

    buffer = ReplayBuffer(scheme, groups, args.buffer_size, env_info["episode_limit"] + 1,
                          preprocess=preprocess,
                          device="cpu" if args.buffer_cpu_only else args.device)
    mac = mac_REGISTRY[args.mac](buffer.scheme, groups, args)

    runner.setup(scheme=scheme, groups=groups, preprocess=preprocess, mac=mac)

    learner = le_REGISTRY[args.learner](mac, buffer.scheme, logger, args)

    if args.use_cuda:
        learner.cuda()

    if args.checkpoint_path != "":

        timesteps = []
        timestep_to_load = 0

        if not os.path.isdir(args.checkpoint_path):
            logger.console_logger.info("Checkpoint directiory {} doesn't exist".format(args.checkpoint_path))
            return

        for name in os.listdir(args.checkpoint_path):
            full_name = os.path.join(args.checkpoint_path, name)
            if os.path.isdir(full_name) and name.isdigit():
                timesteps.append(int(name))

        if args.load_step == 0:
            timestep_to_load = max(timesteps)
        else:
            timestep_to_load = min(timesteps, key=lambda x: abs(x - args.load_step))

        model_path = os.path.join(args.checkpoint_path, str(timestep_to_load))

        logger.console_logger.info("Loading model from {}".format(model_path))
        learner.load_models(model_path)
        runner.t_env = timestep_to_load

        if args.evaluate or args.save_replay:
            evaluate_sequential(args, runner)
            return

    episode = 0
    last_test_T = -args.test_interval - 1
    last_log_T = 0
    model_save_time = 0

    start_time = time.time()
    last_time = start_time

    logger.console_logger.info("Beginning training for {} timesteps".format(args.t_max))

    while runner.t_env <= args.t_max:


        with th.no_grad():
            episode_batch = runner.run(test_mode=False)
            buffer.insert_episode_batch(episode_batch)

        if buffer.can_sample(args.batch_size):
            next_episode = episode + args.batch_size_run
            if args.accumulated_episodes and next_episode % args.accumulated_episodes != 0:
                continue

            episode_sample = buffer.sample(args.batch_size)

            max_ep_t = episode_sample.max_t_filled()
            episode_sample = episode_sample[:, :max_ep_t]

            if episode_sample.device != args.device:
                episode_sample.to(args.device)

            learner.train(episode_sample, runner.t_env, episode)
            del episode_sample

            # Clear the on-policy buffer after each update.
            buffer.buffer_index = 0
            buffer.episodes_in_buffer = 0

        n_test_runs = max(1, args.test_nepisode // runner.batch_size)
        if (runner.t_env - last_test_T) / args.test_interval >= 1.0:

            logger.console_logger.info("t_env: {} / {}".format(runner.t_env, args.t_max))
            logger.console_logger.info("Estimated time left: {}. Time passed: {}".format(
                time_left(last_time, last_test_T, runner.t_env, args.t_max), time_str(time.time() - start_time)))
            last_time = time.time()

            last_test_T = runner.t_env
            for _ in range(n_test_runs):
                runner.run(test_mode=True)

        if args.save_model and (runner.t_env - model_save_time >= args.save_model_interval or model_save_time == 0):
            model_save_time = runner.t_env
            save_path = os.path.join(dirname(dirname(abspath(__file__))), "../results", "models", args.local_results_path, args.unique_token, str(runner.t_env))
            os.makedirs(save_path, exist_ok=True)
            logger.console_logger.info("Saving models to {}".format(save_path))

            learner.save_models(save_path)

            checkpoint_dir = os.path.dirname(save_path)
            keep = getattr(args, "keep_checkpoints", 10)
            saved = sorted([d for d in os.listdir(checkpoint_dir) if d.isdigit()], key=int)
            for old in saved[:-keep]:
                shutil.rmtree(os.path.join(checkpoint_dir, old))
                logger.console_logger.info("Removed old checkpoint {}".format(old))

        episode += args.batch_size_run

        if (runner.t_env - last_log_T) >= args.log_interval:
            logger.log_stat("episode", episode, runner.t_env)
            logger.print_recent_stats()
            last_log_T = runner.t_env

    runner.close_env()
    logger.console_logger.info("Finished Training")


def args_sanity_check(config, _log):

    if config["use_cuda"] and not th.cuda.is_available():
        config["use_cuda"] = False
        _log.warning("CUDA flag use_cuda was switched OFF automatically because no CUDA devices are available!")

    if config["test_nepisode"] < config["batch_size_run"]:
        config["test_nepisode"] = config["batch_size_run"]
    else:
        config["test_nepisode"] = (config["test_nepisode"]//config["batch_size_run"]) * config["batch_size_run"]

    return config
