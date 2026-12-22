import time
import traceback

import numpy as np


_WORKER_ERROR = "__worker_error__"


def get_env_worker_timeout(args):
    """Allow for SC2 launch attempts, retries, and cleanup."""
    timeout = getattr(args, "env_worker_timeout", 300)
    if getattr(args, "env", None) != "sc2_v2":
        return timeout
    env_args = getattr(args, "env_args", {})
    launch_timeout = int(env_args.get("sc2_launch_timeout", 60))
    max_retries = int(env_args.get("reset_max_retries", 3))
    if launch_timeout <= 0 or max_retries <= 0:
        raise ValueError("SMACv2 launch timeout and reset retries must be positive")
    backoff = sum(min(2 ** attempt, 5) for attempt in range(max_retries - 1))
    recovery_budget = max_retries * (2 * launch_timeout + 15) + backoff + 30
    return max(timeout, recovery_budget)


def recv_worker(conn, process, timeout, worker_id, operation):
    """Receive a response with a worker liveness check and timeout."""
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Environment worker {worker_id} timed out after {timeout}s "
                f"while handling {operation}; alive={process.is_alive()}, "
                f"exitcode={process.exitcode}")
        if conn.poll(min(1.0, remaining)):
            break
        if not process.is_alive():
            raise RuntimeError(
                f"Environment worker {worker_id} exited while handling "
                f"{operation}; exitcode={process.exitcode}")

    try:
        response = conn.recv()
    except EOFError as exc:
        raise RuntimeError(
            f"Environment worker {worker_id} closed its pipe while handling "
            f"{operation}; exitcode={process.exitcode}") from exc

    if isinstance(response, dict) and _WORKER_ERROR in response:
        raise RuntimeError(
            f"Environment worker {worker_id} failed while handling "
            f"{response.get('command', operation)}:\n{response[_WORKER_ERROR]}")
    return response


def close_workers(parent_conns, processes, timeout=10):
    """Close and join environment workers."""
    for conn in parent_conns:
        try:
            conn.send(("close", None))
        except (BrokenPipeError, EOFError, OSError):
            pass

    deadline = time.monotonic() + timeout
    for process in processes:
        process.join(timeout=max(0.0, deadline - time.monotonic()))

    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=1)

    for conn in parent_conns:
        try:
            conn.close()
        except OSError:
            pass


def _transition_data(env, include_alive_agents, include_laies_data):
    response = {
        "state": env.get_state(),
        "avail_actions": env.get_avail_actions(),
        "obs": env.get_obs(),
    }
    if include_alive_agents:
        response["alive_agents"] = env.get_alive_agent()
    if include_laies_data:
        response["extrinsic_state"] = env.get_extrinsic_state()
        response["visible_matrix"] = np.asarray(
            env.get_visibility_matrix(), dtype=np.float32)
    return response


def run_env_worker(remote, env_fn, include_alive_agents=False,
                   include_laies_data=False):
    """Run an environment worker and report exceptions to the parent."""
    env = None
    command = "initialization"
    try:
        env = env_fn.x()
        while True:
            command, data = remote.recv()
            if command == "step":
                if isinstance(data, dict) and "action" in data:
                    action = data["action"]
                    animate = bool(data.get("animate", False))
                else:
                    action = data
                    animate = False
                if animate:
                    reward, terminated, env_info = env.step(action, animate=True)
                else:
                    reward, terminated, env_info = env.step(action)
                response = _transition_data(
                    env, include_alive_agents, include_laies_data)
                response.update({
                    "true_reward": reward,
                    "terminated": terminated,
                    "info": env_info,
                })
                remote.send(response)
            elif command == "restart":
                if env is not None:
                    env.close()
                env = env_fn.x()
                remote.send({"restarted": True})
            elif command == "save_animation":
                env.save_animation(data)
                remote.send({"saved": True})
            elif command == "get_replay_data":
                remote.send(env.get_replay_data())
            elif command == "save_replay":
                remote.send({"replay_path": env.save_replay(data)})
            elif command == "reset":
                env.reset()
                remote.send(_transition_data(
                    env, include_alive_agents, include_laies_data))
            elif command == "close":
                break
            elif command == "get_env_info":
                env_info = env.get_env_info()
                if include_laies_data:
                    env_info = dict(env_info)
                    env_info["extra_inf_size"], env_info["n_enemies"] = (
                        env.get_ext_info())
                remote.send(env_info)
            elif command == "get_stats":
                remote.send(env.get_stats())
            else:
                raise NotImplementedError(command)
    except (EOFError, KeyboardInterrupt):
        pass
    except Exception:
        try:
            remote.send({
                _WORKER_ERROR: traceback.format_exc(),
                "command": command,
            })
        except Exception:
            pass
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        try:
            remote.close()
        except Exception:
            pass
