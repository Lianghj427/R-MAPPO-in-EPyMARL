import copy
import numpy as np
import torch.distributions as D
import torch as th
from torch.optim import Adam
import torch.nn.functional as F
from components.episode_buffer import EpisodeBatch
from modules.critics import REGISTRY as critic_registry
from components.standarize_stream import ValueNorm


def huber_loss(e, d):
    a = (abs(e) <= d).float()
    b = (abs(e) > d).float()
    return a * e ** 2 / 2 + b * d * (abs(e) - d / 2)


def mse_loss(e):
    return e ** 2 / 2


class RMAPPOLearner:
    def __init__(self, mac, scheme, logger, args):
        self.args = args
        self.mac = mac
        self.logger = logger
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions

        self.clip_param = args.eps_clip
        self.ppo_epoch = args.epochs
        self.mini_batch_size = getattr(args, "mini_batch_size", 64)
        self.data_chunk_length = getattr(args, "data_chunk_length", 10)
        self.entropy_coef = getattr(args, "entropy_coef", 0.01)
        self.max_grad_norm = getattr(args, "grad_norm_clip", 10.0)
        self.use_clipped_value_loss = getattr(args, "use_clipped_value_loss", True)
        self.use_huber_loss = getattr(args, "use_huber_loss", True)
        self.huber_delta = getattr(args, "huber_delta", 10.0)
        self.use_valuenorm = getattr(args, "use_valuenorm", True)
        self.value_loss_coef = getattr(args, "value_loss_coef", 1.0)
        self.critic_rnn = getattr(args, "critic_rnn", False)
        self.is_normalized_advantage = getattr(args, "is_normalized_advantage", True)
        self.mask_before_softmax = getattr(args, "mask_before_softmax", False)
        self.use_gae = getattr(args, "use_gae", True)

        self.agent_params = list(mac.parameters())
        self.agent_optimiser = Adam(
            params=self.agent_params, lr=args.lr, eps=1e-5
        )

        self.critic = critic_registry[args.critic_type](scheme, args)
        self.critic_params = list(self.critic.parameters())
        self.critic_lr = getattr(args, "critic_lr", args.lr)
        self.critic_optimiser = Adam(
            params=self.critic_params, lr=self.critic_lr, eps=1e-5
        )

        if self.use_valuenorm:
            self.value_normalizer = ValueNorm(
                input_shape=(1,),
                beta=0.99999,
                epsilon=1e-5,
                device=self.args.device,
            )
        else:
            self.value_normalizer = None

        self.device = self.args.device
        self.log_stats_t = -self.args.learner_log_interval - 1

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int):
        # Reconstruct old outputs and hidden states.
        rewards = batch["true_reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()

        mask = batch["filled"][:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        mask = mask.repeat(1, 1, self.n_agents)
        critic_mask = mask.clone()

        avail_actions = batch["avail_actions"][:, :-1]
        alive_mask = mask.unsqueeze(-1)
        actions_onehot = batch["actions_onehot"][:, :-1]

        last_actions_onehot = th.zeros_like(actions_onehot)
        last_actions_onehot[:, 1:] = actions_onehot[:, :-1]

        batch_size = batch.batch_size
        max_seq_length = batch.max_seq_length - 1

        old_mac_out = []
        values = []
        actor_hidden_states = []
        critic_hidden_states = []

        self.mac.init_hidden(batch_size)

        c_hidden = None
        if self.critic_rnn:
            c_hidden = self.critic.init_hidden(batch_size)

        with th.no_grad():
            for t in range(max_seq_length):
                actor_h = self.mac.hidden_states.clone()
                actor_hidden_states.append(actor_h)
                agent_outs = self.mac.forward(batch, t=t)
                old_mac_out.append(agent_outs)

                if c_hidden is not None:
                    critic_hidden_states.append(c_hidden.clone())
                    v, c_hidden = self.critic.forward(
                        batch, t=t, hidden_state=c_hidden,
                        alive_agents=critic_mask[:, t:t+1]
                    )
                else:
                    v = self.critic.forward(batch, t=t)
                values.append(v)

            old_mac_out = th.stack(old_mac_out, dim=1)
            old_values = th.stack(values, dim=1)
            actor_hidden_states = th.stack(actor_hidden_states, dim=1)
            if len(critic_hidden_states) > 0:
                critic_hidden_states = th.stack(critic_hidden_states, dim=1)

            old_masked_logits = old_mac_out.clone()
            old_masked_logits[avail_actions == 0] = -1e10
            log_prob_all = F.log_softmax(old_masked_logits, dim=-1)
            old_action_log_probs = th.gather(
                log_prob_all, dim=-1, index=actions
            ).squeeze(-1)

            old_values_raw = old_values.squeeze(-1).detach()
            old_values_padded = th.cat(
                (old_values_raw, th.zeros_like(old_values_raw[:, 0:1, ...])),
                dim=1,
            )

            # Denormalize values for GAE.
            if self.use_valuenorm:
                values_for_gae = self.value_normalizer.denormalize(
                    old_values_padded
                )
            else:
                values_for_gae = old_values_padded

            returns, advantages = self._compute_returns_advs(
                values_for_gae,
                rewards.repeat(1, 1, self.n_agents),
                terminated.repeat(1, 1, self.n_agents),
            )

        # Normalize advantages over active entries before chunking.
        if self.is_normalized_advantage:
            alive_flat = alive_mask.squeeze(-1).bool()
            active_adv = advantages[alive_flat]
            adv_mean = active_adv.mean()
            adv_std = active_adv.std()
            advantages = (advantages - adv_mean) / (adv_std + 1e-5)

        episode_data = {
            "obs": batch["obs"][:, :-1],
            "state": batch["state"][:, :-1],
            "actions": actions,
            "avail_actions": avail_actions,
            "old_action_log_probs": old_action_log_probs,
            "returns": returns,
            "values_old": old_values_raw,
            "mask": mask,
            "alive_mask": alive_mask.squeeze(-1),
            "actor_hidden_states": actor_hidden_states,
            "actions_onehot": actions_onehot,
            "last_actions_onehot": last_actions_onehot,
            "rewards": rewards,
            "terminated": terminated,
            "advantages": advantages,
        }

        if len(critic_hidden_states) > 0:
            episode_data["critic_hidden_states"] = critic_hidden_states

        train_info = {
            "value_loss": 0,
            "policy_loss": 0,
            "dist_entropy": 0,
            "actor_grad_norm": 0,
            "critic_grad_norm": 0,
            "ratio": 0,
            "advantages": 0,
            "pg_loss": 0,
        }

        num_updates = 0

        for _ in range(self.ppo_epoch):
            data_generator = self._generate_data_chunks(
                episode_data, self.mini_batch_size, self.data_chunk_length
            )

            for sample in data_generator:
                self._ppo_update(sample, train_info)
                num_updates += 1

        for k in train_info.keys():
            train_info[k] /= num_updates

        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            for k, v in train_info.items():
                self.logger.log_stat(f"{k}_avg", v, t_env)
            self.log_stats_t = t_env

    def _compute_returns_advs(self, _values, _rewards, _terminated):
        """Compute GAE from denormalized values."""
        returns = th.zeros_like(_rewards)
        advs = th.zeros_like(_rewards)
        lastgaelam = th.zeros_like(_rewards[:, 0]).flatten()
        ts = _rewards.size(1)

        gamma = self.args.gamma
        gae_lambda = getattr(self.args, "tau", 0.95)

        for t in reversed(range(ts)):
            nextnonterminal = (1 - _terminated[:, t]).flatten()
            nextvalues = _values[:, t + 1].flatten()
            reward_t = _rewards[:, t].flatten()

            delta = (
                reward_t
                + gamma * nextvalues * nextnonterminal
                - _values[:, t].flatten()
            )
            lastgaelam = (
                delta + gamma * gae_lambda * nextnonterminal * lastgaelam
            )

            advs[:, t] = lastgaelam.view(_rewards[:, t].shape)

        returns = advs + _values[:, :-1]
        return returns, advs

    def _generate_data_chunks(self, data, mini_batch_size, chunk_length):
        batch_size, max_seq_len = data["obs"].shape[0], data["obs"].shape[1]

        num_chunks_per_episode = max_seq_len // chunk_length
        if num_chunks_per_episode == 0:
            return

        total_chunks = batch_size * num_chunks_per_episode

        num_mini_batch = getattr(self.args, "num_mini_batch", None)
        if num_mini_batch is not None:
            mini_batch_size = total_chunks // num_mini_batch
        if mini_batch_size >= total_chunks:
            mini_batch_size = total_chunks

        rand_perm = th.randperm(total_chunks).tolist()

        def slice_chunks(tensor):
            shape = tensor.shape
            dims = shape[2:]
            limit = num_chunks_per_episode * chunk_length
            truncated = tensor[:, :limit]
            chunked = truncated.reshape(
                batch_size, num_chunks_per_episode, chunk_length, *dims
            )
            return chunked.reshape(total_chunks, chunk_length, *dims)

        chunked_data = {k: slice_chunks(v) for k, v in data.items()}

        num_minibatches = total_chunks // mini_batch_size

        for i in range(num_minibatches):
            indices = rand_perm[
                i * mini_batch_size : (i + 1) * mini_batch_size
            ]

            batch_sample = {}
            for k, v in chunked_data.items():
                batch_sample[k] = v[indices]

            yield batch_sample

    def _ppo_update(self, sample, train_info):
        obs = sample["obs"]
        state = sample["state"]
        actions = sample["actions"]
        log_probs_old = sample["old_action_log_probs"]
        mask = sample["mask"]
        advantages = sample["advantages"].detach()
        alive_mask = sample["alive_mask"]
        avail_actions = sample["avail_actions"]
        actor_h_start = sample["actor_hidden_states"]
        last_actions_onehot = sample["last_actions_onehot"]
        returns = sample["returns"]
        values_old = sample["values_old"]

        B, T_obs, N, _ = obs.shape
        T_alive = alive_mask.shape[1]
        if T_obs != T_alive:
            T = min(T_obs, T_alive)
            obs = obs[:, :T]
            state = state[:, :T]
            actions = actions[:, :T]
            log_probs_old = log_probs_old[:, :T]
            mask = mask[:, :T]
            advantages = advantages[:, :T]
            alive_mask = alive_mask[:, :T]
            avail_actions = avail_actions[:, :T]
            last_actions_onehot = last_actions_onehot[:, :T]
            returns = returns[:, :T]
            values_old = values_old[:, :T]
        else:
            T = T_obs

        normalized_advantages = advantages

        # Start each chunk from its reconstructed hidden states.
        init_h = actor_h_start[:, 0, :, :].contiguous()
        self.mac.hidden_states = init_h

        critic_h = None
        if "critic_hidden_states" in sample:
            critic_h_start = sample["critic_hidden_states"]
            critic_h = (
                critic_h_start[:, 0, :, :]
                .reshape(-1, self.args.rnn_hidden_dim)
                .contiguous()
            )

        new_mac_out = []
        new_values = []

        for t in range(T):
            last_action_input = last_actions_onehot[:, t]
            agent_inputs = self._build_inputs_from_tensors(
                obs[:, t], last_action_input, B, N
            )
            alive_agent = alive_mask[:, t]
            agent_outs, self.mac.hidden_states = self.mac.agent(
                agent_inputs, self.mac.hidden_states, alive_agent
            )
            new_mac_out.append(agent_outs.view(B, N, -1))

            critic_inputs = self._build_critic_inputs_from_tensors(
                state[:, t], last_actions_onehot[:, t], B, N
            )
            critic_mask_t = mask[:, t].reshape(-1, 1)
            c_q, critic_h = self.critic.forward_step(
                critic_inputs, critic_h, alive_agents=critic_mask_t
            )
            new_values.append(c_q.reshape(B, N, 1))

        new_mac_out = th.stack(new_mac_out, dim=1)
        new_values = th.stack(new_values, dim=1)

        new_masked_logits = new_mac_out.clone()
        new_masked_logits[avail_actions == 0] = -1e10
        log_prob_all = F.log_softmax(new_masked_logits, dim=-1)
        log_probs_new = th.gather(log_prob_all, dim=-1, index=actions).squeeze(-1)

        ratio = th.exp(log_probs_new - log_probs_old)

        surr1 = ratio * normalized_advantages
        surr2 = (
            th.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            * normalized_advantages
        )

        if getattr(self.args, "use_policy_active_masks", True):
            policy_loss = -(
                (th.min(surr1, surr2) * alive_mask).sum()
                / (alive_mask.sum() + 1e-8)
            )
        else:
            policy_loss = -th.min(surr1, surr2).mean()

        probs = F.softmax(new_masked_logits, dim=-1)
        p_log_p = probs * log_prob_all
        p_log_p = th.where(
            avail_actions.bool(), p_log_p, th.tensor(0.0).to(self.device)
        )
        entropy = -p_log_p.sum(dim=-1)
        dist_entropy = (entropy * alive_mask).sum() / (alive_mask.sum() + 1e-8)

        pg_loss = policy_loss - self.entropy_coef * dist_entropy

        self.agent_optimiser.zero_grad()
        pg_loss.backward()
        actor_grad_norm = th.nn.utils.clip_grad_norm_(
            self.agent_params, self.max_grad_norm
        )
        self.agent_optimiser.step()

        value_loss, critic_grad_norm = self._update_critic(
            sample, new_values, returns, values_old
        )

        train_info["value_loss"] += value_loss.item()
        train_info["policy_loss"] += policy_loss.item()
        train_info["dist_entropy"] += dist_entropy.item()
        train_info["pg_loss"] += pg_loss.item()
        train_info["actor_grad_norm"] += actor_grad_norm.item()
        train_info["critic_grad_norm"] += critic_grad_norm.item()
        train_info["advantages"] += (
            (normalized_advantages * alive_mask).sum()
            / (alive_mask.sum() + 1e-8)
        ).item()
        train_info["ratio"] += (
            (ratio * alive_mask).sum()
            / (alive_mask.sum() + 1e-8)
        ).item()

    def _update_critic(self, batch, new_values, returns, values_old):
        """Update ValueNorm once per mini-batch before computing value loss."""
        alive_mask = batch["alive_mask"]
        value_preds_batch = values_old.unsqueeze(-1)
        return_batch = returns.unsqueeze(-1)

        value_pred_clipped = value_preds_batch + (
            new_values - value_preds_batch
        ).clamp(-self.clip_param, self.clip_param)

        if self.use_valuenorm:
            self.value_normalizer.update(return_batch)
            target = self.value_normalizer.normalize(return_batch)
        else:
            target = return_batch

        if self.use_huber_loss:
            error_clipped = target - value_pred_clipped
            error_original = target - new_values
            value_loss_clipped = huber_loss(error_clipped, self.huber_delta)
            value_loss_original = huber_loss(error_original, self.huber_delta)
        else:
            error_clipped = target - value_pred_clipped
            error_original = target - new_values
            value_loss_clipped = mse_loss(error_clipped)
            value_loss_original = mse_loss(error_original)

        if self.use_clipped_value_loss:
            value_loss = th.max(value_loss_original, value_loss_clipped)
        else:
            value_loss = value_loss_original

        if getattr(self.args, "use_value_active_masks", True):
            value_loss = (
                value_loss * alive_mask.unsqueeze(-1)
            ).sum() / (alive_mask.sum() + 1e-8)
        else:
            value_loss = value_loss.mean()

        self.critic_optimiser.zero_grad()
        (value_loss * self.value_loss_coef).backward()
        critic_grad_norm = th.nn.utils.clip_grad_norm_(
            self.critic_params, self.max_grad_norm
        )
        self.critic_optimiser.step()

        return value_loss, critic_grad_norm

    def _build_inputs_from_tensors(self, obs_t, last_action_onehot_t, B, N):
        inputs = []
        inputs.append(obs_t)

        if self.args.obs_last_action:
            inputs.append(last_action_onehot_t)

        if self.args.obs_agent_id:
            eye = th.eye(self.n_agents, device=self.device).unsqueeze(0).expand(B, -1, -1)
            inputs.append(eye)

        inputs = th.cat([x.reshape(B * N, -1) for x in inputs], dim=1)
        return inputs

    def _build_critic_inputs_from_tensors(self, state_t, last_action_t, B, N):
        inputs = []

        state_repeated = state_t.unsqueeze(1).expand(B, N, -1)
        inputs.append(state_repeated)

        if getattr(self.args, "critic_use_last_action", getattr(self.args, "obs_last_action", False)):
            inputs.append(last_action_t)

        if getattr(self.args, "critic_use_agent_id", True):
            eye = th.eye(N, device=self.device).unsqueeze(0).expand(B, -1, -1)
            inputs.append(eye)

        inputs = th.cat(inputs, dim=-1)
        return inputs.reshape(B * N, -1)

    def cuda(self):
        self.mac.cuda()
        self.critic.cuda()

    def save_models(self, path):
        self.mac.save_models(path)
        th.save(self.agent_optimiser.state_dict(), "{}/actor_opt.th".format(path))
        th.save(
            self.critic_optimiser.state_dict(), "{}/critic_opt.th".format(path)
        )
        th.save(self.critic.state_dict(), "{}/critic.th".format(path))

    def load_models(self, path):
        self.mac.load_models(path)
        self.agent_optimiser.load_state_dict(
            th.load(
                "{}/actor_opt.th".format(path),
                map_location=lambda storage, loc: storage,
            )
        )
        self.critic_optimiser.load_state_dict(
            th.load(
                "{}/critic_opt.th".format(path),
                map_location=lambda storage, loc: storage,
            )
        )
        self.critic.load_state_dict(
            th.load(
                "{}/critic.th".format(path),
                map_location=lambda storage, loc: storage,
            )
        )
