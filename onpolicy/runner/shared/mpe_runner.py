import copy
import math
import time
from collections import deque

import imageio
import numpy as np
import torch
import torch.nn.functional as F

from onpolicy.runner.shared.base_runner import Runner
from network.b_net import GlobalRewardPredictor
from network.arg_net import Time_Agent_Transformer


def _t2n(x):
    return x.detach().cpu().numpy()


class RewardBufferGate:
    """Episode-level gate: only use intrinsic shaping on episodes that beat a moving baseline."""

    def __init__(self, buffer_size=320, reward_clip=10.0):
        self.score_buffer = deque(maxlen=buffer_size)
        self.reward_clip = reward_clip

    def apply_gate(self, env_rewards, env_masks):
        clipped_rewards = torch.clamp(env_rewards, min=-self.reward_clip, max=self.reward_clip)
        valid_steps = env_masks.sum(dim=1).squeeze(-1)
        efficiency = (clipped_rewards * env_masks).sum(dim=1).squeeze(-1) / (valid_steps + 1e-8)

        if len(self.score_buffer) < 10:
            gate_mask = torch.ones_like(efficiency)
        else:
            baseline = torch.tensor(
                np.asarray(self.score_buffer, dtype=np.float32),
                device=efficiency.device,
                dtype=efficiency.dtype,
            ).mean()
            gate_mask = (efficiency >= baseline).float()

        self.score_buffer.extend(efficiency.detach().cpu().numpy().tolist())
        return gate_mask


class MPERunner(Runner):
    """ATLAS runner for cooperative MPE with raw env-reward logging and task-completion metrics."""

    def __init__(self, config):
        super(MPERunner, self).__init__(config)

        self.obs_dim = self.buffer.obs.shape[-1]
        if self.use_centralized_V:
            self.state_dim = self.buffer.share_obs.shape[-1]
        else:
            self.state_dim = self.obs_dim * self.num_agents

        action_space = self.envs.action_space[0]
        action_type = action_space.__class__.__name__
        if action_type == "Discrete":
            self.is_multidiscrete = False
            self.action_branches = [action_space.n]
            self.n_actions = action_space.n
        elif action_type == "MultiDiscrete":
            self.is_multidiscrete = True
            self.action_branches = (np.asarray(action_space.high, dtype=np.int64) + 1).tolist()
            self.n_actions = int(np.sum(self.action_branches))
        else:
            raise NotImplementedError(f"Unsupported MPE action space for ATLAS: {action_type}")

        self.b_net = GlobalRewardPredictor(
            state_dim=self.state_dim,
            n_agents=self.num_agents,
            n_actions=self.n_actions,
            hidden_dim=getattr(self.all_args, "b_hidden_dim", 128),
        ).to(self.device)

        self.b_net_target = copy.deepcopy(self.b_net)
        for param in self.b_net_target.parameters():
            param.requires_grad = False
        self.b_net_target.eval()

        self.arg_net = Time_Agent_Transformer(
            emb=self.obs_dim,
            heads=getattr(self.all_args, "n_heads", 4),
            depth=getattr(self.all_args, "arel_depth", 2),
            seq_length=self.episode_length,
            n_agents=self.num_agents,
            agent=True,
            comp=True,
        ).to(self.device)

        self.arg_gate = RewardBufferGate(
            buffer_size=getattr(self.all_args, "gate_buffer_size", 320),
            reward_clip=getattr(self.all_args, "gate_reward_clip", 10.0),
        )

        self.b_optimizer = torch.optim.Adam(
            self.b_net.parameters(), lr=getattr(self.all_args, "lr_b", self.all_args.lr)
        )
        self.arg_optimizer = torch.optim.Adam(
            self.arg_net.parameters(), lr=getattr(self.all_args, "lr_arel", 1e-4)
        )

        self.learn_calls = 0
        self.u_onehot = None

    def _build_actions_env(self, actions, action_space):
        action_type = action_space.__class__.__name__
        if action_type == "MultiDiscrete":
            branch_num = action_space.shape if isinstance(action_space.shape, int) else int(action_space.shape[0])
            env_actions = []
            for i in range(branch_num):
                env_actions.append(np.eye(action_space.high[i] + 1)[actions[:, :, i]])
            return np.concatenate(env_actions, axis=2)
        if action_type == "Discrete":
            return np.squeeze(np.eye(action_space.n)[actions], axis=2)
        raise NotImplementedError

    def _build_bnet_state(self, t_obs, t_share_obs):
        if self.use_centralized_V:
            return t_share_obs[:, :, 0, :].permute(1, 0, 2).contiguous()
        return t_obs.reshape(t_obs.shape[0], t_obs.shape[1], -1).permute(1, 0, 2).contiguous()

    def _build_joint_action_features(self, t_actions, B, T, N):
        if self.u_onehot is None or self.u_onehot.shape != (B, T, N, self.n_actions):
            self.u_onehot = torch.zeros(B, T, N, self.n_actions, device=self.device)
        else:
            self.u_onehot.zero_()

        actions_btna = t_actions.permute(1, 0, 2, 3).long().contiguous()

        if not self.is_multidiscrete:
            self.u_onehot.scatter_(3, actions_btna, 1.0)
            return self.u_onehot

        offset = 0
        for branch_id, branch_dim in enumerate(self.action_branches):
            branch_actions = actions_btna[..., branch_id:branch_id + 1]
            self.u_onehot[..., offset:offset + branch_dim].scatter_(3, branch_actions, 1.0)
            offset += branch_dim
        return self.u_onehot

    def _build_time_mask(self, env_masks):
        B, T, _ = env_masks.shape
        env_masks_flat = env_masks.squeeze(-1)
        episode_boundary = env_masks_flat[:, 1:] < env_masks_flat[:, :-1]
        episode_boundary_pad = torch.cat(
            [torch.zeros(B, 1, device=env_masks.device), episode_boundary.float()], dim=1
        )
        episode_ids = torch.cumsum(episode_boundary_pad, dim=1)
        same_episode = (episode_ids.unsqueeze(2) == episode_ids.unsqueeze(1)).float()
        causal = torch.tril(torch.ones(T, T, device=env_masks.device)).unsqueeze(0).expand(B, -1, -1)
        allowed = same_episode * causal
        return torch.where(
            allowed > 0,
            torch.zeros(1, device=env_masks.device),
            torch.full((1,), -1e9, device=env_masks.device),
        ), episode_ids

    def _safe_backward(self, loss, optimizer, module, max_grad_norm=10.0):
        if loss is None or not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            return False

        optimizer.zero_grad()
        loss.backward()
        for param in module.parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                param.grad = None
        torch.nn.utils.clip_grad_norm_(module.parameters(), max_grad_norm)
        optimizer.step()
        return True

    def _normalize_intrinsic(self, e_raw, valid_mask):
        valid_count = valid_mask.sum()
        if valid_count.item() <= 0:
            return torch.zeros_like(e_raw)

        mean = (e_raw * valid_mask).sum() / (valid_count + 1e-8)
        var = (((e_raw - mean) ** 2) * valid_mask).sum() / (valid_count + 1e-8)
        std = torch.sqrt(torch.clamp(var, min=1e-8))
        z = ((e_raw - mean) / std) * valid_mask
        z = torch.clamp(z, min=0.0, max=getattr(self.all_args, "intrinsic_clip", 5.0))
        return z

    def _extract_metrics_from_obs(self, obs_batch):
        """
        For custom long-horizon scenarios, the observation appends an 8-dim global tail:
        [progress_ratio, unlocked_stage, success, decoy_hits_norm, final_hold_norm,
         key0_hold_norm, key1_hold_norm, key2_hold_norm]
        obs_batch: [n_env, n_agent, obs_dim]
        """
        tail = obs_batch[:, 0, -8:]
        progress_ratio = tail[:, 0]
        unlocked_stage = tail[:, 1]
        success = tail[:, 2]
        decoy_hits_norm = tail[:, 3]
        final_hold_norm = tail[:, 4]
        return {
            "success": success,
            "unlock_rate": np.clip(unlocked_stage / max(1.0, getattr(self.all_args, "num_keys", 3)), 0.0, 1.0),
            "stage_progress": unlocked_stage,
            "completion_ratio": progress_ratio,
            "decoy_hits": decoy_hits_norm * float(getattr(self.all_args, "num_decoys", 3)),
            "final_hold_ratio": final_hold_norm,
        }

    def run(self):
        self.warmup()

        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

        for episode in range(episodes):
            if self.use_linear_lr_decay:
                self.trainer.policy.lr_decay(episode, episodes)

            last_infos = None
            for step in range(self.episode_length):
                values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env = self.collect(step)
                obs, rewards, dones, infos = self.envs.step(actions_env)
                data = obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic
                self.insert(data)
                last_infos = infos

            self.learn_calls += 1
            T = self.episode_length
            B = self.n_rollout_threads
            N = self.num_agents
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads

            raw_env_buffer_rewards = self.buffer.rewards.copy()

            t_obs = torch.as_tensor(self.buffer.obs[:-1], dtype=torch.float32, device=self.device)
            t_share_obs = torch.as_tensor(self.buffer.share_obs[:-1], dtype=torch.float32, device=self.device)
            t_actions = torch.as_tensor(self.buffer.actions, dtype=torch.long, device=self.device)
            t_rewards = torch.as_tensor(raw_env_buffer_rewards, dtype=torch.float32, device=self.device)
            t_masks = torch.as_tensor(self.buffer.masks[:-1], dtype=torch.float32, device=self.device)

            obs_arg = t_obs.permute(1, 2, 0, 3).contiguous()
            s_bnet = self._build_bnet_state(t_obs, t_share_obs)
            u_onehot = self._build_joint_action_features(t_actions, B, T, N)

            r_env = t_rewards[:, :, 0, :].permute(1, 0, 2).contiguous()
            r_env = torch.nan_to_num(torch.clamp(r_env, min=-50.0, max=50.0), nan=0.0, posinf=0.0, neginf=0.0)

            env_masks = t_masks[:, :, 0, :].permute(1, 0, 2).contiguous()
            active_masks_arg = torch.ones((B, N, T, 1), dtype=torch.float32, device=self.device)
            time_mask, episode_ids = self._build_time_mask(env_masks)

            pred_r = self.b_net(s_bnet, u_onehot)
            pred_r = torch.nan_to_num(pred_r, nan=0.0, posinf=0.0, neginf=0.0)
            loss_b = (((pred_r - r_env) ** 2) * env_masks).sum() / (env_masks.sum() + 1e-8)
            b_updated = self._safe_backward(loss_b, self.b_optimizer, self.b_net)

            with torch.no_grad():
                pred_r_target = self.b_net_target(s_bnet, u_onehot)
                pred_r_target = torch.nan_to_num(pred_r_target, nan=0.0, posinf=0.0, neginf=0.0)

            local_surprise = ((r_env - pred_r_target) ** 2) * env_masks
            local_surprise = torch.nan_to_num(local_surprise, nan=0.0, posinf=0.0, neginf=0.0)
            E_total = local_surprise.sum(dim=1)
            T_mask = env_masks.sum(dim=1)

            _, x_time_wise = self.arg_net(obs_arg, time_mask=time_mask, active_masks=active_masks_arg)
            x_time_wise = torch.nan_to_num(x_time_wise, nan=0.0, posinf=0.0, neginf=0.0)
            e_predict = F.relu(x_time_wise).unsqueeze(-1) * env_masks

            sum_e_predict = e_predict.sum(dim=1)
            loss_r = (((sum_e_predict - E_total) ** 2) / (T_mask + 1e-8)).mean()
            mean_e = sum_e_predict / (T_mask + 1e-8)
            variance_per_step = ((e_predict - mean_e.unsqueeze(1)) ** 2) * env_masks
            loss_v = (variance_per_step.sum(dim=1) / (T_mask + 1e-8)).mean()

            omega = getattr(self.all_args, "arel_omega", 5.0)
            loss_arg = loss_r + omega * loss_v
            arg_updated = self._safe_backward(loss_arg, self.arg_optimizer, self.arg_net)

            base_beta = getattr(self.all_args, "beta_curiosity", 0.02)
            warmup_steps = float(getattr(self.all_args, "curiosity_warmup_steps", 5e5))
            warmup_coeff = 1.0 - math.exp(-((total_num_steps / warmup_steps) ** 2))
            dynamic_beta = base_beta * min(1.0, warmup_coeff)

            gate_mask = self.arg_gate.apply_gate(r_env.detach(), env_masks)
            gate_mask_expanded = gate_mask.unsqueeze(1).unsqueeze(2)
            valid_mask = env_masks * gate_mask_expanded

            e_gated = e_predict.detach() * gate_mask_expanded
            e_norm = self._normalize_intrinsic(e_gated, valid_mask)
            intrinsic_rewards = dynamic_beta * e_norm
            intrinsic_rewards = torch.nan_to_num(intrinsic_rewards, nan=0.0, posinf=0.0, neginf=0.0)

            intrinsic_rewards_tbn = intrinsic_rewards.permute(1, 0, 2).unsqueeze(2).expand(T, B, N, 1)
            intrinsic_rewards_np = intrinsic_rewards_tbn.detach().cpu().numpy().astype(np.float32)
            intrinsic_rewards_np = np.nan_to_num(intrinsic_rewards_np, nan=0.0, posinf=0.0, neginf=0.0)

            self.buffer.rewards = np.nan_to_num(raw_env_buffer_rewards + intrinsic_rewards_np, nan=0.0, posinf=0.0, neginf=0.0)

            target_update_cycle = max(1, int(getattr(self.all_args, "target_update_cycle", 10)))
            if self.learn_calls == 1 or self.learn_calls % target_update_cycle == 0:
                with torch.no_grad():
                    self.b_net_target.load_state_dict(self.b_net.state_dict())
                    self.b_net_target.eval()

            self.compute()
            self.buffer.rewards = np.nan_to_num(self.buffer.rewards, nan=0.0, posinf=0.0, neginf=0.0)
            self.buffer.value_preds = np.nan_to_num(self.buffer.value_preds, nan=0.0, posinf=0.0, neginf=0.0)
            self.buffer.returns = np.nan_to_num(self.buffer.returns, nan=0.0, posinf=0.0, neginf=0.0)

            train_infos = self.train()
            train_infos.update(
                {
                    "average_episode_rewards": float(np.mean(raw_env_buffer_rewards) * self.episode_length),
                    "env_average_episode_rewards": float(np.mean(raw_env_buffer_rewards) * self.episode_length),
                    "ATLAS/loss_b_net": float(loss_b.item()) if torch.isfinite(loss_b) else 0.0,
                    "ATLAS/loss_arg_reg": float(loss_r.item()) if torch.isfinite(loss_r) else 0.0,
                    "ATLAS/loss_arg_var": float(loss_v.item()) if torch.isfinite(loss_v) else 0.0,
                    "ATLAS/dynamic_beta": float(dynamic_beta),
                    "ATLAS/gate_pass_rate": float(gate_mask.mean().item()),
                    "ATLAS/mean_intrinsic": float((intrinsic_rewards.sum() / (env_masks.sum() + 1e-8)).item()),
                    "ATLAS/b_updated": float(b_updated),
                    "ATLAS/arg_updated": float(arg_updated),
                    "ATLAS/episode_count_in_buffer": float(episode_ids.max().item() + 1),
                }
            )

            if episode % self.save_interval == 0 or episode == episodes - 1:
                self.save()

            if episode % self.log_interval == 0:
                end = time.time()
                print(
                    "\n Scenario {} Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.\n".format(
                        self.all_args.scenario_name,
                        self.algorithm_name,
                        self.experiment_name,
                        episode,
                        episodes,
                        total_num_steps,
                        self.num_env_steps,
                        int(total_num_steps / (end - start)),
                    )
                )

                env_infos = {}
                if self.env_name == "MPE" and last_infos is not None:
                    for agent_id in range(self.num_agents):
                        idv_rews = []
                        for info in last_infos:
                            if isinstance(info[agent_id], dict) and "individual_reward" in info[agent_id]:
                                idv_rews.append(info[agent_id]["individual_reward"])
                        env_infos[f"agent{agent_id}/individual_rewards"] = idv_rews

                print("average episode env rewards is {}".format(train_infos["average_episode_rewards"]))
                self.log_train(train_infos, total_num_steps)
                self.log_env(env_infos, total_num_steps)

            if episode % self.eval_interval == 0 and self.use_eval:
                self.eval(total_num_steps)

    def warmup(self):
        obs = self.envs.reset()

        if self.use_centralized_V:
            share_obs = obs.reshape(self.n_rollout_threads, -1)
            share_obs = np.expand_dims(share_obs, 1).repeat(self.num_agents, axis=1)
        else:
            share_obs = obs

        self.buffer.share_obs[0] = share_obs.copy()
        self.buffer.obs[0] = obs.copy()

    @torch.no_grad()
    def collect(self, step):
        self.trainer.prep_rollout()
        value, action, action_log_prob, rnn_states, rnn_states_critic = self.trainer.policy.get_actions(
            np.concatenate(self.buffer.share_obs[step]),
            np.concatenate(self.buffer.obs[step]),
            np.concatenate(self.buffer.rnn_states[step]),
            np.concatenate(self.buffer.rnn_states_critic[step]),
            np.concatenate(self.buffer.masks[step]),
        )

        values = np.array(np.split(_t2n(value), self.n_rollout_threads))
        actions = np.array(np.split(_t2n(action), self.n_rollout_threads))
        action_log_probs = np.array(np.split(_t2n(action_log_prob), self.n_rollout_threads))
        rnn_states = np.array(np.split(_t2n(rnn_states), self.n_rollout_threads))
        rnn_states_critic = np.array(np.split(_t2n(rnn_states_critic), self.n_rollout_threads))
        actions_env = self._build_actions_env(actions, self.envs.action_space[0])
        return values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env

    def insert(self, data):
        obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic = data

        rnn_states[dones == True] = np.zeros(
            ((dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32
        )
        rnn_states_critic[dones == True] = np.zeros(
            ((dones == True).sum(), *self.buffer.rnn_states_critic.shape[3:]), dtype=np.float32
        )

        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)

        active_masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        bad_masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)

        if self.use_centralized_V:
            share_obs = obs.reshape(self.n_rollout_threads, -1)
            share_obs = np.expand_dims(share_obs, 1).repeat(self.num_agents, axis=1)
        else:
            share_obs = obs

        rewards = np.nan_to_num(rewards, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        self.buffer.insert(
            share_obs,
            obs,
            rnn_states,
            rnn_states_critic,
            actions,
            action_log_probs,
            values,
            rewards,
            masks,
            bad_masks,
            active_masks,
        )

    @torch.no_grad()
    def eval(self, total_num_steps):
        eval_episode_rewards = []
        eval_obs = self.eval_envs.reset()

        eval_rnn_states = np.zeros(
            (self.n_eval_rollout_threads, *self.buffer.rnn_states.shape[2:]), dtype=np.float32
        )
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

        success_flags = []
        unlock_flags = []
        stage_progress = []
        decoy_hits = []

        for _ in range(self.episode_length):
            self.trainer.prep_rollout()
            eval_action, eval_rnn_states = self.trainer.policy.act(
                np.concatenate(eval_obs),
                np.concatenate(eval_rnn_states),
                np.concatenate(eval_masks),
                deterministic=True,
            )
            eval_actions = np.array(np.split(_t2n(eval_action), self.n_eval_rollout_threads))
            eval_rnn_states = np.array(np.split(_t2n(eval_rnn_states), self.n_eval_rollout_threads))
            eval_actions_env = self._build_actions_env(eval_actions, self.eval_envs.action_space[0])

            eval_obs, eval_rewards, eval_dones, eval_infos = self.eval_envs.step(eval_actions_env)
            eval_episode_rewards.append(eval_rewards)

            for env_i in range(self.n_eval_rollout_threads):
                # 约定 cooperative 场景里每个 agent 的 info 相同，取第 0 个即可
                info0 = eval_infos[env_i][0] if isinstance(eval_infos[env_i], (list, tuple)) else eval_infos[env_i]

                if 'success' in info0:
                    success_flags.append(float(info0['success']))
                if 'unlock' in info0:
                    unlock_flags.append(float(info0['unlock']))
                if 'stage_id' in info0:
                    stage_progress.append(float(info0['stage_id']))
                if 'fake_hit_count' in info0:
                    decoy_hits.append(float(info0['fake_hit_count']))

            eval_rnn_states[eval_dones == True] = np.zeros(
                ((eval_dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32
            )
            eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
            eval_masks[eval_dones == True] = np.zeros(((eval_dones == True).sum(), 1), dtype=np.float32)

        eval_episode_rewards = np.array(eval_episode_rewards)  # [T, B, N, 1] or similar
        per_env_returns = np.sum(eval_episode_rewards, axis=0)  # [B, N, 1] or [B, N]
        eval_average_episode_rewards = float(np.mean(per_env_returns))

        print("eval average episode env rewards: " + str(eval_average_episode_rewards))
        if len(success_flags) > 0:
            print("eval success rate: " + str(np.mean(success_flags)))

        # 关键：传给 log_env 的必须是 list / ndarray，不要是 float
        eval_env_infos = {
            "eval_average_episode_rewards": [eval_average_episode_rewards],
        }

        if len(success_flags) > 0:
            eval_env_infos["eval_success_rate"] = success_flags
        if len(unlock_flags) > 0:
            eval_env_infos["eval_unlock_rate"] = unlock_flags
        if len(stage_progress) > 0:
            eval_env_infos["eval_avg_stage_progress"] = stage_progress
        if len(decoy_hits) > 0:
            eval_env_infos["eval_avg_decoy_hits"] = decoy_hits

        self.log_env(eval_env_infos, total_num_steps)
    @torch.no_grad()
    def render(self):
        envs = self.envs

        all_frames = []
        for _ in range(self.all_args.render_episodes):
            obs = envs.reset()
            if self.all_args.save_gifs:
                image = envs.render("rgb_array")[0][0]
                all_frames.append(image)
            else:
                envs.render("human")

            rnn_states = np.zeros(
                (self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size),
                dtype=np.float32,
            )
            masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
            episode_rewards = []

            for _ in range(self.episode_length):
                calc_start = time.time()
                self.trainer.prep_rollout()
                action, rnn_states = self.trainer.policy.act(
                    np.concatenate(obs),
                    np.concatenate(rnn_states),
                    np.concatenate(masks),
                    deterministic=True,
                )
                actions = np.array(np.split(_t2n(action), self.n_rollout_threads))
                rnn_states = np.array(np.split(_t2n(rnn_states), self.n_rollout_threads))
                actions_env = self._build_actions_env(actions, envs.action_space[0])

                obs, rewards, dones, infos = envs.step(actions_env)
                episode_rewards.append(rewards)

                rnn_states[dones == True] = np.zeros(
                    ((dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32
                )
                masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
                masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)

                if self.all_args.save_gifs:
                    image = envs.render("rgb_array")[0][0]
                    all_frames.append(image)
                    elapsed = time.time() - calc_start
                    if elapsed < self.all_args.ifi:
                        time.sleep(self.all_args.ifi - elapsed)
                else:
                    envs.render("human")

            print("average episode env rewards is: " + str(np.mean(np.sum(np.array(episode_rewards), axis=0))))

        if self.all_args.save_gifs:
            imageio.mimsave(str(self.gif_dir) + "/render.gif", all_frames, duration=self.all_args.ifi)
