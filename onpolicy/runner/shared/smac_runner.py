import time
import wandb
import numpy as np
from functools import reduce
import torch
from onpolicy.runner.shared.base_runner import Runner

# --- 引入自定义探索模块 (ARG) 及其依赖 ---
import math
import copy
import torch.nn.functional as F
from collections import deque
from network.b_net import GlobalRewardPredictor
from network.arg_net import Time_Agent_Transformer

# =========================================================
# [核心组件 1] 进化版：基于均值与截断的微操效率门控器 (Efficiency Gate)
# =========================================================
class RewardBufferGate:
    def __init__(self, buffer_size=320, reward_clip=10.0):
        self.buffer_size = buffer_size
        self.score_buffer = deque(maxlen=buffer_size)
        self.reward_clip = reward_clip

    def apply_gate(self, env_rewards, mask):
        clipped_rewards = torch.clamp(env_rewards, min=-self.reward_clip, max=self.reward_clip)
        valid_steps = mask.sum(dim=1).squeeze(-1) 
        efficiency_scores = (clipped_rewards * mask).sum(dim=1).squeeze(-1) / (valid_steps + 1e-8) 
        
        if len(self.score_buffer) < 10: 
            gate_mask = torch.ones_like(efficiency_scores)
        else:
            # 消除隐式设备拷贝开销，使用异步传输
            baseline_np = np.array(self.score_buffer, dtype=np.float32)
            baseline_tensor = torch.from_numpy(baseline_np).to(efficiency_scores.device, non_blocking=True)
            baseline_efficiency = baseline_tensor.mean()
            gate_mask = (efficiency_scores > baseline_efficiency).float()
            
        self.score_buffer.extend(efficiency_scores.detach().cpu().numpy().tolist())
        return gate_mask 

def _t2n(x):
    return x.detach().cpu().numpy()

class SMACRunner(Runner):
    def __init__(self, config):
        super(SMACRunner, self).__init__(config)

        # =========================================================
        # 1. 初始化 ARG 相关网络与优化器
        # =========================================================
        # [第一性原理]：直接从已分配好的底层内存中读取绝对正确的物理维度！
        self.state_dim = self.buffer.share_obs.shape[-1]
        self.obs_dim = self.buffer.obs.shape[-1]
        
        if hasattr(self.envs.action_space[0], 'n'):
            self.n_actions = self.envs.action_space[0].n
        else:
            self.n_actions = self.envs.action_space[0].shape[0]

        self.b_net = GlobalRewardPredictor(
            state_dim=self.state_dim,
            n_agents=self.num_agents,
            n_actions=self.n_actions,
            hidden_dim=128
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
            comp=True
        ).to(self.device)

        self.arg_gate = RewardBufferGate(
            buffer_size=getattr(self.all_args, "gate_buffer_size", 320),
            reward_clip=10.0
        )

        self.b_optimizer = torch.optim.Adam(self.b_net.parameters(), lr=self.all_args.lr)
        self.arg_optimizer = torch.optim.Adam(self.arg_net.parameters(), lr=getattr(self.all_args, "lr_arel", 1e-4))
        
        self.learn_calls = 0
        
        # [性能优化]：预分配 one-hot 张量内存，避免每次 step 反复申请显存
        self.u_onehot = None

    def run(self):
        self.warmup()   
        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

        last_battles_game = np.zeros(self.n_rollout_threads, dtype=np.float32)
        last_battles_won = np.zeros(self.n_rollout_threads, dtype=np.float32)

        for episode in range(episodes):
            if self.use_linear_lr_decay:
                self.trainer.policy.lr_decay(episode, episodes)

            # --- 1. 流水线数据收集 ---
            for step in range(self.episode_length):
                values, actions, action_log_probs, rnn_states, rnn_states_critic = self.collect(step)
                obs, share_obs, rewards, dones, infos, available_actions = self.envs.step(actions)
                data = obs, share_obs, rewards, dones, infos, available_actions, \
                       values, actions, action_log_probs, \
                       rnn_states, rnn_states_critic 
                self.insert(data)

            # --- 2. ARG 时空注资 ---
            self.learn_calls += 1
            T = self.episode_length
            B = self.n_rollout_threads
            N = self.num_agents

            t_obs = torch.FloatTensor(self.buffer.obs[:-1]).to(self.device)
            t_share_obs = torch.FloatTensor(self.buffer.share_obs[:-1]).to(self.device)
            t_actions = torch.LongTensor(self.buffer.actions).to(self.device)
            t_rewards = torch.FloatTensor(self.buffer.rewards).to(self.device)   # ✅ 修复：不切片，它本来就是 T
            t_masks = torch.FloatTensor(self.buffer.masks[:-1]).to(self.device)             
            t_active_masks = torch.FloatTensor(self.buffer.active_masks[:-1]).to(self.device)

            obs_arg = t_obs.permute(1, 2, 0, 3).contiguous() 
            s_bnet = t_share_obs[:, :, 0, :].permute(1, 0, 2).contiguous() 
            
            # [性能优化]：复用显存，极速构建 one-hot
            if self.u_onehot is None or self.u_onehot.shape != (B, T, N, self.n_actions):
                self.u_onehot = torch.zeros(B, T, N, self.n_actions, device=self.device)
            else:
                self.u_onehot.zero_()
            self.u_onehot.scatter_(3, t_actions.permute(1, 0, 2, 3), 1.0)
            u_onehot = self.u_onehot
            
            # [环境奖励防爆处理]
            r_env = t_rewards[:, :, 0, :].permute(1, 0, 2).contiguous()    
            r_env = torch.clamp(r_env, min=-1e3, max=1e3) 
            r_env = torch.nan_to_num(r_env, nan=0.0, posinf=0.0, neginf=0.0)

            env_masks = t_masks[:, :, 0, :].permute(1, 0, 2).contiguous()  
            active_masks_arg = t_active_masks.permute(1, 2, 0, 3).contiguous() 

            # [局号生成核心修正 + 性能优化]：直接拼接 float，省去多余强转
            env_masks_flat = env_masks.squeeze(-1) 
            episode_boundary = env_masks_flat[:, 1:] < env_masks_flat[:, :-1]  
            episode_boundary_pad = torch.cat([torch.zeros(B, 1, device=env_masks.device), episode_boundary.float()], dim=1) 
            
            episode_ids = torch.cumsum(episode_boundary_pad, dim=1)  
            episode_ids_expand = episode_ids.unsqueeze(2) 
            episode_mask = (episode_ids_expand == episode_ids_expand.transpose(1, 2)).float()  
            
            causal_mask = torch.tril(torch.ones(T, T, device=self.device)).unsqueeze(0).expand(B, -1, -1)  
            time_isolation_mask = episode_mask * causal_mask  
            time_mask = torch.where(time_isolation_mask == 1, torch.tensor(0.0, device=self.device), torch.tensor(-1e9, device=self.device))

            # --- 3. 训练 B_net ---
            pred_r = self.b_net(s_bnet, u_onehot)
            loss_b = (((pred_r - r_env) ** 2) * env_masks).sum() / (env_masks.sum() + 1e-8)
            
            self.b_optimizer.zero_grad()
            loss_b.backward()
            
            # [梯度NaN防护]
            for name, param in self.b_net.named_parameters():
                if param.grad is not None:
                    if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                        param.grad = None
            
            torch.nn.utils.clip_grad_norm_(self.b_net.parameters(), 10.0)
            self.b_optimizer.step()

            # --- 4. 训练 ARG_net ---
            with torch.no_grad():
                pred_r_target = self.b_net_target(s_bnet, u_onehot)
            local_surprise = ((r_env - pred_r_target.detach()) ** 2) * env_masks
            E_total = local_surprise.sum(dim=1) 
            T_mask = env_masks.sum(dim=1) 

            _, x_time_wise = self.arg_net(
                obs_arg, 
                time_mask=time_mask,  
                active_masks=active_masks_arg  
            )
            e_predict = x_time_wise.unsqueeze(-1) * env_masks 
            
            sum_e_predict = e_predict.sum(dim=1)
            loss_r_arg = (((sum_e_predict - E_total) ** 2) / (T_mask + 1e-8)).mean()
            
            e_mean = sum_e_predict / (T_mask + 1e-8)
            variance_per_step = ((e_predict - e_mean.unsqueeze(1)) ** 2) * env_masks
            loss_v_arg = (variance_per_step.sum(dim=1) / (T_mask + 1e-8)).mean()
            
            omega = getattr(self.all_args, "arel_omega", 20.0)
            loss_arg = loss_r_arg + omega * loss_v_arg
            
            self.arg_optimizer.zero_grad()
            loss_arg.backward()
            
            # [梯度NaN防护]
            for name, param in self.arg_net.named_parameters():
                if param.grad is not None:
                    if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                        param.grad = None
                        
            torch.nn.utils.clip_grad_norm_(self.arg_net.parameters(), 10.0)
            self.arg_optimizer.step()

            # --- 5. 门控验证与安全标准化 ---
            base_beta = getattr(self.all_args, "beta_curiosity", 0.1)
            warmup_steps = getattr(self.all_args, "curiosity_warmup_steps", 500000.0)
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads
            
            warmup_coeff = 1.0 - math.exp(- ((total_num_steps / warmup_steps) ** 2)) if total_num_steps < warmup_steps * 3 else 1.0
            dynamic_beta = base_beta * warmup_coeff
            
            gate_mask = self.arg_gate.apply_gate(r_env, env_masks) 
            gate_mask_expanded = gate_mask.unsqueeze(1).unsqueeze(2).expand(-1, T, -1) 
            e_gated_raw = e_predict.detach() * gate_mask_expanded
            
            valid_elements = (e_gated_raw > 0).float()
            valid_count = valid_elements.sum()
            
            if valid_count > 0:
                e_mean_batch = (e_gated_raw * valid_elements).sum() / valid_count
                e_std_batch = torch.sqrt(((e_gated_raw - e_mean_batch) ** 2 * valid_elements).sum() / valid_count + 1e-8)
                e_std_batch = torch.clamp(e_std_batch, min=1e-4)
                e_predict_gated = ((e_gated_raw - e_mean_batch) / e_std_batch) * valid_elements
                e_predict_gated = torch.clamp(e_predict_gated, -5.0, 5.0) 
            else:
                e_predict_gated = torch.zeros_like(e_gated_raw)

            # --- 6. 安全内存注资 ---
            intrinsic_rewards = dynamic_beta * e_predict_gated 
            intrinsic_rewards_TBN = intrinsic_rewards.permute(1, 0, 2).unsqueeze(2).expand(T, B, N, 1).cpu().numpy()
            
            # print(f"\n[ARG 验血] 当前Beta: {dynamic_beta:.4f}, 门控通过率: {gate_mask.mean().item():.2f}")
            # print(f"[ARG 验血] 注入奖励 Max: {intrinsic_rewards_TBN.max():.4f}, Min: {intrinsic_rewards_TBN.min():.4f}")
            # print(f"[ARG 验血] 原始奖励均值: {self.buffer.rewards[:-1].mean():.4f}")


            buffer_rewards = self.buffer.rewards.copy()
            # [极致防御]：防止隐性广播摧毁内存结构
            if buffer_rewards.shape != intrinsic_rewards_TBN.shape:
                raise ValueError(f"维度异常拦截! Buffer: {buffer_rewards.shape}, Intrinsic: {intrinsic_rewards_TBN.shape}")
            buffer_rewards += intrinsic_rewards_TBN
            self.buffer.rewards = buffer_rewards

            # --- 7. Target更新与日志聚合 ---
            target_update_cycle = getattr(self.all_args, "target_update_cycle", 10)
            if self.learn_calls == 1 or self.learn_calls % target_update_cycle == 0:
                with torch.no_grad(): # [梯度守卫] 绝对剥离计算图
                    self.b_net_target.load_state_dict(self.b_net.state_dict())
                    self.b_net_target.eval()
            
            # [性能优化]：纯 GPU 态聚合计算，最后只做一次 .item() 同步
            mean_intrinsic = torch.nan_to_num(e_predict.sum() / (T_mask.sum() + 1e-8), nan=0.0, posinf=0.0, neginf=0.0).item()
            valid_ratio = torch.clamp(valid_count / (B * T), 0.0, 1.0).item() if (B * T) > 0 else 0.0

            self.train_infos_arg = {
                "ARG/loss_b_net": loss_b.item(),
                "ARG/arg_loss_reg": loss_r_arg.item(),
                "ARG/arg_loss_var": loss_v_arg.item(),
                "ARG/mean_intrinsic_reward": mean_intrinsic,
                "ARG/gate_pass_rate": gate_mask.mean().item(),
                "ARG/dynamic_beta": dynamic_beta,
                "ARG/episode_count": episode_ids.max().item() + 1,
                "ARG/valid_element_ratio": valid_ratio
            }

            # --- 8. 原生 PPO 学习流程 ---
            self.compute()
            train_infos = self.train()
            train_infos.update(self.train_infos_arg)
            
            # --- 以下为原生保存与日志功能 ---
            if (episode % self.save_interval == 0 or episode == episodes - 1):
                self.save()

            if episode % self.log_interval == 0:
                end = time.time()
                print("\n Map {} Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.\n"
                        .format(self.all_args.map_name,
                                self.algorithm_name,
                                self.experiment_name,
                                episode,
                                episodes,
                                total_num_steps,
                                self.num_env_steps,
                                int(total_num_steps / (end - start))))

                if self.env_name in ["StarCraft2", "SMACv2", "SMAC", "StarCraft2v2"]:
                    battles_won = []
                    battles_game = []
                    incre_battles_won = []
                    incre_battles_game = []                    

                    for i, info in enumerate(infos):
                        if 'battles_won' in info[0].keys():
                            battles_won.append(info[0]['battles_won'])
                            incre_battles_won.append(info[0]['battles_won']-last_battles_won[i])
                        if 'battles_game' in info[0].keys():
                            battles_game.append(info[0]['battles_game'])
                            incre_battles_game.append(info[0]['battles_game']-last_battles_game[i])

                    incre_win_rate = np.sum(incre_battles_won)/np.sum(incre_battles_game) if np.sum(incre_battles_game)>0 else 0.0
                    print("incre win rate is {}.".format(incre_win_rate))
                    if self.use_wandb:
                        wandb.log({"incre_win_rate": incre_win_rate}, step=total_num_steps)
                    else:
                        self.writter.add_scalars("incre_win_rate", {"incre_win_rate": incre_win_rate}, total_num_steps)
                    
                    last_battles_game = battles_game
                    last_battles_won = battles_won

                train_infos['dead_ratio'] = 1 - self.buffer.active_masks.sum() / reduce(lambda x, y: x*y, list(self.buffer.active_masks.shape)) 
                self.log_train(train_infos, total_num_steps)

            if episode % self.eval_interval == 0 and self.use_eval:
                self.eval(total_num_steps)

    def warmup(self):
        obs, share_obs, available_actions = self.envs.reset()
        if not self.use_centralized_V:
            share_obs = obs
        self.buffer.share_obs[0] = share_obs.copy()
        self.buffer.obs[0] = obs.copy()
        self.buffer.available_actions[0] = available_actions.copy()

    @torch.no_grad()
    def collect(self, step):
        self.trainer.prep_rollout()
        value, action, action_log_prob, rnn_state, rnn_state_critic \
            = self.trainer.policy.get_actions(np.concatenate(self.buffer.share_obs[step]),
                                            np.concatenate(self.buffer.obs[step]),
                                            np.concatenate(self.buffer.rnn_states[step]),
                                            np.concatenate(self.buffer.rnn_states_critic[step]),
                                            np.concatenate(self.buffer.masks[step]),
                                            np.concatenate(self.buffer.available_actions[step]))
        values = np.array(np.split(_t2n(value), self.n_rollout_threads))
        actions = np.array(np.split(_t2n(action), self.n_rollout_threads))
        action_log_probs = np.array(np.split(_t2n(action_log_prob), self.n_rollout_threads))
        rnn_states = np.array(np.split(_t2n(rnn_state), self.n_rollout_threads))
        rnn_states_critic = np.array(np.split(_t2n(rnn_state_critic), self.n_rollout_threads))

        return values, actions, action_log_probs, rnn_states, rnn_states_critic

    def insert(self, data):
        obs, share_obs, rewards, dones, infos, available_actions, \
        values, actions, action_log_probs, rnn_states, rnn_states_critic = data

        dones_env = np.all(dones, axis=1)

        rnn_states[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        rnn_states_critic[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, *self.buffer.rnn_states_critic.shape[3:]), dtype=np.float32)

        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

        active_masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        active_masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)
        active_masks[dones_env == True] = np.ones(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

        bad_masks = np.array([[[0.0] if info[agent_id]['bad_transition'] else [1.0] for agent_id in range(self.num_agents)] for info in infos])
        
        if not self.use_centralized_V:
            share_obs = obs

        self.buffer.insert(share_obs, obs, rnn_states, rnn_states_critic,
                           actions, action_log_probs, values, rewards, masks, bad_masks, active_masks, available_actions)

    def log_train(self, train_infos, total_num_steps):
        train_infos["average_step_rewards"] = np.mean(self.buffer.rewards)
        for k, v in train_infos.items():
            if self.use_wandb:
                wandb.log({k: v}, step=total_num_steps)
            else:
                self.writter.add_scalars(k, {k: v}, total_num_steps)
    
    @torch.no_grad()
    def eval(self, total_num_steps):
        eval_battles_won = 0
        eval_episode = 0

        eval_episode_rewards = []
        one_episode_rewards = []

        eval_obs, eval_share_obs, eval_available_actions = self.eval_envs.reset()

        eval_rnn_states = np.zeros((self.n_eval_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

        while True:
            self.trainer.prep_rollout()
            if self.algorithm_name == "mat" or self.algorithm_name == "mat_dec":
                eval_actions, eval_rnn_states = \
                    self.trainer.policy.act(np.concatenate(eval_share_obs),
                                            np.concatenate(eval_obs),
                                            np.concatenate(eval_rnn_states),
                                            np.concatenate(eval_masks),
                                            np.concatenate(eval_available_actions),
                                            deterministic=True)
            else:
                eval_actions, eval_rnn_states = \
                    self.trainer.policy.act(np.concatenate(eval_obs),
                                            np.concatenate(eval_rnn_states),
                                            np.concatenate(eval_masks),
                                            np.concatenate(eval_available_actions),
                                            deterministic=True)
            eval_actions = np.array(np.split(_t2n(eval_actions), self.n_eval_rollout_threads))
            eval_rnn_states = np.array(np.split(_t2n(eval_rnn_states), self.n_eval_rollout_threads))
            
            eval_obs, eval_share_obs, eval_rewards, eval_dones, eval_infos, eval_available_actions = self.eval_envs.step(eval_actions)
            one_episode_rewards.append(eval_rewards)

            eval_dones_env = np.all(eval_dones, axis=1)
            eval_rnn_states[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)

            eval_masks = np.ones((self.all_args.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
            eval_masks[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

            for eval_i in range(self.n_eval_rollout_threads):
                if eval_dones_env[eval_i]:
                    eval_episode += 1
                    eval_episode_rewards.append(np.sum(one_episode_rewards, axis=0))
                    one_episode_rewards = []
                    if eval_infos[eval_i][0]['won']:
                        eval_battles_won += 1

            if eval_episode >= self.all_args.eval_episodes:
                eval_episode_rewards = np.array(eval_episode_rewards)
                eval_env_infos = {'eval_average_episode_rewards': eval_episode_rewards}                
                self.log_env(eval_env_infos, total_num_steps)
                eval_win_rate = eval_battles_won/eval_episode
                print("eval win rate is {}.".format(eval_win_rate))
                if self.use_wandb:
                    wandb.log({"eval_win_rate": eval_win_rate}, step=total_num_steps)
                else:
                    self.writter.add_scalars("eval_win_rate", {"eval_win_rate": eval_win_rate}, total_num_steps)
                break