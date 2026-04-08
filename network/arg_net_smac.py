import torch
import torch.nn as nn
import torch.nn.functional as F

class Time_Agent_Transformer(nn.Module):
    """
    ARG 核心网络：严格按照 AREL 论文实现的双重注意力架构
    支持时空双重掩码（Time Isolation Mask & Agent Active Mask）的高维动态广播
    """
    def __init__(self, emb, heads, depth, seq_length, n_agents, agent=True, comp=True):
        super().__init__()
        self.n_agents = n_agents
        self.seq_length = seq_length
        self.hidden_dim = 64
        self.use_agent_attn = agent
        self.heads = heads  # 必须保存头数，供后续 3D Mask 膨胀计算使用
        
        # ==========================================
        # 1. 增强版特征压缩 (MLP Encoder)
        # ==========================================
        self.obs_proj = nn.Sequential(
            nn.Linear(emb, 128),
            nn.LayerNorm(128), 
            nn.ReLU(),
            nn.Linear(128, self.hidden_dim)
        )
        
        self.pos_embedding = nn.Parameter(torch.randn(1, 1, seq_length, self.hidden_dim))
        
        # ==========================================
        # 2. 时间注意力层 (Temporal Attention)
        # ==========================================
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim, 
            nhead=heads, 
            dim_feedforward=self.hidden_dim * 2, 
            batch_first=True
        )
        self.temporal_transformer = nn.TransformerEncoder(temporal_layer, num_layers=depth)
        
        # ==========================================
        # 3. 智能体注意力层 (Agent Attention)
        # ==========================================
        if self.use_agent_attn:
            agent_layer = nn.TransformerEncoderLayer(
                d_model=self.hidden_dim, 
                nhead=heads, 
                dim_feedforward=self.hidden_dim * 2, 
                batch_first=True
            )
            self.agent_transformer = nn.TransformerEncoder(agent_layer, num_layers=1) 
        
        # ==========================================
        # 4. 信用分配多层感知机 (Deep Sets)
        # ==========================================
        self.g1 = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim), 
            nn.LayerNorm(self.hidden_dim), 
            nn.ReLU()
        )
        self.g2 = nn.Sequential(
            nn.Linear(self.hidden_dim, 32), 
            nn.ReLU(), 
            nn.Linear(32, 1)
        )

    def forward(self, obs_arg, time_mask=None, active_masks=None):
        """
        obs_arg: [B, N, T, Obs_Dim]
        time_mask: [B, T, T] (包含因果防穿越 + 局号物理隔离)
        active_masks: [B, N, T, 1] (死者过滤掩码)
        """
        B, N, T, _ = obs_arg.shape
        
        # ------------------------------------------
        # 阶段 A: 特征提炼与定位
        # ------------------------------------------
        x = self.obs_proj(obs_arg) 
        x = x + self.pos_embedding[:, :, :T, :] 
        
        # ------------------------------------------
        # 阶段 B: 时间因果注意力 (局号隔离结界)
        # ------------------------------------------
        x_tem = x.view(B * N, T, self.hidden_dim) # [B*N, T, H]
        
        # 【极其硬核的掩码广播机制】
        if time_mask is not None:
            # 输入的 time_mask 是 [B, T, T]
            # PyTorch 的 MHA 需要的 3D mask 形状严格为 [Batch * Heads, T, T]
            # 此时的 Batch 是 (B * N)，所以我们需要构造 [B * N * Heads, T, T]
            # 步骤：先展开为 [B, 1, 1, T, T] -> 膨胀为 [B, N, Heads, T, T] -> 压扁
            time_mask_expanded = time_mask.unsqueeze(1).unsqueeze(2).expand(-1, N, self.heads, -1, -1)
            time_mask_expanded = time_mask_expanded.reshape(B * N * self.heads, T, T)
        else:
            time_mask_expanded = torch.triu(torch.ones(T, T, device=x.device) * float('-inf'), diagonal=1)
            
        tem_out = self.temporal_transformer(x_tem, mask=time_mask_expanded) 
        tem_out = tem_out.view(B, N, T, self.hidden_dim)
        
        # 【死者过滤 - 时间维度】：直接剥离死者特征
        if active_masks is not None:
            tem_out = tem_out * active_masks

        # ------------------------------------------
        # 阶段 C: 智能体注意力 (死者 Padding 强杀)
        # ------------------------------------------
        if self.use_agent_attn:
            # 切换视角为同一时间帧内的互视：[B*T, N, H]
            x_agt = tem_out.transpose(1, 2).contiguous() 
            x_agt = x_agt.view(B * T, N, self.hidden_dim) 
            
            # 【空间掩码注入】：让活着的智能体绝对看不到死者
            if active_masks is not None:
                # active_masks: [B, N, T, 1] -> 转换为 [B*T, N] 的 Bool 矩阵
                # True 代表需要被 Mask 掉 (死者)
                pad_mask = (active_masks.squeeze(-1).transpose(1, 2).contiguous().view(B * T, N) == 0)
                agt_out = self.agent_transformer(x_agt, src_key_padding_mask=pad_mask)
            else:
                agt_out = self.agent_transformer(x_agt)
                
            Z = agt_out.view(B, T, N, self.hidden_dim)
            
            # 双重保险过滤
            if active_masks is not None:
                Z = Z * active_masks.transpose(1, 2).contiguous()
        else:
            Z = tem_out.transpose(1, 2).contiguous() 
            
        # ------------------------------------------
        # 阶段 D: Deep Sets 坍缩与奖励生成
        # ------------------------------------------
        g1_out = self.g1(Z) # [B, T, N, H]
        
        # 在求和时，仅对活着的智能体特征求和，防止死者的 Bias 污染全局惊奇度
        if active_masks is not None:
            mask_T_N = active_masks.squeeze(-1).transpose(1, 2).unsqueeze(-1) # [B, T, N, 1]
            g1_out = g1_out * mask_T_N
            
        sum_agents = g1_out.sum(dim=2) # [B, T, H]
        
        r_pred_time_wise = self.g2(sum_agents).squeeze(-1) # [B, T]
        
        # 完美对齐 runner 中的 `_, x_time_wise = self.arg_net(...)` 接口
        return None, r_pred_time_wise