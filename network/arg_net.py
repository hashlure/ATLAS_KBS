import torch
import torch.nn as nn


class Time_Agent_Transformer(nn.Module):
    """Stable temporal-agent transformer for ATLAS."""

    def __init__(self, emb, heads, depth, seq_length, n_agents, agent=True, comp=True):
        super().__init__()
        self.n_agents = n_agents
        self.seq_length = seq_length
        self.hidden_dim = 64
        self.use_agent_attn = agent
        self.heads = heads

        self.obs_proj = nn.Sequential(
            nn.Linear(emb, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, self.hidden_dim),
        )
        self.pos_embedding = nn.Parameter(torch.randn(1, 1, seq_length, self.hidden_dim) * 0.02)

        temporal_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=heads,
            dim_feedforward=self.hidden_dim * 2,
            batch_first=True,
            dropout=0.0,
        )
        self.temporal_transformer = nn.TransformerEncoder(temporal_layer, num_layers=depth)

        if self.use_agent_attn:
            agent_layer = nn.TransformerEncoderLayer(
                d_model=self.hidden_dim,
                nhead=heads,
                dim_feedforward=self.hidden_dim * 2,
                batch_first=True,
                dropout=0.0,
            )
            self.agent_transformer = nn.TransformerEncoder(agent_layer, num_layers=1)

        self.g1 = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLU(),
        )
        self.g2 = nn.Sequential(
            nn.Linear(self.hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, obs_arg, time_mask=None, active_masks=None):
        # obs_arg: [B, N, T, D]
        B, N, T, _ = obs_arg.shape

        x = self.obs_proj(obs_arg)
        x = x + self.pos_embedding[:, :, :T, :]

        x_tem = x.reshape(B * N, T, self.hidden_dim)
        if time_mask is not None:
            time_mask_expanded = time_mask.unsqueeze(1).unsqueeze(2).expand(-1, N, self.heads, -1, -1)
            time_mask_expanded = time_mask_expanded.reshape(B * N * self.heads, T, T)
        else:
            base_mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1)
            time_mask_expanded = torch.where(base_mask > 0, torch.full_like(base_mask, -1e9), torch.zeros_like(base_mask))

        tem_out = self.temporal_transformer(x_tem, mask=time_mask_expanded)
        tem_out = torch.nan_to_num(tem_out, nan=0.0, posinf=0.0, neginf=0.0)
        tem_out = tem_out.reshape(B, N, T, self.hidden_dim)

        if active_masks is not None:
            tem_out = tem_out * active_masks

        if self.use_agent_attn:
            x_agt = tem_out.transpose(1, 2).contiguous().reshape(B * T, N, self.hidden_dim)

            if active_masks is not None:
                pad_mask = (active_masks.squeeze(-1).transpose(1, 2).contiguous().reshape(B * T, N) == 0)
                agt_out = torch.zeros_like(x_agt)
                valid_rows = ~pad_mask.all(dim=1)
                if valid_rows.any():
                    agt_out_valid = self.agent_transformer(
                        x_agt[valid_rows],
                        src_key_padding_mask=pad_mask[valid_rows],
                    )
                    agt_out[valid_rows] = agt_out_valid
            else:
                agt_out = self.agent_transformer(x_agt)

            agt_out = torch.nan_to_num(agt_out, nan=0.0, posinf=0.0, neginf=0.0)
            Z = agt_out.reshape(B, T, N, self.hidden_dim)

            if active_masks is not None:
                Z = Z * active_masks.transpose(1, 2).contiguous()
        else:
            Z = tem_out.transpose(1, 2).contiguous()

        g1_out = self.g1(Z)
        if active_masks is not None:
            mask_tn = active_masks.squeeze(-1).transpose(1, 2).unsqueeze(-1)
            g1_out = g1_out * mask_tn

        sum_agents = g1_out.sum(dim=2)
        r_pred_time_wise = self.g2(sum_agents).squeeze(-1)
        r_pred_time_wise = torch.nan_to_num(r_pred_time_wise, nan=0.0, posinf=0.0, neginf=0.0)

        return None, r_pred_time_wise
