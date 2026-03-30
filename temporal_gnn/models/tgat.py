import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from typing import Optional

def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

class Time2Vec(nn.Module):

    def __init__(self, time_dim: int = 16):
        super().__init__()
        self.time_dim = time_dim
        self.w = nn.Parameter(torch.randn(1, time_dim))
        self.b = nn.Parameter(torch.randn(1, time_dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        raw = t * self.w + self.b
        linear = raw[:, :1]
        periodic = torch.sin(raw[:, 1:])
        return torch.cat([linear, periodic], dim=-1)

class TGAT(nn.Module):

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 256,
        out_channels: int = 2,
        num_layers: int = 3,
        time_dim: int = 16,
        heads: int = 4,
        dropout: float = 0.3,
        use_jk: bool = True,
        use_batch_norm: bool = True,
        use_residual: bool = True,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_jk = use_jk
        self.use_bn = use_batch_norm
        self.use_res = use_residual

        hid_out = hidden_channels * heads

        self.time_encoder = Time2Vec(time_dim)
        self.time_proj = nn.Linear(in_channels + time_dim, in_channels)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.convs.append(GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout))
        if use_batch_norm:
            self.norms.append(nn.BatchNorm1d(hid_out))

        for _ in range(num_layers - 1):
            self.convs.append(GATConv(hid_out, hidden_channels, heads=heads, dropout=dropout))
            if use_batch_norm:
                self.norms.append(nn.BatchNorm1d(hid_out))

        if use_jk:
            jk_dim = hid_out * num_layers
        else:
            jk_dim = hid_out

        self.temporal_gru = nn.GRUCell(jk_dim, jk_dim)

        self.head = nn.Sequential(
            nn.Linear(jk_dim, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels),
        )

        self.apply(_init_weights)

    def _spatial_forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        timestamps: torch.Tensor,
    ) -> torch.Tensor:
        time_enc = self.time_encoder(timestamps)
        x = torch.cat([x, time_enc], dim=-1)
        x = self.time_proj(x)

        outs = []
        for i, conv in enumerate(self.convs):
            x_prev = x
            x = conv(x, edge_index)
            if self.use_bn:
                x = self.norms[i](x)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            if self.use_res and i > 0 and x_prev.size(-1) == x.size(-1):
                x = x + x_prev
            if self.use_jk:
                outs.append(x)

        if self.use_jk:
            x = torch.cat(outs, dim=-1)

        return x

    def forward_snapshot(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        timestamps: torch.Tensor,
        hidden_state: Optional[torch.Tensor] = None,
    ):
        n_nodes = x.size(0)

        h = self._spatial_forward(x, edge_index, timestamps)
        jk_dim = h.size(1)

        if hidden_state is not None:
            if hidden_state.size(0) != n_nodes:
                adapted = torch.zeros(n_nodes, jk_dim, device=h.device)
                min_n = min(hidden_state.size(0), n_nodes)
                adapted[:min_n] = hidden_state[:min_n]
                hidden_state = adapted
            if hidden_state.size(1) != jk_dim:
                hidden_state = None

        if hidden_state is not None:
            h = self.temporal_gru(h, hidden_state)
        else:
            h = self.temporal_gru(h, torch.zeros_like(h))

        new_hidden = h.detach()

        logits = self.head(h)
        return logits, new_hidden

    def forward(self, x, edge_index, timestamps=None, hidden_state=None):
        if timestamps is None:
            timestamps = torch.zeros(x.size(0), device=x.device)
        logits, _ = self.forward_snapshot(x, edge_index, timestamps, hidden_state)
        return logits
