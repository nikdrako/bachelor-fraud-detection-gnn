import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from typing import List, Optional

def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

class EvolveGCN_H(nn.Module):

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 256,
        out_channels: int = 2,
        num_layers: int = 3,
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

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.convs.append(SAGEConv(in_channels, hidden_channels))
        if use_batch_norm:
            self.norms.append(nn.BatchNorm1d(hidden_channels))

        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
            if use_batch_norm:
                self.norms.append(nn.BatchNorm1d(hidden_channels))

        if use_jk:
            jk_dim = hidden_channels * num_layers
        else:
            jk_dim = hidden_channels

        self.temporal_gru = nn.GRUCell(jk_dim, jk_dim)

        self.head = nn.Sequential(
            nn.Linear(jk_dim, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels),
        )

        self.apply(_init_weights)

    def _spatial_forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        outs = []
        for i, conv in enumerate(self.convs):
            x_prev = x
            x = conv(x, edge_index)
            if self.use_bn:
                x = self.norms[i](x)
            x = F.relu(x)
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
        hidden_state: Optional[torch.Tensor] = None,
    ):
        n_nodes = x.size(0)

        h = self._spatial_forward(x, edge_index)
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

    def forward(self, x, edge_index, hidden_state=None):
        logits, _ = self.forward_snapshot(x, edge_index, hidden_state)
        return logits

class EvolveGCN_O(nn.Module):

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 256,
        out_channels: int = 2,
        num_layers: int = 3,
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

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.convs.append(SAGEConv(in_channels, hidden_channels))
        if use_batch_norm:
            self.norms.append(nn.BatchNorm1d(hidden_channels))

        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
            if use_batch_norm:
                self.norms.append(nn.BatchNorm1d(hidden_channels))

        if use_jk:
            jk_dim = hidden_channels * num_layers
        else:
            jk_dim = hidden_channels

        self.temporal_gru = nn.GRUCell(jk_dim, jk_dim)

        self.head = nn.Sequential(
            nn.Linear(jk_dim, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels),
        )

        self.apply(_init_weights)

    def _spatial_forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        outs = []
        for i, conv in enumerate(self.convs):
            x_prev = x
            x = conv(x, edge_index)
            if self.use_bn:
                x = self.norms[i](x)
            x = F.relu(x)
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
        hidden_state: Optional[torch.Tensor] = None,
    ):
        n_nodes = x.size(0)
        h = self._spatial_forward(x, edge_index)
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

    def forward(self, x, edge_index, hidden_state=None):
        logits, _ = self.forward_snapshot(x, edge_index, hidden_state)
        return logits
