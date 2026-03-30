import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from typing import Optional

def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

class NodeMemory(nn.Module):

    def __init__(self, num_nodes: int, memory_dim: int, message_dim: int):
        super().__init__()
        self.memory_dim = memory_dim
        self.num_nodes = num_nodes

        self.register_buffer(
            "memory", torch.zeros(num_nodes, memory_dim)
        )

        self.gru = nn.GRUCell(message_dim, memory_dim)
        self.message_proj = nn.Sequential(
            nn.Linear(memory_dim, message_dim),
            nn.ReLU(),
        )

    def get_memory(self, node_ids: torch.Tensor) -> torch.Tensor:
        return self.memory[node_ids]

    def update_memory(self, node_ids: torch.Tensor, messages: torch.Tensor):
        current_memory = self.memory[node_ids]
        new_memory = self.gru(messages, current_memory)
        self.memory[node_ids] = new_memory.detach()

    def reset_memory(self):
        self.memory.zero_()

class TGN(nn.Module):

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 256,
        out_channels: int = 2,
        memory_dim: int = 128,
        message_dim: int = 128,
        num_layers: int = 3,
        max_nodes: int = 200_000,
        dropout: float = 0.3,
        use_jk: bool = True,
        use_batch_norm: bool = True,
        use_residual: bool = True,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.memory_dim = memory_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_jk = use_jk
        self.use_bn = use_batch_norm
        self.use_res = use_residual

        self.node_memory = NodeMemory(max_nodes, memory_dim, message_dim)

        self.input_proj = nn.Linear(in_channels + memory_dim, hidden_channels)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.convs.append(SAGEConv(hidden_channels, hidden_channels))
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

        self.message_fn = nn.Sequential(
            nn.Linear(jk_dim, message_dim),
            nn.ReLU(),
            nn.Linear(message_dim, message_dim),
        )

        self.head = nn.Sequential(
            nn.Linear(jk_dim, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels),
        )

        self.apply(_init_weights)

    def forward_snapshot(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        global_node_ids: Optional[torch.Tensor] = None,
        update_memory: bool = True,
    ):
        n_nodes = x.size(0)

        if global_node_ids is None:
            global_node_ids = torch.arange(n_nodes, device=x.device)

        mem = self.node_memory.get_memory(global_node_ids)
        h = torch.cat([x, mem], dim=-1)
        h = self.input_proj(h)
        h = F.relu(h)

        outs = []
        for i, conv in enumerate(self.convs):
            h_prev = h
            h = conv(h, edge_index)
            if self.use_bn:
                h = self.norms[i](h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            if self.use_res and h_prev.size(-1) == h.size(-1):
                h = h + h_prev
            if self.use_jk:
                outs.append(h)

        if self.use_jk:
            h = torch.cat(outs, dim=-1)

        if update_memory:
            messages = self.message_fn(h)
            self.node_memory.update_memory(global_node_ids, messages)

        logits = self.head(h)
        return logits

    def reset_memory(self):
        self.node_memory.reset_memory()

    def forward(self, x, edge_index, global_node_ids=None):
        return self.forward_snapshot(x, edge_index, global_node_ids)
