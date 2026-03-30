import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv

def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

class GCN(nn.Module):

    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_layers=3, dropout=0.3, drop_edge_rate=0.0,
                 use_jk=True, use_batch_norm=True, use_residual=True,
                 **kwargs):
        super().__init__()
        self.dropout = dropout
        self.use_jk = use_jk
        self.use_bn = use_batch_norm
        self.use_res = use_residual

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.convs.append(GCNConv(in_channels, hidden_channels))
        if use_batch_norm:
            self.norms.append(nn.BatchNorm1d(hidden_channels))

        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
            if use_batch_norm:
                self.norms.append(nn.BatchNorm1d(hidden_channels))

        if use_jk:
            self.head = nn.Sequential(
                nn.Linear(hidden_channels * num_layers, hidden_channels),
                nn.BatchNorm1d(hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, out_channels),
            )
        else:
            self.head = nn.Linear(hidden_channels, out_channels)

        self.apply(_init_weights)

    def forward(self, x, edge_index):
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

        return self.head(x)

class GAT(nn.Module):

    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_layers=3, dropout=0.3, drop_edge_rate=0.0,
                 heads=4, use_jk=True, use_batch_norm=True, use_residual=True,
                 **kwargs):
        super().__init__()
        self.dropout = dropout
        self.use_jk = use_jk
        self.use_bn = use_batch_norm
        self.use_res = use_residual

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        hid_out = hidden_channels * heads

        self.convs.append(GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout))
        if use_batch_norm:
            self.norms.append(nn.BatchNorm1d(hid_out))

        for _ in range(num_layers - 1):
            self.convs.append(GATConv(hid_out, hidden_channels, heads=heads, dropout=dropout))
            if use_batch_norm:
                self.norms.append(nn.BatchNorm1d(hid_out))

        if use_jk:
            self.head = nn.Sequential(
                nn.Linear(hid_out * num_layers, hidden_channels),
                nn.BatchNorm1d(hidden_channels),
                nn.ELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, out_channels),
            )
        else:
            self.head = nn.Linear(hid_out, out_channels)

        self.apply(_init_weights)

    def forward(self, x, edge_index):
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

        return self.head(x)

class GraphSAGE(nn.Module):

    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_layers=3, dropout=0.3, drop_edge_rate=0.0,
                 use_jk=True, use_batch_norm=True, use_residual=True,
                 **kwargs):
        super().__init__()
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
            self.head = nn.Sequential(
                nn.Linear(hidden_channels * num_layers, hidden_channels),
                nn.BatchNorm1d(hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, out_channels),
            )
        else:
            self.head = nn.Linear(hidden_channels, out_channels)

        self.apply(_init_weights)

    def forward(self, x, edge_index):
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

        return self.head(x)

_MODELS = {"GCN": GCN, "GAT": GAT, "GraphSAGE": GraphSAGE}

def get_model(model_name, in_channels, hidden_channels=256, out_channels=2,
              num_layers=3, dropout=0.3, drop_edge_rate=0.0,
              use_jk=True, use_batch_norm=True, use_residual=True,
              heads=4, **kwargs):
    if model_name not in _MODELS:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(_MODELS.keys())}")

    kw = dict(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        out_channels=out_channels,
        num_layers=num_layers,
        dropout=dropout,
        drop_edge_rate=drop_edge_rate,
        use_jk=use_jk,
        use_batch_norm=use_batch_norm,
        use_residual=use_residual,
    )
    if model_name == "GAT":
        kw["heads"] = heads
    return _MODELS[model_name](**kw)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
