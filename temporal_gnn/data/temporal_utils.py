import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import RobustScaler
from sklearn.neighbors import NearestNeighbors
from dataclasses import dataclass
from typing import List, Tuple, Optional

@dataclass
class TemporalSnapshot:
    data: Data
    timestep: int
    time_range: Tuple
    n_nodes: int
    n_edges: int
    n_fraud: int
    n_legit: int

def cyclical_time_encoding(values: np.ndarray, period: float) -> np.ndarray:
    angle = 2 * np.pi * values / period
    return np.column_stack([np.sin(angle), np.cos(angle)])

def compute_temporal_features(
    steps: np.ndarray,
    amounts: np.ndarray,
    max_step: int,
    window_sizes: List[int] = [5, 10, 30],
) -> np.ndarray:
    n = len(steps)
    features = []

    cyc_24h = cyclical_time_encoding(steps.astype(float), 24.0)
    features.append(cyc_24h)

    cyc_7d = cyclical_time_encoding(steps.astype(float), 168.0)
    features.append(cyc_7d)

    norm_time = (steps - steps.min()) / max(steps.max() - steps.min(), 1)
    features.append(norm_time.reshape(-1, 1))

    inv_time = 1.0 - norm_time
    features.append(inv_time.reshape(-1, 1))

    return np.hstack(features).astype(np.float32)

def build_knn_graph(features: np.ndarray, k: int = 10) -> torch.Tensor:
    n = len(features)
    if n < k + 1:
        k = max(1, n - 1)

    knn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=-1)
    knn.fit(features)
    _, indices = knn.kneighbors(features)

    src = np.repeat(np.arange(n), k)
    dst = indices[:, 1:].ravel()

    src_all = np.concatenate([src, dst])
    dst_all = np.concatenate([dst, src])

    edge_index = torch.tensor(np.stack([src_all, dst_all]), dtype=torch.long)

    edge_index = torch.unique(edge_index, dim=1)

    return edge_index

def temporal_train_val_test_split(
    snapshots: List[TemporalSnapshot],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Tuple[List[TemporalSnapshot], List[TemporalSnapshot], List[TemporalSnapshot]]:
    n = len(snapshots)
    train_end = max(1, int(n * train_ratio))
    val_end = max(train_end + 1, int(n * (train_ratio + val_ratio)))

    train_snaps = snapshots[:train_end]
    val_snaps = snapshots[train_end:val_end]
    test_snaps = snapshots[val_end:]

    if not test_snaps and val_snaps:
        test_snaps = [val_snaps[-1]]
        val_snaps = val_snaps[:-1]

    print(f"  Temporal split: train={len(train_snaps)} snapshots, "
          f"val={len(val_snaps)}, test={len(test_snaps)}")

    for name, snaps in [("Train", train_snaps), ("Val", val_snaps), ("Test", test_snaps)]:
        if snaps:
            total_n = sum(s.n_nodes for s in snaps)
            total_f = sum(s.n_fraud for s in snaps)
            steps = f"[{snaps[0].timestep}..{snaps[-1].timestep}]"
            print(f"    {name:5s}: steps {steps}, nodes={total_n:,}, fraud={total_f:,}")

    return train_snaps, val_snaps, test_snaps

def merge_snapshots(snapshots: List[TemporalSnapshot]) -> Data:
    if not snapshots:
        return Data(x=torch.zeros(0, 1), edge_index=torch.zeros(2, 0, dtype=torch.long),
                    y=torch.zeros(0, dtype=torch.long))

    all_x, all_y = [], []
    all_src, all_dst = [], []
    offset = 0

    for snap in snapshots:
        d = snap.data
        all_x.append(d.x)
        all_y.append(d.y)
        all_src.append(d.edge_index[0] + offset)
        all_dst.append(d.edge_index[1] + offset)
        offset += d.num_nodes

    x = torch.cat(all_x, dim=0)
    y = torch.cat(all_y, dim=0)
    edge_index = torch.stack([torch.cat(all_src), torch.cat(all_dst)])

    return Data(x=x, edge_index=edge_index, y=y)
