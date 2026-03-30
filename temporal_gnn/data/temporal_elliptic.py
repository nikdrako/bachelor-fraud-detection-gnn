import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from typing import List, Tuple

from .temporal_utils import (
    TemporalSnapshot,
    compute_temporal_features,
    build_knn_graph,
)

class TemporalEllipticDataset:

    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)

        self.df_classes = pd.read_csv(self.data_dir / "elliptic_txs_classes.csv")
        self.df_edges = pd.read_csv(self.data_dir / "elliptic_txs_edgelist.csv")
        self.df_features = pd.read_csv(
            self.data_dir / "elliptic_txs_features.csv", header=None
        )

        print(f"Elliptic Temporal Dataset: {len(self.df_features):,} вузлів, "
              f"{len(self.df_edges):,} ребер, "
              f"{self.df_features.shape[1] - 1} ознак")

    def prepare_temporal_snapshots(
        self,
        train_steps: Tuple[int, int] = (1, 34),
        val_steps: Tuple[int, int] = (35, 42),
        test_steps: Tuple[int, int] = (43, 49),
        knn_k: int = 0,
        add_temporal_features: bool = True,
    ) -> Tuple[List[TemporalSnapshot], List[TemporalSnapshot], List[TemporalSnapshot]]:
        node_ids = self.df_features.iloc[:, 0].values
        timesteps = self.df_features.iloc[:, 1].values.astype(int)
        raw_features = self.df_features.iloc[:, 1:].values.astype(np.float32)

        id2idx = {nid: i for i, nid in enumerate(node_ids)}

        labels = np.full(len(node_ids), -1, dtype=np.int64)
        for tx_id, cls in zip(self.df_classes["txId"].values,
                              self.df_classes["class"].values):
            if tx_id in id2idx:
                if cls == "1":
                    labels[id2idx[tx_id]] = 1
                elif cls == "2":
                    labels[id2idx[tx_id]] = 0

        known_mask = labels != -1

        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(raw_features)

        if add_temporal_features:
            temporal_feats = compute_temporal_features(
                steps=timesteps,
                amounts=np.zeros(len(timesteps)),
                max_step=49,
            )
            temp_scaler = StandardScaler()
            temporal_feats = temp_scaler.fit_transform(temporal_feats)
            scaled_features = np.hstack([scaled_features, temporal_feats])

        print(f"  Feature dim (з темпоральними): {scaled_features.shape[1]}")

        src_global = self.df_edges["txId1"].values
        dst_global = self.df_edges["txId2"].values
        src_idx = np.array([id2idx.get(s, -1) for s in src_global])
        dst_idx = np.array([id2idx.get(d, -1) for d in dst_global])

        unique_steps = sorted(np.unique(timesteps[known_mask]))
        all_snapshots = []

        for step in unique_steps:
            step_mask = (timesteps == step) & known_mask
            step_indices = np.where(step_mask)[0]

            if len(step_indices) == 0:
                continue

            global2local = {g: l for l, g in enumerate(step_indices)}

            snap_features = scaled_features[step_indices]
            snap_labels = labels[step_indices]

            edge_mask = np.zeros(len(src_idx), dtype=bool)
            for i in range(len(src_idx)):
                if src_idx[i] in global2local and dst_idx[i] in global2local:
                    edge_mask[i] = True

            local_src = np.array([global2local[s] for s in src_idx[edge_mask]])
            local_dst = np.array([global2local[d] for d in dst_idx[edge_mask]])

            if len(local_src) > 0:
                all_src = np.concatenate([local_src, local_dst])
                all_dst = np.concatenate([local_dst, local_src])
                edge_index = torch.tensor(np.stack([all_src, all_dst]), dtype=torch.long)
            else:
                edge_index = torch.zeros(2, 0, dtype=torch.long)

            if knn_k > 0 and len(step_indices) > knn_k:
                knn_edges = build_knn_graph(snap_features, k=knn_k)
                edge_index = torch.cat([edge_index, knn_edges], dim=1)
                edge_index = torch.unique(edge_index, dim=1)

            x = torch.tensor(snap_features, dtype=torch.float)
            y = torch.tensor(snap_labels, dtype=torch.long)
            data = Data(x=x, edge_index=edge_index, y=y)

            n_fraud = (snap_labels == 1).sum()
            n_legit = (snap_labels == 0).sum()

            snap = TemporalSnapshot(
                data=data,
                timestep=int(step),
                time_range=(int(step), int(step)),
                n_nodes=len(step_indices),
                n_edges=edge_index.size(1),
                n_fraud=int(n_fraud),
                n_legit=int(n_legit),
            )
            all_snapshots.append(snap)

        train_snaps = [s for s in all_snapshots
                       if train_steps[0] <= s.timestep <= train_steps[1]]
        val_snaps = [s for s in all_snapshots
                     if val_steps[0] <= s.timestep <= val_steps[1]]
        test_snaps = [s for s in all_snapshots
                      if test_steps[0] <= s.timestep <= test_steps[1]]

        total = sum(s.n_nodes for s in all_snapshots)
        total_fraud = sum(s.n_fraud for s in all_snapshots)
        print(f"  Всього знімків: {len(all_snapshots)}, "
              f"вузлів: {total:,}, illicit: {total_fraud:,}")

        for name, snaps in [("Train", train_snaps),
                            ("Val", val_snaps),
                            ("Test", test_snaps)]:
            if not snaps:
                print(f"    {name:5s}: 0 snapshots")
                continue
            n = sum(s.n_nodes for s in snaps)
            f = sum(s.n_fraud for s in snaps)
            steps_range = f"[{snaps[0].timestep}..{snaps[-1].timestep}]"
            print(f"    {name:5s}: {len(snaps)} snapshots, steps {steps_range}, "
                  f"nodes={n:,}, fraud={f:,} ({f/max(n,1)*100:.2f}%)")

        return train_snaps, val_snaps, test_snaps
