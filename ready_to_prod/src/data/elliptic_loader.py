import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import NearestNeighbors
from pathlib import Path

class EllipticDataset:
    def __init__(self, data_dir, use_unknown=False):
        self.data_dir = Path(data_dir)
        self.use_unknown = use_unknown

        self.df_classes = pd.read_csv(self.data_dir / "elliptic_txs_classes.csv")
        self.df_edges = pd.read_csv(self.data_dir / "elliptic_txs_edgelist.csv")
        self.df_features = pd.read_csv(self.data_dir / "elliptic_txs_features.csv", header=None)

        print(f"Elliptic Dataset: {len(self.df_features):,} вузлів, "
              f"{len(self.df_edges):,} ребер, "
              f"{self.df_features.shape[1] - 1} ознак")

    def prepare_graph_data(self, knn_k=0) -> Data:
        raw_features = self.df_features.iloc[:, 1:].values.astype(np.float32)

        scaler = StandardScaler()
        node_features = scaler.fit_transform(raw_features)

        node_ids = self.df_features.iloc[:, 0].values
        id2idx = {nid: i for i, nid in enumerate(node_ids)}

        labels = np.full(len(node_ids), -1, dtype=np.int64)
        for tx_id, cls in zip(self.df_classes["txId"].values, self.df_classes["class"].values):
            if tx_id in id2idx:
                if cls == "1":
                    labels[id2idx[tx_id]] = 0
                elif cls == "2":
                    labels[id2idx[tx_id]] = 1

        known_mask = labels != -1 if not self.use_unknown else np.ones(len(labels), dtype=bool)
        n_known = known_mask.sum()
        n_class0 = (labels == 0).sum()
        n_class1 = (labels == 1).sum()
        print(f"  Мічених: {n_known:,}  (illicit/class0: {n_class0:,}, licit/class1: {n_class1:,})")

        src_global = self.df_edges["txId1"].values
        dst_global = self.df_edges["txId2"].values

        src_idx = np.array([id2idx.get(s, -1) for s in src_global])
        dst_idx = np.array([id2idx.get(d, -1) for d in dst_global])

        valid = (src_idx >= 0) & (dst_idx >= 0) & known_mask[src_idx] & known_mask[dst_idx]
        src_idx = src_idx[valid]
        dst_idx = dst_idx[valid]

        src_all = np.concatenate([src_idx, dst_idx])
        dst_all = np.concatenate([dst_idx, src_idx])

        if not self.use_unknown:
            old2new = np.full(len(labels), -1, dtype=np.int64)
            new_idx_arr = np.arange(known_mask.sum())
            old2new[known_mask] = new_idx_arr

            src_all = old2new[src_all]
            dst_all = old2new[dst_all]
            node_features = node_features[known_mask]
            labels = labels[known_mask]

        edge_index = torch.tensor(np.stack([src_all, dst_all]), dtype=torch.long)
        x = torch.tensor(node_features, dtype=torch.float)
        y = torch.tensor(labels, dtype=torch.long)

        if knn_k > 0:
            print(f"  Додавання k-NN ребер (k={knn_k})...")
            knn = NearestNeighbors(n_neighbors=knn_k + 1, metric="euclidean", n_jobs=-1)
            knn.fit(node_features)
            _, knn_indices = knn.kneighbors(node_features)
            n = len(node_features)
            knn_src = np.repeat(np.arange(n), knn_k)
            knn_dst = knn_indices[:, 1:].ravel()
            knn_edges = torch.tensor(
                np.stack([np.concatenate([knn_src, knn_dst]),
                          np.concatenate([knn_dst, knn_src])]),
                dtype=torch.long,
            )
            edge_index = torch.cat([edge_index, knn_edges], dim=1)
            edge_index = torch.unique(edge_index, dim=1)
            print(f"  Після k-NN: {edge_index.size(1):,} ребер")

        data = Data(x=x, edge_index=edge_index, y=y)
        print(f"  Граф: {data.num_nodes:,} вузлів, {data.num_edges:,} ребер, "
              f"dim={data.num_features}")
        return data

    @staticmethod
    def create_train_val_test_masks(
        data: Data,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
    ) -> Data:
        y_np = data.y.numpy()
        n = len(y_np)
        idx = np.arange(n)

        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio + test_ratio, random_state=seed)
        train_idx, rest_idx = next(sss1.split(idx, y_np))

        rel_test = test_ratio / (val_ratio + test_ratio)
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
        val_local, test_local = next(sss2.split(rest_idx, y_np[rest_idx]))
        val_idx = rest_idx[val_local]
        test_idx = rest_idx[test_local]

        train_mask = torch.zeros(n, dtype=torch.bool)
        val_mask = torch.zeros(n, dtype=torch.bool)
        test_mask = torch.zeros(n, dtype=torch.bool)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True

        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask

        for name, mask in [("Train", train_mask), ("Val", val_mask), ("Test", test_mask)]:
            cnt = torch.bincount(data.y[mask])
            pct = mask.sum().item() / n * 100
            fraud_pct = cnt[1].item() / mask.sum().item() * 100 if len(cnt) > 1 else 0
            print(f"  {name:5s}: {mask.sum():,}  ({pct:.1f}%)  fraud={fraud_pct:.2f}%")

        return data
