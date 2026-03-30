import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import StratifiedShuffleSplit
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

class PaySimDataset:
    def __init__(self, data_path, max_samples=None):
        self.data_path = Path(data_path)
        self.max_samples = max_samples

        print("Завантаження PaySim Dataset...")

        if max_samples and max_samples < 500_000:
            chunk_size = 100_000
            fraud_parts, normal_parts = [], []
            for chunk in pd.read_csv(self.data_path, chunksize=chunk_size):
                fraud_parts.append(chunk[chunk["isFraud"] == 1])
                normal_parts.append(chunk[chunk["isFraud"] == 0])

            all_fraud = pd.concat(fraud_parts)
            all_normal = pd.concat(normal_parts)
            fraud_n = min(len(all_fraud), max_samples // 5)
            normal_n = max_samples - fraud_n

            fraud_sample = all_fraud.sample(n=fraud_n, random_state=42)
            normal_sample = all_normal.sample(n=min(len(all_normal), normal_n), random_state=42)
            self.df = pd.concat([fraud_sample, normal_sample]).sample(frac=1, random_state=42).reset_index(drop=True)
        else:
            self.df = pd.read_csv(self.data_path)

        print(f"  Транзакцій: {len(self.df):,}  |  "
              f"Fraud: {self.df['isFraud'].sum():,} ({self.df['isFraud'].mean()*100:.2f}%)")

    def prepare_features(self):
        df = self.df.copy()

        le = LabelEncoder()
        df["type_enc"] = le.fit_transform(df["type"])

        feats = pd.DataFrame()
        feats["step"] = df["step"]
        feats["type_enc"] = df["type_enc"]
        feats["amount"] = df["amount"]
        feats["oldbalanceOrg"] = df["oldbalanceOrg"]
        feats["newbalanceOrig"] = df["newbalanceOrig"]
        feats["oldbalanceDest"] = df["oldbalanceDest"]
        feats["newbalanceDest"] = df["newbalanceDest"]

        feats["balance_change_orig"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
        feats["balance_change_dest"] = df["newbalanceDest"] - df["oldbalanceDest"]

        feats["amount_ratio_orig"] = df["amount"] / (df["oldbalanceOrg"] + 1.0)
        feats["amount_ratio_dest"] = df["amount"] / (df["oldbalanceDest"] + 1.0)

        feats["log_amount"] = np.log1p(df["amount"])

        feats["balance_error_orig"] = (
            df["oldbalanceOrg"] - df["newbalanceOrig"] - df["amount"]
        )
        feats["balance_error_dest"] = (
            df["newbalanceDest"] - df["oldbalanceDest"] - df["amount"]
        )

        feats["is_zero_orig"] = (df["oldbalanceOrg"] == 0).astype(np.float32)
        feats["is_full_withdraw"] = (
            (df["newbalanceOrig"] == 0) & (df["oldbalanceOrg"] > 0)
        ).astype(np.float32)
        feats["dest_unchanged"] = (
            df["oldbalanceDest"] == df["newbalanceDest"]
        ).astype(np.float32)
        feats["orig_equals_amount"] = (
            np.isclose(df["oldbalanceOrg"], df["amount"], rtol=1e-3)
        ).astype(np.float32)

        features = feats.replace([np.inf, -np.inf], np.nan).fillna(0).values.astype(np.float32)

        scaler = RobustScaler()
        features = scaler.fit_transform(features)

        labels = df["isFraud"].values

        print(f"  Feature dim: {features.shape[1]}")
        return features, labels, df

    def build_graph_knn(self, features, k=15):
        print(f"  Побудова KNN-графу (k={k})...")

        knn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=-1)
        knn.fit(features)
        _, indices = knn.kneighbors(features)

        n = len(features)
        src = np.repeat(np.arange(n), k)
        dst = indices[:, 1:].ravel()

        src_all = np.concatenate([src, dst])
        dst_all = np.concatenate([dst, src])

        edge_index = torch.tensor(np.stack([src_all, dst_all]), dtype=torch.long)
        print(f"  Граф: {n:,} вузлів, {edge_index.size(1):,} ребер")
        return edge_index

    def prepare_graph_data(self, graph_method="knn", k_neighbors=15):
        features, labels, _ = self.prepare_features()

        if graph_method == "knn":
            edge_index = self.build_graph_knn(features, k=k_neighbors)
        else:
            raise ValueError(f"Unknown graph method: {graph_method}")

        x = torch.tensor(features, dtype=torch.float)
        y = torch.tensor(labels, dtype=torch.long)
        data = Data(x=x, edge_index=edge_index, y=y)

        cnt = torch.bincount(y)
        print(f"  Класи: normal={cnt[0]:,}  fraud={cnt[1]:,}  "
              f"ratio=1:{cnt[0].item()/cnt[1].item():.1f}")
        return data

    @staticmethod
    def create_train_val_test_masks(
        data: Data,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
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
