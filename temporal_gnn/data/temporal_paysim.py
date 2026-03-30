import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import RobustScaler, LabelEncoder
from pathlib import Path
from typing import List, Tuple
import warnings

from .temporal_utils import (
    TemporalSnapshot,
    compute_temporal_features,
    build_knn_graph,
    temporal_train_val_test_split,
)

warnings.filterwarnings("ignore")

class TemporalPaySimDataset:

    def __init__(self, data_path: str, max_samples: int = 100_000):
        self.data_path = Path(data_path)
        self.max_samples = max_samples

        print("Завантаження PaySim Dataset (temporal mode)...")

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
            normal_sample = all_normal.sample(
                n=min(len(all_normal), normal_n), random_state=42
            )
            self.df = (
                pd.concat([fraud_sample, normal_sample])
                .sample(frac=1, random_state=42)
                .reset_index(drop=True)
            )
        else:
            self.df = pd.read_csv(self.data_path)

        self.df = self.df.sort_values("step").reset_index(drop=True)

        print(f"  Транзакцій: {len(self.df):,}  |  "
              f"Fraud: {self.df['isFraud'].sum():,} "
              f"({self.df['isFraud'].mean()*100:.2f}%)")
        print(f"  Steps: {self.df['step'].min()} — {self.df['step'].max()}")

    def _engineer_features(self, df: pd.DataFrame) -> np.ndarray:
        le = LabelEncoder()
        df = df.copy()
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
        feats["orig_equals_amount"] = np.isclose(
            df["oldbalanceOrg"], df["amount"], rtol=1e-3
        ).astype(np.float32)

        temporal = compute_temporal_features(
            steps=df["step"].values,
            amounts=df["amount"].values,
            max_step=self.df["step"].max(),
        )
        for i in range(temporal.shape[1]):
            feats[f"temporal_{i}"] = temporal[:, i]

        features = (
            feats.replace([np.inf, -np.inf], np.nan)
            .fillna(0)
            .values.astype(np.float32)
        )

        return features

    def prepare_temporal_snapshots(
        self,
        window_size: int = 30,
        k_neighbors: int = 10,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
    ) -> Tuple[List[TemporalSnapshot], List[TemporalSnapshot], List[TemporalSnapshot]]:
        df = self.df
        labels = df["isFraud"].values

        print("  Feature engineering...")
        all_features = self._engineer_features(df)

        scaler = RobustScaler()
        all_features = scaler.fit_transform(all_features)

        print(f"  Feature dim (з темпоральними): {all_features.shape[1]}")

        steps = df["step"].values
        min_step, max_step = steps.min(), steps.max()

        windows = list(range(min_step, max_step + 1, window_size))
        if windows[-1] < max_step:
            windows.append(max_step + 1)

        snapshots = []
        for w_idx in range(len(windows) - 1):
            w_start = windows[w_idx]
            w_end = windows[w_idx + 1]

            mask = (steps >= w_start) & (steps < w_end)
            window_indices = np.where(mask)[0]

            if len(window_indices) < 5:
                continue

            snap_features = all_features[window_indices]
            snap_labels = labels[window_indices]

            edge_index = build_knn_graph(snap_features, k=k_neighbors)

            x = torch.tensor(snap_features, dtype=torch.float)
            y = torch.tensor(snap_labels, dtype=torch.long)
            data = Data(x=x, edge_index=edge_index, y=y)

            n_fraud = int(snap_labels.sum())
            n_legit = len(snap_labels) - n_fraud

            snap = TemporalSnapshot(
                data=data,
                timestep=w_idx,
                time_range=(int(w_start), int(w_end - 1)),
                n_nodes=len(window_indices),
                n_edges=edge_index.size(1),
                n_fraud=n_fraud,
                n_legit=n_legit,
            )
            snapshots.append(snap)

        print(f"  Створено {len(snapshots)} часових знімків (window={window_size} steps)")

        train_snaps, val_snaps, test_snaps = temporal_train_val_test_split(
            snapshots, train_ratio=train_ratio, val_ratio=val_ratio
        )

        return train_snaps, val_snaps, test_snaps
