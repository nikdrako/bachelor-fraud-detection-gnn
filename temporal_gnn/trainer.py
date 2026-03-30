import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    balanced_accuracy_score, confusion_matrix, classification_report,
    precision_recall_curve, roc_curve, cohen_kappa_score,
    log_loss, brier_score_loss,
)
from typing import List, Tuple, Optional, Dict
import json
from pathlib import Path

from data.temporal_utils import TemporalSnapshot, merge_snapshots

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.75):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce)
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        loss = alpha_t * (1 - pt) ** self.gamma * ce
        return loss.mean()

class TemporalTrainer:

    def __init__(
        self,
        model: nn.Module,
        model_type: str,
        device: torch.device,
        lr: float = 0.005,
        weight_decay: float = 5e-4,
        use_focal_loss: bool = True,
        focal_gamma: float = 2.0,
        focal_alpha: float = 0.75,
        grad_clip: float = 1.0,
        scheduler_type: str = "cosine",
        t_max: int = 200,
        eta_min: float = 1e-5,
    ):
        self.model = model.to(device)
        self.model_type = model_type
        self.device = device
        self.grad_clip = grad_clip

        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

        if scheduler_type == "cosine":
            self.scheduler = CosineAnnealingLR(
                self.optimizer, T_max=t_max, eta_min=eta_min
            )
        else:
            self.scheduler = None

        if use_focal_loss:
            self.criterion = FocalLoss(gamma=focal_gamma, alpha=focal_alpha)
        else:
            self.criterion = nn.CrossEntropyLoss()

    def _get_timestamps(self, snap: TemporalSnapshot) -> torch.Tensor:
        n = snap.data.num_nodes
        t = snap.timestep
        return torch.full((n,), float(t), device=self.device)

    def train_epoch(
        self,
        train_snapshots: List[TemporalSnapshot],
    ) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_nodes = 0

        hidden_state = None

        if self.model_type == 'TGN':
            self.model.reset_memory()

        for snap in train_snapshots:
            data = snap.data.to(self.device)

            self.optimizer.zero_grad()

            if self.model_type == 'EvolveGCN_H':
                logits, hidden_state = self.model.forward_snapshot(
                    data.x, data.edge_index, hidden_state
                )
            elif self.model_type == 'EvolveGCN_O':
                logits, hidden_state = self.model.forward_snapshot(
                    data.x, data.edge_index, hidden_state
                )
            elif self.model_type == 'TGAT':
                timestamps = self._get_timestamps(snap)
                logits, hidden_state = self.model.forward_snapshot(
                    data.x, data.edge_index, timestamps, hidden_state
                )
            elif self.model_type == 'TGN':
                logits = self.model.forward_snapshot(
                    data.x, data.edge_index, update_memory=True
                )
            else:
                logits = self.model(data.x, data.edge_index)

            loss = self.criterion(logits, data.y)
            loss.backward()

            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            self.optimizer.step()

            total_loss += loss.item() * data.num_nodes
            preds = logits.argmax(dim=1)
            total_correct += (preds == data.y).sum().item()
            total_nodes += data.num_nodes

        if self.scheduler:
            self.scheduler.step()

        avg_loss = total_loss / max(total_nodes, 1)
        avg_acc = total_correct / max(total_nodes, 1)

        return {"loss": avg_loss, "accuracy": avg_acc}

    @torch.no_grad()
    def evaluate(
        self,
        train_snapshots: List[TemporalSnapshot],
        eval_snapshots: List[TemporalSnapshot],
        optimize_threshold: bool = True,
    ) -> Dict[str, float]:
        self.model.eval()
        hidden_state = None

        if self.model_type == 'TGN':
            self.model.reset_memory()

        for snap in train_snapshots:
            data = snap.data.to(self.device)

            if self.model_type in ('EvolveGCN_H', 'EvolveGCN_O'):
                _, hidden_state = self.model.forward_snapshot(
                    data.x, data.edge_index, hidden_state
                )
            elif self.model_type == 'TGAT':
                timestamps = self._get_timestamps(snap)
                _, hidden_state = self.model.forward_snapshot(
                    data.x, data.edge_index, timestamps, hidden_state
                )
            elif self.model_type == 'TGN':
                self.model.forward_snapshot(
                    data.x, data.edge_index, update_memory=True
                )

        all_logits, all_labels = [], []

        for snap in eval_snapshots:
            data = snap.data.to(self.device)

            if self.model_type in ('EvolveGCN_H', 'EvolveGCN_O'):
                logits, hidden_state = self.model.forward_snapshot(
                    data.x, data.edge_index, hidden_state
                )
            elif self.model_type == 'TGAT':
                timestamps = self._get_timestamps(snap)
                logits, hidden_state = self.model.forward_snapshot(
                    data.x, data.edge_index, timestamps, hidden_state
                )
            elif self.model_type == 'TGN':
                logits = self.model.forward_snapshot(
                    data.x, data.edge_index, update_memory=True
                )
            else:
                logits = self.model(data.x, data.edge_index)

            all_logits.append(logits.cpu())
            all_labels.append(data.y.cpu())

        if not all_logits:
            return {"accuracy": 0.0, "f1": 0.0}

        all_logits = torch.cat(all_logits, dim=0)
        all_labels = torch.cat(all_labels, dim=0)

        probs = F.softmax(all_logits, dim=1)[:, 1].numpy()
        y_true = all_labels.numpy()

        if optimize_threshold and len(np.unique(y_true)) > 1:
            best_thr, best_f1 = 0.5, -1
            for thr in np.arange(0.05, 0.95, 0.005):
                preds_thr = (probs >= thr).astype(int)
                f1_thr = f1_score(y_true, preds_thr, pos_label=1, zero_division=0)
                if f1_thr > best_f1:
                    best_f1, best_thr = f1_thr, thr
            y_pred = (probs >= best_thr).astype(int)
            threshold = best_thr
        else:
            threshold = 0.5
            y_pred = (probs >= threshold).astype(int)

        metrics = self._compute_metrics(y_true, probs, y_pred, threshold)
        return metrics

    def _compute_metrics(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        y_pred: np.ndarray,
        threshold: float,
    ) -> Dict[str, float]:
        metrics = {}

        metrics["accuracy"] = accuracy_score(y_true, y_pred)
        metrics["balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)
        metrics["precision"] = precision_score(y_true, y_pred, zero_division=0)
        metrics["recall"] = recall_score(y_true, y_pred, zero_division=0)
        metrics["f1"] = f1_score(y_true, y_pred, zero_division=0)
        metrics["f1_macro"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
        metrics["mcc"] = matthews_corrcoef(y_true, y_pred)
        metrics["kappa"] = cohen_kappa_score(y_true, y_pred)

        try:
            metrics["auc_roc"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics["auc_roc"] = 0.0
        try:
            metrics["auc_pr"] = average_precision_score(y_true, y_prob)
        except ValueError:
            metrics["auc_pr"] = 0.0
        try:
            metrics["log_loss"] = log_loss(y_true, y_prob)
        except ValueError:
            metrics["log_loss"] = 0.0

        metrics["brier_score"] = brier_score_loss(y_true, y_prob)
        metrics["threshold"] = threshold

        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics["tp"] = int(tp)
            metrics["tn"] = int(tn)
            metrics["fp"] = int(fp)
            metrics["fn"] = int(fn)
            metrics["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0
            metrics["fpr"] = fp / (fp + tn) if (fp + tn) > 0 else 0
            metrics["fnr"] = fn / (fn + tp) if (fn + tp) > 0 else 0

        return metrics

def print_metrics(metrics: Dict[str, float], title: str):
    w = 70
    print("\n" + "=" * w)
    print(f"  {title}")
    print("=" * w)

    sections = [
        ("BASIC METRICS", [
            ("Accuracy", "accuracy"),
            ("Balanced Accuracy", "balanced_accuracy"),
            ("MCC", "mcc"),
            ("Cohen Kappa", "kappa"),
            ("Threshold", "threshold"),
        ]),
        ("CLASSIFICATION", [
            ("Precision", "precision"),
            ("Recall / Sensitivity", "recall"),
            ("F1 Score", "f1"),
            ("F1 (macro)", "f1_macro"),
            ("Specificity", "specificity"),
            ("FPR", "fpr"),
            ("FNR", "fnr"),
        ]),
        ("PROBABILITY-BASED", [
            ("AUC-ROC", "auc_roc"),
            ("AUC-PR", "auc_pr"),
            ("Log Loss", "log_loss"),
            ("Brier Score", "brier_score"),
        ]),
        ("CONFUSION MATRIX", [
            ("TP", "tp"), ("TN", "tn"), ("FP", "fp"), ("FN", "fn"),
        ]),
    ]

    for section_name, items in sections:
        print(f"\n  {section_name}")
        print(f"  {'-' * (w - 4)}")
        for label, key in items:
            val = metrics.get(key, "N/A")
            if isinstance(val, float):
                print(f"    {label:30s}: {val:.6f}")
            else:
                print(f"    {label:30s}: {val}")

    print("=" * w)
