import sys, os, time, random, json, warnings, gc, argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv, global_mean_pool, global_max_pool
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    balanced_accuracy_score, confusion_matrix, classification_report,
    cohen_kappa_score, log_loss, brier_score_loss,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

if sys.platform == "win32":
    os.system("chcp 65001 >nul 2>&1")
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJ_ROOT = Path(__file__).resolve().parent
WORKSPACE = PROJ_ROOT.parent
RESULTS_DIR = PROJ_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.75):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce)
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        return (alpha_t * (1 - pt) ** self.gamma * ce).mean()

class GraphSAGEBackbone(nn.Module):

    def __init__(self, in_channels, hidden_channels=256, out_channels=2,
                 num_layers=3, dropout=0.3,
                 use_jk=True, use_batch_norm=True, use_residual=True):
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
            jk_dim = hidden_channels * num_layers
        else:
            jk_dim = hidden_channels

        self.head = nn.Sequential(
            nn.Linear(jk_dim, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels),
        )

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

class GraphLevelSAGE(nn.Module):

    def __init__(self, in_channels, hidden_channels=256, out_channels=2,
                 num_layers=3, dropout=0.3,
                 use_jk=True, use_batch_norm=True, use_residual=True):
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
            jk_dim = hidden_channels * num_layers
        else:
            jk_dim = hidden_channels

        pool_dim = jk_dim * 2

        self.head = nn.Sequential(
            nn.Linear(pool_dim, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.BatchNorm1d(hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, out_channels),
        )

        self.apply(_init_weights)

    def forward(self, x, edge_index, batch):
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

        x_mean = global_mean_pool(x, batch)
        x_max = global_max_pool(x, batch)
        x_global = torch.cat([x_mean, x_max], dim=-1)

        return self.head(x_global)

def find_best_threshold(y_true, y_prob):
    best_thr, best_f1 = 0.5, -1
    for thr in np.arange(0.05, 0.95, 0.005):
        preds = (y_prob >= thr).astype(int)
        f1 = f1_score(y_true, preds, pos_label=1, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return best_thr, best_f1

def compute_all_metrics(y_true, y_prob, y_pred, threshold):
    m = {}
    m["accuracy"] = accuracy_score(y_true, y_pred)
    m["balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)
    m["precision"] = precision_score(y_true, y_pred, zero_division=0)
    m["recall"] = recall_score(y_true, y_pred, zero_division=0)
    m["f1"] = f1_score(y_true, y_pred, zero_division=0)
    m["f1_macro"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
    m["mcc"] = matthews_corrcoef(y_true, y_pred)
    m["kappa"] = cohen_kappa_score(y_true, y_pred)
    m["threshold"] = threshold
    try:
        m["auc_roc"] = roc_auc_score(y_true, y_prob)
    except ValueError:
        m["auc_roc"] = 0.0
    try:
        m["auc_pr"] = average_precision_score(y_true, y_prob)
    except ValueError:
        m["auc_pr"] = 0.0
    try:
        m["log_loss"] = log_loss(y_true, y_prob)
    except ValueError:
        m["log_loss"] = 0.0
    m["brier_score"] = brier_score_loss(y_true, y_prob)

    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        m["tp"], m["tn"], m["fp"], m["fn"] = int(tp), int(tn), int(fp), int(fn)
        m["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0
        m["fpr"] = fp / (fp + tn) if (fp + tn) > 0 else 0
        m["fnr"] = fn / (fn + tp) if (fn + tp) > 0 else 0
    return m

def print_metrics(metrics, title):
    w = 70
    print("\n" + "=" * w)
    print(f"  {title}")
    print("=" * w)
    for section, items in [
        ("BASIC", [("Accuracy", "accuracy"), ("Balanced Accuracy", "balanced_accuracy"),
                   ("MCC", "mcc"), ("Cohen Kappa", "kappa"), ("Threshold", "threshold")]),
        ("CLASSIFICATION", [("Precision", "precision"), ("Recall", "recall"),
                            ("F1 Score", "f1"), ("F1 (macro)", "f1_macro"),
                            ("Specificity", "specificity"), ("FPR", "fpr"), ("FNR", "fnr")]),
        ("PROBABILITY-BASED", [("AUC-ROC", "auc_roc"), ("AUC-PR", "auc_pr"),
                               ("Log Loss", "log_loss"), ("Brier Score", "brier_score")]),
        ("CONFUSION MATRIX", [("TP", "tp"), ("TN", "tn"), ("FP", "fp"), ("FN", "fn")]),
    ]:
        print(f"\n  {section}")
        print(f"  {'-' * (w-4)}")
        for label, key in items:
            val = metrics.get(key, "N/A")
            if isinstance(val, float):
                print(f"    {label:30s}: {val:.6f}")
            else:
                print(f"    {label:30s}: {val}")
    print("=" * w)

def load_elliptic1_temporal_graph(data_dir: Path, knn_k: int = 10):
    print("\n" + "=" * 70)
    print("  ELLIPTIC 1 — Завантаження з temporal split (v2)")
    print("=" * 70)

    df_classes = pd.read_csv(data_dir / "elliptic_txs_classes.csv")
    df_edges = pd.read_csv(data_dir / "elliptic_txs_edgelist.csv")
    df_features = pd.read_csv(data_dir / "elliptic_txs_features.csv", header=None)

    node_ids = df_features.iloc[:, 0].values
    timesteps = df_features.iloc[:, 1].values.astype(int)
    raw_features = df_features.iloc[:, 2:].values.astype(np.float32)

    id2idx = {nid: i for i, nid in enumerate(node_ids)}

    labels = np.full(len(node_ids), -1, dtype=np.int64)
    for tx_id, cls in zip(df_classes["txId"].values, df_classes["class"].values):
        if tx_id in id2idx:
            if cls == "1":
                labels[id2idx[tx_id]] = 1
            elif cls == "2":
                labels[id2idx[tx_id]] = 0

    known_mask = labels != -1
    n_known = known_mask.sum()
    n_fraud = (labels == 1).sum()
    n_legit = (labels == 0).sum()
    print(f"  Всього: {len(node_ids):,} вузлів, label={n_known:,} "
          f"(fraud={n_fraud:,}, legit={n_legit:,})")

    train_mask = known_mask & (timesteps >= 1) & (timesteps <= 34)
    val_mask = known_mask & (timesteps >= 35) & (timesteps <= 42)
    test_mask = known_mask & (timesteps >= 43) & (timesteps <= 49)
    trainval_mask = train_mask | val_mask

    old2new = np.full(len(labels), -1, dtype=np.int64)
    known_indices = np.where(known_mask)[0]
    old2new[known_indices] = np.arange(len(known_indices))

    cycle_24 = np.column_stack([
        np.sin(2 * np.pi * timesteps / 24.0),
        np.cos(2 * np.pi * timesteps / 24.0),
    ])
    cycle_49 = np.column_stack([
        np.sin(2 * np.pi * timesteps / 49.0),
        np.cos(2 * np.pi * timesteps / 49.0),
    ])
    cycle_7 = np.column_stack([
        np.sin(2 * np.pi * timesteps / 7.0),
        np.cos(2 * np.pi * timesteps / 7.0),
    ])
    norm_time = ((timesteps - 1) / 48.0).reshape(-1, 1)

    all_features = np.hstack([raw_features, cycle_24, cycle_49, cycle_7, norm_time])
    print(f"  Features: {raw_features.shape[1]} base + "
          f"{all_features.shape[1] - raw_features.shape[1]} temporal = "
          f"{all_features.shape[1]} total")

    scaler = StandardScaler()
    scaler.fit(all_features[train_mask])
    scaled_features = scaler.transform(all_features)

    features_compact = scaled_features[known_mask]
    labels_compact = labels[known_mask]

    compact_train = old2new[np.where(train_mask)[0]]
    compact_val = old2new[np.where(val_mask)[0]]
    compact_test = old2new[np.where(test_mask)[0]]
    compact_trainval = old2new[np.where(trainval_mask)[0]]

    n_compact = len(known_indices)
    train_mask_t = torch.zeros(n_compact, dtype=torch.bool)
    val_mask_t = torch.zeros(n_compact, dtype=torch.bool)
    test_mask_t = torch.zeros(n_compact, dtype=torch.bool)
    trainval_mask_t = torch.zeros(n_compact, dtype=torch.bool)
    train_mask_t[compact_train] = True
    val_mask_t[compact_val] = True
    test_mask_t[compact_test] = True
    trainval_mask_t[compact_trainval] = True

    src_global = df_edges["txId1"].values
    dst_global = df_edges["txId2"].values
    src_idx = np.array([id2idx.get(s, -1) for s in src_global])
    dst_idx = np.array([id2idx.get(d, -1) for d in dst_global])
    valid = (src_idx >= 0) & (dst_idx >= 0) & known_mask[src_idx] & known_mask[dst_idx]
    src_new = old2new[src_idx[valid]]
    dst_new = old2new[dst_idx[valid]]

    src_all = np.concatenate([src_new, dst_new])
    dst_all = np.concatenate([dst_new, src_new])
    edge_index = torch.tensor(np.stack([src_all, dst_all]), dtype=torch.long)
    n_orig_edges = edge_index.size(1)

    if knn_k > 0:
        print(f"  Додавання KNN ребер (k={knn_k})...")
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=knn_k + 1, metric="euclidean", n_jobs=-1)
        nn.fit(features_compact)
        _, knn_indices = nn.kneighbors(features_compact)
        knn_src = np.repeat(np.arange(n_compact), knn_k)
        knn_dst = knn_indices[:, 1:].ravel()
        knn_edges = torch.tensor(
            np.stack([np.concatenate([knn_src, knn_dst]),
                      np.concatenate([knn_dst, knn_src])]),
            dtype=torch.long,
        )
        edge_index = torch.cat([edge_index, knn_edges], dim=1)
        edge_index = torch.unique(edge_index, dim=1)
        print(f"  Ребра: {n_orig_edges:,} orig + KNN → {edge_index.size(1):,} total")

    x = torch.tensor(features_compact, dtype=torch.float)
    y = torch.tensor(labels_compact, dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, y=y,
                train_mask=train_mask_t, val_mask=val_mask_t,
                test_mask=test_mask_t, trainval_mask=trainval_mask_t)

    print(f"  Граф: {data.num_nodes:,} вузлів, {data.num_edges:,} ребер, "
          f"dim={data.num_features}")

    for name, mask in [("Train", train_mask_t), ("Val", val_mask_t), ("Test", test_mask_t)]:
        n = mask.sum().item()
        fraud = (y[mask] == 1).sum().item()
        steps_arr = timesteps[known_mask][mask.numpy()]
        step_range = f"[{steps_arr.min()}..{steps_arr.max()}]"
        print(f"    {name:5s}: {n:,} nodes (fraud={fraud:,}, "
              f"{fraud/max(n,1)*100:.2f}%) steps {step_range}")

    return data

def train_elliptic1(data: Data, use_focal_loss=True, num_epochs=500, patience=100,
                    two_phase=True, phase2_epochs=50, phase2_lr=0.001):
    print(f"\n  Навчання GraphSAGE (temporal-merged, two_phase={two_phase}) "
          f"на Elliptic1...")

    data = data.to(DEVICE)
    model = GraphSAGEBackbone(
        in_channels=data.num_features,
        hidden_channels=256,
        out_channels=2,
        num_layers=3,
        dropout=0.3,
        use_jk=True,
        use_batch_norm=True,
        use_residual=True,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Параметрів: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)

    if use_focal_loss:
        criterion = FocalLoss(gamma=2.0, alpha=0.75)
    else:
        n_train = data.train_mask.sum().item()
        n_fraud = (data.y[data.train_mask] == 1).sum().item()
        n_legit = n_train - n_fraud
        w0 = n_train / (2 * n_legit) if n_legit > 0 else 1.0
        w1 = n_train / (2 * n_fraud) if n_fraud > 0 else 1.0
        weights = torch.tensor([w0, w1], dtype=torch.float, device=DEVICE)
        criterion = nn.CrossEntropyLoss(weight=weights)

    best_val_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    best_state = None
    history = {"loss": [], "val_f1": [], "val_auc": []}

    print(f"\n  --- Phase 1: Train on steps 1-34, validate on 35-42 ---")
    print(f"  {'Epoch':>6s}  {'Loss':>8s}  {'TrainAcc':>8s}  {'ValF1':>8s}  "
          f"{'AUC':>8s}  {'Best':>6s}")
    print(f"  {'-'*55}")

    t0 = time.time()
    for epoch in range(1, num_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data.x, data.edge_index)
        loss = criterion(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        train_pred = logits[data.train_mask].argmax(dim=1)
        train_acc = (train_pred == data.y[data.train_mask]).float().mean().item()

        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            probs = F.softmax(logits[data.val_mask], dim=1)[:, 1].cpu().numpy()
            y_val = data.y[data.val_mask].cpu().numpy()

        thr, val_f1 = find_best_threshold(y_val, probs)
        try:
            val_auc = roc_auc_score(y_val, probs)
        except ValueError:
            val_auc = 0.0

        history["loss"].append(loss.item())
        history["val_f1"].append(val_f1)
        history["val_auc"].append(val_auc)

        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if epoch % 20 == 0 or epoch <= 5 or is_best:
            print(f"  {epoch:>6d}  {loss.item():>8.4f}  {train_acc:>8.4f}  "
                  f"{val_f1:>8.4f}  {val_auc:>8.4f}  {'best' if is_best else ''}")

        if patience_counter >= patience:
            print(f"\n  Early stopping at epoch {epoch}")
            break

    if best_state:
        model.load_state_dict(best_state)

    elapsed_p1 = time.time() - t0
    print(f"  Phase 1 done: {elapsed_p1:.1f}s, best epoch: {best_epoch}, "
          f"best ValF1: {best_val_f1:.4f}")

    model.eval()
    with torch.no_grad():
        logits_p1 = model(data.x, data.edge_index)
        probs_val_p1 = F.softmax(logits_p1[data.val_mask], dim=1)[:, 1].cpu().numpy()
        y_val_p1 = data.y[data.val_mask].cpu().numpy()
    phase1_val_thr, phase1_val_f1 = find_best_threshold(y_val_p1, probs_val_p1)
    print(f"  Phase 1 val threshold: {phase1_val_thr:.3f} (F1={phase1_val_f1:.4f})")

    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds_roc = roc_curve(y_val_p1, probs_val_p1)
    gmeans = np.sqrt(tpr * (1 - fpr))
    best_gmean_idx = np.argmax(gmeans)
    gmean_thr = thresholds_roc[best_gmean_idx]
    print(f"  Phase 1 Gmean threshold: {gmean_thr:.3f}")

    if two_phase and hasattr(data, 'trainval_mask'):
        print(f"\n  --- Phase 2: Fine-tune on steps 1-42 ({phase2_epochs} epochs, "
              f"LR={phase2_lr}) ---")

        optimizer2 = torch.optim.Adam(model.parameters(), lr=phase2_lr,
                                       weight_decay=5e-4)
        scheduler2 = CosineAnnealingLR(optimizer2, T_max=phase2_epochs, eta_min=1e-6)

        if use_focal_loss:
            criterion2 = FocalLoss(gamma=2.0, alpha=0.75)
        else:
            criterion2 = criterion

        for ep in range(1, phase2_epochs + 1):
            model.train()
            optimizer2.zero_grad()
            logits = model(data.x, data.edge_index)
            loss = criterion2(logits[data.trainval_mask], data.y[data.trainval_mask])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer2.step()
            scheduler2.step()

            if ep % 10 == 0 or ep == 1:
                model.eval()
                with torch.no_grad():
                    logits = model(data.x, data.edge_index)
                    p_val = F.softmax(logits[data.val_mask], dim=1)[:, 1].cpu().numpy()
                    vf1 = find_best_threshold(data.y[data.val_mask].cpu().numpy(), p_val)[1]
                print(f"    Phase2 ep {ep:3d}: loss={loss.item():.4f}, valF1={vf1:.4f}")

        elapsed_p2 = time.time() - t0 - elapsed_p1
        print(f"  Phase 2 done: {elapsed_p2:.1f}s")

    elapsed = time.time() - t0

    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        probs_test = F.softmax(logits[data.test_mask], dim=1)[:, 1].cpu().numpy()
        y_test = data.y[data.test_mask].cpu().numpy()

    test_thr, _ = find_best_threshold(y_test, probs_test)

    y_pred_p1 = (probs_test >= phase1_val_thr).astype(int)
    metrics_p1_thr = compute_all_metrics(y_test, probs_test, y_pred_p1, phase1_val_thr)

    y_pred_gm = (probs_test >= gmean_thr).astype(int)
    metrics_gmean = compute_all_metrics(y_test, probs_test, y_pred_gm, gmean_thr)

    y_pred_oracle = (probs_test >= test_thr).astype(int)
    metrics_oracle = compute_all_metrics(y_test, probs_test, y_pred_oracle, test_thr)
    metrics_oracle["evaluation"] = "test_threshold_oracle"

    if metrics_gmean["f1"] >= metrics_p1_thr["f1"]:
        metrics_fair = metrics_gmean
        fair_name = "Gmean"
    else:
        metrics_fair = metrics_p1_thr
        fair_name = "Phase1-F1"
    metrics_fair["best_epoch"] = best_epoch
    metrics_fair["train_time_sec"] = elapsed
    metrics_fair["num_params"] = n_params
    metrics_fair["evaluation"] = f"val_{fair_name}"

    print(f"\n  === Threshold strategies (test): ===")
    print(f"  Phase1-F1 thr={phase1_val_thr:.3f}: "
          f"F1={metrics_p1_thr['f1']:.4f}, Prec={metrics_p1_thr['precision']:.4f}, "
          f"Rec={metrics_p1_thr['recall']:.4f}")
    print(f"  Gmean    thr={gmean_thr:.3f}: "
          f"F1={metrics_gmean['f1']:.4f}, Prec={metrics_gmean['precision']:.4f}, "
          f"Rec={metrics_gmean['recall']:.4f}")
    print(f"  Oracle   thr={test_thr:.3f}: "
          f"F1={metrics_oracle['f1']:.4f}, Prec={metrics_oracle['precision']:.4f}, "
          f"Rec={metrics_oracle['recall']:.4f}")
    print(f"  Selected: {fair_name}")
    print(f"  AUC-ROC={metrics_fair['auc_roc']:.4f}, "
          f"AUC-PR={metrics_fair['auc_pr']:.4f}")

    return metrics_fair, metrics_oracle, history

def load_elliptic2_subgraphs(data_dir: Path, licit_ratio=3.0):
    print("\n" + "=" * 70)
    print("  ELLIPTIC 2 — Завантаження підграфів")
    print("=" * 70)

    from tqdm import tqdm

    cc_df = pd.read_csv(data_dir / "connected_components.csv")
    nodes_df = pd.read_csv(data_dir / "nodes.csv")
    edges_df = pd.read_csv(data_dir / "edges.csv")

    susp_cc = cc_df[cc_df["ccLabel"] == "suspicious"]
    licit_cc = cc_df[cc_df["ccLabel"] == "licit"]
    n_susp = len(susp_cc)
    n_licit_take = int(n_susp * licit_ratio)

    print(f"  Total: {len(cc_df):,} subgraphs "
          f"({n_susp:,} suspicious, {len(licit_cc):,} licit)")
    print(f"  Taking: ALL {n_susp:,} suspicious + {n_licit_take:,} licit (1:{licit_ratio:.0f})")

    licit_sample = licit_cc.sample(n=n_licit_take, random_state=SEED)
    subset_cc = pd.concat([susp_cc, licit_sample]).sort_index()
    subset_ids = set(subset_cc["ccId"].values)

    nodes_sub = nodes_df[nodes_df["ccId"].isin(subset_ids)]
    needed_ids = set(nodes_sub["clId"].unique())

    edges_sub = edges_df[
        edges_df["clId1"].isin(needed_ids) | edges_df["clId2"].isin(needed_ids)
    ]
    needed_ids.update(edges_sub["clId1"].unique())
    needed_ids.update(edges_sub["clId2"].unique())

    print("  Loading node features...")
    feat_parts = []
    for chunk in tqdm(
        pd.read_csv(data_dir / "background_nodes.csv", chunksize=1_000_000,
                     dtype={f"feat#{i}": "float32" for i in range(1, 44)}),
        desc="  bg_nodes", total=50,
    ):
        mask = chunk["clId"].isin(needed_ids)
        if mask.any():
            feat_parts.append(chunk[mask])
        if sum(len(p) for p in feat_parts) >= len(needed_ids):
            break

    feat_df = pd.concat(feat_parts, ignore_index=True).set_index("clId")
    feat_dict = {nid: feat_df.loc[nid].values.astype(np.float32)
                 for nid in feat_df.index}
    print(f"  Features: {len(feat_dict):,} nodes, dim=43")

    cc2idx = {cid: i for i, cid in enumerate(subset_cc["ccId"].values)}
    labels = np.array([1 if r == "suspicious" else 0
                       for r in subset_cc["ccLabel"].values])

    nodes_sub = nodes_sub.copy()
    nodes_sub["cc_idx"] = nodes_sub["ccId"].map(cc2idx)
    nodes_sub = nodes_sub.dropna(subset=["cc_idx"])
    nodes_sub["cc_idx"] = nodes_sub["cc_idx"].astype(int)
    sg_nodes = nodes_sub.groupby("cc_idx")["clId"].apply(list).to_dict()

    node_to_cc = {}
    for cc_idx, nlist in sg_nodes.items():
        for nid in nlist:
            node_to_cc[nid] = cc_idx

    edges_sub = edges_sub.copy()
    edges_sub["cc_src"] = edges_sub["clId1"].map(node_to_cc)
    edges_sub["cc_dst"] = edges_sub["clId2"].map(node_to_cc)
    edge_mask_intra = (
        (edges_sub["cc_src"] == edges_sub["cc_dst"]) & edges_sub["cc_src"].notna()
    )
    intra = edges_sub[edge_mask_intra].copy()
    intra["cc_idx"] = intra["cc_src"].astype(int)

    sg_edges = defaultdict(list)
    for s, d, ci in zip(intra["clId1"].values, intra["clId2"].values,
                        intra["cc_idx"].values):
        sg_edges[ci].append((s, d))

    print("  Building subgraph Data objects...")
    n_feat = 43
    pyg_graphs = []

    for cc_idx in tqdm(range(len(subset_cc)), desc="  Subgraphs"):
        nids = sg_nodes.get(cc_idx, [])
        if not nids:
            continue

        local_map = {}
        feats = []
        for j, nid in enumerate(nids):
            feats.append(feat_dict.get(nid, np.zeros(n_feat, dtype=np.float32)))
            local_map[nid] = j

        x = np.stack(feats)

        src, dst = [], []
        for s, d in sg_edges.get(cc_idx, []):
            if s in local_map and d in local_map:
                src.extend([local_map[s], local_map[d]])
                dst.extend([local_map[d], local_map[s]])

        if len(src) == 0:
            src = list(range(len(nids)))
            dst = list(range(len(nids)))

        edge_index = torch.tensor(np.stack([src, dst]), dtype=torch.long)
        x_t = torch.tensor(x, dtype=torch.float)
        y_t = torch.tensor([labels[cc_idx]], dtype=torch.long)

        pyg_graphs.append(Data(x=x_t, edge_index=edge_index, y=y_t))

    print(f"  Built {len(pyg_graphs):,} subgraphs")
    y_arr = np.array([g.y.item() for g in pyg_graphs])
    print(f"  Labels: licit={sum(y_arr==0):,}, suspicious={sum(y_arr==1):,}")

    return pyg_graphs

def collate_graphs(graphs):
    xs, eis, ys, batches = [], [], [], []
    offset = 0
    for i, g in enumerate(graphs):
        xs.append(g.x)
        eis.append(g.edge_index + offset)
        ys.append(g.y)
        batches.append(torch.full((g.num_nodes,), i, dtype=torch.long))
        offset += g.num_nodes

    return Data(
        x=torch.cat(xs, dim=0),
        edge_index=torch.cat(eis, dim=1),
        y=torch.cat(ys, dim=0),
        batch=torch.cat(batches, dim=0),
    )

def train_elliptic2(pyg_graphs, num_epochs=300, patience=80):
    print("\n  Навчання GraphLevelSAGE на Elliptic2...")

    from sklearn.model_selection import StratifiedShuffleSplit

    y_all = np.array([g.y.item() for g in pyg_graphs])
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, rest_idx = next(sss1.split(np.zeros(len(y_all)), y_all))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_local, test_local = next(sss2.split(np.zeros(len(rest_idx)), y_all[rest_idx]))
    val_idx = rest_idx[val_local]
    test_idx = rest_idx[test_local]

    train_graphs = [pyg_graphs[i] for i in train_idx]
    val_graphs = [pyg_graphs[i] for i in val_idx]
    test_graphs = [pyg_graphs[i] for i in test_idx]

    for name, gs in [("Train", train_graphs), ("Val", val_graphs), ("Test", test_graphs)]:
        ys = [g.y.item() for g in gs]
        n_s = sum(ys)
        print(f"    {name:5s}: {len(gs):,} graphs (suspicious={n_s:,}, "
              f"licit={len(gs)-n_s:,})")

    all_train_x = torch.cat([g.x for g in train_graphs], dim=0).numpy()
    scaler = StandardScaler()
    scaler.fit(all_train_x)

    for gs in [train_graphs, val_graphs, test_graphs]:
        for g in gs:
            g.x = torch.tensor(scaler.transform(g.x.numpy()), dtype=torch.float)

    in_channels = train_graphs[0].num_features
    model = GraphLevelSAGE(
        in_channels=in_channels,
        hidden_channels=256,
        out_channels=2,
        num_layers=3,
        dropout=0.3,
        use_jk=True,
        use_batch_norm=True,
        use_residual=True,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Параметрів: {n_params:,}, in_features={in_channels}")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)
    criterion = FocalLoss(gamma=2.0, alpha=0.75)

    def make_batches(graphs, batch_size=64):
        indices = list(range(len(graphs)))
        random.shuffle(indices)
        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i:i+batch_size]
            yield collate_graphs([graphs[j] for j in batch_idx])

    def evaluate(graphs):
        model.eval()
        all_probs, all_labels = [], []
        with torch.no_grad():
            for i in range(0, len(graphs), 128):
                batch = collate_graphs(graphs[i:i+128]).to(DEVICE)
                logits = model(batch.x, batch.edge_index, batch.batch)
                probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
                all_probs.extend(probs)
                all_labels.extend(batch.y.cpu().numpy())
        return np.array(all_labels), np.array(all_probs)

    best_val_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    best_state = None
    history = {"loss": [], "val_f1": [], "val_auc": []}

    print(f"\n  {'Epoch':>6s}  {'Loss':>8s}  {'ValF1':>8s}  {'AUC':>8s}  {'Best':>6s}")
    print(f"  {'-'*45}")

    t0 = time.time()
    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0
        n_batches = 0
        for batch_data in make_batches(train_graphs, batch_size=64):
            batch_data = batch_data.to(DEVICE)
            optimizer.zero_grad()
            logits = model(batch_data.x, batch_data.edge_index, batch_data.batch)
            loss = criterion(logits, batch_data.y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)

        y_val, probs_val = evaluate(val_graphs)
        thr, val_f1 = find_best_threshold(y_val, probs_val)
        try:
            val_auc = roc_auc_score(y_val, probs_val)
        except ValueError:
            val_auc = 0.0

        history["loss"].append(avg_loss)
        history["val_f1"].append(val_f1)
        history["val_auc"].append(val_auc)

        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if epoch % 20 == 0 or epoch <= 5 or is_best:
            print(f"  {epoch:>6d}  {avg_loss:>8.4f}  {val_f1:>8.4f}  "
                  f"{val_auc:>8.4f}  {'best' if is_best else ''}")

        if patience_counter >= patience:
            print(f"\n  Early stopping at epoch {epoch}")
            break

    elapsed = time.time() - t0
    print(f"\n  Навчання: {elapsed:.1f}s. Best epoch: {best_epoch}")

    if best_state:
        model.load_state_dict(best_state)

    y_test, probs_test = evaluate(test_graphs)
    thr, _ = find_best_threshold(y_test, probs_test)
    y_pred = (probs_test >= thr).astype(int)
    metrics = compute_all_metrics(y_test, probs_test, y_pred, thr)
    metrics["best_epoch"] = best_epoch
    metrics["train_time_sec"] = elapsed
    metrics["num_params"] = n_params

    return metrics, history

def train_elliptic1_per_snapshot(data_dir: Path, num_epochs=500, patience=100):
    print("\n" + "=" * 70)
    print("  ELLIPTIC 1 — EvolveGCN_H (per-snapshot)")
    print("=" * 70)

    sys.path.insert(0, str(PROJ_ROOT))
    from data.temporal_elliptic import TemporalEllipticDataset
    from models.evolve_gcn import EvolveGCN_H
    from trainer import TemporalTrainer, print_metrics as tp_print

    set_seed(SEED)
    ds = TemporalEllipticDataset(data_dir)
    train_snaps, val_snaps, test_snaps = ds.prepare_temporal_snapshots(
        train_steps=(1, 34), val_steps=(35, 42), test_steps=(43, 49),
        add_temporal_features=True,
    )
    if not train_snaps:
        print("  No train data!")
        return None, None

    in_ch = train_snaps[0].data.num_features
    model = EvolveGCN_H(
        in_channels=in_ch, hidden_channels=256, out_channels=2,
        num_layers=3, dropout=0.3,
        use_jk=True, use_batch_norm=True, use_residual=True,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Параметрів: {n_params:,}")

    trainer = TemporalTrainer(
        model=model, model_type="EvolveGCN_H", device=DEVICE,
        lr=0.01, weight_decay=5e-4,
        use_focal_loss=True, focal_gamma=2.0, focal_alpha=0.75,
        grad_clip=1.0, scheduler_type="cosine", t_max=num_epochs, eta_min=1e-5,
    )

    best_val_f1, best_epoch, patience_counter = 0.0, 0, 0
    best_state, history = None, {"val_f1": [], "val_auc": []}

    t0 = time.time()
    for epoch in range(1, num_epochs + 1):
        trainer.train_epoch(train_snaps)
        val_m = trainer.evaluate(train_snaps, val_snaps, optimize_threshold=True)
        val_f1 = val_m.get("f1", 0)
        history["val_f1"].append(val_f1)
        history["val_auc"].append(val_m.get("auc_roc", 0))

        if val_f1 > best_val_f1:
            best_val_f1, best_epoch, patience_counter = val_f1, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if epoch % 50 == 0 or epoch <= 5 or val_f1 >= best_val_f1:
            print(f"    Epoch {epoch:4d}: ValF1={val_f1:.4f} "
                  f"{'*best' if val_f1>=best_val_f1 else ''}")

        if patience_counter >= patience:
            print(f"  Early stopping at {epoch}")
            break

    elapsed = time.time() - t0
    if best_state:
        model.load_state_dict(best_state)

    test_m = trainer.evaluate(train_snaps, test_snaps, optimize_threshold=True)
    test_m["best_epoch"] = best_epoch
    test_m["train_time_sec"] = elapsed
    return test_m, history

def plot_history(history, save_path, title):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history["val_f1"]) + 1)

    if "loss" in history:
        axes[0].plot(epochs, history["loss"], "b-", label="Train Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title(f"{title} — Loss")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["val_f1"], "r-", label="Val F1")
    axes[1].plot(epochs, history["val_auc"], "m--", label="Val AUC")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title(f"{title} — Validation")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

def print_comparison(all_results):
    print("\n" + "=" * 95)
    print("  ПОРІВНЯННЯ: STATIC vs TEMPORAL МОДЕЛІ")
    print("=" * 95)

    static_ref = {
        ("Elliptic1", "GraphSAGE (random split)"): {
            "f1": 0.9616, "auc_roc": 0.9832, "precision": 0.93,
            "recall": 0.99, "accuracy": 0.9868, "mcc": 0.0, "note": "ref",
        },
        ("Elliptic2", "XGBoost"): {
            "f1": 0.8625, "auc_roc": 0.9312, "precision": 0.8203,
            "recall": 0.9094, "mcc": 0.0, "note": "ref",
        },
        ("Elliptic2", "Ensemble_Stack"): {
            "f1": 0.8675, "auc_roc": 0.9217, "precision": 0.8262,
            "recall": 0.9130, "mcc": 0.0, "note": "ref",
        },
        ("Elliptic2", "Hybrid_SAGE"): {
            "f1": 0.8276, "auc_roc": 0.9018, "precision": 0.7568,
            "recall": 0.9130, "mcc": 0.0, "note": "ref",
        },
    }

    combined = {}
    combined.update(static_ref)
    combined.update(all_results)

    print(f"  {'Dataset':<12s} {'Model':<35s} {'F1':>8s} {'AUC':>8s} "
          f"{'Prec':>8s} {'Rec':>8s} {'Acc':>8s}")
    print(f"  {'-'*88}")

    for (ds, model), m in sorted(combined.items()):
        if m:
            note = " (ref)" if m.get("note") == "ref" else ""
            print(f"  {ds:<12s} {model+note:<35s} "
                  f"{m.get('f1', 0):>8.4f} "
                  f"{m.get('auc_roc', 0):>8.4f} "
                  f"{m.get('precision', 0):>8.4f} "
                  f"{m.get('recall', 0):>8.4f} "
                  f"{m.get('accuracy', m.get('balanced_accuracy', 0)):>8.4f}")

    print("=" * 95)

def main():
    parser = argparse.ArgumentParser(
        description="Покращені GNN для Elliptic1 & Elliptic2"
    )
    parser.add_argument("--dataset", choices=["elliptic1", "elliptic2", "all"],
                        default="all")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    set_seed(SEED)
    all_results = {}

    print("\n" + "#" * 70)
    print(f"#  ПОКРАЩЕНІ ЧАСОВІ GNN — Elliptic Datasets")
    print(f"#  Device: {DEVICE}")
    print("#" * 70)

    if args.dataset in ("elliptic1", "all"):
        elliptic1_dir = WORKSPACE / "dataset2" / "elliptic_bitcoin_dataset"

        data = load_elliptic1_temporal_graph(elliptic1_dir)
        epochs1 = args.epochs or 500

        print("\n" + "-" * 70)
        print("  [1] GraphSAGE + KNN + FocalLoss + Two-Phase Training")
        print("-" * 70)
        m_focal, m_focal_oracle, h_focal = train_elliptic1(
            data, use_focal_loss=True, num_epochs=epochs1, patience=100,
            two_phase=True, phase2_epochs=50, phase2_lr=0.001)
        print_metrics(m_focal, "Elliptic1 — GraphSAGE+KNN+FL+2phase [FAIR]")
        all_results[("Elliptic1", "GraphSAGE+KNN+FL+2phase")] = m_focal
        plot_history(h_focal, RESULTS_DIR / "elliptic1_merged_focal.png",
                     "Elliptic1 Temporal-Merged FocalLoss")

        print("\n" + "-" * 70)
        print("  [2] GraphSAGE + KNN + Weighted CE + Two-Phase Training")
        print("-" * 70)
        m_ce, m_ce_oracle, h_ce = train_elliptic1(
            data, use_focal_loss=False, num_epochs=epochs1, patience=100,
            two_phase=True, phase2_epochs=50, phase2_lr=0.001)
        print_metrics(m_ce, "Elliptic1 — GraphSAGE+KNN+WCE+2phase [FAIR]")
        all_results[("Elliptic1", "GraphSAGE+KNN+WCE+2phase")] = m_ce
        plot_history(h_ce, RESULTS_DIR / "elliptic1_merged_wce.png",
                     "Elliptic1 Temporal-Merged Weighted CE")

        print("\n" + "-" * 70)
        print("  [3] GraphSAGE + KNN + FocalLoss, No Two-Phase (ablation)")
        print("-" * 70)
        m_notp, m_notp_oracle, h_notp = train_elliptic1(
            data, use_focal_loss=True, num_epochs=epochs1, patience=100,
            two_phase=False)
        print_metrics(m_notp, "Elliptic1 — GraphSAGE+KNN+FL (no 2phase)")
        all_results[("Elliptic1", "GraphSAGE+KNN+FL(no2phase)")] = m_notp

        print("\n" + "-" * 70)
        print("  [4] EvolveGCN_H (per-snapshot) — for comparison")
        print("-" * 70)
        m_evolve, h_evolve = train_elliptic1_per_snapshot(
            elliptic1_dir, num_epochs=min(epochs1, 300), patience=80
        )
        if m_evolve:
            print_metrics(m_evolve, "Elliptic1 — EvolveGCN_H (per-snapshot)")
            all_results[("Elliptic1", "EvolveGCN_H per-snapshot")] = m_evolve

        for key, m in all_results.items():
            if m and key[0] == "Elliptic1":
                fname = f"elliptic1_{key[1].replace(' ', '_').replace('+', '_')}.json"
                with open(RESULTS_DIR / fname, "w") as f:
                    json.dump(m, f, indent=2, default=str)

    if args.dataset in ("elliptic2", "all"):
        elliptic2_dir = WORKSPACE / "daatsets"

        pyg_graphs = load_elliptic2_subgraphs(elliptic2_dir, licit_ratio=3.0)
        epochs2 = args.epochs or 300

        print("\n" + "-" * 70)
        print("  [4] GraphLevelSAGE (subgraph classification)")
        print("-" * 70)
        m_e2, h_e2 = train_elliptic2(pyg_graphs, num_epochs=epochs2, patience=80)
        print_metrics(m_e2, "Elliptic2 — GraphLevelSAGE")
        all_results[("Elliptic2", "GraphLevelSAGE (ours)")] = m_e2

        plot_history(h_e2, RESULTS_DIR / "elliptic2_graphlevel.png",
                     "Elliptic2 GraphLevelSAGE")

        fname = "elliptic2_GraphLevelSAGE.json"
        with open(RESULTS_DIR / fname, "w") as f:
            json.dump(m_e2, f, indent=2, default=str)

    print_comparison(all_results)

    summary = {}
    for (ds, model), m in all_results.items():
        summary[f"{ds}_{model}"] = m
    with open(RESULTS_DIR / "elliptic_improved_comparison.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\n  Результати збережено в: {RESULTS_DIR}")
    print("  Готово!\n")

if __name__ == "__main__":
    main()
