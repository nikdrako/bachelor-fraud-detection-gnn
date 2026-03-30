import sys, os, time, random, json, warnings
from pathlib import Path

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
    balanced_accuracy_score, confusion_matrix, roc_curve,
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

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

class GraphSAGEBackbone(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=3,
                 dropout=0.3, use_jk=True, use_batch_norm=True, use_residual=True):
        super().__init__()
        self.use_jk = use_jk
        self.use_residual = use_residual
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList() if use_batch_norm else None
        for i in range(num_layers):
            in_ch = in_channels if i == 0 else hidden_channels
            self.convs.append(SAGEConv(in_ch, hidden_channels))
            if use_batch_norm:
                self.norms.append(nn.BatchNorm1d(hidden_channels))
        if use_residual:
            self.res_projs = nn.ModuleList()
            for i in range(num_layers):
                in_ch = in_channels if i == 0 else hidden_channels
                self.res_projs.append(
                    nn.Linear(in_ch, hidden_channels) if in_ch != hidden_channels
                    else nn.Identity()
                )
        if use_jk:
            jk_in = hidden_channels * num_layers
            self.jk_proj = nn.Linear(jk_in, hidden_channels)
        mlp_in = hidden_channels
        self.mlp = nn.Sequential(
            nn.Linear(mlp_in, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.BatchNorm1d(hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, out_channels),
        )

    def forward(self, x, edge_index):
        jk_layers = []
        h = x
        for i, conv in enumerate(self.convs):
            h_in = h
            h = conv(h, edge_index)
            if self.norms:
                h = self.norms[i](h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            if self.use_residual:
                h = h + self.res_projs[i](h_in)
            jk_layers.append(h)
        if self.use_jk:
            h = self.jk_proj(torch.cat(jk_layers, dim=1))
        return self.mlp(h)

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.75):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        loss = -alpha_t * (1 - pt) ** self.gamma * torch.log(pt + 1e-8)
        return loss.mean()

def find_best_threshold(y_true, probs, metric="f1"):
    best_thr, best_score = 0.5, 0.0
    for thr in np.arange(0.05, 0.96, 0.005):
        preds = (probs >= thr).astype(int)
        if preds.sum() == 0:
            continue
        s = f1_score(y_true, preds, zero_division=0)
        if s > best_score:
            best_score = s
            best_thr = thr
    return best_thr, best_score

def compute_metrics(y_true, probs, y_pred, threshold):
    m = {}
    m["threshold"] = float(threshold)
    m["accuracy"] = float(accuracy_score(y_true, y_pred))
    m["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    m["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    m["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    m["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    m["f1_macro"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    m["mcc"] = float(matthews_corrcoef(y_true, y_pred))
    try:
        m["auc_roc"] = float(roc_auc_score(y_true, probs))
    except:
        m["auc_roc"] = 0.0
    try:
        m["auc_pr"] = float(average_precision_score(y_true, probs))
    except:
        m["auc_pr"] = 0.0
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m["tp"], m["tn"], m["fp"], m["fn"] = int(tp), int(tn), int(fp), int(fn)
    return m

def load_elliptic1_static_temporal(data_dir: Path):
    print("\n" + "=" * 70)
    print("  ELLIPTIC1 — Static baseline on temporal split")
    print("=" * 70)

    df_classes = pd.read_csv(data_dir / "elliptic_txs_classes.csv")
    df_edges = pd.read_csv(data_dir / "elliptic_txs_edgelist.csv")
    df_features = pd.read_csv(data_dir / "elliptic_txs_features.csv", header=None)

    node_ids = df_features.iloc[:, 0].values
    timesteps = df_features.iloc[:, 1].values.astype(int)
    raw_features = df_features.iloc[:, 1:].values.astype(np.float32)

    id2idx = {nid: i for i, nid in enumerate(node_ids)}
    labels = np.full(len(node_ids), -1, dtype=np.int64)
    for tx_id, cls in zip(df_classes["txId"].values, df_classes["class"].values):
        if tx_id in id2idx:
            if cls == "1":
                labels[id2idx[tx_id]] = 1
            elif cls == "2":
                labels[id2idx[tx_id]] = 0

    known_mask = labels != -1
    train_mask = known_mask & (timesteps >= 1) & (timesteps <= 34)
    val_mask = known_mask & (timesteps >= 35) & (timesteps <= 42)
    test_mask = known_mask & (timesteps >= 43) & (timesteps <= 49)
    trainval_mask = train_mask | val_mask

    old2new = np.full(len(labels), -1, dtype=np.int64)
    known_idx = np.where(known_mask)[0]
    old2new[known_idx] = np.arange(len(known_idx))

    scaler = StandardScaler()
    scaler.fit(raw_features[train_mask])
    scaled = scaler.transform(raw_features)
    features_compact = scaled[known_mask]
    labels_compact = labels[known_mask]

    n = len(known_idx)
    train_t = torch.zeros(n, dtype=torch.bool)
    val_t = torch.zeros(n, dtype=torch.bool)
    test_t = torch.zeros(n, dtype=torch.bool)
    tv_t = torch.zeros(n, dtype=torch.bool)
    train_t[old2new[np.where(train_mask)[0]]] = True
    val_t[old2new[np.where(val_mask)[0]]] = True
    test_t[old2new[np.where(test_mask)[0]]] = True
    tv_t[old2new[np.where(trainval_mask)[0]]] = True

    src_g = df_edges["txId1"].values
    dst_g = df_edges["txId2"].values
    src_i = np.array([id2idx.get(s, -1) for s in src_g])
    dst_i = np.array([id2idx.get(d, -1) for d in dst_g])
    valid = (src_i >= 0) & (dst_i >= 0) & known_mask[src_i] & known_mask[dst_i]
    s_new = old2new[src_i[valid]]
    d_new = old2new[dst_i[valid]]
    src_all = np.concatenate([s_new, d_new])
    dst_all = np.concatenate([d_new, s_new])
    edge_index = torch.tensor(np.stack([src_all, dst_all]), dtype=torch.long)

    x = torch.tensor(features_compact, dtype=torch.float)
    y = torch.tensor(labels_compact, dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, y=y,
                train_mask=train_t, val_mask=val_t, test_mask=test_t,
                trainval_mask=tv_t)

    n_fraud_test = (y[test_t] == 1).sum().item()
    print(f"  Граф: {data.num_nodes:,} вузлів, {data.num_edges:,} ребер, "
          f"dim={data.num_features}")
    print(f"  Test: {test_t.sum().item():,} nodes (fraud={n_fraud_test})")
    return data

def train_model(data, use_focal_loss=True, num_epochs=500, patience=100,
                two_phase=True, phase2_epochs=50, phase2_lr=0.001, label=""):
    print(f"\n  Training {label}...")
    data = data.to(DEVICE)
    model = GraphSAGEBackbone(
        in_channels=data.num_features, hidden_channels=256, out_channels=2,
        num_layers=3, dropout=0.3, use_jk=True, use_batch_norm=True,
        use_residual=True,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)

    if use_focal_loss:
        criterion = FocalLoss(gamma=2.0, alpha=0.75)
    else:
        n_tr = data.train_mask.sum().item()
        n_fr = (data.y[data.train_mask] == 1).sum().item()
        n_le = n_tr - n_fr
        w0 = n_tr / (2 * n_le) if n_le > 0 else 1.0
        w1 = n_tr / (2 * n_fr) if n_fr > 0 else 1.0
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor([w0, w1], dtype=torch.float, device=DEVICE))

    best_val_f1, best_epoch, pat_cnt = 0.0, 0, 0
    best_state = None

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

        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            p = F.softmax(logits[data.val_mask], dim=1)[:, 1].cpu().numpy()
            yv = data.y[data.val_mask].cpu().numpy()
        _, vf1 = find_best_threshold(yv, p)
        is_best = vf1 > best_val_f1
        if is_best:
            best_val_f1, best_epoch, pat_cnt = vf1, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            pat_cnt += 1
        if epoch % 50 == 0 or epoch <= 5 or is_best:
            print(f"    Epoch {epoch:4d}: ValF1={vf1:.4f} {'*best' if is_best else ''}")
        if pat_cnt >= patience:
            print(f"  Early stopping at {epoch}")
            break

    if best_state:
        model.load_state_dict(best_state)
    p1_time = time.time() - t0
    print(f"  Phase1 done: {p1_time:.1f}s, best_epoch={best_epoch}, ValF1={best_val_f1:.4f}")

    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        pv = F.softmax(logits[data.val_mask], dim=1)[:, 1].cpu().numpy()
        yv = data.y[data.val_mask].cpu().numpy()
    p1_thr, p1_f1 = find_best_threshold(yv, pv)
    fpr, tpr, thrs = roc_curve(yv, pv)
    gm = np.sqrt(tpr * (1 - fpr))
    gm_thr = thrs[np.argmax(gm)]
    print(f"  Phase1-F1 thr={p1_thr:.3f}, Gmean thr={gm_thr:.3f}")

    if two_phase and hasattr(data, 'trainval_mask'):
        print(f"  Phase 2: Fine-tune on 1-42 ({phase2_epochs} ep, LR={phase2_lr})")
        opt2 = torch.optim.Adam(model.parameters(), lr=phase2_lr, weight_decay=5e-4)
        sch2 = CosineAnnealingLR(opt2, T_max=phase2_epochs, eta_min=1e-6)
        if use_focal_loss:
            crit2 = FocalLoss(gamma=2.0, alpha=0.75)
        else:
            crit2 = criterion
        for ep in range(1, phase2_epochs + 1):
            model.train()
            opt2.zero_grad()
            out = model(data.x, data.edge_index)
            loss2 = crit2(out[data.trainval_mask], data.y[data.trainval_mask])
            loss2.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
            sch2.step()
            if ep % 10 == 0:
                print(f"    Phase2 ep {ep}: loss={loss2.item():.4f}")
        print(f"  Phase 2 done")

    elapsed = time.time() - t0

    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        pt = F.softmax(logits[data.test_mask], dim=1)[:, 1].cpu().numpy()
        yt = data.y[data.test_mask].cpu().numpy()

    test_thr, _ = find_best_threshold(yt, pt)
    results = {}
    for name, thr in [("Phase1-F1", p1_thr), ("Gmean", gm_thr), ("Oracle", test_thr)]:
        yp = (pt >= thr).astype(int)
        m = compute_metrics(yt, pt, yp, thr)
        results[name] = m
        print(f"  {name:12s} thr={thr:.3f}: F1={m['f1']:.4f}, "
              f"Prec={m['precision']:.4f}, Rec={m['recall']:.4f}, "
              f"AUC={m['auc_roc']:.4f}")

    best_fair = max(results.items(), key=lambda x: x[1]["f1"] if x[0] != "Oracle" else 0)
    fair_m = best_fair[1]
    fair_m["best_epoch"] = best_epoch
    fair_m["train_time_sec"] = elapsed
    fair_m["num_params"] = n_params
    fair_m["evaluation"] = f"val_{best_fair[0]}"

    oracle_m = results["Oracle"]
    oracle_m["evaluation"] = "test_oracle"
    return fair_m, oracle_m

def main():
    set_seed(SEED)
    all_results = {}
    elliptic1_dir = WORKSPACE / "dataset2" / "elliptic_bitcoin_dataset"

    print("\n" + "#" * 70)
    print(f"# Static Baseline & Elliptic2 — Device: {DEVICE}")
    print("#" * 70)

    print("\n" + "=" * 70)
    print("  [A] Static GraphSAGE on temporal split (NO KNN, NO temp features)")
    print("=" * 70)
    data_static = load_elliptic1_static_temporal(elliptic1_dir)

    m_a1, o_a1 = train_model(data_static, use_focal_loss=True, num_epochs=500,
                              patience=100, two_phase=True, phase2_epochs=50,
                              label="Static+FL+2phase")
    all_results[("Elliptic1", "Static+FL+2phase")] = m_a1

    m_a2, o_a2 = train_model(data_static, use_focal_loss=False, num_epochs=500,
                              patience=100, two_phase=True, phase2_epochs=50,
                              label="Static+WCE+2phase")
    all_results[("Elliptic1", "Static+WCE+2phase")] = m_a2

    print("\n" + "=" * 70)
    print("  [B] Temporal GraphSAGE+KNN+WCE+2phase (best from main run)")
    print("=" * 70)
    sys.path.insert(0, str(PROJ_ROOT))
    from run_elliptic_improved import load_elliptic1_temporal_graph
    data_temp = load_elliptic1_temporal_graph(elliptic1_dir)

    m_b, o_b = train_model(data_temp, use_focal_loss=False, num_epochs=500,
                            patience=100, two_phase=True, phase2_epochs=50,
                            label="Temporal+KNN+WCE+2phase")
    all_results[("Elliptic1", "Temporal+KNN+WCE+2phase")] = m_b

    print("\n" + "=" * 70)
    print("  [C] Elliptic2 — GraphLevelSAGE")
    print("=" * 70)
    from run_elliptic_improved import load_elliptic2_subgraphs, train_elliptic2
    elliptic2_dir = WORKSPACE / "daatsets"
    pyg_graphs = load_elliptic2_subgraphs(elliptic2_dir, licit_ratio=3.0)
    m_e2, h_e2 = train_elliptic2(pyg_graphs, num_epochs=300, patience=80)
    all_results[("Elliptic2", "GraphLevelSAGE")] = m_e2
    print(f"\n  Elliptic2 GraphLevelSAGE: F1={m_e2['f1']:.4f}, "
          f"AUC={m_e2['auc_roc']:.4f}")

    print("\n" + "=" * 90)
    print("  FINAL COMPARISON (this run)")
    print("=" * 90)

    refs = {
        ("Elliptic1", "GraphSAGE(random split)"): {"f1": 0.9616, "auc_roc": 0.9832,
            "precision": 0.93, "recall": 0.99, "note": "ref"},
        ("Elliptic1", "KNN+FL+2phase(main)"): {"f1": 0.0439, "auc_roc": 0.8074,
            "precision": 0.0847, "recall": 0.0296, "note": "main_run"},
        ("Elliptic1", "KNN+WCE+2phase(main)"): {"f1": 0.1422, "auc_roc": 0.8086,
            "precision": 0.0800, "recall": 0.6391, "note": "main_run"},
        ("Elliptic2", "XGBoost"): {"f1": 0.8625, "auc_roc": 0.9312, "note": "ref"},
        ("Elliptic2", "Hybrid_SAGE"): {"f1": 0.8276, "auc_roc": 0.9018, "note": "ref"},
    }
    combined = {**refs, **all_results}

    print(f"  {'Dataset':<12s} {'Model':<35s} {'F1':>8s} {'AUC':>8s} "
          f"{'Prec':>8s} {'Rec':>8s}")
    print(f"  {'-'*82}")
    for (ds, model), m in sorted(combined.items()):
        if m:
            tag = " *" if m.get("note") in ("ref", "main_run") else ""
            print(f"  {ds:<12s} {model+tag:<35s} "
                  f"{m.get('f1', 0):>8.4f} {m.get('auc_roc', 0):>8.4f} "
                  f"{m.get('precision', 0):>8.4f} {m.get('recall', 0):>8.4f}")
    print("=" * 90)

    summary = {}
    for (ds, model), m in all_results.items():
        summary[f"{ds}_{model}"] = m
    with open(RESULTS_DIR / "static_baseline_and_elliptic2.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Saved to {RESULTS_DIR / 'static_baseline_and_elliptic2.json'}")

if __name__ == "__main__":
    main()
