import sys, os, time, random, json, warnings, gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score,
    classification_report,
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tqdm import tqdm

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

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

set_seed(SEED)

def load_subset(data_dir, licit_ratio=3.0):
    t0 = time.time()
    print("Loading metadata...")
    cc_df = pd.read_csv(os.path.join(data_dir, "connected_components.csv"))
    nodes_df = pd.read_csv(os.path.join(data_dir, "nodes.csv"))
    edges_df = pd.read_csv(os.path.join(data_dir, "edges.csv"))

    susp_cc = cc_df[cc_df["ccLabel"] == "suspicious"]
    licit_cc = cc_df[cc_df["ccLabel"] == "licit"]
    n_susp = len(susp_cc)
    n_licit_take = int(n_susp * licit_ratio)

    print(f"  Total: {len(cc_df):,} subgraphs ({n_susp:,} suspicious, {len(licit_cc):,} licit)")
    print(f"  Taking: ALL {n_susp:,} suspicious + {n_licit_take:,} licit (ratio 1:{licit_ratio:.0f})")

    licit_sample = licit_cc.sample(n=n_licit_take, random_state=SEED)
    subset_cc = pd.concat([susp_cc, licit_sample]).sort_index()
    subset_cc_ids = set(subset_cc["ccId"].values)

    nodes_sub = nodes_df[nodes_df["ccId"].isin(subset_cc_ids)]
    needed_ids = set(nodes_sub["clId"].unique())
    edges_sub = edges_df[
        edges_df["clId1"].isin(needed_ids) | edges_df["clId2"].isin(needed_ids)
    ]
    needed_ids.update(edges_sub["clId1"].unique())
    needed_ids.update(edges_sub["clId2"].unique())
    print(f"  Subset nodes: {len(needed_ids):,}")

    print("Loading node features (chunked)...")
    feat_parts = []
    for chunk in tqdm(
        pd.read_csv(
            os.path.join(data_dir, "background_nodes.csv"),
            chunksize=1_000_000,
            dtype={f"feat#{i}": "float32" for i in range(1, 44)},
        ),
        desc="bg_nodes", total=50,
    ):
        mask = chunk["clId"].isin(needed_ids)
        if mask.any():
            feat_parts.append(chunk[mask])
        if sum(len(p) for p in feat_parts) >= len(needed_ids):
            break

    feat_df = pd.concat(feat_parts, ignore_index=True).set_index("clId")
    feat_dict = {nid: feat_df.loc[nid].values.astype(np.float32) for nid in feat_df.index}
    print(f"  Features loaded: {len(feat_dict):,} nodes")

    cc2idx = {cid: i for i, cid in enumerate(subset_cc["ccId"].values)}
    labels = np.array([1 if r == "suspicious" else 0 for r in subset_cc["ccLabel"].values])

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
    edge_mask = (edges_sub["cc_src"] == edges_sub["cc_dst"]) & edges_sub["cc_src"].notna()
    intra = edges_sub[edge_mask].copy()
    intra["cc_idx"] = intra["cc_src"].astype(int)

    from collections import defaultdict
    sg_edges = defaultdict(list)
    sg_txids = defaultdict(set)
    for s, d, ci, tx in zip(intra["clId1"].values, intra["clId2"].values, 
                            intra["cc_idx"].values, intra["txId"].values):
        sg_edges[ci].append((s, d))
        sg_txids[ci].add(tx)

    print("Building subgraph objects...")
    n_feat = 43
    subgraphs = []

    for cc_idx in tqdm(range(len(subset_cc)), desc="Subgraphs"):
        nids = sg_nodes.get(cc_idx, [])
        if not nids:
            continue

        feats = []
        local_map = {}
        for j, nid in enumerate(nids):
            feats.append(feat_dict.get(nid, np.zeros(n_feat, dtype=np.float32)))
            local_map[nid] = j

        x = np.stack(feats)

        edge_list = sg_edges.get(cc_idx, [])
        src, dst = [], []
        for s, d in edge_list:
            if s in local_map and d in local_map:
                src.extend([local_map[s], local_map[d]])
                dst.extend([local_map[d], local_map[s]])

        subgraphs.append({
            "x": x,
            "src": np.array(src, dtype=np.int64),
            "dst": np.array(dst, dtype=np.int64),
            "y": labels[cc_idx],
            "n": len(nids),
            "n_txid": len(sg_txids.get(cc_idx, set())),
            "n_edges_raw": len(edge_list),
        })

    print(f"  Built {len(subgraphs):,} subgraphs in {time.time()-t0:.1f}s")
    y_arr = np.array([s["y"] for s in subgraphs])
    print(f"  Labels: licit={sum(y_arr==0)}, suspicious={sum(y_arr==1)}")

    return subgraphs

def compute_features(sg):
    x = sg["x"]
    n = sg["n"]
    src, dst = sg["src"], sg["dst"]

    num_e = len(src) // 2
    deg = np.zeros(n, dtype=np.float32)
    if len(src) > 0:
        np.add.at(deg, src, 1)

    feats = []
    feats.append(x.mean(0))
    feats.append(x.std(0) if n > 1 else np.zeros(43))
    feats.append(x.min(0))
    feats.append(x.max(0))
    feats.append(np.median(x, 0))
    feats.append(x.sum(0))
    feats.append(np.percentile(x, 25, 0))
    feats.append(np.percentile(x, 75, 0))
    feats.append(x.max(0) - x.min(0))
    std = x.std(0)
    mean = x.mean(0)
    feats.append((mean - np.median(x, 0)) / (std + 1e-8))
    if n > 3:
        m4 = ((x - mean) ** 4).mean(0)
        m2 = ((x - mean) ** 2).mean(0)
        feats.append(m4 / (m2 ** 2 + 1e-8) - 3)
    else:
        feats.append(np.zeros(43, dtype=np.float32))
    feats.append(std / (np.abs(mean) + 1e-8))

    if len(src) > 0:
        deg_norm = deg / (deg.sum() + 1e-8)
        feats.append((x * deg_norm[:, None]).sum(0))
        feats.append(((x - mean) ** 2 * deg_norm[:, None]).sum(0))
    else:
        feats.append(np.zeros(43, dtype=np.float32))
        feats.append(np.zeros(43, dtype=np.float32))

    if n >= 2 and n <= 20:
        dists = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
        tri_dists = dists[np.triu_indices(n, k=1)]
        pw = [tri_dists.mean(), tri_dists.std(), tri_dists.min(), tri_dists.max()]
        norms_v = np.linalg.norm(x, axis=1, keepdims=True)
        x_normed = x / (norms_v + 1e-8)
        cosines = (x_normed @ x_normed.T)
        tri_cos = cosines[np.triu_indices(n, k=1)]
        pw.extend([tri_cos.mean(), tri_cos.std(), tri_cos.min(), tri_cos.max()])
        if n >= 3:
            corr = np.corrcoef(x)
            corr = np.nan_to_num(corr, 0)
            tri_corr = corr[np.triu_indices(n, k=1)]
            pw.extend([tri_corr.mean(), tri_corr.std()])
        else:
            pw.extend([0, 0])
        feats.append(np.array(pw, dtype=np.float32))
    else:
        feats.append(np.zeros(10, dtype=np.float32))

    k_top = 5
    norms_raw = np.linalg.norm(x, axis=1)
    sorted_idx = np.argsort(-norms_raw)
    raw_feats = np.zeros((k_top, 43), dtype=np.float32)
    for ki in range(min(k_top, n)):
        raw_feats[ki] = x[sorted_idx[ki]]
    feats.append(raw_feats.flatten())

    deg_sorted = np.argsort(-deg)
    hub_feats = np.zeros((3, 43), dtype=np.float32)
    for ki in range(min(3, n)):
        hub_feats[ki] = x[deg_sorted[ki]]
    feats.append(hub_feats.flatten())

    n_txid = sg.get("n_txid", 0)
    n_edges_raw = sg.get("n_edges_raw", 0)
    tx_feats = [
        n_txid, np.log1p(n_txid),
        n_edges_raw / (n_txid + 1e-8),
        n_txid / (n + 1e-8),
        n_txid / (num_e + 1e-8) if num_e > 0 else 0,
    ]
    feats.append(np.array(tx_feats, dtype=np.float32))

    struct = [n, num_e, np.log1p(n), np.log1p(num_e)]
    max_e = n * (n - 1) / 2 if n > 1 else 1
    struct.append(num_e / max_e)

    if len(src) > 0:
        struct.extend([deg.mean(), deg.std(), deg.min(), deg.max(), np.median(deg)])
        struct.append((deg == 0).sum() / n)
        struct.append((deg == 1).sum() / n)
        struct.append(deg.max() / (n - 1) if n > 1 else 0)
        dc = np.bincount(deg.astype(int))
        dp = dc[dc > 0] / dc[dc > 0].sum()
        struct.append(-np.sum(dp * np.log(dp + 1e-12)))
        struct.append(np.var(deg))
        struct.append((deg >= 2).sum() / n)
        struct.append(np.sum(deg ** 2) / (n + 1e-8))
    else:
        struct.extend([0]*13)

    if len(src) > 0 and n <= 500:
        adj = [set() for _ in range(n)]
        for i in range(len(src)):
            adj[src[i]].add(dst[i])
        tri = sum(len(adj[u] & adj[v]) for u in range(n) for v in adj[u] if v > u)
        struct.extend([tri, np.log1p(tri)])
        cc = 0
        for u in range(n):
            k = len(adj[u])
            if k >= 2:
                neigh = list(adj[u])
                e_n = sum(1 for i in range(len(neigh)) for j in range(i+1, len(neigh))
                          if neigh[j] in adj[neigh[i]])
                cc += 2 * e_n / (k * (k - 1))
        struct.append(cc / n)
        open_tri = sum(deg_i * (deg_i - 1) for deg_i in deg if deg_i >= 2)
        struct.append(3 * tri / (open_tri + 1e-8))
    else:
        struct.extend([0, 0, 0, 0])

    if n > 1:
        struct.append(np.var(x.mean(0)))
        struct.append(np.mean(x.var(0)))
        norms = np.linalg.norm(x, axis=1)
        struct.append(norms.max() / (norms.mean() + 1e-8))
        struct.append(norms.std() / (norms.mean() + 1e-8))
    else:
        struct.extend([0, 0, 0, 0])

    k_eig = 5
    if n >= 3 and len(src) > 0:
        try:
            adj_mat = np.zeros((n, n), dtype=np.float32)
            for i in range(len(src)):
                adj_mat[src[i], dst[i]] = 1.0
            D = np.diag(adj_mat.sum(1))
            L = D - adj_mat
            eigvals = np.sort(np.linalg.eigvalsh(L))
            eigs = eigvals[1:k_eig+1] if len(eigvals) > k_eig else np.pad(eigvals[1:], (0, k_eig - len(eigvals) + 1))
            struct.extend(eigs.tolist()[:k_eig])
            struct.append(float(eigvals[1]) if len(eigvals) > 1 else 0)
            struct.append(float(eigvals[-1] - eigvals[1]) if len(eigvals) > 1 else 0)
        except Exception:
            struct.extend([0] * (k_eig + 2))
    else:
        struct.extend([0] * (k_eig + 2))

    feats.append(np.array(struct, dtype=np.float32))
    return np.concatenate(feats).astype(np.float32)

def extract_features(subgraphs):
    print("Extracting features...")
    X = np.stack([compute_features(sg) for sg in tqdm(subgraphs, desc="Features")])
    X = np.nan_to_num(X, nan=0, posinf=1e6, neginf=-1e6)
    print(f"  Shape: {X.shape}")
    return X

def find_best_threshold(y, probs):
    best_f1, best_t = 0, 0.5
    for t in np.arange(0.01, 0.99, 0.002):
        f = f1_score(y, (probs >= t).astype(int), zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, t
    return best_t, best_f1

def eval_metrics(y, probs, t=None):
    if t is None:
        t, _ = find_best_threshold(y, probs)
    pred = (probs >= t).astype(int)
    return {
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "auc": roc_auc_score(y, probs) if len(np.unique(y)) > 1 else 0,
        "threshold": t,
        "pred": pred,
        "label": y,
        "prob": probs,
    }

def train_xgboost(X_tr, y_tr, X_v, y_v, X_te, y_te):
    import xgboost as xgb
    n0, n1 = (y_tr == 0).sum(), (y_tr == 1).sum()
    spw = n0 / max(n1, 1)
    print(f"\n  XGBoost | scale_pos_weight={spw:.1f}")

    model = xgb.XGBClassifier(
        n_estimators=3000, max_depth=9, learning_rate=0.02,
        subsample=0.85, colsample_bytree=0.6, colsample_bylevel=0.7,
        scale_pos_weight=spw,
        reg_alpha=0.2, reg_lambda=2.0,
        min_child_weight=1, gamma=0.2,
        eval_metric="aucpr", early_stopping_rounds=80,
        random_state=SEED, n_jobs=-1, tree_method="hist",
    )
    t0 = time.time()
    model.fit(X_tr, y_tr, eval_set=[(X_v, y_v)], verbose=100)
    elapsed = time.time() - t0

    vp = model.predict_proba(X_v)[:, 1]
    tp = model.predict_proba(X_te)[:, 1]
    t_opt, vf1 = find_best_threshold(y_v, vp)
    m = eval_metrics(y_te, tp, t_opt)
    print(f"  Val F1={vf1:.4f} | Test F1={m['f1']:.4f} P={m['precision']:.3f} "
          f"R={m['recall']:.3f} AUC={m['auc']:.4f} t={t_opt:.3f} [{elapsed:.0f}s]")
    print(classification_report(y_te, m["pred"], target_names=["licit","suspicious"], zero_division=0))
    return model, m, vf1, elapsed, tp, vp

def train_lightgbm(X_tr, y_tr, X_v, y_v, X_te, y_te):
    import lightgbm as lgb
    n0, n1 = (y_tr == 0).sum(), (y_tr == 1).sum()
    spw = n0 / max(n1, 1)
    print(f"\n  LightGBM | scale_pos_weight={spw:.1f}")

    model = lgb.LGBMClassifier(
        n_estimators=3000, max_depth=9, learning_rate=0.02,
        subsample=0.85, colsample_bytree=0.6,
        scale_pos_weight=spw,
        reg_alpha=0.2, reg_lambda=2.0,
        min_child_samples=5, num_leaves=127,
        random_state=SEED, n_jobs=-1, verbose=-1,
    )
    callbacks = [lgb.early_stopping(80, verbose=True), lgb.log_evaluation(200)]
    t0 = time.time()
    model.fit(X_tr, y_tr, eval_set=[(X_v, y_v)], eval_metric="average_precision", callbacks=callbacks)
    elapsed = time.time() - t0

    vp = model.predict_proba(X_v)[:, 1]
    tp = model.predict_proba(X_te)[:, 1]
    t_opt, vf1 = find_best_threshold(y_v, vp)
    m = eval_metrics(y_te, tp, t_opt)
    print(f"  Val F1={vf1:.4f} | Test F1={m['f1']:.4f} P={m['precision']:.3f} "
          f"R={m['recall']:.3f} AUC={m['auc']:.4f} t={t_opt:.3f} [{elapsed:.0f}s]")
    print(classification_report(y_te, m["pred"], target_names=["licit","suspicious"], zero_division=0))
    return model, m, vf1, elapsed, tp, vp

def train_random_forest(X_tr, y_tr, X_v, y_v, X_te, y_te):
    from sklearn.ensemble import RandomForestClassifier
    print(f"\n  RandomForest | balanced, 1000 trees")
    t0 = time.time()
    model = RandomForestClassifier(
        n_estimators=1000, max_depth=15, min_samples_leaf=3,
        class_weight="balanced_subsample", max_features="sqrt",
        random_state=SEED, n_jobs=-1,
    )
    model.fit(X_tr, y_tr)
    elapsed = time.time() - t0

    vp = model.predict_proba(X_v)[:, 1]
    tp = model.predict_proba(X_te)[:, 1]
    t_opt, vf1 = find_best_threshold(y_v, vp)
    m = eval_metrics(y_te, tp, t_opt)
    print(f"  Val F1={vf1:.4f} | Test F1={m['f1']:.4f} P={m['precision']:.3f} "
          f"R={m['recall']:.3f} AUC={m['auc']:.4f} t={t_opt:.3f} [{elapsed:.0f}s]")
    print(classification_report(y_te, m["pred"], target_names=["licit","suspicious"], zero_division=0))
    return model, m, vf1, elapsed, tp, vp

def train_catboost(X_tr, y_tr, X_v, y_v, X_te, y_te):
    from catboost import CatBoostClassifier
    n0, n1 = (y_tr == 0).sum(), (y_tr == 1).sum()
    print(f"\n  CatBoost | auto_class_weights")
    t0 = time.time()
    model = CatBoostClassifier(
        iterations=2000, depth=8, learning_rate=0.05,
        auto_class_weights="Balanced",
        l2_leaf_reg=3.0, random_strength=1.0,
        bagging_temperature=0.8,
        eval_metric="F1", early_stopping_rounds=100,
        random_seed=SEED, verbose=200, task_type="CPU",
    )
    model.fit(X_tr, y_tr, eval_set=(X_v, y_v), verbose=200)
    elapsed = time.time() - t0

    vp = model.predict_proba(X_v)[:, 1]
    tp = model.predict_proba(X_te)[:, 1]
    t_opt, vf1 = find_best_threshold(y_v, vp)
    m = eval_metrics(y_te, tp, t_opt)
    print(f"  Val F1={vf1:.4f} | Test F1={m['f1']:.4f} P={m['precision']:.3f} "
          f"R={m['recall']:.3f} AUC={m['auc']:.4f} t={t_opt:.3f} [{elapsed:.0f}s]")
    print(classification_report(y_te, m["pred"], target_names=["licit","suspicious"], zero_division=0))
    return model, m, vf1, elapsed, tp, vp

class SubgraphMLP(nn.Module):
    def __init__(self, in_dim, hidden=256, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, hidden//2), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden//2, 2),
        )
    def forward(self, x):
        return self.net(x)

def train_mlp(X_tr, y_tr, X_v, y_v, X_te, y_te, epochs=200, patience=30, hidden=512, lr=3e-4):
    print(f"\n  MLP | hidden={hidden}, epochs={epochs}")
    device = torch.device(DEVICE)
    set_seed(SEED)

    try:
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=SEED, k_neighbors=min(5, (y_tr==1).sum()-1))
        X_res, y_res = sm.fit_resample(X_tr, y_tr)
        print(f"    SMOTE: {len(X_tr)} -> {len(X_res)} (pos={sum(y_res==1)})")
    except Exception:
        pos_idx = np.where(y_tr == 1)[0]
        neg_idx = np.where(y_tr == 0)[0]
        ratio = len(neg_idx) // max(len(pos_idx), 1)
        over_idx = np.concatenate([neg_idx, np.tile(pos_idx, max(ratio, 1))])
        np.random.shuffle(over_idx)
        X_res, y_res = X_tr[over_idx], y_tr[over_idx]

    Xt = torch.tensor(X_res, dtype=torch.float)
    yt = torch.tensor(y_res, dtype=torch.long)
    Xv = torch.tensor(X_v, dtype=torch.float).to(device)
    Xte = torch.tensor(X_te, dtype=torch.float).to(device)

    ds = torch.utils.data.TensorDataset(Xt, yt)
    dl = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=True, drop_last=True)

    n0 = (y_tr == 0).sum(); n1 = (y_tr == 1).sum()
    wt = torch.tensor([1.0, n0 / max(n1, 1)], dtype=torch.float).to(device)
    model = SubgraphMLP(X_tr.shape[1], hidden).to(device)
    crit = nn.CrossEntropyLoss(weight=wt)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)

    best_f1, wait, best_st = 0, 0, None
    t0 = time.time()

    for ep in range(1, epochs+1):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = F.softmax(model(Xv), dim=-1)[:, 1].cpu().numpy()
        _, vf1 = find_best_threshold(y_v, vp)
        if ep % 20 == 0 or vf1 > best_f1:
            print(f"    Ep {ep:3d} | Val F1={vf1:.4f}")
        if vf1 > best_f1:
            best_f1 = vf1; wait = 0
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if wait >= patience:
            print(f"    Early stop at ep {ep}")
            break

    elapsed = time.time() - t0
    if best_st: model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        vp = F.softmax(model(Xv), dim=-1)[:, 1].cpu().numpy()
        tp = F.softmax(model(Xte), dim=-1)[:, 1].cpu().numpy()
    t_opt, _ = find_best_threshold(y_v, vp)
    m = eval_metrics(y_te, tp, t_opt)
    print(f"  Val F1={best_f1:.4f} | Test F1={m['f1']:.4f} P={m['precision']:.3f} "
          f"R={m['recall']:.3f} AUC={m['auc']:.4f} t={t_opt:.3f} [{elapsed:.0f}s]")
    print(classification_report(y_te, m["pred"], target_names=["licit","suspicious"], zero_division=0))
    return model, m, best_f1, elapsed, tp, vp

def build_pyg_data(subgraphs, sg_features):
    from torch_geometric.data import Data
    data_list = []
    for i, sg in enumerate(subgraphs):
        x = torch.tensor(sg["x"], dtype=torch.float)
        if len(sg["src"]) > 0:
            ei = torch.tensor(np.stack([sg["src"], sg["dst"]]), dtype=torch.long)
        else:
            ei = torch.zeros((2, 0), dtype=torch.long)
        y = torch.tensor([sg["y"]], dtype=torch.long)
        d = Data(x=x, edge_index=ei, y=y, num_nodes=sg["n"])
        d.sg_feat = torch.tensor(sg_features[i], dtype=torch.float).unsqueeze(0)
        data_list.append(d)
    return data_list

class HybridGNN(nn.Module):
    def __init__(self, in_ch, feat_dim, hidden=128, n_layers=2, drop=0.3, conv="sage"):
        super().__init__()
        from torch_geometric.nn import SAGEConv, GINConv, BatchNorm
        self.n_layers = n_layers; self.drop = drop
        self.proj = nn.Linear(in_ch, hidden)
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for _ in range(n_layers):
            if conv == "sage":
                self.convs.append(SAGEConv(hidden, hidden))
            else:
                mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
                self.convs.append(GINConv(mlp))
            self.bns.append(BatchNorm(hidden))
        self.feat_proj = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(drop),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, 2),
        )

    def forward(self, x, edge_index, batch, sg_feat):
        from torch_geometric.nn import global_mean_pool, global_max_pool
        x = F.relu(self.proj(x))
        x = F.dropout(x, self.drop, self.training)
        for conv, bn in zip(self.convs, self.bns):
            xr = x; x = F.relu(bn(conv(x, edge_index))) + xr
            x = F.dropout(x, self.drop, self.training)
        gnn = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=-1)
        feat = self.feat_proj(sg_feat)
        return self.head(torch.cat([gnn, feat], dim=-1))

def train_hybrid_gnn(data_list, train_idx, val_idx, test_idx, feat_dim,
                     epochs=100, patience=20, hidden=128, conv="sage"):
    from torch_geometric.loader import DataLoader
    print(f"\n  Hybrid GNN ({conv}) | hidden={hidden}, epochs={epochs}")
    device = torch.device(DEVICE)
    set_seed(SEED)

    train_data = [data_list[i] for i in train_idx]
    val_data = [data_list[i] for i in val_idx]
    test_data = [data_list[i] for i in test_idx]

    susp = [d for d in train_data if d.y.item() == 1]
    licit = [d for d in train_data if d.y.item() == 0]
    ratio = max(len(licit) // max(len(susp), 1), 1)
    train_over = licit + susp * ratio
    random.shuffle(train_over)
    print(f"    Train: {len(train_over)} (susp={sum(d.y.item()==1 for d in train_over)})")

    tl = DataLoader(train_over, batch_size=256, shuffle=True, drop_last=True, num_workers=0)
    vl = DataLoader(val_data, batch_size=256, shuffle=False, num_workers=0)
    tel = DataLoader(test_data, batch_size=256, shuffle=False, num_workers=0)

    in_ch = data_list[0].x.size(1)
    model = HybridGNN(in_ch, feat_dim, hidden, n_layers=2, conv=conv).to(device)
    n0 = sum(d.y.item()==0 for d in train_data)
    n1 = sum(d.y.item()==1 for d in train_data)
    wt = torch.tensor([1.0, n0/max(n1,1)], dtype=torch.float).to(device)
    crit = nn.CrossEntropyLoss(weight=wt)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)

    best_f1, wait, best_st = 0, 0, None
    t0 = time.time()

    for ep in range(1, epochs+1):
        model.train()
        for batch in tl:
            batch = batch.to(device)
            opt.zero_grad()
            out = model(batch.x, batch.edge_index, batch.batch, batch.sg_feat)
            loss = crit(out, batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval(); all_p, all_y = [], []
        with torch.no_grad():
            for batch in vl:
                batch = batch.to(device)
                p = F.softmax(model(batch.x, batch.edge_index, batch.batch, batch.sg_feat), dim=-1)[:, 1]
                all_p.append(p.cpu()); all_y.append(batch.y.cpu())
        vp = torch.cat(all_p).numpy(); vy = torch.cat(all_y).numpy()
        _, vf1 = find_best_threshold(vy, vp)

        if ep % 20 == 0 or vf1 > best_f1:
            print(f"    Ep {ep:3d} | Val F1={vf1:.4f}")
        if vf1 > best_f1:
            best_f1 = vf1; wait = 0
            best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if wait >= patience:
            print(f"    Early stop at ep {ep}")
            break

    elapsed = time.time() - t0
    if best_st: model.load_state_dict(best_st)
    model = model.to(device); model.eval()

    all_p, all_y = [], []
    with torch.no_grad():
        for batch in vl:
            batch = batch.to(device)
            p = F.softmax(model(batch.x, batch.edge_index, batch.batch, batch.sg_feat), dim=-1)[:, 1]
            all_p.append(p.cpu()); all_y.append(batch.y.cpu())
    t_opt, _ = find_best_threshold(torch.cat(all_y).numpy(), torch.cat(all_p).numpy())

    all_p, all_y = [], []
    with torch.no_grad():
        for batch in tel:
            batch = batch.to(device)
            p = F.softmax(model(batch.x, batch.edge_index, batch.batch, batch.sg_feat), dim=-1)[:, 1]
            all_p.append(p.cpu()); all_y.append(batch.y.cpu())
    tp = torch.cat(all_p).numpy(); ty = torch.cat(all_y).numpy()
    m = eval_metrics(ty, tp, t_opt)
    print(f"  Val F1={best_f1:.4f} | Test F1={m['f1']:.4f} P={m['precision']:.3f} "
          f"R={m['recall']:.3f} AUC={m['auc']:.4f} t={t_opt:.3f} [{elapsed:.0f}s]")
    print(classification_report(ty, m["pred"], target_names=["licit","suspicious"], zero_division=0))
    val_p = []
    with torch.no_grad():
        for batch in vl:
            batch = batch.to(device)
            p = F.softmax(model(batch.x, batch.edge_index, batch.batch, batch.sg_feat), dim=-1)[:, 1]
            val_p.append(p.cpu())
    vp = torch.cat(val_p).numpy()
    return model, m, best_f1, elapsed, tp, vp

def save_plots(results, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    names = list(results.keys())
    f1s = [results[n]["f1"] for n in names]
    aucs = [results[n]["auc"] for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Elliptic2 Subset -- Model Comparison", fontsize=14)
    colors = plt.cm.Set2(np.linspace(0, 1, len(names)))
    bars = ax1.barh(names, f1s, color=colors)
    ax1.set_xlabel("F1 (Suspicious)"); ax1.set_xlim(0, 1); ax1.grid(True, alpha=0.3)
    for b, v in zip(bars, f1s): ax1.text(v+0.01, b.get_y()+b.get_height()/2, f"{v:.4f}", va='center')
    bars2 = ax2.barh(names, aucs, color=colors)
    ax2.set_xlabel("AUC-ROC"); ax2.set_xlim(0, 1); ax2.grid(True, alpha=0.3)
    for b, v in zip(bars2, aucs): ax2.text(v+0.01, b.get_y()+b.get_height()/2, f"{v:.4f}", va='center')
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison.png", dpi=200, bbox_inches="tight"); plt.close()

    for name in names:
        m = results[name]
        if "pred" not in m: continue
        from sklearn.metrics import ConfusionMatrixDisplay
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_predictions(m["label"], m["pred"],
            display_labels=["licit","suspicious"], ax=ax, cmap="Blues")
        ax.set_title(f"{name}"); plt.tight_layout()
        plt.savefig(out_dir / f"cm_{name.replace(' ','_')}.png", dpi=200, bbox_inches="tight"); plt.close()

    from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay
    fig, ax = plt.subplots(figsize=(8, 6))
    for n in names:
        if "prob" in results[n]: RocCurveDisplay.from_predictions(results[n]["label"], results[n]["prob"], ax=ax, name=n)
    ax.set_title("ROC Curves"); plt.tight_layout()
    plt.savefig(out_dir / "roc_all.png", dpi=200, bbox_inches="tight"); plt.close()

    fig, ax = plt.subplots(figsize=(8, 6))
    for n in names:
        if "prob" in results[n]: PrecisionRecallDisplay.from_predictions(results[n]["label"], results[n]["prob"], ax=ax, name=n)
    ax.set_title("PR Curves"); plt.tight_layout()
    plt.savefig(out_dir / "pr_all.png", dpi=200, bbox_inches="tight"); plt.close()

    print(f"  Plots saved to {out_dir}")

def kfold_xgboost(X, y, X_test_full, y_test_full, n_splits=5, n_seeds=3):
    import xgboost as xgb
    from sklearn.model_selection import StratifiedKFold
    print(f"\n  Multi-Seed K-Fold XGBoost ({n_seeds} seeds x {n_splits} folds = {n_seeds*n_splits} models)")

    all_oof = np.zeros(len(y))
    all_test = np.zeros(len(y_test_full))
    
    for seed_i in range(n_seeds):
        s = SEED + seed_i * 7
        kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=s)
        oof_probs = np.zeros(len(y))
        
        for fold, (tr_idx, va_idx) in enumerate(kf.split(X, y)):
            n0, n1 = (y[tr_idx] == 0).sum(), (y[tr_idx] == 1).sum()
            spw = n0 / max(n1, 1)
            model = xgb.XGBClassifier(
                n_estimators=3000, max_depth=9, learning_rate=0.02,
                subsample=0.85, colsample_bytree=0.6, colsample_bylevel=0.7,
                scale_pos_weight=spw, reg_alpha=0.2, reg_lambda=2.0,
                min_child_weight=1, gamma=0.2,
                eval_metric="aucpr", early_stopping_rounds=80,
                random_state=s+fold, n_jobs=-1, tree_method="hist",
            )
            model.fit(X[tr_idx], y[tr_idx], eval_set=[(X[va_idx], y[va_idx])], verbose=0)
            oof_probs[va_idx] = model.predict_proba(X[va_idx])[:, 1]
            all_test += model.predict_proba(X_test_full)[:, 1] / (n_splits * n_seeds)
        
        all_oof += oof_probs / n_seeds
        _, seed_f1 = find_best_threshold(y, oof_probs)
        print(f"    Seed {seed_i+1} OOF F1={seed_f1:.4f}")

    oof_t, oof_f1 = find_best_threshold(y, all_oof)
    m = eval_metrics(y_test_full, all_test, oof_t)
    print(f"  Final OOF F1={oof_f1:.4f} | Test F1={m['f1']:.4f} P={m['precision']:.3f} "
          f"R={m['recall']:.3f} AUC={m['auc']:.4f} t={oof_t:.3f}")
    print(classification_report(y_test_full, m["pred"], target_names=["licit","suspicious"], zero_division=0))
    return m, oof_f1, all_test, all_oof

def kfold_lgbm(X, y, X_test_full, y_test_full, n_splits=5, n_seeds=3):
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold
    print(f"\n  Multi-Seed K-Fold LightGBM ({n_seeds} seeds x {n_splits} folds = {n_seeds*n_splits} models)")

    all_oof = np.zeros(len(y))
    all_test = np.zeros(len(y_test_full))

    for seed_i in range(n_seeds):
        s = SEED + seed_i * 7
        kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=s)
        oof_probs = np.zeros(len(y))

        for fold, (tr_idx, va_idx) in enumerate(kf.split(X, y)):
            n0, n1 = (y[tr_idx] == 0).sum(), (y[tr_idx] == 1).sum()
            spw = n0 / max(n1, 1)
            model = lgb.LGBMClassifier(
                n_estimators=3000, max_depth=9, learning_rate=0.02,
                subsample=0.85, colsample_bytree=0.6,
                scale_pos_weight=spw, reg_alpha=0.2, reg_lambda=2.0,
                min_child_samples=5, num_leaves=127,
                random_state=s+fold, n_jobs=-1, verbose=-1,
            )
            callbacks = [lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)]
            model.fit(X[tr_idx], y[tr_idx], eval_set=[(X[va_idx], y[va_idx])],
                      eval_metric="average_precision", callbacks=callbacks)
            oof_probs[va_idx] = model.predict_proba(X[va_idx])[:, 1]
            all_test += model.predict_proba(X_test_full)[:, 1] / (n_splits * n_seeds)

        all_oof += oof_probs / n_seeds
        _, seed_f1 = find_best_threshold(y, oof_probs)
        print(f"    Seed {seed_i+1} OOF F1={seed_f1:.4f}")

    oof_t, oof_f1 = find_best_threshold(y, all_oof)
    m = eval_metrics(y_test_full, all_test, oof_t)
    print(f"  Final OOF F1={oof_f1:.4f} | Test F1={m['f1']:.4f} P={m['precision']:.3f} "
          f"R={m['recall']:.3f} AUC={m['auc']:.4f} t={oof_t:.3f}")
    print(classification_report(y_test_full, m["pred"], target_names=["licit","suspicious"], zero_division=0))
    return m, oof_f1, all_test, all_oof

def main():
    print("=" * 70)
    print("  ELLIPTIC2 — SUBSET-FIRST STRATEGY")
    print("=" * 70)

    OUT_DIR = Path(__file__).parent
    RESULTS_DIR = OUT_DIR / "results"
    MODELS_DIR = OUT_DIR / "models"
    DATA_DIR = WORKSPACE / "daatsets"

    subgraphs = load_subset(str(DATA_DIR), licit_ratio=1.0)
    y = np.array([s["y"] for s in subgraphs])

    X = extract_features(subgraphs)
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    X = np.nan_to_num(X, nan=0, posinf=0, neginf=0)
    feat_dim = X.shape[1]

    idx = np.arange(len(y))
    tr_idx, rest_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    v_idx, te_idx = train_test_split(rest_idx, test_size=0.5, stratify=y[rest_idx], random_state=SEED)

    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_v, y_v = X[v_idx], y[v_idx]
    X_te, y_te = X[te_idx], y[te_idx]

    print(f"\n  Split: train={len(tr_idx)} (pos={y_tr.sum()}) | "
          f"val={len(v_idx)} (pos={y_v.sum()}) | test={len(te_idx)} (pos={y_te.sum()})")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    all_test_probs = []
    all_val_probs = []

    print("\n" + "="*70 + "\n  XGBOOST\n" + "="*70)
    try:
        xgb_model, xgb_m, xgb_vf1, xgb_t, xgb_tp, xgb_vp = train_xgboost(X_tr, y_tr, X_v, y_v, X_te, y_te)
        results["XGBoost"] = {**{k:v for k,v in xgb_m.items()}, "val_f1": xgb_vf1, "time": xgb_t}
        all_test_probs.append(xgb_tp); all_val_probs.append(xgb_vp)
        import joblib; joblib.dump(xgb_model, str(MODELS_DIR / "xgboost_best.pkl"))
    except Exception as e:
        print(f"  FAILED: {e}"); import traceback; traceback.print_exc()

    print("\n" + "="*70 + "\n  LIGHTGBM\n" + "="*70)
    try:
        lgb_model, lgb_m, lgb_vf1, lgb_t, lgb_tp, lgb_vp = train_lightgbm(X_tr, y_tr, X_v, y_v, X_te, y_te)
        results["LightGBM"] = {**{k:v for k,v in lgb_m.items()}, "val_f1": lgb_vf1, "time": lgb_t}
        all_test_probs.append(lgb_tp); all_val_probs.append(lgb_vp)
        import joblib; joblib.dump(lgb_model, str(MODELS_DIR / "lightgbm_best.pkl"))
    except Exception as e:
        print(f"  FAILED: {e}"); import traceback; traceback.print_exc()

    print("\n" + "="*70 + "\n  RANDOM FOREST\n" + "="*70)
    try:
        rf_model, rf_m, rf_vf1, rf_t, rf_tp, rf_vp = train_random_forest(X_tr, y_tr, X_v, y_v, X_te, y_te)
        results["RandomForest"] = {**{k:v for k,v in rf_m.items()}, "val_f1": rf_vf1, "time": rf_t}
        all_test_probs.append(rf_tp); all_val_probs.append(rf_vp)
        import joblib; joblib.dump(rf_model, str(MODELS_DIR / "rf_best.pkl"))
    except Exception as e:
        print(f"  FAILED: {e}"); import traceback; traceback.print_exc()

    print("\n" + "="*70 + "\n  CATBOOST\n" + "="*70)
    try:
        cb_model, cb_m, cb_vf1, cb_t, cb_tp, cb_vp = train_catboost(X_tr, y_tr, X_v, y_v, X_te, y_te)
        results["CatBoost"] = {**{k:v for k,v in cb_m.items()}, "val_f1": cb_vf1, "time": cb_t}
        all_test_probs.append(cb_tp); all_val_probs.append(cb_vp)
    except Exception as e:
        print(f"  FAILED: {e}"); import traceback; traceback.print_exc()

    print("\n" + "="*70 + "\n  MLP\n" + "="*70)
    try:
        mlp_model, mlp_m, mlp_vf1, mlp_t, mlp_tp, mlp_vp = train_mlp(X_tr, y_tr, X_v, y_v, X_te, y_te)
        results["MLP"] = {**{k:v for k,v in mlp_m.items()}, "val_f1": mlp_vf1, "time": mlp_t}
        all_test_probs.append(mlp_tp); all_val_probs.append(mlp_vp)
        torch.save(mlp_model.state_dict(), str(MODELS_DIR / "mlp_best.pth"))
    except Exception as e:
        print(f"  FAILED: {e}"); import traceback; traceback.print_exc()

    print("\n" + "="*70 + "\n  HYBRID GNN (SAGE)\n" + "="*70)
    try:
        data_list = build_pyg_data(subgraphs, X)
        hgnn_model, hgnn_m, hgnn_vf1, hgnn_t, hgnn_tp, hgnn_vp = train_hybrid_gnn(
            data_list, tr_idx, v_idx, te_idx, feat_dim, epochs=100, patience=25, hidden=128, conv="sage")
        results["Hybrid_SAGE"] = {**{k:v for k,v in hgnn_m.items()}, "val_f1": hgnn_vf1, "time": hgnn_t}
        all_test_probs.append(hgnn_tp); all_val_probs.append(hgnn_vp)
        torch.save(hgnn_model.state_dict(), str(MODELS_DIR / "Hybrid_SAGE_best.pth"))
    except Exception as e:
        print(f"  FAILED: {e}"); import traceback; traceback.print_exc()

    if len(all_test_probs) >= 2:
        print("\n" + "="*70 + "\n  ENSEMBLE\n" + "="*70)
        ens_val_prob = np.mean(all_val_probs, axis=0)
        ens_test_prob = np.mean(all_test_probs, axis=0)
        t_opt, vf1 = find_best_threshold(y_v, ens_val_prob)
        ens_m = eval_metrics(y_te, ens_test_prob, t_opt)
        print(f"  Avg Ensemble | Val F1={vf1:.4f} | Test F1={ens_m['f1']:.4f}")
        results["Ensemble_Avg"] = {**{k:v for k,v in ens_m.items()}}

        from sklearn.linear_model import LogisticRegressionCV
        stack_val = np.column_stack(all_val_probs)
        stack_test = np.column_stack(all_test_probs)
        meta = LogisticRegressionCV(cv=5, class_weight="balanced", max_iter=1000, random_state=SEED)
        meta.fit(stack_val, y_v)
        stack_tp = meta.predict_proba(stack_test)[:, 1]
        stack_vp = meta.predict_proba(stack_val)[:, 1]
        t_opt2, vf1_2 = find_best_threshold(y_v, stack_vp)
        stack_m = eval_metrics(y_te, stack_tp, t_opt2)
        print(f"  Stacking Ens | Test F1={stack_m['f1']:.4f}")
        results["Ensemble_Stack"] = {**{k:v for k,v in stack_m.items()}}

    print("\n" + "="*70 + "\n  K-FOLD BAGGING\n" + "="*70)
    X_trainval = np.concatenate([X_tr, X_v])
    y_trainval = np.concatenate([y_tr, y_v])
    kf_test_probs, kf_oof_probs = [], []

    try:
        xgb_kf_m, xgb_kf_vf1, xgb_kf_tp, xgb_kf_oof = kfold_xgboost(X_trainval, y_trainval, X_te, y_te)
        results["XGBoost_KFold"] = {**{k:v for k,v in xgb_kf_m.items()}, "val_f1": xgb_kf_vf1}
        kf_test_probs.append(xgb_kf_tp); kf_oof_probs.append(xgb_kf_oof)
    except Exception as e:
        print(f"  FAILED: {e}")

    try:
        lgb_kf_m, lgb_kf_vf1, lgb_kf_tp, lgb_kf_oof = kfold_lgbm(X_trainval, y_trainval, X_te, y_te)
        results["LightGBM_KFold"] = {**{k:v for k,v in lgb_kf_m.items()}, "val_f1": lgb_kf_vf1}
        kf_test_probs.append(lgb_kf_tp); kf_oof_probs.append(lgb_kf_oof)
    except Exception as e:
        print(f"  FAILED: {e}")

    if len(kf_oof_probs) >= 2:
        print("\n" + "="*70 + "\n  LEVEL-2 STACKING\n" + "="*70)
        oof_stack = np.column_stack(kf_oof_probs)
        test_stack = np.column_stack(kf_test_probs)
        X_meta_train = np.hstack([X_trainval, oof_stack])
        X_meta_test = np.hstack([X_te, test_stack])

        import xgboost as xgb
        from sklearn.model_selection import StratifiedKFold
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED+1)
        meta_oof = np.zeros(len(y_trainval))
        meta_test = np.zeros(len(y_te))

        for fold, (tr_i, va_i) in enumerate(kf.split(X_meta_train, y_trainval)):
            n0, n1 = (y_trainval[tr_i]==0).sum(), (y_trainval[tr_i]==1).sum()
            meta_model = xgb.XGBClassifier(
                n_estimators=2000, max_depth=7, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.5,
                scale_pos_weight=n0/max(n1,1),
                reg_alpha=0.3, reg_lambda=2.0,
                eval_metric="aucpr", early_stopping_rounds=60,
                random_state=SEED, n_jobs=-1, tree_method="hist",
            )
            meta_model.fit(X_meta_train[tr_i], y_trainval[tr_i],
                          eval_set=[(X_meta_train[va_i], y_trainval[va_i])], verbose=0)
            meta_oof[va_i] = meta_model.predict_proba(X_meta_train[va_i])[:, 1]
            meta_test += meta_model.predict_proba(X_meta_test)[:, 1] / 5

        meta_t, meta_oof_f1 = find_best_threshold(y_trainval, meta_oof)
        meta_m = eval_metrics(y_te, meta_test, meta_t)
        print(f"  Level-2 Stack | Test F1={meta_m['f1']:.4f}")
        results["Level2_Stack"] = {**{k:v for k,v in meta_m.items()}, "val_f1": meta_oof_f1}

    if len(kf_test_probs) >= 2:
        super_prob = np.mean(kf_test_probs, axis=0)
        super_m = eval_metrics(y_te, super_prob)
        results["KFold_Ensemble"] = {**{k:v for k,v in super_m.items()}}

    print("\n" + "="*70)
    print("  FINAL RESULTS")
    print("="*70)
    summary = {}
    for n, r in results.items():
        summary[n] = {k: float(v) if isinstance(v, (int, float, np.floating)) else v
                      for k, v in r.items() if k not in ("pred", "label", "prob")}
    df = pd.DataFrame(summary).T.sort_values("f1", ascending=False)
    print(df.to_string())
    df.to_csv(str(RESULTS_DIR / "subset_results.csv"))

    json_r = {n: {k: float(v) for k, v in d.items() if isinstance(v, (int, float, np.floating))}
              for n, d in summary.items()}
    with open(str(RESULTS_DIR / "subset_results.json"), "w") as f:
        json.dump(json_r, f, indent=2)

    save_plots(results, str(RESULTS_DIR))

    best = max(results, key=lambda n: results[n]["f1"])
    print(f"\n  BEST: {best} — F1 = {results[best]['f1']:.4f}")
    print(f"  Results: {RESULTS_DIR}")
    print(f"  Models:  {MODELS_DIR}")

if __name__ == "__main__":
    main()
