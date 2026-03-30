import sys
import os
import argparse
import random
import warnings
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

if sys.platform == "win32":
    os.system("chcp 65001 >nul 2>&1")
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.config import Config
from src.data.paysim_loader import PaySimDataset
from src.data.elliptic_loader import EllipticDataset
from src.models.gnn_models import get_model

SEED = Config.RANDOM_SEED
DEVICE = Config.DEVICE
OUT_BASE = ROOT / "explanations_all"

PAYSIM_FEATURE_NAMES = [
    "step", "type_enc", "amount",
    "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest",
    "balance_change_orig", "balance_change_dest",
    "amount_ratio_orig", "amount_ratio_dest",
    "log_amount",
    "balance_error_orig", "balance_error_dest",
    "is_zero_orig", "is_full_withdraw",
    "dest_unchanged", "orig_equals_amount",
]

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def extract_khop_subgraph(data, node_idx: int, num_hops: int = 3, max_nodes: int = 5000):
    subset, sub_edge_index, mapping, edge_mask = k_hop_subgraph(
        node_idx=node_idx,
        num_hops=num_hops,
        edge_index=data.edge_index,
        relabel_nodes=True,
        num_nodes=data.num_nodes,
    )
    if len(subset) > max_nodes:
        keep = subset[:max_nodes]
        mask = torch.isin(sub_edge_index[0], torch.arange(max_nodes)) & \
               torch.isin(sub_edge_index[1], torch.arange(max_nodes))
        sub_edge_index = sub_edge_index[:, mask]
        subset = keep

    sub_data = Data(
        x=data.x[subset],
        edge_index=sub_edge_index,
        y=data.y[subset],
    )
    new_node_idx = int(mapping.item()) if mapping.numel() == 1 else int(mapping[0].item())
    return sub_data, new_node_idx, subset

def pick_explanation_nodes(data, n_fraud=5, n_normal=5) -> np.ndarray:
    test_mask = data.test_mask.cpu().numpy()
    y = data.y.cpu().numpy()
    rng = np.random.RandomState(SEED)

    class1_idx = np.where(test_mask & (y == 1))[0]
    class0_idx = np.where(test_mask & (y == 0))[0]

    pick1 = rng.choice(class1_idx, size=min(n_fraud, len(class1_idx)), replace=False) if len(class1_idx) > 0 else np.array([], dtype=int)
    pick0 = rng.choice(class0_idx, size=min(n_normal, len(class0_idx)), replace=False) if len(class0_idx) > 0 else np.array([], dtype=int)

    nodes = np.concatenate([pick1, pick0]).astype(int)
    print(f"\n  Обрано вузлів: {len(nodes)} (class1={len(pick1)}, class0={len(pick0)})")
    return nodes

def load_paysim(model_name: str = "GraphSAGE"):
    ds = PaySimDataset(WORKSPACE / Config.PAYSIM_PATH, max_samples=Config.PAYSIM_MAX_SAMPLES)
    data = ds.prepare_graph_data(graph_method=Config.PAYSIM_GRAPH_METHOD, k_neighbors=Config.PAYSIM_K_NEIGHBORS)
    data = ds.create_train_val_test_masks(data, Config.TRAIN_RATIO, Config.VAL_RATIO, Config.TEST_RATIO, SEED)

    model_path = ROOT / "paysim" / model_name.lower() / "model" / f"best_paysim_{model_name.lower()}.pth"
    if not model_path.exists():
        model_path = ROOT / "paysim" / "graphsage" / "model" / "best_paysim_graphsage.pth"
        model_name = "GraphSAGE"

    model = get_model(model_name, in_channels=data.num_features,
                      hidden_channels=Config.HIDDEN_CHANNELS, out_channels=2,
                      num_layers=Config.NUM_LAYERS, dropout=Config.DROPOUT,
                      drop_edge_rate=Config.DROP_EDGE_RATE, use_jk=Config.USE_JK,
                      use_batch_norm=Config.USE_BATCH_NORM, use_residual=Config.USE_RESIDUAL)

    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(DEVICE).eval()

    feature_names = PAYSIM_FEATURE_NAMES.copy()
    n = data.num_features
    if len(feature_names) < n:
        feature_names += [f"feat_{i}" for i in range(len(feature_names), n)]
    elif len(feature_names) > n:
        feature_names = feature_names[:n]

    print(f"[PaySim] {model_name} | Ознак: {n}, Вузлів: {data.num_nodes:,}, Ребер: {data.edge_index.shape[1]:,}")
    return data, model, model_name, feature_names, "node"

def load_elliptic(model_name: str = "GraphSAGE"):
    ds = EllipticDataset(WORKSPACE / Config.ELLIPTIC_DIR, use_unknown=Config.ELLIPTIC_USE_UNKNOWN)
    data = ds.prepare_graph_data()
    data = ds.create_train_val_test_masks(data, Config.TRAIN_RATIO, Config.VAL_RATIO, Config.TEST_RATIO, SEED)

    model_path = ROOT / "elliptic" / model_name.lower() / "model" / f"best_elliptic_{model_name.lower()}.pth"
    if not model_path.exists():
        model_path = ROOT / "elliptic" / "graphsage" / "model" / "best_elliptic_graphsage.pth"
        model_name = "GraphSAGE"

    model = get_model(model_name, in_channels=data.num_features,
                      hidden_channels=Config.HIDDEN_CHANNELS, out_channels=2,
                      num_layers=Config.NUM_LAYERS, dropout=Config.DROPOUT,
                      drop_edge_rate=Config.DROP_EDGE_RATE, use_jk=Config.USE_JK,
                      use_batch_norm=Config.USE_BATCH_NORM, use_residual=Config.USE_RESIDUAL)

    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(DEVICE).eval()

    feature_names = [f"feat_{i}" for i in range(data.num_features)]
    print(f"[Elliptic] {model_name} | Ознак: {data.num_features}, Вузлів: {data.num_nodes:,}, Ребер: {data.edge_index.shape[1]:,}")
    return data, model, model_name, feature_names, "node"

def load_elliptic2():
    from tqdm import tqdm

    data_dir = WORKSPACE / "daatsets"
    if not (data_dir / "connected_components.csv").exists():
        print(f"[Elliptic2] Дані не знайдені у {data_dir}")
        return None, None, "HybridGNN", [], "graph"

    e2_dir = ROOT / "elliptic2"
    sys.path.insert(0, str(e2_dir))
    from train_elliptic2 import load_subset, extract_features, build_pyg_data, HybridGNN

    subgraphs = load_subset(str(data_dir), licit_ratio=3.0)
    sg_features = extract_features(subgraphs)

    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split

    y_arr = np.array([sg["y"] for sg in subgraphs])
    idx = np.arange(len(subgraphs))
    train_idx, rest_idx = train_test_split(idx, test_size=0.3, stratify=y_arr, random_state=SEED)
    val_idx, test_idx = train_test_split(rest_idx, test_size=0.5, stratify=y_arr[rest_idx], random_state=SEED)

    scaler = StandardScaler()
    sg_features_scaled = scaler.fit_transform(sg_features)
    for i in range(len(subgraphs)):
        sg_features[i] = sg_features_scaled[i]

    data_list = build_pyg_data(subgraphs, sg_features_scaled)

    model_path = ROOT / "elliptic2" / "models" / "Hybrid_SAGE_best.pth"
    if not model_path.exists():
        print(f"[Elliptic2] Модель не знайдена: {model_path}")
        return data_list, None, "HybridGNN", [], "graph"

    in_ch = data_list[0].x.size(1)
    feat_dim = sg_features_scaled.shape[1]

    model = HybridGNN(in_ch, feat_dim, hidden=128, n_layers=2, conv="sage")
    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt)
    model.to(DEVICE).eval()

    print(f"[Elliptic2] HybridGNN | Підграфів: {len(data_list):,}, "
          f"Node dim: {in_ch}, SG feat dim: {feat_dim}")
    print(f"  Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    print(f"  Suspicious: {y_arr.sum()}, Licit: {(y_arr == 0).sum()}")

    return data_list, model, "HybridGNN", test_idx, "graph"

def run_gnnexplainer_node(data, model, explain_nodes, feature_names, out_dir, dataset_name):
    from torch_geometric.explain import Explainer, GNNExplainer

    print("\n" + "=" * 70)
    print(f"  GNNExplainer (Ying et al., 2019) — {dataset_name}")
    print("=" * 70)

    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=200, lr=0.01),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(mode="multiclass_classification", task_level="node", return_type="raw"),
    )

    all_node_masks = []
    node_results = []
    y = data.y.cpu().numpy()

    for node_idx in explain_nodes:
        nid = int(node_idx)
        label_str = "FRAUD" if y[nid] == 1 else "NORMAL"
        try:
            sub_data, sub_idx, subset = extract_khop_subgraph(data, nid, num_hops=3)
            explanation = explainer(sub_data.x.to(DEVICE), sub_data.edge_index.to(DEVICE), index=sub_idx)

            if explanation.node_mask is not None:
                node_mask = explanation.node_mask[sub_idx].detach().cpu().numpy()
                all_node_masks.append(node_mask)
            else:
                node_mask = np.zeros(len(feature_names))

            top_idx = np.argsort(np.abs(node_mask))[::-1][:5]
            print(f"\n  Вузол {nid} [{label_str}] (subgraph: {sub_data.num_nodes}):")
            for i in top_idx:
                print(f"    {feature_names[i]:30s} → {node_mask[i]:.4f}")

            edge_mask = explanation.edge_mask.detach().cpu().numpy() if explanation.edge_mask is not None else np.array([])
            n_imp = int((edge_mask > 0.5).sum()) if len(edge_mask) > 0 else 0
            print(f"    Важливих ребер (>0.5): {n_imp}")

            node_results.append({"node": nid, "label": label_str, "n_important_edges": n_imp})
        except Exception as e:
            print(f"  [WARN] Вузол {nid}: {e}")

    feature_importance = _aggregate_masks(all_node_masks, feature_names)
    if feature_importance:
        _print_importance("GNNExplainer", feature_importance)
        _plot_feature_importance(feature_importance, f"GNNExplainer — {dataset_name}",
                                out_dir / "gnnexplainer_feature_importance.png", "OrRd_r")
    return feature_importance, node_results

def run_gnnexplainer_graph(data_list, model, test_idx, out_dir, dataset_name, n_explain=10):
    from torch_geometric.explain import Explainer, GNNExplainer

    print("\n" + "=" * 70)
    print(f"  GNNExplainer (graph-level) — {dataset_name}")
    print("=" * 70)

    class HybridWrapper(nn.Module):
        def __init__(self, base_model, sg_feat, batch_vec):
            super().__init__()
            self.base = base_model
            self.sg_feat = sg_feat
            self.batch_vec = batch_vec

        def forward(self, x, edge_index):
            return self.base(x, edge_index, self.batch_vec, self.sg_feat)

    rng = np.random.RandomState(SEED)
    y_test = np.array([data_list[i].y.item() for i in test_idx])
    susp_idx = test_idx[y_test == 1] if isinstance(test_idx, np.ndarray) else np.array([test_idx[i] for i, yt in enumerate(y_test) if yt == 1])
    licit_idx = test_idx[y_test == 0] if isinstance(test_idx, np.ndarray) else np.array([test_idx[i] for i, yt in enumerate(y_test) if yt == 0])

    pick_susp = rng.choice(susp_idx, size=min(n_explain, len(susp_idx)), replace=False) if len(susp_idx) > 0 else np.array([], dtype=int)
    pick_licit = rng.choice(licit_idx, size=min(n_explain, len(licit_idx)), replace=False) if len(licit_idx) > 0 else np.array([], dtype=int)
    explain_graphs = np.concatenate([pick_susp, pick_licit]).astype(int)
    print(f"  Пояснення для {len(explain_graphs)} підграфів (susp={len(pick_susp)}, licit={len(pick_licit)})")

    all_edge_masks = []
    results = []

    for gi in explain_graphs:
        d = data_list[gi]
        label = d.y.item()
        label_str = "SUSPICIOUS" if label == 1 else "LICIT"

        try:
            x = d.x.to(DEVICE)
            ei = d.edge_index.to(DEVICE)
            batch_vec = torch.zeros(d.num_nodes, dtype=torch.long, device=DEVICE)
            sg_feat = d.sg_feat.to(DEVICE)

            wrapper = HybridWrapper(model, sg_feat, batch_vec)
            wrapper.eval()

            explainer = Explainer(
                model=wrapper,
                algorithm=GNNExplainer(epochs=200, lr=0.01),
                explanation_type="model",
                edge_mask_type="object",
                model_config=dict(mode="multiclass_classification", task_level="graph", return_type="raw"),
            )

            explanation = explainer(x, ei)

            if explanation.edge_mask is not None:
                emask = explanation.edge_mask.detach().cpu().numpy()
                all_edge_masks.append(emask)
                n_imp = int((emask > 0.5).sum())
                mean_m = float(emask.mean())
            else:
                n_imp, mean_m = 0, 0.0

            print(f"  Graph {gi} [{label_str}] ({d.num_nodes} вузлів, {ei.shape[1]} ребер): "
                  f"mean_mask={mean_m:.4f}, important={n_imp}")

            results.append({"graph_idx": int(gi), "label": label_str,
                           "n_nodes": d.num_nodes, "mean_edge_mask": mean_m,
                           "n_important_edges": n_imp})
        except Exception as e:
            print(f"  [WARN] Graph {gi}: {e}")
            import traceback; traceback.print_exc()

    if all_edge_masks and len(all_edge_masks) > 0:
        fig, ax = plt.subplots(figsize=(10, 5))
        all_flat = np.concatenate(all_edge_masks)
        ax.hist(all_flat, bins=50, color="#e74c3c", edgecolor="white", alpha=0.8)
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1.5, label="Threshold 0.5")
        ax.set_xlabel("Edge mask value")
        ax.set_ylabel("Count")
        ax.set_title(f"GNNExplainer — Edge Masks ({dataset_name})")
        ax.legend()
        plt.tight_layout()
        fig.savefig(out_dir / "gnnexplainer_graph_edge_masks.png", dpi=200)
        plt.close()
        print(f"  Збережено: {out_dir / 'gnnexplainer_graph_edge_masks.png'}")

    return results

def run_pgexplainer_node(data, model, explain_nodes, feature_names, out_dir, dataset_name):
    from torch_geometric.explain import Explainer, PGExplainer

    print("\n" + "=" * 70)
    print(f"  PGExplainer (Luo et al., 2020) — {dataset_name}")
    print("=" * 70)

    model_device = next(model.parameters()).device
    model_cpu = model.cpu()

    explainer = Explainer(
        model=model_cpu,
        algorithm=PGExplainer(epochs=50, lr=0.005),
        explanation_type="phenomenon",
        edge_mask_type="object",
        model_config=dict(mode="multiclass_classification", task_level="node", return_type="raw"),
    )

    y = data.y.cpu().numpy()
    data_cpu = Data(x=data.x.cpu(), edge_index=data.edge_index.cpu(),
                    y=data.y.cpu(), train_mask=data.train_mask.cpu(),
                    test_mask=data.test_mask.cpu() if hasattr(data, 'test_mask') else None)

    train_nodes = torch.where(data_cpu.train_mask)[0]
    max_train = min(200, len(train_nodes))
    rng = np.random.RandomState(SEED)
    train_subset = train_nodes[rng.choice(len(train_nodes), max_train, replace=False)]

    n_epochs = 50
    print(f"  Навчання PGExplainer на {len(train_subset)} вузлах (CPU, {n_epochs} epochs)...")
    for epoch in range(n_epochs):
        loss_total = 0.0
        for nidx in train_subset:
            nint = nidx.item()
            sub_data, sub_idx, subset = extract_khop_subgraph(data_cpu, nint, num_hops=3)
            loss = explainer.algorithm.train(
                epoch=epoch, model=model_cpu,
                x=sub_data.x, edge_index=sub_data.edge_index,
                target=sub_data.y, index=sub_idx,
            )
            loss_total += loss
        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1:3d}/{n_epochs}  loss={loss_total / len(train_subset):.4f}")

    all_edge_masks = []
    node_results = []

    for node_idx in explain_nodes:
        nid = int(node_idx)
        label_str = "FRAUD" if y[nid] == 1 else "NORMAL"
        try:
            sub_data, sub_idx, subset = extract_khop_subgraph(data_cpu, nid, num_hops=3)
            explanation = explainer(sub_data.x, sub_data.edge_index,
                                   target=sub_data.y, index=sub_idx)
            if explanation.edge_mask is not None:
                emask = explanation.edge_mask.detach().cpu().numpy()
                all_edge_masks.append(emask)
                n_imp = int((emask > 0.5).sum())
                mean_m = float(emask.mean())
                max_m = float(emask.max())
            else:
                n_imp, mean_m, max_m = 0, 0.0, 0.0

            print(f"  Вузол {nid} [{label_str}]: mean={mean_m:.6f}, max={max_m:.6f}, important(>0.5)={n_imp}")
            node_results.append({"node": nid, "label": label_str,
                                 "mean_edge_mask": mean_m, "max_edge_mask": max_m,
                                 "n_important_edges": n_imp})
        except Exception as e:
            print(f"  [WARN] Вузол {nid}: {e}")

    if all_edge_masks:
        all_flat = np.concatenate(all_edge_masks)
        global_max = float(all_flat.max())
        global_mean = float(all_flat.mean())
        if global_max < 0.01:
            print(f"\n  ⚠ PGExplainer: маски дегенеративні (max={global_max:.8f})")
            print(f"    Модель занадто robust до видалення ребер → PGExplainer")
            print(f"    не може знайти значущі ребра. Це типово для глибоких")
            print(f"    GNN з JK, residual, BatchNorm. GNNExplainer працює краще.")
        else:
            print(f"\n  PGExplainer: mask stats — mean={global_mean:.4f}, max={global_max:.4f}, "
                  f"edges>0.5={int((all_flat > 0.5).sum())}")

    model.to(model_device)

    if all_edge_masks:
        _plot_edge_mask_distribution(all_edge_masks, "PGExplainer", dataset_name, out_dir)

    if node_results:
        df_res = pd.DataFrame(node_results)
        df_res.to_csv(out_dir / "pgexplainer_node_results.csv", index=False)
        print(f"  Збережено: {out_dir / 'pgexplainer_node_results.csv'}")

    return node_results

def run_pgexplainer_graph(data_list, model, test_idx, out_dir, dataset_name, n_explain=10):
    from torch_geometric.explain import Explainer, PGExplainer
    from torch_geometric.loader import DataLoader

    print("\n" + "=" * 70)
    print(f"  PGExplainer (graph-level) — {dataset_name}")
    print("=" * 70)

    class HybridWrapper(nn.Module):
        def __init__(self, base_model):
            super().__init__()
            self.base = base_model
            self._sg_feat = None
            self._batch = None
        def set_context(self, sg_feat, batch):
            self._sg_feat = sg_feat
            self._batch = batch
        def forward(self, x, edge_index):
            return self.base(x, edge_index, self._batch, self._sg_feat)

    model_device = next(model.parameters()).device
    model.cpu()
    wrapper = HybridWrapper(model)
    wrapper.eval()

    explainer = Explainer(
        model=wrapper,
        algorithm=PGExplainer(epochs=50, lr=0.005),
        explanation_type="phenomenon",
        edge_mask_type="object",
        model_config=dict(mode="multiclass_classification", task_level="graph", return_type="raw"),
    )

    rng = np.random.RandomState(SEED)

    all_idx = set(range(len(data_list)))
    train_pool = sorted(all_idx - set(test_idx.tolist() if hasattr(test_idx, 'tolist') else list(test_idx)))
    max_train_graphs = min(200, len(train_pool))
    train_sample = rng.choice(train_pool, size=max_train_graphs, replace=False)

    n_epochs = 50
    print(f"  Навчання PGExplainer на {len(train_sample)} підграфах (CPU, {n_epochs} epochs)...")
    for epoch in range(n_epochs):
        loss_total = 0.0
        count = 0
        for gi in train_sample:
            d = data_list[gi]
            batch_vec = torch.zeros(d.num_nodes, dtype=torch.long)
            wrapper.set_context(d.sg_feat, batch_vec)
            try:
                loss = explainer.algorithm.train(
                    epoch=epoch, model=wrapper,
                    x=d.x, edge_index=d.edge_index,
                    target=d.y,
                )
                loss_total += loss
                count += 1
            except Exception:
                pass
        if (epoch + 1) % 10 == 0 and count > 0:
            print(f"    Epoch {epoch+1:3d}/{n_epochs}  loss={loss_total / count:.4f}")

    y_test = np.array([data_list[i].y.item() for i in test_idx])
    susp_idx = test_idx[y_test == 1] if isinstance(test_idx, np.ndarray) else np.array([test_idx[i] for i, yt in enumerate(y_test) if yt == 1])
    licit_idx = test_idx[y_test == 0] if isinstance(test_idx, np.ndarray) else np.array([test_idx[i] for i, yt in enumerate(y_test) if yt == 0])

    pick_susp = rng.choice(susp_idx, size=min(n_explain, len(susp_idx)), replace=False) if len(susp_idx) > 0 else np.array([], dtype=int)
    pick_licit = rng.choice(licit_idx, size=min(n_explain, len(licit_idx)), replace=False) if len(licit_idx) > 0 else np.array([], dtype=int)
    explain_graphs = np.concatenate([pick_susp, pick_licit]).astype(int)
    print(f"  Пояснення для {len(explain_graphs)} підграфів (susp={len(pick_susp)}, licit={len(pick_licit)})")

    all_edge_masks = []
    results = []

    for gi in explain_graphs:
        d = data_list[gi]
        label = d.y.item()
        label_str = "SUSPICIOUS" if label == 1 else "LICIT"
        try:
            batch_vec = torch.zeros(d.num_nodes, dtype=torch.long)
            wrapper.set_context(d.sg_feat, batch_vec)

            explanation = explainer(d.x, d.edge_index, target=d.y)

            if explanation.edge_mask is not None:
                emask = explanation.edge_mask.detach().cpu().numpy()
                all_edge_masks.append(emask)
                n_imp = int((emask > 0.5).sum())
                mean_m = float(emask.mean())
            else:
                n_imp, mean_m = 0, 0.0

            print(f"  Graph {gi} [{label_str}] ({d.num_nodes} вузлів, {d.edge_index.shape[1]} ребер): "
                  f"mean_mask={mean_m:.4f}, important={n_imp}")
            results.append({"graph_idx": int(gi), "label": label_str,
                           "n_nodes": d.num_nodes, "mean_edge_mask": mean_m,
                           "n_important_edges": n_imp})
        except Exception as e:
            print(f"  [WARN] Graph {gi}: {e}")
            import traceback; traceback.print_exc()

    model.to(model_device)

    if all_edge_masks:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        all_flat = np.concatenate(all_edge_masks)
        axes[0].hist(all_flat, bins=50, color="#2ecc71", edgecolor="white", alpha=0.8)
        axes[0].axvline(0.5, color="black", linestyle="--", linewidth=1.5, label="Threshold 0.5")
        axes[0].set_xlabel("Edge mask value")
        axes[0].set_ylabel("Count")
        axes[0].set_title(f"PGExplainer — Edge Masks ({dataset_name})")
        axes[0].legend()

        susp_masks = [all_edge_masks[i] for i in range(len(results)) if results[i]["label"] == "SUSPICIOUS"]
        licit_masks = [all_edge_masks[i] for i in range(len(results)) if results[i]["label"] == "LICIT"]
        if susp_masks:
            axes[1].hist(np.concatenate(susp_masks), bins=30, alpha=0.6, color="#e74c3c", label="Suspicious", edgecolor="white")
        if licit_masks:
            axes[1].hist(np.concatenate(licit_masks), bins=30, alpha=0.6, color="#3498db", label="Licit", edgecolor="white")
        axes[1].set_xlabel("Edge mask value")
        axes[1].set_title("PGExplainer — Susp vs Licit")
        axes[1].legend()

        plt.tight_layout()
        fig.savefig(out_dir / "pgexplainer_graph_edge_masks.png", dpi=200)
        plt.close()
        print(f"  Збережено: {out_dir / 'pgexplainer_graph_edge_masks.png'}")

    if results:
        df_res = pd.DataFrame(results)
        df_res.to_csv(out_dir / "pgexplainer_graph_results.csv", index=False)
        print(f"  Збережено: {out_dir / 'pgexplainer_graph_results.csv'}")

    return results

def run_captum_node(data, model, explain_nodes, feature_names, out_dir, dataset_name):
    try:
        from torch_geometric.explain import Explainer, CaptumExplainer
    except ImportError:
        print("\n  [SKIP] CaptumExplainer: pip install captum")
        return {}, []

    print("\n" + "=" * 70)
    print(f"  Integrated Gradients (Captum) — {dataset_name}")
    print("=" * 70)

    explainer = Explainer(
        model=model,
        algorithm=CaptumExplainer("IntegratedGradients"),
        explanation_type="model",
        node_mask_type="attributes",
        model_config=dict(mode="multiclass_classification", task_level="node", return_type="raw"),
    )

    all_node_masks = []
    node_results = []
    y = data.y.cpu().numpy()

    for node_idx in explain_nodes:
        nid = int(node_idx)
        label_str = "FRAUD" if y[nid] == 1 else "NORMAL"
        try:
            sub_data, sub_idx, subset = extract_khop_subgraph(data, nid, num_hops=3)
            explanation = explainer(sub_data.x.to(DEVICE), sub_data.edge_index.to(DEVICE),
                                   index=sub_idx, target=int(y[nid]))
            if explanation.node_mask is not None:
                nm = explanation.node_mask[sub_idx].detach().cpu().numpy()
                all_node_masks.append(nm)
            else:
                nm = np.zeros(len(feature_names))

            top_idx = np.argsort(np.abs(nm))[::-1][:5]
            print(f"\n  Вузол {nid} [{label_str}] (subgraph: {sub_data.num_nodes}):")
            for i in top_idx:
                print(f"    {feature_names[i]:30s} → {nm[i]:+.6f}")
            node_results.append({"node": nid, "label": label_str})
        except Exception as e:
            print(f"  [WARN] Вузол {nid}: {e}")

    feature_importance = _aggregate_masks(all_node_masks, feature_names)
    if feature_importance:
        _print_importance("Integrated Gradients", feature_importance)
        _plot_feature_importance(feature_importance, f"Integrated Gradients — {dataset_name}",
                                out_dir / "captum_ig_feature_importance.png", "PuBu_r")
    return feature_importance, node_results

def run_attention_analysis(data, model, explain_nodes, feature_names, out_dir, dataset_name):
    from torch_geometric.nn import GATConv

    print("\n" + "=" * 70)
    print(f"  Attention Weights Analysis — {dataset_name}")
    print("=" * 70)

    gat_layers = [(n, m) for n, m in model.named_modules() if isinstance(m, GATConv)]
    if not gat_layers:
        print("  [SKIP] Немає GATConv шарів")
        return {}

    print(f"  {len(gat_layers)} GATConv шарів знайдено")

    attention_weights = {}
    def make_hook(layer_name):
        def hook_fn(module, inp, out):
            if isinstance(out, tuple) and len(out) == 2:
                attention_weights[layer_name] = out[1][1].detach().cpu()
        return hook_fn

    hooks = []
    for name, layer in gat_layers:
        layer.return_attention_weights = True
        hooks.append(layer.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        model(data.x.to(DEVICE), data.edge_index.to(DEVICE))

    for h in hooks:
        h.remove()
    for _, layer in gat_layers:
        layer.return_attention_weights = None

    if not attention_weights:
        print("  [WARN] Attention weights не зібрані")
        return {}

    edge_index_cpu = data.edge_index.cpu().numpy()
    y = data.y.cpu().numpy()

    for layer_name, alpha in attention_weights.items():
        alpha_np = alpha.numpy()
        alpha_mean = alpha_np.mean(axis=1) if alpha_np.ndim == 2 else alpha_np
        print(f"\n  Шар {layer_name}: min={alpha_mean.min():.4f}, max={alpha_mean.max():.4f}, mean={alpha_mean.mean():.4f}")

        for nid in explain_nodes[:5]:
            nid = int(nid)
            label_str = "FRAUD" if y[nid] == 1 else "NORMAL"
            incoming = edge_index_cpu[1] == nid
            if incoming.sum() == 0:
                continue
            att = alpha_mean[incoming]
            src = edge_index_cpu[0][incoming]
            top_k = min(5, len(att))
            top_att = np.argsort(att)[::-1][:top_k]
            print(f"    Вузол {nid} [{label_str}] — top-{top_k} сусідів:")
            for idx in top_att:
                print(f"      Сусід {src[idx]:6d} → attention = {att[idx]:.4f}")

    fig, axes = plt.subplots(1, len(attention_weights), figsize=(7 * len(attention_weights), 5))
    if len(attention_weights) == 1:
        axes = [axes]
    for ax, (ln, alpha) in zip(axes, attention_weights.items()):
        a = alpha.numpy()
        a_flat = a.mean(axis=1) if a.ndim == 2 else a
        ax.hist(a_flat, bins=100, color="#9b59b6", edgecolor="white", alpha=0.8)
        ax.axvline(a_flat.mean(), color="red", linestyle="--", label=f"Mean={a_flat.mean():.4f}")
        ax.set_xlabel("Attention weight")
        ax.set_title(f"GAT Attention — {ln}")
        ax.legend()
    plt.tight_layout()
    fig.savefig(out_dir / "gat_attention_distribution.png", dpi=200)
    plt.close()
    print(f"\n  Збережено: {out_dir / 'gat_attention_distribution.png'}")
    return attention_weights

def _aggregate_masks(all_masks, feature_names):
    if not all_masks:
        return {}
    mean_mask = np.mean(np.abs(np.array(all_masks)), axis=0)
    imp = dict(zip(feature_names, mean_mask))
    return dict(sorted(imp.items(), key=lambda x: x[1], reverse=True))

def _print_importance(method_name, importance):
    print(f"\n  Середня важливість ({method_name}):")
    mx = max(importance.values()) + 1e-9
    for fn, v in importance.items():
        bar = "█" * int(v * 60 / mx)
        print(f"    {fn:30s} {v:.6f}  {bar}")

def _plot_feature_importance(importance, title, save_path, palette="OrRd_r"):
    names, vals = list(importance.keys()), list(importance.values())
    colors = sns.color_palette(palette, len(names))
    fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.35)))
    ax.barh(names[::-1], vals[::-1], color=colors)
    ax.set_xlabel("Mean |importance|", fontsize=12)
    ax.set_title(title, fontsize=14)
    plt.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close()
    print(f"  Збережено: {save_path}")

def _plot_edge_mask_distribution(all_masks, method, dataset_name, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    all_flat = np.concatenate(all_masks)
    axes[0].hist(all_flat, bins=50, color="#3498db", edgecolor="white", alpha=0.8)
    axes[0].axvline(0.5, color="red", linestyle="--", label="Threshold 0.5")
    axes[0].set_xlabel("Edge mask value")
    axes[0].set_title(f"{method} — Edge Mask Distribution ({dataset_name})")
    axes[0].legend()

    axes[1].boxplot(all_masks, vert=True, patch_artist=True,
                    boxprops=dict(facecolor="#2ecc71", alpha=0.6))
    axes[1].set_xlabel("Explained node")
    axes[1].set_ylabel("Edge mask value")
    axes[1].set_title(f"{method} — Edge Masks per Node")
    plt.tight_layout()
    save_path = out_dir / f"{method.lower()}_edge_masks.png"
    fig.savefig(save_path, dpi=200)
    plt.close()
    print(f"  Збережено: {save_path}")

def compare_explainers(results: Dict[str, dict], feature_names: List[str],
                       out_dir: Path, dataset_name: str):
    methods = list(results.keys())
    if not methods:
        return

    print("\n" + "=" * 70)
    print(f"  Порівняння методів — {dataset_name}")
    print("=" * 70)

    df = pd.DataFrame({"Feature": feature_names})
    for m, imp in results.items():
        df[m] = [imp.get(fn, 0.0) for fn in feature_names]

    for col in methods:
        mx = df[col].max()
        df[f"{col}_norm"] = df[col] / mx if mx > 0 else 0.0

    norm_cols = [f"{m}_norm" for m in methods]
    df["mean_rank"] = df[norm_cols].mean(axis=1)
    df = df.sort_values("mean_rank", ascending=False).reset_index(drop=True)

    print("\n" + df[["Feature"] + methods + ["mean_rank"]].to_string(index=False))
    csv_path = out_dir / "comparison.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  Таблиця: {csv_path}")

    heat = df.set_index("Feature")[norm_cols]
    heat.columns = methods
    fig, ax = plt.subplots(figsize=(max(6, len(methods) * 2.5), max(6, len(feature_names) * 0.35)))
    sns.heatmap(heat, annot=True, fmt=".3f", cmap="YlOrRd", linewidths=0.5, ax=ax, vmin=0, vmax=1)
    ax.set_title(f"GNN Explainability — {dataset_name}", fontsize=14)
    plt.tight_layout()
    fig.savefig(out_dir / "comparison_heatmap.png", dpi=200)
    plt.close()
    print(f"  Heatmap: {out_dir / 'comparison_heatmap.png'}")

    top_n = min(8, len(df))
    top_feat = df["Feature"].head(top_n).tolist()
    angles = np.linspace(0, 2 * np.pi, top_n, endpoint=False).tolist() + [0]
    cmap = {"GNNExplainer": "#e74c3c", "Integrated Gradients": "#3498db",
            "PGExplainer": "#2ecc71", "Attention": "#9b59b6"}
    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    for m in methods:
        vals = [df.loc[df["Feature"] == fn, f"{m}_norm"].values[0] if fn in df["Feature"].values else 0
                for fn in top_feat]
        vals += vals[:1]
        c = cmap.get(m, "#95a5a6")
        ax.plot(angles, vals, "o-", linewidth=2, label=m, color=c)
        ax.fill(angles, vals, alpha=0.08, color=c)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(top_feat, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_title(f"Top-{top_n} Features — {dataset_name}", fontsize=13, pad=25)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))
    plt.tight_layout()
    fig.savefig(out_dir / "comparison_radar.png", dpi=200)
    plt.close()
    print(f"  Radar: {out_dir / 'comparison_radar.png'}")

def visualize_subgraph(data, node_idx, out_dir, method_name, label_names=("NORMAL", "FRAUD")):
    try:
        import networkx as nx
    except ImportError:
        return

    ei = data.edge_index.cpu().numpy()
    y = data.y.cpu().numpy()
    label_str = label_names[1] if y[node_idx] == 1 else label_names[0]

    neighbors = {node_idx}
    for _ in range(2):
        new = set()
        for n_ in neighbors:
            mask = (ei[0] == n_) | (ei[1] == n_)
            new.update(ei[0][mask].tolist())
            new.update(ei[1][mask].tolist())
        neighbors = neighbors.union(new)
        if len(neighbors) > 100:
            break
    neighbors = list(neighbors)[:100]
    nset = set(neighbors)

    G = nx.Graph()
    for i in range(ei.shape[1]):
        s, t = ei[0, i], ei[1, i]
        if s in nset and t in nset:
            G.add_edge(s, t)
    if not G.nodes():
        return

    colors = ["#e74c3c" if n_ == node_idx else ("#f39c12" if y[n_] == 1 else "#3498db") for n_ in G.nodes()]
    fig, ax = plt.subplots(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=42, k=2.0)
    nx.draw(G, pos, ax=ax, node_color=colors, node_size=120, edge_color="#cccccc", width=0.5, alpha=0.8)
    nx.draw_networkx_nodes(G, pos, nodelist=[node_idx], node_color="#e74c3c",
                           node_size=300, edgecolors="black", linewidths=2, ax=ax)
    ax.set_title(f"{method_name} — Node {node_idx} [{label_str}]", fontsize=13)

    from matplotlib.lines import Line2D
    legend = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#e74c3c", markersize=12, label="Target"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#f39c12", markersize=10, label=label_names[1]),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#3498db", markersize=10, label=label_names[0]),
    ]
    ax.legend(handles=legend, loc="upper left")
    plt.tight_layout()
    fig.savefig(out_dir / f"{method_name.lower()}_subgraph_{node_idx}.png", dpi=200)
    plt.close()

def process_node_dataset(dataset_key, model_name, run_methods, n_fraud, n_normal):
    t0 = time.time()
    if dataset_key == "paysim":
        data, model, model_name, feature_names, _ = load_paysim(model_name)
        label_names = ("NORMAL", "FRAUD")
    else:
        data, model, model_name, feature_names, _ = load_elliptic(model_name)
        label_names = ("ILLICIT", "LICIT")

    out_dir = OUT_BASE / f"{dataset_key}_{model_name.lower()}"
    out_dir.mkdir(parents=True, exist_ok=True)

    explain_nodes = pick_explanation_nodes(data, n_fraud=n_fraud, n_normal=n_normal)
    comparison = {}
    ds_label = f"{dataset_key.capitalize()} {model_name}"

    if "gnnexplainer" in run_methods:
        imp, _ = run_gnnexplainer_node(data, model, explain_nodes, feature_names, out_dir, ds_label)
        if imp:
            comparison["GNNExplainer"] = imp
        if len(explain_nodes) > 0:
            visualize_subgraph(data, int(explain_nodes[0]), out_dir, "GNNExplainer", label_names)

    if "pgexplainer" in run_methods:
        run_pgexplainer_node(data, model, explain_nodes, feature_names, out_dir, ds_label)

    if "captum" in run_methods:
        imp, _ = run_captum_node(data, model, explain_nodes, feature_names, out_dir, ds_label)
        if imp:
            comparison["Integrated Gradients"] = imp

    if "attention" in run_methods or model_name == "GAT":
        run_attention_analysis(data, model, explain_nodes, feature_names, out_dir, ds_label)

    if len(comparison) >= 1:
        compare_explainers(comparison, feature_names, out_dir, ds_label)

    elapsed = time.time() - t0
    print(f"\n  [{ds_label}] Завершено за {elapsed:.1f}с → {out_dir}")
    return out_dir

def process_elliptic2(run_methods, n_explain=5):
    t0 = time.time()
    data_list, model, model_name, test_idx, _ = load_elliptic2()

    if data_list is None or model is None:
        print("  [SKIP] Elliptic2 — дані або модель не знайдені")
        return None

    out_dir = OUT_BASE / "elliptic2_hybridgnn"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds_label = "Elliptic2 HybridGNN"

    if "gnnexplainer" in run_methods:
        run_gnnexplainer_graph(data_list, model, test_idx, out_dir, ds_label, n_explain=n_explain)

    if "pgexplainer" in run_methods:
        run_pgexplainer_graph(data_list, model, test_idx, out_dir, ds_label, n_explain=n_explain)

    elapsed = time.time() - t0
    print(f"\n  [{ds_label}] Завершено за {elapsed:.1f}с → {out_dir}")
    return out_dir

def parse_args():
    p = argparse.ArgumentParser(description="GNN Explainability — All Datasets")
    p.add_argument("--dataset", nargs="+", default=["paysim", "elliptic", "elliptic2"],
                   choices=["paysim", "elliptic", "elliptic2", "all"],
                   help="Датасети (можна кілька)")
    p.add_argument("--model", type=str, default="GraphSAGE",
                   choices=["GraphSAGE", "GAT", "GCN"],
                   help="Архітектура GNN (для PaySim/Elliptic)")
    p.add_argument("--methods", nargs="+",
                   default=["gnnexplainer", "captum"],
                   choices=["gnnexplainer", "pgexplainer", "captum", "attention", "all"],
                   help="Методи пояснення")
    p.add_argument("--n-fraud", type=int, default=5, help="Fraud вузлів для пояснення")
    p.add_argument("--n-normal", type=int, default=5, help="Normal вузлів для пояснення")
    p.add_argument("--n-graphs", type=int, default=5, help="Підграфів для Elliptic2")
    return p.parse_args()

def main():
    args = parse_args()
    set_seed(SEED)

    datasets = args.dataset
    if "all" in datasets:
        datasets = ["paysim", "elliptic", "elliptic2"]

    methods = args.methods
    if "all" in methods:
        methods = ["gnnexplainer", "pgexplainer", "captum", "attention"]

    OUT_BASE.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 70)
    print("  GNN Explainability — All Datasets")
    print(f"  Датасети: {datasets}")
    print(f"  Методи:   {methods}")
    print(f"  Модель:   {args.model} (для node-level)")
    print("=" * 70)

    all_results = {}
    t_total = time.time()

    for ds in ["paysim", "elliptic"]:
        if ds in datasets:
            print(f"\n{'─' * 70}")
            print(f"  DATASET: {ds.upper()}")
            print(f"{'─' * 70}")
            out = process_node_dataset(ds, args.model, methods, args.n_fraud, args.n_normal)
            all_results[ds] = out

    if "elliptic2" in datasets:
        print(f"\n{'─' * 70}")
        print(f"  DATASET: ELLIPTIC2 (graph-level)")
        print(f"{'─' * 70}")
        out = process_elliptic2(methods, n_explain=args.n_graphs)
        if out:
            all_results["elliptic2"] = out

    elapsed = time.time() - t_total
    print("\n\n" + "=" * 70)
    print(f"  ГОТОВО! Загальний час: {elapsed:.1f}с")
    print(f"  Результати:")
    for ds, path in all_results.items():
        print(f"    {ds:12s} → {path}")
    print("=" * 70)

if __name__ == "__main__":
    main()
