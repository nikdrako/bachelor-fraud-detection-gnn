import sys
import os
import argparse
import random
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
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

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.config import Config
from src.data.paysim_loader import PaySimDataset
from src.data.elliptic_loader import EllipticDataset
from src.models.gnn_models import get_model

SEED = Config.RANDOM_SEED
DEVICE = Config.DEVICE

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

def load_paysim(model_name: str = "GraphSAGE"):
    ds = PaySimDataset(
        WORKSPACE / Config.PAYSIM_PATH,
        max_samples=Config.PAYSIM_MAX_SAMPLES,
    )
    data = ds.prepare_graph_data(
        graph_method=Config.PAYSIM_GRAPH_METHOD,
        k_neighbors=Config.PAYSIM_K_NEIGHBORS,
    )
    data = ds.create_train_val_test_masks(
        data, Config.TRAIN_RATIO, Config.VAL_RATIO, Config.TEST_RATIO, SEED,
    )

    model_path = ROOT / "paysim" / model_name.lower() / "model" / f"best_paysim_{model_name.lower()}.pth"
    if not model_path.exists():
        model_path = ROOT / "paysim" / "graphsage" / "model" / "best_paysim_graphsage.pth"
        model_name = "GraphSAGE"

    model = get_model(
        model_name,
        in_channels=data.num_features,
        hidden_channels=Config.HIDDEN_CHANNELS,
        out_channels=2,
        num_layers=Config.NUM_LAYERS,
        dropout=Config.DROPOUT,
        drop_edge_rate=Config.DROP_EDGE_RATE,
        use_jk=Config.USE_JK,
        use_batch_norm=Config.USE_BATCH_NORM,
        use_residual=Config.USE_RESIDUAL,
    )

    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.to(DEVICE).eval()

    feature_names = PAYSIM_FEATURE_NAMES.copy()
    if len(feature_names) < data.num_features:
        feature_names += [f"feat_{i}" for i in range(len(feature_names), data.num_features)]
    elif len(feature_names) > data.num_features:
        feature_names = feature_names[:data.num_features]

    print(f"[PaySim] Модель {model_name} завантажена з {model_path}")
    print(f"  Ознак: {data.num_features}, Вузлів: {data.num_nodes}, Ребер: {data.edge_index.shape[1]}")
    return data, model, model_name, feature_names

def load_elliptic(model_name: str = "GraphSAGE"):
    ds = EllipticDataset(
        WORKSPACE / Config.ELLIPTIC_DIR,
        use_unknown=Config.ELLIPTIC_USE_UNKNOWN,
    )
    data = ds.prepare_graph_data()
    data = ds.create_train_val_test_masks(
        data, Config.TRAIN_RATIO, Config.VAL_RATIO, Config.TEST_RATIO, SEED,
    )

    model_path = ROOT / "elliptic" / model_name.lower() / "model" / f"best_elliptic_{model_name.lower()}.pth"
    if not model_path.exists():
        model_path = ROOT / "elliptic" / "graphsage" / "model" / "best_elliptic_graphsage.pth"
        model_name = "GraphSAGE"

    model = get_model(
        model_name,
        in_channels=data.num_features,
        hidden_channels=Config.HIDDEN_CHANNELS,
        out_channels=2,
        num_layers=Config.NUM_LAYERS,
        dropout=Config.DROPOUT,
        drop_edge_rate=Config.DROP_EDGE_RATE,
        use_jk=Config.USE_JK,
        use_batch_norm=Config.USE_BATCH_NORM,
        use_residual=Config.USE_RESIDUAL,
    )

    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.to(DEVICE).eval()

    feature_names = [f"feat_{i}" for i in range(data.num_features)]
    print(f"[Elliptic] Модель {model_name} завантажена з {model_path}")
    print(f"  Ознак: {data.num_features}, Вузлів: {data.num_nodes}, Ребер: {data.edge_index.shape[1]}")
    return data, model, model_name, feature_names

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

    from torch_geometric.data import Data as PyGData
    sub_data = PyGData(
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

    fraud_idx = np.where(test_mask & (y == 1))[0]
    normal_idx = np.where(test_mask & (y == 0))[0]

    fraud_pick = rng.choice(fraud_idx, size=min(n_fraud, len(fraud_idx)), replace=False) if len(fraud_idx) > 0 else np.array([], dtype=int)
    normal_pick = rng.choice(normal_idx, size=min(n_normal, len(normal_idx)), replace=False) if len(normal_idx) > 0 else np.array([], dtype=int)

    nodes = np.concatenate([fraud_pick, normal_pick]).astype(int)
    print(f"\n  Обрано вузлів для пояснення: {len(nodes)} (fraud={len(fraud_pick)}, normal={len(normal_pick)})")
    return nodes

def run_gnnexplainer(data, model, explain_nodes, feature_names, out_dir, dataset_name="paysim"):
    from torch_geometric.explain import Explainer, GNNExplainer

    print("\n" + "=" * 70)
    print("  1) GNNExplainer (Ying et al., 2019)")
    print("     Вивчає м'яку маску на ребрах та ознаках вузлів")
    print("=" * 70)

    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=200, lr=0.01),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(
            mode="multiclass_classification",
            task_level="node",
            return_type="raw",
        ),
    )

    all_node_masks = []
    all_edge_importances = []
    node_results = []

    y = data.y.cpu().numpy()

    for node_idx in explain_nodes:
        node_idx_int = int(node_idx)
        true_label = y[node_idx_int]
        label_str = "FRAUD" if true_label == 1 else "NORMAL"

        try:
            sub_data, sub_idx, subset = extract_khop_subgraph(data, node_idx_int, num_hops=3)
            sub_x = sub_data.x.to(DEVICE)
            sub_edge = sub_data.edge_index.to(DEVICE)

            explanation = explainer(sub_x, sub_edge, index=sub_idx)

            if explanation.node_mask is not None:
                node_mask = explanation.node_mask[sub_idx].detach().cpu().numpy()
                all_node_masks.append(node_mask)
            else:
                node_mask = np.zeros(len(feature_names))

            if explanation.edge_mask is not None:
                edge_mask_vals = explanation.edge_mask.detach().cpu().numpy()
                all_edge_importances.append(edge_mask_vals.mean())
            else:
                edge_mask_vals = np.array([])

            top_idx = np.argsort(np.abs(node_mask))[::-1][:5]
            top_feats = [(feature_names[i], node_mask[i]) for i in top_idx]

            print(f"\n  Вузол {node_idx_int} [{label_str}] (subgraph: {sub_data.num_nodes} вузлів):")
            for fn, w in top_feats:
                print(f"    {fn:30s} → {w:.4f}")

            n_important_edges = (edge_mask_vals > 0.5).sum() if len(edge_mask_vals) > 0 else 0
            print(f"    Важливих ребер (mask > 0.5): {n_important_edges}")

            node_results.append({
                "node": node_idx_int,
                "label": label_str,
                "top_features": top_feats,
                "n_important_edges": int(n_important_edges),
            })

        except Exception as e:
            print(f"  [WARN] Вузол {node_idx_int}: {e}")
            import traceback; traceback.print_exc()
            continue

    if all_node_masks:
        mean_mask = np.mean(np.abs(np.array(all_node_masks)), axis=0)
        feature_importance = dict(zip(feature_names, mean_mask))
        feature_importance = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))

        print("\n  Середня важливість ознак (GNNExplainer):")
        max_val = max(feature_importance.values()) + 1e-9
        for fn, v in feature_importance.items():
            bar = "█" * int(v * 60 / max_val)
            print(f"    {fn:30s} {v:.6f}  {bar}")

        _plot_feature_importance(
            feature_importance,
            title=f"GNNExplainer — Feature Importance ({dataset_name})",
            save_path=out_dir / "gnnexplainer_feature_importance.png",
            palette="OrRd_r",
        )
    else:
        feature_importance = {}

    return feature_importance, node_results

def run_pgexplainer(data, model, explain_nodes, feature_names, out_dir, dataset_name="paysim"):
    from torch_geometric.explain import Explainer, PGExplainer

    print("\n" + "=" * 70)
    print("  2) PGExplainer (Luo et al., 2020)")
    print("     Параметризований генератор масок (навчається на всьому графі)")
    print("=" * 70)

    explainer = Explainer(
        model=model,
        algorithm=PGExplainer(epochs=30, lr=0.003),
        explanation_type="phenomenon",
        edge_mask_type="object",
        model_config=dict(
            mode="multiclass_classification",
            task_level="node",
            return_type="raw",
        ),
    )

    x = data.x.to(DEVICE)
    edge_index = data.edge_index.to(DEVICE)
    y = data.y.cpu().numpy()
    target = data.y.to(DEVICE)

    print("  Навчання PGExplainer на train вузлах (subgraph-based)...")
    train_nodes = torch.where(data.train_mask)[0]
    max_train = min(200, len(train_nodes))
    rng = np.random.RandomState(SEED)
    train_subset_idx = rng.choice(len(train_nodes), max_train, replace=False)
    train_subset = train_nodes[train_subset_idx]

    for epoch in range(30):
        loss_total = 0.0
        for node_idx in train_subset:
            node_int = node_idx.item()
            sub_data, sub_idx, subset = extract_khop_subgraph(data, node_int, num_hops=3)
            sub_x = sub_data.x.to(DEVICE)
            sub_edge = sub_data.edge_index.to(DEVICE)
            sub_target = sub_data.y.to(DEVICE)
            loss = explainer.algorithm.train(
                epoch=epoch,
                model=model,
                x=sub_x,
                edge_index=sub_edge,
                target=sub_target,
                index=sub_idx,
            )
            loss_total += loss
        if (epoch + 1) % 10 == 0:
            avg_loss = loss_total / len(train_subset)
            print(f"    Epoch {epoch+1:3d}/30  loss={avg_loss:.4f}")

    all_edge_masks = []
    node_results = []

    for node_idx in explain_nodes:
        node_idx_int = int(node_idx)
        true_label = y[node_idx_int]
        label_str = "FRAUD" if true_label == 1 else "NORMAL"

        try:
            sub_data, sub_idx, subset = extract_khop_subgraph(data, node_idx_int, num_hops=3)
            sub_x = sub_data.x.to(DEVICE)
            sub_edge = sub_data.edge_index.to(DEVICE)
            sub_target = sub_data.y.to(DEVICE)

            explanation = explainer(sub_x, sub_edge, target=sub_target, index=sub_idx)

            if explanation.edge_mask is not None:
                edge_mask = explanation.edge_mask.detach().cpu().numpy()
                all_edge_masks.append(edge_mask)
                n_important = (edge_mask > 0.5).sum()
                mean_importance = edge_mask.mean()
            else:
                n_important = 0
                mean_importance = 0.0

            print(f"  Вузол {node_idx_int} [{label_str}] (subgraph: {sub_data.num_nodes} вузлів): "
                  f"mean_edge_mask={mean_importance:.4f}, "
                  f"important_edges (>0.5)={n_important}")

            node_results.append({
                "node": node_idx_int,
                "label": label_str,
                "mean_edge_mask": float(mean_importance),
                "n_important_edges": int(n_important),
            })

        except Exception as e:
            print(f"  [WARN] Вузол {node_idx_int}: {e}")
            continue

    if all_edge_masks:
        all_masks_flat = np.concatenate(all_edge_masks)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        axes[0].hist(all_masks_flat, bins=50, color="#3498db", edgecolor="white", alpha=0.8)
        axes[0].set_xlabel("Edge mask value", fontsize=12)
        axes[0].set_ylabel("Count", fontsize=12)
        axes[0].set_title("PGExplainer — Edge Mask Distribution", fontsize=13)
        axes[0].axvline(0.5, color="red", linestyle="--", linewidth=1.5, label="Threshold 0.5")
        axes[0].legend()

        mask_per_node = [m for m in all_edge_masks]
        axes[1].boxplot(mask_per_node, vert=True, patch_artist=True,
                       boxprops=dict(facecolor="#2ecc71", alpha=0.6))
        axes[1].set_xlabel("Explained node index", fontsize=12)
        axes[1].set_ylabel("Edge mask value", fontsize=12)
        axes[1].set_title("PGExplainer — Edge Masks per Node", fontsize=13)

        plt.tight_layout()
        fig.savefig(out_dir / "pgexplainer_edge_masks.png", dpi=200)
        plt.close()
        print(f"\n  Збережено: {out_dir / 'pgexplainer_edge_masks.png'}")

    return node_results

def run_captum_ig(data, model, explain_nodes, feature_names, out_dir, dataset_name="paysim"):
    try:
        from torch_geometric.explain import Explainer, CaptumExplainer
    except ImportError:
        print("\n  [SKIP] CaptumExplainer недоступний. Встановіть captum: pip install captum")
        return {}, []

    print("\n" + "=" * 70)
    print("  3) Integrated Gradients (Captum)")
    print("     Інтеграл градієнтів від baseline до реального входу")
    print("=" * 70)

    explainer = Explainer(
        model=model,
        algorithm=CaptumExplainer("IntegratedGradients"),
        explanation_type="model",
        node_mask_type="attributes",
        model_config=dict(
            mode="multiclass_classification",
            task_level="node",
            return_type="raw",
        ),
    )

    all_node_masks = []
    node_results = []

    y = data.y.cpu().numpy()

    for node_idx in explain_nodes:
        node_idx_int = int(node_idx)
        true_label = y[node_idx_int]
        label_str = "FRAUD" if true_label == 1 else "NORMAL"

        try:
            sub_data, sub_idx, subset = extract_khop_subgraph(data, node_idx_int, num_hops=3)
            sub_x = sub_data.x.to(DEVICE)
            sub_edge = sub_data.edge_index.to(DEVICE)

            explanation = explainer(sub_x, sub_edge, index=sub_idx, target=int(true_label))

            if explanation.node_mask is not None:
                node_mask = explanation.node_mask[sub_idx].detach().cpu().numpy()
                all_node_masks.append(node_mask)
            else:
                node_mask = np.zeros(len(feature_names))

            top_idx = np.argsort(np.abs(node_mask))[::-1][:5]
            top_feats = [(feature_names[i], node_mask[i]) for i in top_idx]

            print(f"\n  Вузол {node_idx_int} [{label_str}] (subgraph: {sub_data.num_nodes} вузлів):")
            for fn, w in top_feats:
                print(f"    {fn:30s} → {w:+.6f}")

            node_results.append({
                "node": node_idx_int,
                "label": label_str,
                "top_features": top_feats,
            })

        except Exception as e:
            print(f"  [WARN] Вузол {node_idx_int}: {e}")
            continue

    if all_node_masks:
        mean_mask = np.mean(np.abs(np.array(all_node_masks)), axis=0)
        feature_importance = dict(zip(feature_names, mean_mask))
        feature_importance = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))

        print("\n  Середня |IG| важливість (Integrated Gradients):")
        max_val = max(feature_importance.values()) + 1e-9
        for fn, v in feature_importance.items():
            bar = "█" * int(v * 60 / max_val)
            print(f"    {fn:30s} {v:.6f}  {bar}")

        _plot_feature_importance(
            feature_importance,
            title=f"Integrated Gradients — Feature Importance ({dataset_name})",
            save_path=out_dir / "captum_ig_feature_importance.png",
            palette="PuBu_r",
        )
    else:
        feature_importance = {}

    return feature_importance, node_results

def run_attention_analysis(data, model, explain_nodes, feature_names, out_dir, dataset_name="paysim"):
    from torch_geometric.nn import GATConv

    print("\n" + "=" * 70)
    print("  4) Attention Weights Analysis (GAT)")
    print("     Аналіз коефіцієнтів уваги GATConv шарів")
    print("=" * 70)

    gat_layers = []
    for name, module in model.named_modules():
        if isinstance(module, GATConv):
            gat_layers.append((name, module))

    if not gat_layers:
        print("  [SKIP] Модель не містить GATConv шарів. Використовуйте --model GAT")
        return {}

    print(f"  Знайдено {len(gat_layers)} GATConv шарів")

    attention_weights = {}

    def make_hook(layer_name):
        def hook_fn(module, input, output):
            if isinstance(output, tuple) and len(output) == 2:
                attention_weights[layer_name] = output[1][1].detach().cpu()
        return hook_fn

    hooks = []
    for name, layer in gat_layers:
        layer.return_attention_weights = True
        h = layer.register_forward_hook(make_hook(name))
        hooks.append(h)

    x = data.x.to(DEVICE)
    edge_index = data.edge_index.to(DEVICE)
    y = data.y.cpu().numpy()

    with torch.no_grad():
        model(x, edge_index)

    for h in hooks:
        h.remove()
    for _, layer in gat_layers:
        layer.return_attention_weights = None

    if not attention_weights:
        print("  [WARN] Не вдалося зібрати attention weights")
        return {}

    edge_index_cpu = data.edge_index.cpu().numpy()
    results = {}

    for layer_name, alpha in attention_weights.items():
        alpha_np = alpha.numpy()
        if alpha_np.ndim == 2:
            alpha_mean = alpha_np.mean(axis=1)
        else:
            alpha_mean = alpha_np

        print(f"\n  Шар {layer_name}:")
        print(f"    Ребер: {len(alpha_mean)}, Attention: min={alpha_mean.min():.4f}, "
              f"max={alpha_mean.max():.4f}, mean={alpha_mean.mean():.4f}")

        for node_idx in explain_nodes[:5]:
            node_idx_int = int(node_idx)
            label_str = "FRAUD" if y[node_idx_int] == 1 else "NORMAL"

            incoming_mask = edge_index_cpu[1] == node_idx_int
            if incoming_mask.sum() == 0:
                continue

            incoming_attention = alpha_mean[incoming_mask]
            source_nodes = edge_index_cpu[0][incoming_mask]

            top_k = min(5, len(incoming_attention))
            top_att_idx = np.argsort(incoming_attention)[::-1][:top_k]

            print(f"\n    Вузол {node_idx_int} [{label_str}] — top-{top_k} сусідів:")
            for idx in top_att_idx:
                print(f"      Сусід {source_nodes[idx]:6d} → attention = {incoming_attention[idx]:.4f}")

        results[layer_name] = alpha_mean

    fig, axes = plt.subplots(1, len(attention_weights), figsize=(7 * len(attention_weights), 5))
    if len(attention_weights) == 1:
        axes = [axes]

    for ax, (layer_name, alpha) in zip(axes, attention_weights.items()):
        alpha_np = alpha.numpy()
        if alpha_np.ndim == 2:
            alpha_flat = alpha_np.mean(axis=1)
        else:
            alpha_flat = alpha_np
        ax.hist(alpha_flat, bins=100, color="#9b59b6", edgecolor="white", alpha=0.8)
        ax.set_xlabel("Attention weight", fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        ax.set_title(f"GAT Attention — {layer_name}", fontsize=13)
        ax.axvline(alpha_flat.mean(), color="red", linestyle="--", linewidth=1.5,
                   label=f"Mean={alpha_flat.mean():.4f}")
        ax.legend()

    plt.tight_layout()
    fig.savefig(out_dir / "gat_attention_distribution.png", dpi=200)
    plt.close()
    print(f"\n  Збережено: {out_dir / 'gat_attention_distribution.png'}")

    return results

def _plot_feature_importance(importance_dict: dict, title: str, save_path: Path,
                             palette: str = "OrRd_r"):
    names = list(importance_dict.keys())
    vals = list(importance_dict.values())
    colors = sns.color_palette(palette, len(names))

    fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.35)))
    ax.barh(names[::-1], vals[::-1], color=colors)
    ax.set_xlabel("Mean |importance|", fontsize=12)
    ax.set_title(title, fontsize=14)
    plt.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close()
    print(f"  Збережено: {save_path}")

def compare_explainers(results: Dict[str, dict], feature_names: List[str],
                       out_dir: Path, dataset_name: str):
    print("\n" + "=" * 70)
    print("  Порівняння графових методів пояснення")
    print("=" * 70)

    methods = list(results.keys())
    if not methods:
        print("  Немає результатів для порівняння.")
        return

    df = pd.DataFrame({"Feature": feature_names})
    for method_name, imp_dict in results.items():
        df[method_name] = [imp_dict.get(fn, 0.0) for fn in feature_names]

    for col in methods:
        mx = df[col].max()
        if mx > 0:
            df[f"{col}_norm"] = df[col] / mx
        else:
            df[f"{col}_norm"] = 0.0

    norm_cols = [f"{m}_norm" for m in methods]
    df["mean_rank"] = df[norm_cols].mean(axis=1)
    df = df.sort_values("mean_rank", ascending=False).reset_index(drop=True)

    print("\n" + df[["Feature"] + methods + ["mean_rank"]].to_string(index=False))

    df.to_csv(out_dir / "gnn_explainers_comparison.csv", index=False)
    print(f"\n  Таблиця: {out_dir / 'gnn_explainers_comparison.csv'}")

    heat_data = df.set_index("Feature")[norm_cols]
    heat_data.columns = methods

    fig, ax = plt.subplots(figsize=(max(6, len(methods) * 2.5), max(6, len(feature_names) * 0.35)))
    sns.heatmap(
        heat_data,
        annot=True, fmt=".3f",
        cmap="YlOrRd", linewidths=0.5,
        ax=ax, vmin=0, vmax=1,
    )
    ax.set_title(f"GNN Explainability Comparison ({dataset_name})\nNormalized Feature Importance", fontsize=14)
    plt.tight_layout()
    fig.savefig(out_dir / "gnn_explainers_heatmap.png", dpi=200)
    plt.close()
    print(f"  Heatmap: {out_dir / 'gnn_explainers_heatmap.png'}")

    top_n = min(8, len(df))
    top_features = df["Feature"].head(top_n).tolist()

    angles = np.linspace(0, 2 * np.pi, top_n, endpoint=False).tolist()
    angles += angles[:1]

    colors_map = {"GNNExplainer": "#e74c3c", "Integrated Gradients": "#3498db",
                  "PGExplainer": "#2ecc71", "Attention": "#9b59b6"}

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    for method_name in methods:
        vals = [df.loc[df["Feature"] == fn, f"{method_name}_norm"].values[0]
                if fn in df["Feature"].values else 0
                for fn in top_features]
        vals += vals[:1]
        color = colors_map.get(method_name, "#95a5a6")
        ax.plot(angles, vals, "o-", linewidth=2, label=method_name, color=color)
        ax.fill(angles, vals, alpha=0.08, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(top_features, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_title(f"Top-{top_n} Features — GNN Explainers\n({dataset_name})", fontsize=13, pad=25)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))
    plt.tight_layout()
    fig.savefig(out_dir / "gnn_explainers_radar.png", dpi=200)
    plt.close()
    print(f"  Radar: {out_dir / 'gnn_explainers_radar.png'}")

def visualize_subgraph_explanation(data, explanation_masks, node_idx, out_dir, method_name="gnnexplainer"):
    try:
        import networkx as nx
    except ImportError:
        return

    edge_index = data.edge_index.cpu().numpy()
    y = data.y.cpu().numpy()
    label_str = "FRAUD" if y[node_idx] == 1 else "NORMAL"

    neighbors = set([node_idx])
    for _ in range(2):
        new_neighbors = set()
        for n in neighbors:
            mask = (edge_index[0] == n) | (edge_index[1] == n)
            new_neighbors.update(edge_index[0][mask].tolist())
            new_neighbors.update(edge_index[1][mask].tolist())
        neighbors = neighbors.union(new_neighbors)
        if len(neighbors) > 100:
            break

    neighbors = list(neighbors)[:100]
    node_set = set(neighbors)

    G = nx.Graph()
    for i in range(edge_index.shape[1]):
        s, t = edge_index[0, i], edge_index[1, i]
        if s in node_set and t in node_set:
            G.add_edge(s, t)

    if len(G.nodes()) == 0:
        return

    node_colors = []
    for n in G.nodes():
        if n == node_idx:
            node_colors.append("#e74c3c")
        elif y[n] == 1:
            node_colors.append("#f39c12")
        else:
            node_colors.append("#3498db")

    fig, ax = plt.subplots(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=42, k=2.0)
    nx.draw(G, pos, ax=ax, node_color=node_colors, node_size=120,
            edge_color="#cccccc", width=0.5, alpha=0.8, with_labels=False)
    nx.draw_networkx_nodes(G, pos, nodelist=[node_idx], node_color="#e74c3c",
                           node_size=300, edgecolors="black", linewidths=2, ax=ax)

    ax.set_title(f"{method_name} — Node {node_idx} [{label_str}]\n2-hop subgraph", fontsize=13)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#e74c3c", markersize=12, label="Target node"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#f39c12", markersize=10, label="Fraud"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#3498db", markersize=10, label="Normal"),
    ]
    ax.legend(handles=legend_elements, loc="upper left")

    plt.tight_layout()
    fig.savefig(out_dir / f"{method_name}_subgraph_node_{node_idx}.png", dpi=200)
    plt.close()

def parse_args():
    parser = argparse.ArgumentParser(description="GNN Explainability Methods")
    parser.add_argument("--dataset", type=str, default="paysim",
                       choices=["paysim", "elliptic"],
                       help="Датасет (paysim або elliptic)")
    parser.add_argument("--model", type=str, default="GraphSAGE",
                       choices=["GraphSAGE", "GAT", "GCN"],
                       help="Архітектура GNN")
    parser.add_argument("--methods", nargs="+",
                       default=["gnnexplainer", "pgexplainer", "captum"],
                       choices=["gnnexplainer", "pgexplainer", "captum", "attention", "all"],
                       help="Методи пояснення")
    parser.add_argument("--n-fraud", type=int, default=5,
                       help="Кількість fraud вузлів для пояснення")
    parser.add_argument("--n-normal", type=int, default=5,
                       help="Кількість normal вузлів для пояснення")
    return parser.parse_args()

def main():
    args = parse_args()
    set_seed(SEED)

    run_methods = args.methods
    if "all" in run_methods:
        run_methods = ["gnnexplainer", "pgexplainer", "captum", "attention"]

    if args.dataset == "paysim":
        data, model, model_name, feature_names = load_paysim(args.model)
    else:
        data, model, model_name, feature_names = load_elliptic(args.model)

    out_dir = Path(__file__).parent / "explanations" / "gnn_methods"
    out_dir.mkdir(parents=True, exist_ok=True)

    explain_nodes = pick_explanation_nodes(data, n_fraud=args.n_fraud, n_normal=args.n_normal)

    comparison_results = {}
    dataset_label = f"{args.dataset.capitalize()} {model_name}"

    if "gnnexplainer" in run_methods:
        gnn_imp, gnn_nodes = run_gnnexplainer(
            data, model, explain_nodes, feature_names, out_dir, dataset_label)
        if gnn_imp:
            comparison_results["GNNExplainer"] = gnn_imp
        if len(explain_nodes) > 0:
            visualize_subgraph_explanation(data, {}, int(explain_nodes[0]), out_dir, "GNNExplainer")

    if "pgexplainer" in run_methods:
        pg_nodes = run_pgexplainer(
            data, model, explain_nodes, feature_names, out_dir, dataset_label)

    if "captum" in run_methods:
        ig_imp, ig_nodes = run_captum_ig(
            data, model, explain_nodes, feature_names, out_dir, dataset_label)
        if ig_imp:
            comparison_results["Integrated Gradients"] = ig_imp

    if "attention" in run_methods or args.model == "GAT":
        att_results = run_attention_analysis(
            data, model, explain_nodes, feature_names, out_dir, dataset_label)

    if len(comparison_results) >= 1:
        compare_explainers(comparison_results, feature_names, out_dir, dataset_label)

    print("\n" + "=" * 70)
    print(f"  Всі результати збережено у: {out_dir}")
    print("=" * 70)

if __name__ == "__main__":
    main()
