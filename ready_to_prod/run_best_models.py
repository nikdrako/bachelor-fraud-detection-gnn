import sys, os, time, random, json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    matthews_corrcoef, cohen_kappa_score,
    log_loss, brier_score_loss,
    confusion_matrix, classification_report,
    roc_curve, precision_recall_curve,
)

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
sys.path.insert(0, str(PROJ_ROOT))

from src.config import Config
from src.data.elliptic_loader import EllipticDataset
from src.data.paysim_loader import PaySimDataset
from src.models.gnn_models import get_model, count_parameters
from src.utils.trainer import Trainer

SEED = 42
DEVICE = Config.DEVICE
OUT_DIR = PROJ_ROOT / "evaluation_results"

def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def extended_metrics(y_true, y_prob, y_pred, class_names, title, save_dir):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    n_classes = len(class_names)

    tn, fp, fn, tp = cm.ravel() if n_classes == 2 else (0, 0, 0, 0)

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    prevalence = (tp + fn) / len(y_true)
    detection_rate = tp / len(y_true)

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    prec_weighted = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    rec_weighted = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_pos = f1_score(y_true, y_pred, pos_label=1 if n_classes == 2 else None, zero_division=0)
    f1_neg = f1_score(y_true, y_pred, pos_label=0, zero_division=0) if n_classes == 2 else 0
    f1_mac = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_wei = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)

    try:
        auc_roc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc_roc = 0.0
    try:
        auc_pr = average_precision_score(y_true, y_prob)
    except ValueError:
        auc_pr = 0.0
    try:
        ll = log_loss(y_true, y_prob)
    except ValueError:
        ll = 0.0
    brier = brier_score_loss(y_true, y_prob)

    w = 70
    print("\n" + "=" * w)
    print(f"  {title}")
    print("=" * w)

    print(f"\n  {'CONFUSION MATRIX':^{w-4}}")
    print(f"  {'(rows=actual, cols=predicted)':^{w-4}}")
    header = "          " + "  ".join(f"{c:>12s}" for c in class_names)
    print(f"  {header}")
    for i, row_name in enumerate(class_names):
        vals = "  ".join(f"{cm[i, j]:>12,d}" for j in range(n_classes))
        print(f"    {row_name:<8s}{vals}")

    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    print(f"\n  {'NORMALIZED CONFUSION MATRIX (%)':^{w-4}}")
    print(f"  {header}")
    for i, row_name in enumerate(class_names):
        vals = "  ".join(f"{cm_norm[i, j]*100:>11.2f}%" for j in range(n_classes))
        print(f"    {row_name:<8s}{vals}")

    print(f"\n  {'BASIC METRICS':^{w-4}}")
    print(f"    {'Accuracy':30s}: {acc:.6f}  ({acc*100:.2f}%)")
    print(f"    {'Balanced Accuracy':30s}: {bal_acc:.6f}  ({bal_acc*100:.2f}%)")
    print(f"    {'MCC (Matthews Corr. Coef.)':30s}: {mcc:.6f}")
    print(f"    {'Cohen Kappa':30s}: {kappa:.6f}")
    print(f"    {'Log Loss':30s}: {ll:.6f}")
    print(f"    {'Brier Score':30s}: {brier:.6f}")

    pos_header = f"POSITIVE CLASS ({class_names[-1]})"
    print(f"\n  {pos_header:^{w-4}}")
    prec_pos = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec_pos = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    print(f"    {'Precision':30s}: {prec_pos:.6f}")
    print(f"    {'Recall / Sensitivity / TPR':30s}: {rec_pos:.6f}")
    print(f"    {'F1 Score':30s}: {f1_pos:.6f}")
    print(f"    {'Specificity / TNR':30s}: {specificity:.6f}")
    print(f"    {'NPV (Neg Pred Value)':30s}: {npv:.6f}")
    print(f"    {'FPR (False Positive Rate)':30s}: {fpr:.6f}")
    print(f"    {'FNR (False Negative Rate)':30s}: {fnr:.6f}")
    print(f"    {'Prevalence':30s}: {prevalence:.6f}")
    print(f"    {'Detection Rate':30s}: {detection_rate:.6f}")

    print(f"\n  {'AGGREGATED SCORES':^{w-4}}")
    print(f"    {'Precision (macro)':30s}: {prec_macro:.6f}")
    print(f"    {'Precision (weighted)':30s}: {prec_weighted:.6f}")
    print(f"    {'Recall (macro)':30s}: {rec_macro:.6f}")
    print(f"    {'Recall (weighted)':30s}: {rec_weighted:.6f}")
    f1_neg_label = f"F1 ({class_names[0]})"
    f1_pos_label = f"F1 ({class_names[-1]})"
    print(f"    {f1_neg_label:30s}: {f1_neg:.6f}")
    print(f"    {f1_pos_label:30s}: {f1_pos:.6f}")
    print(f"    {'F1 (macro)':30s}: {f1_mac:.6f}")
    print(f"    {'F1 (weighted)':30s}: {f1_wei:.6f}")

    print(f"\n  {'PROBABILITY-BASED METRICS':^{w-4}}")
    print(f"    {'AUC-ROC':30s}: {auc_roc:.6f}")
    print(f"    {'AUC-PR (Avg Precision)':30s}: {auc_pr:.6f}")

    print(f"\n  {'CLASSIFICATION REPORT':^{w-4}}")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0))

    metrics_dict = {
        "accuracy": acc, "balanced_accuracy": bal_acc,
        "precision_pos": prec_pos, "recall_pos": rec_pos,
        "f1_pos": f1_pos, "f1_neg": f1_neg,
        "f1_macro": f1_mac, "f1_weighted": f1_wei,
        "precision_macro": prec_macro, "precision_weighted": prec_weighted,
        "recall_macro": rec_macro, "recall_weighted": rec_weighted,
        "specificity": specificity, "npv": npv,
        "fpr": fpr, "fnr": fnr,
        "prevalence": prevalence, "detection_rate": detection_rate,
        "mcc": mcc, "cohen_kappa": kappa,
        "auc_roc": auc_roc, "auc_pr": auc_pr,
        "log_loss": ll, "brier_score": brier,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"{title} — Confusion Matrix", fontsize=14, fontweight="bold")

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names,
                yticklabels=class_names, ax=axes[0], cbar=True,
                annot_kws={"size": 14})
    axes[0].set_title("Absolute"); axes[0].set_ylabel("Actual"); axes[0].set_xlabel("Predicted")

    sns.heatmap(cm_norm * 100, annot=True, fmt=".2f", cmap="Blues", xticklabels=class_names,
                yticklabels=class_names, ax=axes[1], cbar=True, vmin=0, vmax=100,
                annot_kws={"size": 14})
    axes[1].set_title("Normalized (%)"); axes[1].set_ylabel("Actual"); axes[1].set_xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(save_dir / "confusion_matrix.png", dpi=200, bbox_inches="tight"); plt.close()

    fpr_curve, tpr_curve, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr_curve, tpr_curve, linewidth=2, label=f"AUC = {auc_roc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random")
    ax.fill_between(fpr_curve, tpr_curve, alpha=0.15)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{title} — ROC Curve"); ax.legend(fontsize=12); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / "roc_curve.png", dpi=200, bbox_inches="tight"); plt.close()

    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(rec_curve, prec_curve, linewidth=2, label=f"AP = {auc_pr:.4f}")
    ax.fill_between(rec_curve, prec_curve, alpha=0.15)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(f"{title} — Precision-Recall Curve"); ax.legend(fontsize=12); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / "pr_curve.png", dpi=200, bbox_inches="tight"); plt.close()

    bar_metrics = {
        "Accuracy": acc, "Balanced\nAccuracy": bal_acc,
        "Precision": prec_pos, "Recall": rec_pos,
        "F1": f1_pos, "F1\n(macro)": f1_mac,
        "AUC-ROC": auc_roc, "AUC-PR": auc_pr,
        "MCC": mcc, "Kappa": kappa,
    }
    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(bar_metrics.keys(), bar_metrics.values(), color=plt.cm.Set2(np.linspace(0, 1, len(bar_metrics))))
    for b, v in zip(bars, bar_metrics.values()):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01,
                f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 1.15); ax.set_title(f"{title} — Key Metrics"); ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(save_dir / "metrics_bar.png", dpi=200, bbox_inches="tight"); plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    for cls_val, cls_name in enumerate(class_names):
        mask = y_true == cls_val
        if mask.any():
            ax.hist(y_prob[mask], bins=50, alpha=0.6, label=cls_name, density=True)
    ax.set_xlabel("Predicted Probability (positive class)")
    ax.set_ylabel("Density"); ax.set_title(f"{title} — Score Distribution")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / "score_distribution.png", dpi=200, bbox_inches="tight"); plt.close()

    print(f"  Plots saved to {save_dir}")
    return metrics_dict

def train_elliptic_graphsage():
    print("\n" + "#" * 70)
    print("#  1. ELLIPTIC BITCOIN — GraphSAGE")
    print("#" * 70)
    set_seed(SEED)

    ds = EllipticDataset(WORKSPACE / Config.ELLIPTIC_DIR, use_unknown=Config.ELLIPTIC_USE_UNKNOWN)
    data = ds.prepare_graph_data()
    data = ds.create_train_val_test_masks(
        data, Config.TRAIN_RATIO, Config.VAL_RATIO, Config.TEST_RATIO, Config.RANDOM_SEED
    )

    model = get_model(
        "GraphSAGE",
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
    print(f"  Parameters: {count_parameters(model):,}")

    t0 = time.time()
    trainer = Trainer(model, data, DEVICE, Config)
    history = trainer.train(verbose=True)
    elapsed = time.time() - t0

    model.eval()
    with torch.no_grad():
        out = model(data.x.to(DEVICE), data.edge_index.to(DEVICE))
        probs = F.softmax(out, dim=1)[:, 1]
        mask = data.test_mask
        y_true = data.y[mask].cpu().numpy()
        y_prob = probs[mask].cpu().numpy()
        y_pred = out[mask].argmax(dim=1).cpu().numpy()

    save_dir = OUT_DIR / "elliptic_graphsage"
    m = extended_metrics(y_true, y_prob, y_pred, ["Illicit", "Licit"],
                         "Elliptic Bitcoin — GraphSAGE", save_dir)
    m["training_time_s"] = elapsed
    m["parameters"] = count_parameters(model)

    model_dir = PROJ_ROOT / "elliptic" / "graphsage" / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(model_dir / "best_elliptic_graphsage.pth")

    from src.utils.evaluation import plot_training_history
    plot_training_history(history, save_path=save_dir / "training_history.png")

    return m

def train_paysim_graphsage():
    print("\n" + "#" * 70)
    print("#  2. PAYSIM — GraphSAGE")
    print("#" * 70)
    set_seed(SEED)

    ds = PaySimDataset(WORKSPACE / Config.PAYSIM_PATH, max_samples=Config.PAYSIM_MAX_SAMPLES)
    data = ds.prepare_graph_data(
        graph_method=Config.PAYSIM_GRAPH_METHOD, k_neighbors=Config.PAYSIM_K_NEIGHBORS
    )
    data = ds.create_train_val_test_masks(
        data, Config.TRAIN_RATIO, Config.VAL_RATIO, Config.TEST_RATIO, Config.RANDOM_SEED
    )

    model = get_model(
        "GraphSAGE",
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
    print(f"  Parameters: {count_parameters(model):,}")

    t0 = time.time()
    trainer = Trainer(model, data, DEVICE, Config)
    history = trainer.train(verbose=True)
    elapsed = time.time() - t0

    model.eval()
    with torch.no_grad():
        out = model(data.x.to(DEVICE), data.edge_index.to(DEVICE))
        probs = F.softmax(out, dim=1)[:, 1]
        mask = data.test_mask
        y_true = data.y[mask].cpu().numpy()
        y_prob = probs[mask].cpu().numpy()
        y_pred = out[mask].argmax(dim=1).cpu().numpy()

    save_dir = OUT_DIR / "paysim_graphsage"
    m = extended_metrics(y_true, y_prob, y_pred, ["Normal", "Fraud"],
                         "PaySim — GraphSAGE", save_dir)
    m["training_time_s"] = elapsed
    m["parameters"] = count_parameters(model)

    model_dir = PROJ_ROOT / "paysim" / "graphsage" / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(model_dir / "best_paysim_graphsage.pth")

    from src.utils.evaluation import plot_training_history
    plot_training_history(history, save_path=save_dir / "training_history.png")

    return m

def train_elliptic2_hybrid_gnn():
    print("\n" + "#" * 70)
    print("#  3. ELLIPTIC2 — Hybrid GNN (SAGE)")
    print("#" * 70)
    set_seed(SEED)

    sys.path.insert(0, str(PROJ_ROOT / "elliptic2"))
    from train_elliptic2 import (
        load_subset, extract_features, find_best_threshold,
        build_pyg_data, HybridGNN, train_hybrid_gnn,
    )
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from torch_geometric.loader import DataLoader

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

    print(f"\n  Split: train={len(tr_idx)} (pos={y[tr_idx].sum()}) | "
          f"val={len(v_idx)} (pos={y[v_idx].sum()}) | test={len(te_idx)} (pos={y[te_idx].sum()})")

    data_list = build_pyg_data(subgraphs, X)

    t0 = time.time()
    gnn_model, gnn_m, gnn_vf1, gnn_t, test_probs, val_probs = train_hybrid_gnn(
        data_list, tr_idx, v_idx, te_idx, feat_dim,
        epochs=150, patience=30, hidden=128, conv="sage",
    )
    elapsed = time.time() - t0

    y_te = y[te_idx]

    y_v = y[v_idx]
    t_opt, vf1 = find_best_threshold(y_v, val_probs)
    print(f"  Optimal threshold: {t_opt:.3f} (Val F1={vf1:.4f})")

    y_pred = (test_probs >= t_opt).astype(int)

    save_dir = OUT_DIR / "elliptic2_hybrid_gnn"
    m = extended_metrics(y_te, test_probs, y_pred, ["Licit", "Suspicious"],
                         "Elliptic2 — Hybrid GNN (SAGE)", save_dir)
    m["training_time_s"] = elapsed
    m["optimal_threshold"] = t_opt
    m["n_features"] = feat_dim

    n_params = sum(p.numel() for p in gnn_model.parameters())
    m["parameters"] = n_params
    print(f"  Parameters: {n_params:,}")

    model_dir = PROJ_ROOT / "elliptic2" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(gnn_model.state_dict(), str(model_dir / "Hybrid_SAGE_best.pth"))

    return m

def print_combined_summary(results):
    w = 74
    print("\n\n" + "=" * w)
    print(f"{'COMBINED RESULTS — BEST MODELS':^{w}}")
    print("=" * w)

    header = f"  {'Metric':<30s}  {'Elliptic':>12s}  {'PaySim':>12s}  {'Elliptic2':>12s}"
    print(header)
    print("  " + "-" * (w - 4))

    key_metrics = [
        ("Accuracy", "accuracy"),
        ("Balanced Accuracy", "balanced_accuracy"),
        ("Precision (pos)", "precision_pos"),
        ("Recall (pos)", "recall_pos"),
        ("F1 (pos class)", "f1_pos"),
        ("F1 (macro)", "f1_macro"),
        ("F1 (weighted)", "f1_weighted"),
        ("Specificity", "specificity"),
        ("NPV", "npv"),
        ("FPR", "fpr"),
        ("FNR", "fnr"),
        ("MCC", "mcc"),
        ("Cohen Kappa", "cohen_kappa"),
        ("AUC-ROC", "auc_roc"),
        ("AUC-PR", "auc_pr"),
        ("Log Loss", "log_loss"),
        ("Brier Score", "brier_score"),
        ("Training Time (s)", "training_time_s"),
    ]

    for name, key in key_metrics:
        vals = []
        for r in results:
            v = r.get(key, None)
            if v is not None:
                if key == "training_time_s":
                    vals.append(f"{v:>11.1f}s")
                else:
                    vals.append(f"{v:>12.6f}")
            else:
                vals.append(f"{'N/A':>12s}")
        print(f"  {name:<30s}  {'  '.join(vals)}")

    print("\n  " + "-" * (w - 4))
    datasets = ["Elliptic", "PaySim", "Elliptic2"]
    for i, (ds, r) in enumerate(zip(datasets, results)):
        cm_str = f"TP={r.get('tp', 0):,}  FP={r.get('fp', 0):,}  FN={r.get('fn', 0):,}  TN={r.get('tn', 0):,}"
        print(f"  {ds} CM: {cm_str}")

    print("=" * w)

def main():
    total_t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  TRAINING BEST MODELS — EXTENDED EVALUATION")
    print(f"  Device: {DEVICE}")
    print("=" * 70)

    results = []

    m1 = train_elliptic_graphsage()
    results.append(m1)

    m2 = train_paysim_graphsage()
    results.append(m2)

    m3 = train_elliptic2_hybrid_gnn()
    results.append(m3)

    print_combined_summary(results)

    df = pd.DataFrame({
        "Elliptic_GraphSAGE": m1,
        "PaySim_GraphSAGE": m2,
        "Elliptic2_HybridGNN": m3,
    }).T
    df.to_csv(str(OUT_DIR / "all_extended_results.csv"))
    print(f"\n  Results CSV: {OUT_DIR / 'all_extended_results.csv'}")

    json_results = {
        "Elliptic_GraphSAGE": {k: float(v) if isinstance(v, (int, float, np.integer, np.floating)) else v
                               for k, v in m1.items()},
        "PaySim_GraphSAGE": {k: float(v) if isinstance(v, (int, float, np.integer, np.floating)) else v
                             for k, v in m2.items()},
        "Elliptic2_HybridGNN": {k: float(v) if isinstance(v, (int, float, np.integer, np.floating)) else v
                                for k, v in m3.items()},
    }
    with open(str(OUT_DIR / "all_extended_results.json"), "w") as f:
        json.dump(json_results, f, indent=2)

    total_elapsed = time.time() - total_t0
    print(f"\n  Total time: {total_elapsed:.0f}s ({total_elapsed/60:.1f} min)")
    print("  DONE!")

if __name__ == "__main__":
    main()
