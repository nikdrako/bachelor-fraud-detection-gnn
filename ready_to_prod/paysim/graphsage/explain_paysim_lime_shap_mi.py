import sys
import os
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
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
from src.models.gnn_models import get_model

SEED = Config.RANDOM_SEED
MODEL_PATH = Path(__file__).parent / "model" / "best_paysim_graphsage.pth"
OUT_DIR = Path(__file__).parent / "explanations"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = Config.DEVICE

FEATURE_NAMES = [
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

def load_data_and_model():
    set_seed(SEED)

    ds = PaySimDataset(
        WORKSPACE / Config.PAYSIM_PATH,
        max_samples=Config.PAYSIM_MAX_SAMPLES,
    )
    data = ds.prepare_graph_data(
        graph_method=Config.PAYSIM_GRAPH_METHOD,
        k_neighbors=Config.PAYSIM_K_NEIGHBORS,
    )
    data = ds.create_train_val_test_masks(
        data,
        Config.TRAIN_RATIO,
        Config.VAL_RATIO,
        Config.TEST_RATIO,
        Config.RANDOM_SEED,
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
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.to(DEVICE)
    model.eval()

    global FEATURE_NAMES
    n_feat = data.num_features
    if len(FEATURE_NAMES) != n_feat:
        print(f"[WARN] Очікували {len(FEATURE_NAMES)} ознак, а у Data → {n_feat}. "
              f"Доповнюємо / обрізаємо список імен.")
        if len(FEATURE_NAMES) < n_feat:
            FEATURE_NAMES += [f"feat_{i}" for i in range(len(FEATURE_NAMES), n_feat)]
        else:
            FEATURE_NAMES = FEATURE_NAMES[:n_feat]

    print(f"Модель завантажена з {MODEL_PATH}")
    print(f"Кількість ознак: {n_feat}, класів: 2")
    return data, model

class GNNTabularWrapper:

    def __init__(self, model, data, device, node_indices=None):
        self.model = model
        self.data = data
        self.device = device
        self.edge_index = data.edge_index.to(device)
        self.x_base = data.x.clone().to(device)
        self.node_indices = node_indices

    def predict_proba(self, X_new: np.ndarray) -> np.ndarray:
        X_new = np.atleast_2d(X_new)
        n_samples = len(X_new)
        target_idx = self.node_indices[0] if self.node_indices is not None else 0

        probs_list = []
        BATCH = 32
        with torch.no_grad():
            for b_start in range(0, n_samples, BATCH):
                batch = X_new[b_start:b_start + BATCH]
                batch_probs = []
                for row in batch:
                    x = self.x_base.clone()
                    x[target_idx] = torch.tensor(row, dtype=torch.float, device=self.device)
                    logits = self.model(x, self.edge_index)
                    prob = F.softmax(logits[target_idx], dim=-1).cpu().numpy()
                    batch_probs.append(prob)
                probs_list.extend(batch_probs)

        return np.array(probs_list)

def run_lime(data, model, n_explain=5, n_samples=500):
    import lime
    import lime.lime_tabular

    print("\n" + "=" * 70)
    print("  LIME — Local Interpretable Model-Agnostic Explanations")
    print("=" * 70)

    test_mask = data.test_mask.numpy()
    y = data.y.numpy()

    fraud_test_idx = np.where(test_mask & (y == 1))[0]
    normal_test_idx = np.where(test_mask & (y == 0))[0]

    rng = np.random.RandomState(SEED)
    fraud_pick = rng.choice(fraud_test_idx, size=min(n_explain, len(fraud_test_idx)), replace=False)
    normal_pick = rng.choice(normal_test_idx, size=min(n_explain, len(normal_test_idx)), replace=False)
    explain_nodes = np.concatenate([fraud_pick, normal_pick])

    X_train = data.x[data.train_mask].numpy()

    explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train,
        feature_names=FEATURE_NAMES,
        class_names=["Normal", "Fraud"],
        mode="classification",
        random_state=SEED,
        discretize_continuous=True,
    )

    all_importances = {fn: [] for fn in FEATURE_NAMES}

    for i, node_idx in enumerate(explain_nodes):
        wrapper = GNNTabularWrapper(model, data, DEVICE, node_indices=[node_idx])
        instance = data.x[node_idx].numpy()
        true_label = y[node_idx]

        exp = explainer.explain_instance(
            instance,
            wrapper.predict_proba,
            num_features=len(FEATURE_NAMES),
            num_samples=n_samples,
            labels=(0, 1),
        )

        label_str = "FRAUD" if true_label == 1 else "NORMAL"
        print(f"\n  Вузол {node_idx} [{label_str}]:")
        for feat_name, weight in exp.as_list(label=1)[:8]:
            print(f"    {feat_name:40s} → {weight:+.4f}")

        if i < 4:
            exp.save_to_file(str(OUT_DIR / f"lime_node_{node_idx}_{label_str}.html"))

        for feat_name, weight in exp.as_list(label=1):
            for fn in FEATURE_NAMES:
                if fn in feat_name:
                    all_importances[fn].append(abs(weight))
                    break

    mean_imp = {fn: np.mean(vals) if vals else 0 for fn, vals in all_importances.items()}
    mean_imp = dict(sorted(mean_imp.items(), key=lambda x: x[1], reverse=True))

    print("\n  Середня абсолютна LIME-важливість (по пояснених вузлах):")
    for fn, v in mean_imp.items():
        bar = "█" * int(v * 80 / (max(mean_imp.values()) + 1e-9))
        print(f"    {fn:28s} {v:.4f}  {bar}")

    fig, ax = plt.subplots(figsize=(10, 6))
    names = list(mean_imp.keys())
    vals = list(mean_imp.values())
    colors = sns.color_palette("YlOrRd_r", len(names))
    ax.barh(names[::-1], vals[::-1], color=colors)
    ax.set_xlabel("Mean |LIME weight|", fontsize=12)
    ax.set_title("LIME — Feature Importance (PaySim GraphSAGE)", fontsize=14)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "lime_feature_importance.png", dpi=200)
    plt.close()
    print(f"\n  Збережено: {OUT_DIR / 'lime_feature_importance.png'}")

    return mean_imp

def run_shap(data, model, n_explain=200):
    import shap
    from sklearn.ensemble import GradientBoostingClassifier

    print("\n" + "=" * 70)
    print("  SHAP — SHapley Additive exPlanations (Surrogate)")
    print("=" * 70)

    print("  Обчислення GNN-прогнозів для всіх вузлів...")
    with torch.no_grad():
        logits = model(data.x.to(DEVICE), data.edge_index.to(DEVICE))
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        gnn_preds = (probs[:, 1] > 0.5).astype(int)

    X_all = data.x.numpy()
    y_gnn = gnn_preds

    train_mask = data.train_mask.numpy()
    test_mask = data.test_mask.numpy()

    print("  Навчання сурогатної моделі (GradientBoosting)...")
    surrogate = GradientBoostingClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        subsample=0.8, random_state=SEED,
    )
    surrogate.fit(X_all[train_mask], y_gnn[train_mask])

    surr_acc = (surrogate.predict(X_all[test_mask]) == y_gnn[test_mask]).mean()
    print(f"  Fidelity сурогату (accuracy vs GNN): {surr_acc:.4f}")

    print("  Обчислення SHAP-значень (TreeExplainer)...")
    explainer = shap.TreeExplainer(surrogate)

    rng = np.random.RandomState(SEED)
    y_np = data.y.numpy()
    fraud_test = np.where(test_mask & (y_np == 1))[0]
    normal_test = np.where(test_mask & (y_np == 0))[0]
    exp_fraud = rng.choice(fraud_test, size=min(n_explain // 2, len(fraud_test)), replace=False)
    exp_normal = rng.choice(normal_test, size=min(n_explain // 2, len(normal_test)), replace=False)
    explain_idx = np.concatenate([exp_fraud, exp_normal])

    X_explain = X_all[explain_idx]
    shap_values = explainer.shap_values(X_explain)

    if isinstance(shap_values, list):
        shap_matrix = shap_values[1]
    else:
        shap_matrix = shap_values

    mean_abs_shap = np.mean(np.abs(shap_matrix), axis=0)
    sorted_idx = np.argsort(mean_abs_shap)[::-1]

    print("\n  Середні |SHAP| значення (fraud-клас):")
    for idx_ in sorted_idx:
        bar = "█" * int(mean_abs_shap[idx_] * 80 / (mean_abs_shap.max() + 1e-9))
        print(f"    {FEATURE_NAMES[idx_]:28s} {mean_abs_shap[idx_]:.6f}  {bar}")

    fig, ax = plt.subplots(figsize=(10, 6))
    names_sorted = [FEATURE_NAMES[i] for i in sorted_idx]
    vals_sorted = mean_abs_shap[sorted_idx]
    colors = sns.color_palette("coolwarm_r", len(names_sorted))
    ax.barh(names_sorted[::-1], vals_sorted[::-1], color=colors)
    ax.set_xlabel("Mean |SHAP value|", fontsize=12)
    ax.set_title("SHAP — Feature Importance (PaySim GraphSAGE, surrogate)", fontsize=14)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "shap_feature_importance.png", dpi=200)
    plt.close()
    print(f"\n  Збережено: {OUT_DIR / 'shap_feature_importance.png'}")

    fig, ax = plt.subplots(figsize=(10, 7))
    X_explain_sorted = X_explain[:, sorted_idx]
    shap_sorted = shap_matrix[:, sorted_idx]

    for fi in range(len(FEATURE_NAMES)):
        feat_vals = X_explain_sorted[:, fi]
        shap_vals = shap_sorted[:, fi]
        norm_feat = (feat_vals - feat_vals.min()) / (feat_vals.max() - feat_vals.min() + 1e-9)
        colormap = plt.cm.coolwarm(norm_feat)
        y_pos = len(FEATURE_NAMES) - fi - 1
        jitter = np.random.RandomState(42).normal(0, 0.15, len(shap_vals))
        ax.scatter(shap_vals, y_pos + jitter, c=colormap, s=8, alpha=0.6, edgecolors="none")

    ax.set_yticks(range(len(FEATURE_NAMES)))
    ax.set_yticklabels(names_sorted[::-1])
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.set_xlabel("SHAP value (impact on fraud probability)", fontsize=12)
    ax.set_title("SHAP Beeswarm (PaySim GraphSAGE, surrogate)", fontsize=14)

    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("Feature value (normalized)", fontsize=10)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "shap_beeswarm.png", dpi=200)
    plt.close()
    print(f"  Збережено: {OUT_DIR / 'shap_beeswarm.png'}")

    try:
        fig_shap = plt.figure(figsize=(10, 7))
        shap.summary_plot(
            shap_matrix[:, sorted_idx],
            X_explain[:, sorted_idx],
            feature_names=names_sorted,
            show=False,
            max_display=18,
        )
        plt.title("SHAP Summary (PaySim GraphSAGE)", fontsize=14)
        plt.tight_layout()
        plt.savefig(OUT_DIR / "shap_summary_native.png", dpi=200)
        plt.close()
        print(f"  Збережено: {OUT_DIR / 'shap_summary_native.png'}")
    except Exception as e:
        print(f"  [WARN] shap.summary_plot: {e}")

    return dict(zip(FEATURE_NAMES, mean_abs_shap))

def run_mutual_information(data):
    from sklearn.feature_selection import mutual_info_classif

    print("\n" + "=" * 70)
    print("  Mutual Information — Feature ↔ Label")
    print("=" * 70)

    X = data.x.numpy()
    y = data.y.numpy()

    mi_scores = mutual_info_classif(
        X, y,
        discrete_features=[1, 14, 15, 16, 17],
        n_neighbors=5,
        random_state=SEED,
    )

    mi_dict = dict(zip(FEATURE_NAMES, mi_scores))
    mi_dict = dict(sorted(mi_dict.items(), key=lambda x: x[1], reverse=True))

    print("\n  Mutual Information (bits):")
    for fn, v in mi_dict.items():
        bar = "█" * int(v * 80 / (max(mi_dict.values()) + 1e-9))
        print(f"    {fn:28s} {v:.6f}  {bar}")

    fig, ax = plt.subplots(figsize=(10, 6))
    names = list(mi_dict.keys())
    vals = list(mi_dict.values())
    colors = sns.color_palette("viridis", len(names))
    ax.barh(names[::-1], vals[::-1], color=colors)
    ax.set_xlabel("Mutual Information (nats)", fontsize=12)
    ax.set_title("Mutual Information — Feature vs Fraud label (PaySim)", fontsize=14)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "mutual_information.png", dpi=200)
    plt.close()
    print(f"\n  Збережено: {OUT_DIR / 'mutual_information.png'}")

    return mi_dict

def compare_methods(lime_imp, shap_imp, mi_imp):
    print("\n" + "=" * 70)
    print("  Порівняння методів — зведена таблиця")
    print("=" * 70)

    df = pd.DataFrame({
        "Feature": FEATURE_NAMES,
        "LIME": [lime_imp.get(fn, 0) for fn in FEATURE_NAMES],
        "SHAP": [shap_imp.get(fn, 0) for fn in FEATURE_NAMES],
        "MI": [mi_imp.get(fn, 0) for fn in FEATURE_NAMES],
    })

    for col in ["LIME", "SHAP", "MI"]:
        mx = df[col].max()
        if mx > 0:
            df[f"{col}_norm"] = df[col] / mx
        else:
            df[f"{col}_norm"] = 0.0

    df["mean_rank"] = df[["LIME_norm", "SHAP_norm", "MI_norm"]].mean(axis=1)
    df = df.sort_values("mean_rank", ascending=False).reset_index(drop=True)

    print(df[["Feature", "LIME", "SHAP", "MI", "mean_rank"]].to_string(index=False))

    df.to_csv(OUT_DIR / "comparison_table.csv", index=False)
    print(f"\n  Зведена таблиця: {OUT_DIR / 'comparison_table.csv'}")

    heat_data = df.set_index("Feature")[["LIME_norm", "SHAP_norm", "MI_norm"]]
    heat_data.columns = ["LIME", "SHAP", "Mutual Info"]

    fig, ax = plt.subplots(figsize=(8, 8))
    sns.heatmap(
        heat_data,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        linewidths=0.5,
        ax=ax,
        vmin=0,
        vmax=1,
    )
    ax.set_title("Feature Importance — LIME vs SHAP vs Mutual Info\n(PaySim GraphSAGE, normalized)", fontsize=13)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "comparison_heatmap.png", dpi=200)
    plt.close()
    print(f"  Heatmap: {OUT_DIR / 'comparison_heatmap.png'}")

    top_n = 8
    top_features = df["Feature"].head(top_n).tolist()
    top_lime = df["LIME_norm"].head(top_n).tolist()
    top_shap = df["SHAP_norm"].head(top_n).tolist()
    top_mi = df["MI_norm"].head(top_n).tolist()

    angles = np.linspace(0, 2 * np.pi, top_n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for values, label, color in [
        (top_lime, "LIME", "#e74c3c"),
        (top_shap, "SHAP", "#3498db"),
        (top_mi, "Mutual Info", "#2ecc71"),
    ]:
        vals = values + values[:1]
        ax.plot(angles, vals, "o-", linewidth=2, label=label, color=color)
        ax.fill(angles, vals, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(top_features, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title("Top-8 Features — LIME / SHAP / MI\n(PaySim GraphSAGE)", fontsize=13, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    plt.tight_layout()
    fig.savefig(OUT_DIR / "comparison_radar.png", dpi=200)
    plt.close()
    print(f"  Radar chart: {OUT_DIR / 'comparison_radar.png'}")

def main():
    data, model = load_data_and_model()

    mi_imp = run_mutual_information(data)

    lime_imp = run_lime(data, model, n_explain=5, n_samples=300)

    shap_imp = run_shap(data, model, n_explain=200)

    compare_methods(lime_imp, shap_imp, mi_imp)

    print("\n" + "=" * 70)
    print(f"  Всі результати збережено у: {OUT_DIR}")
    print("=" * 70)

if __name__ == "__main__":
    main()
