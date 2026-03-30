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
        print(f"[WARN] Очікували {len(FEATURE_NAMES)} ознак, а у Data → {n_feat}.")
        if len(FEATURE_NAMES) < n_feat:
            FEATURE_NAMES += [f"feat_{i}" for i in range(len(FEATURE_NAMES), n_feat)]
        else:
            FEATURE_NAMES = FEATURE_NAMES[:n_feat]

    print(f"Модель завантажена: {MODEL_PATH.name}")
    print(f"Ознак: {n_feat}, Класів: 2\n")
    return data, model

def run_shap(data, model, n_explain=300):
    import shap
    from sklearn.ensemble import GradientBoostingClassifier

    print("=" * 70)
    print("  SHAP — SHapley Additive exPlanations (Surrogate)")
    print("=" * 70)

    print("  [1/4] GNN-прогнози для всіх вузлів...")
    with torch.no_grad():
        logits = model(data.x.to(DEVICE), data.edge_index.to(DEVICE))
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        gnn_preds = (probs[:, 1] > 0.5).astype(int)

    X_all = data.x.numpy()
    y_gnn = gnn_preds

    train_mask = data.train_mask.numpy()
    test_mask = data.test_mask.numpy()
    y_true = data.y.numpy()

    print("  [2/4] Навчання сурогатної моделі (GradientBoosting)...")
    surrogate = GradientBoostingClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        subsample=0.8, random_state=SEED,
    )
    surrogate.fit(X_all[train_mask], y_gnn[train_mask])

    surr_acc = (surrogate.predict(X_all[test_mask]) == y_gnn[test_mask]).mean()
    print(f"    Fidelity (accuracy vs GNN): {surr_acc:.4f}")

    print("  [3/4] Обчислення SHAP-значень (TreeExplainer)...")
    explainer = shap.TreeExplainer(surrogate)

    rng = np.random.RandomState(SEED)
    fraud_test = np.where(test_mask & (y_true == 1))[0]
    normal_test = np.where(test_mask & (y_true == 0))[0]
    exp_fraud = rng.choice(fraud_test, size=min(n_explain // 2, len(fraud_test)), replace=False)
    exp_normal = rng.choice(normal_test, size=min(n_explain // 2, len(normal_test)), replace=False)
    explain_idx = np.concatenate([exp_fraud, exp_normal])

    X_explain = X_all[explain_idx]
    y_explain = y_true[explain_idx]
    shap_values = explainer.shap_values(X_explain)

    if isinstance(shap_values, list):
        shap_matrix = shap_values[1]
    else:
        shap_matrix = shap_values

    mean_abs_shap = np.mean(np.abs(shap_matrix), axis=0)
    sorted_idx = np.argsort(mean_abs_shap)[::-1]
    names_sorted = [FEATURE_NAMES[i] for i in sorted_idx]

    print(f"\n    Пояснено вузлів: {len(explain_idx)} "
          f"(fraud={len(exp_fraud)}, normal={len(exp_normal)})")
    print("\n  Середні |SHAP| значення (fraud-клас):")
    for idx_ in sorted_idx:
        bar = "█" * int(mean_abs_shap[idx_] * 60 / (mean_abs_shap.max() + 1e-9))
        print(f"    {FEATURE_NAMES[idx_]:28s} {mean_abs_shap[idx_]:.6f}  {bar}")

    print("\n  [4/4] Збереження графіків...")

    fig, ax = plt.subplots(figsize=(10, 7))
    vals_sorted = mean_abs_shap[sorted_idx]
    palette = sns.color_palette("coolwarm_r", len(names_sorted))
    ax.barh(names_sorted[::-1], vals_sorted[::-1], color=palette)
    ax.set_xlabel("Mean |SHAP value|", fontsize=12)
    ax.set_title("SHAP Feature Importance\n(PaySim — GraphSAGE, surrogate GradientBoosting)", fontsize=14)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "shap_feature_importance.png", dpi=200)
    plt.close()
    print(f"    ✓ {OUT_DIR / 'shap_feature_importance.png'}")

    fig, ax = plt.subplots(figsize=(11, 7))
    X_explain_s = X_explain[:, sorted_idx]
    shap_sorted = shap_matrix[:, sorted_idx]

    for fi in range(len(FEATURE_NAMES)):
        feat_vals = X_explain_s[:, fi]
        shap_vals = shap_sorted[:, fi]
        vmin, vmax = feat_vals.min(), feat_vals.max()
        norm_feat = (feat_vals - vmin) / (vmax - vmin + 1e-9)
        colors = plt.cm.coolwarm(norm_feat)
        y_pos = len(FEATURE_NAMES) - fi - 1
        jitter = rng.normal(0, 0.15, len(shap_vals))
        ax.scatter(shap_vals, y_pos + jitter, c=colors, s=8, alpha=0.6, edgecolors="none")

    ax.set_yticks(range(len(FEATURE_NAMES)))
    ax.set_yticklabels(names_sorted[::-1], fontsize=10)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.set_xlabel("SHAP value (impact on P(fraud))", fontsize=12)
    ax.set_title("SHAP Beeswarm — PaySim GraphSAGE", fontsize=14)

    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("Feature value (normalized)", fontsize=10)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "shap_beeswarm.png", dpi=200)
    plt.close()
    print(f"    ✓ {OUT_DIR / 'shap_beeswarm.png'}")

    try:
        plt.figure(figsize=(10, 7))
        shap.summary_plot(
            shap_matrix,
            X_explain,
            feature_names=FEATURE_NAMES,
            show=False,
            max_display=18,
        )
        plt.title("SHAP Summary — PaySim GraphSAGE", fontsize=13)
        plt.tight_layout()
        plt.savefig(OUT_DIR / "shap_summary_native.png", dpi=200, bbox_inches="tight")
        plt.close()
        print(f"    ✓ {OUT_DIR / 'shap_summary_native.png'}")
    except Exception as e:
        print(f"    [WARN] summary_plot: {e}")

    try:
        base_val = explainer.expected_value
        if isinstance(base_val, (list, np.ndarray)):
            base_val = float(base_val[1]) if len(base_val) > 1 else float(base_val[0])
        else:
            base_val = float(base_val)

        for wi in range(min(3, len(exp_fraud))):
            sv_row = shap_matrix[wi]
            explanation = shap.Explanation(
                values=sv_row,
                base_values=base_val,
                data=X_explain[wi],
                feature_names=FEATURE_NAMES,
            )
            fig = plt.figure(figsize=(10, 7))
            shap.plots.waterfall(explanation, show=False, max_display=14)
            plt.title(f"SHAP Waterfall — Fraud node #{wi+1}", fontsize=13)
            plt.tight_layout()
            plt.savefig(OUT_DIR / f"shap_waterfall_fraud_{wi+1}.png", dpi=200, bbox_inches="tight")
            plt.close()
            print(f"    ✓ shap_waterfall_fraud_{wi+1}.png")
    except Exception as e:
        print(f"    [WARN] waterfall: {e}")

    df_shap = pd.DataFrame(shap_matrix, columns=FEATURE_NAMES)
    df_shap.insert(0, "true_label", y_explain)
    df_shap.insert(1, "gnn_pred", y_gnn[explain_idx])
    df_shap.to_csv(OUT_DIR / "shap_values.csv", index=False)
    print(f"    ✓ {OUT_DIR / 'shap_values.csv'}")

    df_imp = pd.DataFrame({
        "feature": [FEATURE_NAMES[i] for i in sorted_idx],
        "mean_abs_shap": mean_abs_shap[sorted_idx],
    })
    df_imp.to_csv(OUT_DIR / "shap_mean_importance.csv", index=False)
    print(f"    ✓ {OUT_DIR / 'shap_mean_importance.csv'}")

    return dict(zip(FEATURE_NAMES, mean_abs_shap))

def main():
    data, model = load_data_and_model()
    shap_imp = run_shap(data, model, n_explain=300)

    print("\n" + "=" * 70)
    print(f"  SHAP-аналіз завершено. Результати: {OUT_DIR}")
    print("=" * 70)

if __name__ == "__main__":
    main()
