import sys
import os
import time
import random
import json
import argparse
import warnings
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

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

from config import TemporalConfig as Cfg
from data.temporal_elliptic import TemporalEllipticDataset
from data.temporal_paysim import TemporalPaySimDataset
from models.evolve_gcn import EvolveGCN_H, EvolveGCN_O
from models.tgat import TGAT
from models.tgn import TGN
from trainer import TemporalTrainer, print_metrics

def set_seed(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def run_elliptic_temporal(model_name: str, save_dir: Path):
    print("\n" + "=" * 70)
    print(f"  ELLIPTIC BITCOIN — {model_name} (Temporal)")
    print("=" * 70)

    set_seed(Cfg.RANDOM_SEED)

    ds = TemporalEllipticDataset(WORKSPACE / Cfg.ELLIPTIC_DIR)
    train_snaps, val_snaps, test_snaps = ds.prepare_temporal_snapshots(
        train_steps=Cfg.ELLIPTIC_TRAIN_STEPS,
        val_steps=Cfg.ELLIPTIC_VAL_STEPS,
        test_steps=Cfg.ELLIPTIC_TEST_STEPS,
        add_temporal_features=True,
    )

    if not train_snaps:
        print("  ПОМИЛКА: немає даних для навчання!")
        return None

    in_channels = train_snaps[0].data.num_features
    print(f"  Input features: {in_channels}")

    model = _create_model(model_name, in_channels)
    print(f"  Параметрів: {count_parameters(model):,}")

    trainer = TemporalTrainer(
        model=model,
        model_type=model_name,
        device=Cfg.DEVICE,
        lr=Cfg.LEARNING_RATE,
        weight_decay=Cfg.WEIGHT_DECAY,
        use_focal_loss=Cfg.USE_FOCAL_LOSS,
        focal_gamma=Cfg.FOCAL_LOSS_GAMMA,
        focal_alpha=Cfg.FOCAL_LOSS_ALPHA,
        grad_clip=Cfg.GRAD_CLIP,
        scheduler_type=Cfg.SCHEDULER,
        t_max=Cfg.COSINE_T_MAX,
        eta_min=Cfg.COSINE_ETA_MIN,
    )

    results = _train_and_evaluate(
        trainer, train_snaps, val_snaps, test_snaps,
        num_epochs=Cfg.NUM_EPOCHS,
        patience=Cfg.EARLY_STOPPING_PATIENCE,
        save_dir=save_dir,
        dataset_name="elliptic",
        model_name=model_name,
    )

    return results

def run_paysim_temporal(model_name: str, save_dir: Path):
    print("\n" + "=" * 70)
    print(f"  PAYSIM — {model_name} (Temporal)")
    print("=" * 70)

    set_seed(Cfg.RANDOM_SEED)

    ds = TemporalPaySimDataset(
        WORKSPACE / Cfg.PAYSIM_PATH,
        max_samples=Cfg.PAYSIM_MAX_SAMPLES,
    )
    train_snaps, val_snaps, test_snaps = ds.prepare_temporal_snapshots(
        window_size=Cfg.PAYSIM_WINDOW_SIZE,
        k_neighbors=Cfg.PAYSIM_K_NEIGHBORS,
        train_ratio=Cfg.PAYSIM_TRAIN_RATIO,
        val_ratio=Cfg.PAYSIM_VAL_RATIO,
    )

    if not train_snaps:
        print("  ПОМИЛКА: немає даних для навчання!")
        return None

    in_channels = train_snaps[0].data.num_features
    print(f"  Input features: {in_channels}")

    model = _create_model(model_name, in_channels)
    print(f"  Параметрів: {count_parameters(model):,}")

    trainer = TemporalTrainer(
        model=model,
        model_type=model_name,
        device=Cfg.DEVICE,
        lr=Cfg.LEARNING_RATE,
        weight_decay=Cfg.WEIGHT_DECAY,
        use_focal_loss=Cfg.USE_FOCAL_LOSS,
        focal_gamma=Cfg.FOCAL_LOSS_GAMMA,
        focal_alpha=Cfg.FOCAL_LOSS_ALPHA,
        grad_clip=Cfg.GRAD_CLIP,
        scheduler_type=Cfg.SCHEDULER,
        t_max=Cfg.COSINE_T_MAX,
        eta_min=Cfg.COSINE_ETA_MIN,
    )

    results = _train_and_evaluate(
        trainer, train_snaps, val_snaps, test_snaps,
        num_epochs=Cfg.NUM_EPOCHS,
        patience=Cfg.EARLY_STOPPING_PATIENCE,
        save_dir=save_dir,
        dataset_name="paysim",
        model_name=model_name,
    )

    return results

def _create_model(model_name: str, in_channels: int):
    backbone_kw = dict(
        in_channels=in_channels,
        hidden_channels=Cfg.HIDDEN_CHANNELS,
        out_channels=Cfg.NUM_CLASSES,
        num_layers=Cfg.NUM_LAYERS,
        dropout=Cfg.DROPOUT,
        use_jk=Cfg.USE_JK,
        use_batch_norm=Cfg.USE_BATCH_NORM,
        use_residual=Cfg.USE_RESIDUAL,
    )

    if model_name == "EvolveGCN_H":
        return EvolveGCN_H(**backbone_kw)
    elif model_name == "EvolveGCN_O":
        return EvolveGCN_O(**backbone_kw)
    elif model_name == "TGAT":
        return TGAT(
            **backbone_kw,
            time_dim=Cfg.TIME_ENCODING_DIM,
            heads=Cfg.TGAT_HEADS,
        )
    elif model_name == "TGN":
        return TGN(
            **backbone_kw,
            memory_dim=Cfg.MEMORY_DIM,
            message_dim=Cfg.MESSAGE_DIM,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}. "
                         f"Available: EvolveGCN_H, EvolveGCN_O, TGAT, TGN")

def _train_and_evaluate(
    trainer: TemporalTrainer,
    train_snaps, val_snaps, test_snaps,
    num_epochs: int,
    patience: int,
    save_dir: Path,
    dataset_name: str,
    model_name: str,
):
    save_dir.mkdir(parents=True, exist_ok=True)

    best_val_f1 = 0.0
    best_epoch = 0
    patience_counter = 0
    best_state = None
    history = {"train_loss": [], "train_acc": [], "val_f1": [], "val_auc": []}

    start_time = time.time()
    print(f"\n  Навчання {model_name} на {dataset_name} ({num_epochs} epochs)...")
    print(f"  {'Epoch':>6s}  {'Loss':>8s}  {'Acc':>8s}  {'Val_F1':>8s}  "
          f"{'Val_AUC':>8s}  {'Best':>6s}")
    print(f"  {'-'*52}")

    for epoch in range(1, num_epochs + 1):
        train_metrics = trainer.train_epoch(train_snaps)

        val_metrics = trainer.evaluate(train_snaps, val_snaps, optimize_threshold=True)

        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["val_f1"].append(val_metrics.get("f1", 0))
        history["val_auc"].append(val_metrics.get("auc_roc", 0))

        val_f1 = val_metrics.get("f1", 0)
        is_best = val_f1 > best_val_f1

        if is_best:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            best_state = {k: v.clone() for k, v in trainer.model.state_dict().items()}
        else:
            patience_counter += 1

        if epoch % 10 == 0 or epoch <= 5 or is_best:
            marker = " *" if is_best else ""
            print(f"  {epoch:>6d}  {train_metrics['loss']:>8.4f}  "
                  f"{train_metrics['accuracy']:>8.4f}  {val_f1:>8.4f}  "
                  f"{val_metrics.get('auc_roc', 0):>8.4f}  "
                  f"{'best' if is_best else ''}")

        if patience_counter >= patience:
            print(f"\n  Early stopping at epoch {epoch} (patience={patience})")
            break

    elapsed = time.time() - start_time
    print(f"\n  Навчання завершено за {elapsed:.1f}s. Best epoch: {best_epoch}")

    if best_state:
        trainer.model.load_state_dict(best_state)

    test_metrics = trainer.evaluate(
        train_snaps, test_snaps,
        optimize_threshold=Cfg.OPTIMIZE_THRESHOLD,
    )
    test_metrics["best_epoch"] = best_epoch
    test_metrics["train_time_sec"] = elapsed

    print_metrics(test_metrics, f"{model_name} on {dataset_name} — TEST RESULTS")

    results_path = save_dir / f"{dataset_name}_{model_name}_results.json"
    with open(results_path, "w") as f:
        json.dump(test_metrics, f, indent=2, default=str)
    print(f"\n  Результати збережено: {results_path}")

    model_path = save_dir / f"{dataset_name}_{model_name}_model.pth"
    torch.save({
        "model_state_dict": trainer.model.state_dict(),
        "model_type": model_name,
        "best_epoch": best_epoch,
        "test_metrics": test_metrics,
    }, model_path)
    print(f"  Модель збережено: {model_path}")

    _plot_history(history, save_dir, dataset_name, model_name)

    return test_metrics

def _plot_history(history, save_dir, dataset_name, model_name):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], 'b-', label='Train Loss')
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"{model_name} — Training Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], 'g-', label='Train Acc')
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title(f"{model_name} — Training Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, history["val_f1"], 'r-', label='Val F1')
    axes[2].plot(epochs, history["val_auc"], 'm--', label='Val AUC-ROC')
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Score")
    axes[2].set_title(f"{model_name} — Validation Metrics")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / f"{dataset_name}_{model_name}_training.png", dpi=150)
    plt.close()

def print_comparison(all_results: dict):
    print("\n" + "=" * 90)
    print("  ПОРІВНЯННЯ ТЕМПОРАЛЬНИХ GNN МОДЕЛЕЙ")
    print("=" * 90)
    print(f"  {'Dataset':<12s} {'Model':<15s} {'F1':>8s} {'AUC-ROC':>8s} "
          f"{'Precision':>10s} {'Recall':>8s} {'MCC':>8s} {'Time(s)':>8s}")
    print(f"  {'-'*80}")

    for key, metrics in sorted(all_results.items()):
        ds, model = key
        if metrics:
            print(f"  {ds:<12s} {model:<15s} "
                  f"{metrics.get('f1', 0):>8.4f} "
                  f"{metrics.get('auc_roc', 0):>8.4f} "
                  f"{metrics.get('precision', 0):>10.4f} "
                  f"{metrics.get('recall', 0):>8.4f} "
                  f"{metrics.get('mcc', 0):>8.4f} "
                  f"{metrics.get('train_time_sec', 0):>8.1f}")
    print("=" * 90)

def main():
    parser = argparse.ArgumentParser(
        description="Temporal GNN для Fraud Detection"
    )
    parser.add_argument(
        "--model", type=str, default=None,
        choices=["EvolveGCN_H", "EvolveGCN_O", "TGAT", "TGN"],
        help="Модель для запуску (default: всі)"
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        choices=["elliptic", "paysim"],
        help="Датасет (default: всі)"
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="Кількість епох (override config)"
    )
    args = parser.parse_args()

    if args.epochs:
        Cfg.NUM_EPOCHS = args.epochs
        Cfg.COSINE_T_MAX = args.epochs

    Cfg.summary()

    models = [args.model] if args.model else ["EvolveGCN_H", "TGAT", "TGN"]
    datasets = [args.dataset] if args.dataset else ["elliptic", "paysim"]

    save_dir = PROJ_ROOT / Cfg.RESULTS_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for dataset in datasets:
        for model_name in models:
            try:
                if dataset == "elliptic":
                    metrics = run_elliptic_temporal(model_name, save_dir)
                elif dataset == "paysim":
                    metrics = run_paysim_temporal(model_name, save_dir)
                else:
                    continue

                all_results[(dataset, model_name)] = metrics

            except Exception as e:
                print(f"\n  ПОМИЛКА: {dataset} + {model_name}: {e}")
                import traceback
                traceback.print_exc()
                all_results[(dataset, model_name)] = None

    if len(all_results) > 1:
        print_comparison(all_results)

    summary_path = save_dir / "temporal_comparison.json"
    summary = {}
    for (ds, model), metrics in all_results.items():
        key = f"{ds}_{model}"
        summary[key] = metrics
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Зведені результати: {summary_path}")

    print("\n  Готово!")

if __name__ == "__main__":
    main()
