import sys
import os
import time
import random
from pathlib import Path

import torch
import numpy as np

if sys.platform == "win32":
    os.system("chcp 65001 >nul 2>&1")
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.config import Config
from src.data.paysim_loader import PaySimDataset
from src.models.gnn_models import get_model, count_parameters
from src.utils.trainer import Trainer
from src.utils.evaluation import (
    plot_training_history,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_precision_recall_curve,
    print_classification_report,
)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def main():
    set_seed(Config.RANDOM_SEED)
    Config.print_config()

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
    print(f"GraphSAGE parameters: {count_parameters(model):,}")

    t0 = time.time()
    trainer = Trainer(model, data, Config.DEVICE, Config)
    history = trainer.train(verbose=True)
    elapsed = time.time() - t0

    metrics = trainer.test()
    print(f"\n{'='*60}")
    print(f"  GraphSAGE on PaySim — Test Results")
    print(f"{'='*60}")
    for k in ("accuracy", "precision", "recall", "f1", "f1_macro", "f1_weighted", "auc"):
        if k in metrics:
            print(f"    {k:15s}: {metrics[k]:.4f}")
    print(f"    {'time':15s}: {elapsed:.1f}s")

    out = Path(__file__).parent
    (out / "model").mkdir(parents=True, exist_ok=True)
    trainer.save_model(out / "model" / "best_paysim_graphsage.pth")

    res_dir = out / "results"
    res_dir.mkdir(exist_ok=True)
    plot_training_history(history, save_path=res_dir / "history.png")
    plot_confusion_matrix(model, data, data.test_mask, class_names=["Normal", "Fraud"],
                          device=Config.DEVICE, save_path=res_dir / "confusion_matrix.png")
    plot_roc_curve(model, data, data.test_mask, device=Config.DEVICE, save_path=res_dir / "roc.png")
    plot_precision_recall_curve(model, data, data.test_mask, device=Config.DEVICE, save_path=res_dir / "pr.png")
    print_classification_report(model, data, data.test_mask, class_names=["Normal", "Fraud"], device=Config.DEVICE)

    print(f"\nГотово! Модель збережено в {out / 'model'}")

if __name__ == "__main__":
    main()
