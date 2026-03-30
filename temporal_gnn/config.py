import torch

class TemporalConfig:
    RANDOM_SEED = 42
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    PAYSIM_PATH = "dataset1/paysim dataset.csv"
    ELLIPTIC_DIR = "dataset2/elliptic_bitcoin_dataset"
    RESULTS_DIR = "results"

    ELLIPTIC_TRAIN_STEPS = (1, 34)
    ELLIPTIC_VAL_STEPS = (35, 42)
    ELLIPTIC_TEST_STEPS = (43, 49)

    PAYSIM_MAX_SAMPLES = 100_000
    PAYSIM_WINDOW_SIZE = 30
    PAYSIM_TRAIN_RATIO = 0.70
    PAYSIM_VAL_RATIO = 0.15
    PAYSIM_K_NEIGHBORS = 10

    HIDDEN_CHANNELS = 256
    NUM_LAYERS = 3
    DROPOUT = 0.3
    NUM_CLASSES = 2
    USE_JK = True
    USE_BATCH_NORM = True
    USE_RESIDUAL = True

    TGAT_HEADS = 4
    TIME_ENCODING_DIM = 16

    MEMORY_DIM = 128
    MESSAGE_DIM = 128

    LEARNING_RATE = 0.01
    WEIGHT_DECAY = 5e-4
    NUM_EPOCHS = 500
    EARLY_STOPPING_PATIENCE = 100
    GRAD_CLIP = 1.0

    SCHEDULER = "cosine"
    COSINE_T_MAX = 500
    COSINE_ETA_MIN = 1e-5

    USE_FOCAL_LOSS = False
    FOCAL_LOSS_GAMMA = 2.0
    FOCAL_LOSS_ALPHA = 0.75

    OPTIMIZE_THRESHOLD = True

    @classmethod
    def summary(cls):
        print("=" * 70)
        print("  TEMPORAL GNN — КОНФІГУРАЦІЯ (aligned with original)")
        print("=" * 70)
        for k, v in [
            ("Device", cls.DEVICE),
            ("Hidden", cls.HIDDEN_CHANNELS),
            ("Layers", cls.NUM_LAYERS),
            ("JK / BN / Res", f"{cls.USE_JK} / {cls.USE_BATCH_NORM} / {cls.USE_RESIDUAL}"),
            ("Dropout", cls.DROPOUT),
            ("LR", cls.LEARNING_RATE),
            ("Epochs / Patience", f"{cls.NUM_EPOCHS} / {cls.EARLY_STOPPING_PATIENCE}"),
            ("Elliptic split", f"train={cls.ELLIPTIC_TRAIN_STEPS}, "
             f"val={cls.ELLIPTIC_VAL_STEPS}, test={cls.ELLIPTIC_TEST_STEPS}"),
            ("PaySim window", cls.PAYSIM_WINDOW_SIZE),
            ("Time enc dim", cls.TIME_ENCODING_DIM),
            ("TGN memory dim", cls.MEMORY_DIM),
            ("Focal Loss", cls.USE_FOCAL_LOSS),
        ]:
            print(f"  {str(k):30s}: {v}")
        print("=" * 70)
