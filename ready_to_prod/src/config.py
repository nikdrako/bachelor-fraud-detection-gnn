import torch

class Config:
    RANDOM_SEED = 42
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    PAYSIM_PATH = "dataset1/paysim dataset.csv"
    ELLIPTIC_DIR = "dataset2/elliptic_bitcoin_dataset"
    RESULTS_DIR = "results"
    MODELS_DIR = "saved_models"

    HIDDEN_CHANNELS = 256
    NUM_LAYERS = 3
    DROPOUT = 0.3
    DROP_EDGE_RATE = 0.0
    USE_BATCH_NORM = True
    USE_RESIDUAL = True
    USE_JK = True

    GAT_HEADS = 4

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
    LABEL_SMOOTHING = 0.0

    USE_CLASS_WEIGHTS = False

    USE_AMP = False
    NUM_WORKERS = 0
    PIN_MEMORY = True

    PAYSIM_MAX_SAMPLES = 100_000
    PAYSIM_GRAPH_METHOD = "knn"
    PAYSIM_K_NEIGHBORS = 10

    ELLIPTIC_USE_UNKNOWN = False

    TRAIN_RATIO = 0.70
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15

    OPTIMIZE_THRESHOLD = True

    @classmethod
    def print_config(cls):
        print("=" * 80)
        print("КОНФІГУРАЦІЯ НАВЧАННЯ")
        print("=" * 80)
        for k, v in [
            ("Device", cls.DEVICE), ("Hidden", cls.HIDDEN_CHANNELS),
            ("Layers", cls.NUM_LAYERS), ("Dropout", cls.DROPOUT),
            ("DropEdge", cls.DROP_EDGE_RATE), ("JK", cls.USE_JK),
            ("LR", cls.LEARNING_RATE), ("Epochs", cls.NUM_EPOCHS),
            ("Focal Loss", cls.USE_FOCAL_LOSS),
            ("Threshold opt.", cls.OPTIMIZE_THRESHOLD),
        ]:
            print(f"  {k:20s}: {v}")
        print("=" * 80)
