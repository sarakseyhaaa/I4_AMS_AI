import os
import random
import numpy as np
import torch


# ============================================================
# 1. Project directories
# ============================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# Store dataset archives permanently in Google Drive
DATA_DIR = os.path.join(PROJECT_DIR, "data")

# Extract individual dataset images into Colab local storage
LOCAL_DATA_DIR = "/content/data"

# Store full training checkpoints permanently in Google Drive
CHECKPOINT_DIR = os.path.join(PROJECT_DIR, "checkpoints")

# Store experimental results in Google Drive
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")


# ============================================================
# 2. General configuration
# ============================================================

SEED = 42

NUM_CLASSES = 365

BATCH_SIZE = 32

NUM_WORKERS = 0


# ============================================================
# 3. Dataset split
# ============================================================

TRAIN_PER_CLASS = 40

VAL_PER_CLASS = 10

TEST_PER_CLASS = 10


# ============================================================
# 4. Training epochs
# ============================================================

BASELINE_EPOCHS = 30

RESNET_FE_EPOCHS = 30
RESNET_FT_EPOCHS = 30

CONVNEXT_FE_EPOCHS = 30
CONVNEXT_FT_EPOCHS = 30


# ============================================================
# 5. Learning rates
# ============================================================

BASELINE_LR = 0.0001

RESNET_FE_LR = 0.0003
RESNET_FT_LR = 0.000005

CONVNEXT_FE_LR = 0.0003
CONVNEXT_FT_LR = 0.00001


# ============================================================
# 6. Regularization
# ============================================================

WEIGHT_DECAY = 0.05

DROPOUT = 0.5

LABEL_SMOOTHING = 0.1


# ============================================================
# 7. Data augmentation
# ============================================================

CROP_SCALE = (0.6, 1.0)

ROTATION_DEGREES = 10

COLOR_BRIGHTNESS = 0.3
COLOR_CONTRAST = 0.3
COLOR_SATURATION = 0.3

RANDOM_ERASING_PROB = 0.2


# ============================================================
# 8. Early stopping
# ============================================================

PATIENCE = 5

MIN_DELTA = 0.001


# ============================================================
# 9. Learning rate scheduler
# ============================================================

LR_FACTOR = 0.5

LR_PATIENCE = 2

MIN_LR = 0.000001


# ============================================================
# 10. Device configuration
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 11. Create required directories
# ============================================================

os.makedirs(DATA_DIR, exist_ok=True)

os.makedirs(LOCAL_DATA_DIR, exist_ok=True)

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 12. Random seed
# ============================================================

def set_seed(seed=SEED):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)