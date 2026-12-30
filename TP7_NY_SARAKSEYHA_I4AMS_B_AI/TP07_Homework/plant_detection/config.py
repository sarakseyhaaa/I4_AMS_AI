from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "datasets"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"
PLANT_DIR = DATASET_DIR / "plant_detection"
TRAIN_DIR = RESULT_DIR / "plant_training"
PRETRAINED_MODEL = MODEL_DIR / "yolo11n.pt"
BEST_MODEL = TRAIN_DIR / "weights" / "best.pt"
LAST_MODEL = TRAIN_DIR / "weights" / "last.pt"
FINAL_MODEL = MODEL_DIR / "best.pt"
extensions = {".jpg", ".jpeg", ".png"}
DEVICE = 0 if torch.cuda.is_available() else "cpu"

def setup():
    for folder in (DATASET_DIR, MODEL_DIR, RESULT_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    print("Project:", BASE_DIR, "| Device:", DEVICE)

