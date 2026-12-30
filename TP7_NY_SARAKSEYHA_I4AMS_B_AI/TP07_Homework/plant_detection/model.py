from pathlib import Path
import random
import shutil
import subprocess
from collections import Counter
import yaml
import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt
import torch
from PIL import Image
from ultralytics import YOLO
from IPython.display import display, SVG, Video
from .config import *


def prepare_pretrained():
    if not PRETRAINED_MODEL.exists():
        pretrained = YOLO("yolo11n.pt")
        shutil.copy2(pretrained.ckpt_path, PRETRAINED_MODEL)
    print("Pretrained model:", PRETRAINED_MODEL)
    return PRETRAINED_MODEL


def train_model(issues):
    history_file = TRAIN_DIR / "results.csv"
    if BEST_MODEL.is_file() and history_file.is_file() and len(pd.read_csv(history_file)) >= 50:
        print("Completed training found; reusing saved model.")
        return YOLO(str(BEST_MODEL))
    if TRAIN_DIR.exists():
        raise RuntimeError("Incomplete training folder exists. Preserve or resume it before starting a new run.")
    if issues:
        raise ValueError(f"Dataset has {len(issues)} annotation issues.")
    for split in ("train", "valid", "test"):
        folder = PLANT_DIR / split / "images"
        if not folder.is_dir() or not any(p.suffix.lower() in extensions for p in folder.iterdir()):
            raise ValueError(f"Missing or empty {split} split")
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU for new training. Saved models can run on CPU.")
    prepare_pretrained()
    model = YOLO(str(PRETRAINED_MODEL))
    model.train(data=str(PLANT_DIR / "data.yaml"), epochs=50, imgsz=640,
                batch=16, device=0, optimizer="auto", patience=0, seed=42,
                project=str(RESULT_DIR), name="plant_training", exist_ok=False,
                save=True, save_period=-1, plots=True)
    return YOLO(str(BEST_MODEL))


def verify_model():
    # Verify saved files
    required_files = [
        BEST_MODEL,
        LAST_MODEL,
        TRAIN_DIR / "results.csv",
        next((p for p in (TRAIN_DIR / "results.png", TRAIN_DIR / "results.svg") if p.exists()), TRAIN_DIR / "results.png"),
        TRAIN_DIR / "args.yaml"
    ]

    for file in required_files:

        if file.exists():
            size = file.stat().st_size / (1024 ** 2)
            print(f"True {file.name}: {size:.2f} MB")

        else:
            print(f"Fail {file.name}: Not found")

    # Verify training configuration
    history = pd.read_csv(TRAIN_DIR / "results.csv")
    history.columns = history.columns.str.strip()

    training_config = yaml.safe_load(
        (TRAIN_DIR / "args.yaml").read_text()
    )

    print("Completed epochs:", len(history))
    print("Configured epochs:", training_config["epochs"])
    print("Batch size:", training_config["batch"])
    print("Image size:", training_config["imgsz"])
    print("Patience:", training_config["patience"])

    print(
        "Early stopping disabled:",
        training_config["patience"] == 0
    )

    # Load the trained model
    model = YOLO(str(BEST_MODEL))

    print("Model loaded successfully.")
    print("Number of classes:", len(model.names))
    print("Plant classes:")

    for class_id, name in model.names.items():
        print(f"Class {class_id}: {name}")

    # Preserve the best model
    FINAL_MODEL = MODEL_DIR / "best.pt"

    shutil.copy2(BEST_MODEL, FINAL_MODEL)

    print("Final model saved.")
    print("Location:", FINAL_MODEL)
    print("Size:", round(
        FINAL_MODEL.stat().st_size / (1024 ** 2), 2
    ), "MB")
    return FINAL_MODEL

