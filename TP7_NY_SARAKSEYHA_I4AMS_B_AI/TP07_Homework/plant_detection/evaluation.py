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

from .visualization import plot_class_performance


def evaluate_model():
    FINAL_MODEL = MODEL_DIR / "best.pt"

    model = YOLO(str(FINAL_MODEL))

    DEVICE = 0 if torch.cuda.is_available() else "cpu"

    print("Using device:", DEVICE)

    metrics = model.val(
        data=str(PLANT_DIR / "data.yaml"),
        split="test",
        imgsz=640,
        batch=16,
        device=DEVICE,
        plots=True,
        project=str(RESULT_DIR),
        name="test_evaluation",
        exist_ok=True
    )

    evaluation_df = pd.DataFrame({
        "Metric": [
            "Precision",
            "Recall",
            "mAP50",
            "mAP50-95"
        ],
        "Score": [
            metrics.box.mp,
            metrics.box.mr,
            metrics.box.map50,
            metrics.box.map
        ]
    })

    evaluation_df["Percentage (%)"] = (
        evaluation_df["Score"] * 100
    ).round(2)

    display(evaluation_df.round(4))

    evaluation_df.to_csv(
        RESULT_DIR / "test_metrics.csv",
        index=False
    )

    class_results = []

    for i, class_id in enumerate(metrics.box.ap_class_index):

        precision, recall, map50, map5095 = (
            metrics.box.class_result(i)
        )

        class_results.append({
            "Class": model.names[int(class_id)],
            "Precision": precision,
            "Recall": recall,
            "mAP50": map50,
            "mAP50-95": map5095
        })

    class_metrics_df = pd.DataFrame(class_results)

    display(class_metrics_df.round(4))

    class_metrics_df.to_csv(
        RESULT_DIR / "class_metrics.csv",
        index=False
    )
    plot_class_performance(class_metrics_df)
    return metrics, evaluation_df, class_metrics_df


def show_evaluation_plots(metrics=None):
    directory = Path(metrics.save_dir) if metrics is not None else RESULT_DIR / "test_evaluation"
    for stem in ("confusion_matrix", "confusion_matrix_normalized", "BoxPR_curve", "BoxF1_curve", "BoxP_curve", "BoxR_curve"):
        for suffix in (".svg", ".png", ".jpg"):
            file = directory / (stem + suffix)
            if file.is_file():
                display(SVG(filename=str(file)) if suffix == ".svg" else Image.open(file))
                break
        else:
            print(stem, "not found")

