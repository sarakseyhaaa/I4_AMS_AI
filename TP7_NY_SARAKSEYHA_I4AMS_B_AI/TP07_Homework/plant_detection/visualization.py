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


def plot_training():
    # Load traning history
    history = pd.read_csv(TRAIN_DIR / "results.csv")
    history.columns = history.columns.str.strip()

    print("Completed epochs:", len(history))
    print("Available metrics:", len(history.columns))

    display(history.head())
    display(history.tail())

    # plot training and validation losses
    loss_types = ["box_loss", "cls_loss", "dfl_loss"]

    titles = [
        "Bounding Box Loss",
        "Classification Loss",
        "Distribution Focal Loss"
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, loss, title in zip(axes, loss_types, titles):

        ax.plot(
            history["epoch"],
            history[f"train/{loss}"],
            label="Training Loss",
            color="#2563EB",
            linewidth=2
        )

        ax.plot(
            history["epoch"],
            history[f"val/{loss}"],
            label="Validation Loss",
            color="#F59E0B",
            linewidth=2
        )

        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.suptitle(
        "Plant Detection — Training and Validation Losses",
        fontsize=18,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "training_validation_losses.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    # Plot performance metrics
    metric_columns = {
        "metrics/precision(B)": "Precision",
        "metrics/recall(B)": "Recall",
        "metrics/mAP50(B)": "mAP50",
        "metrics/mAP50-95(B)": "mAP50-95"
    }

    colors = ["#2563EB", "#16A34A", "#F59E0B", "#9333EA"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    for ax, (column, title), color in zip(
        axes.flat, metric_columns.items(), colors
    ):

        ax.plot(
            history["epoch"],
            history[column],
            color=color,
            linewidth=2
        )

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)

    plt.suptitle(
        "Plant Detection — Model Performance",
        fontsize=18,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "training_metrics.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    for filename in [
        "training_validation_losses.png",
        "training_metrics.png"
    ]:

        file = RESULT_DIR / filename

        if file.exists():
            print(f"True{filename} saved successfully.")
        else:
            print(f"Fail{filename} not found.")
    return history


def plot_class_performance(class_metrics_df):
    ax = class_metrics_df.set_index("Class").plot(
        kind="bar",
        figsize=(15, 6),
        color=[
            "#2563EB",
            "#16A34A",
            "#F59E0B",
            "#9333EA"
        ],
        width=0.8
    )

    plt.title(
        "Plant Detection — Performance by Class",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Plant Classes")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.legend(loc="upper right")
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "class_performance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

