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

from roboflow import Roboflow
from getpass import getpass


def download_dataset():
    if (PLANT_DIR / "data.yaml").exists():
        print("Dataset already downloaded.")

    else:
        rf = Roboflow(
            api_key=getpass("Enter Roboflow API key: ")
        )

        project = rf.workspace("sk-7xeow").project(
            "plant-detection-em72z"
        )

        dataset = project.version(1).download(
            "yolov11",
            location=str(PLANT_DIR),
            overwrite=True
        )

    print("Dataset location:", PLANT_DIR)


def inspect_dataset():
    yaml_path = PLANT_DIR / "data.yaml"

    with open(yaml_path, "r") as f:
        config = yaml.safe_load(f)

    print("Number of classes:", config["nc"])
    print("Class names:", config["names"])

    print("\nDataset configuration:")
    print(yaml_path.read_text())

    extensions = {".jpg", ".jpeg", ".png"}

    for split in ["train", "valid", "test"]:

        image_dir = PLANT_DIR / split / "images"
        label_dir = PLANT_DIR / split / "labels"

        if image_dir.exists():
            images = [
                p for p in image_dir.iterdir()
                if p.suffix.lower() in extensions
            ]

            labels = list(label_dir.glob("*.txt"))

            print(f"{split}: {len(images)} images, "
                  f"{len(labels)} labels")
        else:
            print(f"{split}: Not available")
    return config


def analyze_dataset(config):
    # Analyze class distributions
    class_names = config["names"]

    if isinstance(class_names, list):
        class_names = dict(enumerate(class_names))
    else:
        class_names = {
            int(k): v for k, v in class_names.items()
        }

    distribution = {}

    for split in ["train", "valid", "test"]:

        counts = Counter()

        label_dir = PLANT_DIR / split / "labels"

        if label_dir.exists():
            for label_file in label_dir.glob("*.txt"):

                for line in label_file.read_text().splitlines():

                    parts = line.split()

                    if parts:
                        class_id = int(parts[0])
                        counts[class_id] += 1

        distribution[split] = {
            name: counts[class_id]
            for class_id, name in class_names.items()
        }

    class_df = pd.DataFrame(distribution).fillna(0).astype(int)

    class_df["Total"] = class_df.sum(axis=1)

    display(class_df)

    # Plot class distribution
    ax = class_df[["train", "valid", "test"]].plot(
        kind="bar",
        figsize=(14, 6),
        color=["#2563EB", "#F59E0B", "#16A34A"],
        width=0.8,
        edgecolor="black"
    )

    plt.title(
        "Plant Dataset — Class Distribution",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Plant Classes", fontsize=12)
    plt.ylabel("Number of Annotated Objects", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.legend(["Training", "Validation", "Testing"])
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "class_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    # Analyze class imbalance
    total_objects = class_df["Total"].sum()

    class_df["Percentage (%)"] = (
        class_df["Total"] / total_objects * 100
    ).round(2)

    display(class_df)

    print("Total annotated objects:", total_objects)

    print("Most represented class:",
          class_df["Total"].idxmax())

    print("Least represented class:",
          class_df["Total"].idxmin())

    class_df.to_csv(
        RESULT_DIR / "class_distribution.csv"
    )
    return class_names, class_df


# Create bounding box visualization function
def draw_annotations(image_path, class_names):

    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    h, w = image.shape[:2]

    label_path = (
        PLANT_DIR / "train" / "labels" /
        f"{image_path.stem}.txt"
    )

    if label_path.exists():

        for line in label_path.read_text().splitlines():

            parts = line.split()

            if len(parts) != 5:
                continue

            class_id = int(parts[0])

            xc, yc, bw, bh = map(float, parts[1:])

            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)

            color = (0, 200, 0)

            cv2.rectangle(
                image, (x1, y1), (x2, y2), color, 2
            )

            cv2.putText(
                image,
                class_names[class_id],
                (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    return image


def show_samples(class_names):
    # Display nine random training images
    TRAIN_IMAGES = PLANT_DIR / "train" / "images"

    images = sorted([
        p for p in TRAIN_IMAGES.iterdir()
        if p.suffix.lower() in extensions
    ])

    random.seed(42)

    samples = random.sample(images, min(9, len(images)))

    fig, axes = plt.subplots(3, 3, figsize=(15, 15))

    for ax in axes.flat:
        ax.axis("off")

    for ax, image_path in zip(axes.flat, samples):

        annotated_image = draw_annotations(image_path, class_names)

        ax.imshow(annotated_image)
        ax.set_title(image_path.name[:25], fontsize=10)

    plt.suptitle(
        "Plant Detection Dataset — Ground Truth Annotations",
        fontsize=18,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "dataset_samples.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    # Check annotation format
    annotation_formats = Counter()

    for label_file in (PLANT_DIR / "train" / "labels").glob("*.txt"):

        for line in label_file.read_text().splitlines():

            if line.strip():
                annotation_formats[len(line.split())] += 1

    for values, count in sorted(annotation_formats.items()):
        print(f"{values} values per annotation: {count} objects")


def validate_dataset(class_names):
    # Validate images and annotations
    issues = []

    for split in ["train", "valid", "test"]:

        image_dir = PLANT_DIR / split / "images"
        label_dir = PLANT_DIR / split / "labels"

        if not image_dir.exists():
            print(f"{split}: Not available")
            continue

        images = [
            p for p in image_dir.iterdir()
            if p.suffix.lower() in extensions
        ]

        for image in images:

            label = label_dir / f"{image.stem}.txt"

            if not label.exists():
                issues.append(f"Missing label: {image.name}")
                continue

            for line in label.read_text().splitlines():

                parts = line.split()

                if not parts:
                    continue

                if len(parts) != 5:
                    issues.append(f"Invalid format: {label.name}")
                    continue

                class_id = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])

                if class_id not in class_names:
                    issues.append(f"Invalid class: {label.name}")

                if not (
                    0 <= xc <= 1 and
                    0 <= yc <= 1 and
                    0 < w <= 1 and
                    0 < h <= 1
                ):
                    issues.append(f"Invalid coordinates: {label.name}")

        print(f"{split}: {len(images)} images checked")

    print("\nTotal issues:", len(issues))

    if not issues:
        print("Dataset validation passed.")
    else:
        for issue in issues[:10]:
            print(issue)
    return issues


def configure_yaml():
    # Configure dataset YAML
    yaml_path = PLANT_DIR / "data.yaml"

    config = yaml.safe_load(yaml_path.read_text())

    config["path"] = str(PLANT_DIR)
    config["train"] = "train/images"
    config["val"] = "valid/images"

    if (PLANT_DIR / "test" / "images").exists():
        config["test"] = "test/images"
    else:
        config.pop("test", None)
        print("Warning: Test dataset is missing.")

    with open(yaml_path, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    print(yaml_path.read_text())
    return yaml_path

