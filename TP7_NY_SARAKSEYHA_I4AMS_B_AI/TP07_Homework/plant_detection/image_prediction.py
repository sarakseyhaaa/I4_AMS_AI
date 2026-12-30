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

from google.colab import files


def predict_test_images():
    TEST_DIR = PLANT_DIR / "test" / "images"

    test_images = sorted([
        p for p in TEST_DIR.iterdir()
        if p.suffix.lower() in extensions
    ])

    random.seed(42)

    selected_images = random.sample(
        test_images,
        min(9, len(test_images))
    )

    print("Available test images:", len(test_images))
    print("Selected images:", len(selected_images))

    FINAL_MODEL = MODEL_DIR / "best.pt"

    model = YOLO(str(FINAL_MODEL))

    predictions = model.predict(
        source=[str(p) for p in selected_images],
        conf=0.25,
        imgsz=640,
        device=0 if torch.cuda.is_available() else "cpu",
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(RESULT_DIR),
        name="test_predictions",
        exist_ok=True
    )

    fig, axes = plt.subplots(3, 3, figsize=(18, 18))

    for ax in axes.flat:
        ax.axis("off")

    for ax, result in zip(axes.flat, predictions):

        image = result.plot()
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        ax.imshow(image)
        ax.set_title(
            f"Detected: {len(result.boxes)} objects",
            fontsize=12
        )

    plt.suptitle(
        "Plant Detection — Prediction Results",
        fontsize=20,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "plant_predictions.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    records = []

    for result in predictions:

        for box in result.boxes:

            class_id = int(box.cls.item())

            records.append({
                "Image": Path(result.path).name,
                "Class": model.names[class_id],
                "Confidence": float(box.conf.item())
            })

    prediction_df = pd.DataFrame(
        records,
        columns=["Image", "Class", "Confidence"]
    )

    display(prediction_df.round(4))

    prediction_df.to_csv(
        RESULT_DIR / "prediction_details.csv",
        index=False
    )

    print("Total detected objects:", len(prediction_df))

    plant_counts = prediction_df["Class"].value_counts()

    display(plant_counts.to_frame("Detected Objects"))

    if not plant_counts.empty:

        plant_counts.plot(
            kind="bar",
            figsize=(12, 5),
            color="#16A34A",
            edgecolor="black"
        )

        plt.title(
            "Detected Plants by Class",
            fontsize=16,
            fontweight="bold"
        )

        plt.xlabel("Plant Class")
        plt.ylabel("Number of Detected Objects")
        plt.xticks(rotation=45, ha="right")
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            RESULT_DIR / "detected_plant_counts.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()
    else:
        print("No plants detected.")
    return prediction_df


def upload_images():
    REAL_IMAGES_DIR = DATASET_DIR / "real_world_images"
    REAL_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    print("Please upload your plant images:")

    uploaded = files.upload()

    uploaded_paths = []

    for filename, content in uploaded.items():

        image_path = REAL_IMAGES_DIR / Path(filename).name

        if image_path.suffix.lower() in extensions:

            image_path.write_bytes(content)
            uploaded_paths.append(image_path)

            print(f"Saved: {image_path.name}")

        else:
            print(f"Unsupported file: {filename}")

    print("\nTotal uploaded images:", len(uploaded_paths))
    return uploaded_paths


def predict_real_images(uploaded_paths, conf=0.25, imgsz=640):
    # Detect plantes and display results
    model = YOLO(str(MODEL_DIR / "best.pt"))

    if uploaded_paths:

        real_predictions = model.predict(
          source=[str(p) for p in uploaded_paths],
          conf=conf,
          imgsz=imgsz,
          device=0 if torch.cuda.is_available() else "cpu",
          save=True,
          save_txt=True,
          save_conf=True,
          project=str(RESULT_DIR),
          name="real_world_predictions",
          exist_ok=True
      )

        for result in real_predictions:

            original = result.orig_img
            original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

            detected = result.plot()
            detected = cv2.cvtColor(detected, cv2.COLOR_BGR2RGB)

            fig, axes = plt.subplots(1, 2, figsize=(16, 7))

            axes[0].imshow(original)
            axes[0].set_title("Original Image")
            axes[0].axis("off")

            axes[1].imshow(detected)
            axes[1].set_title(
                f"Prediction — {len(result.boxes)} objects detected"
            )
            axes[1].axis("off")

            plt.tight_layout()
            plt.show()

            print("Image:", Path(result.path).name)
            print("Total detected objects:", len(result.boxes))

            counts = Counter(
                model.names[int(box.cls.item())]
                for box in result.boxes
            )

            for name, count in counts.items():
                print(f"{name}: {count}")

            print("-" * 50)

    else:
        print("No valid images uploaded.")

