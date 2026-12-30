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
from uuid import uuid4


def upload_videos():
    VIDEO_DIR = DATASET_DIR / "real_world_videos"
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    print("Please upload a plant video:")

    uploaded_videos = files.upload()

    video_paths = []

    for filename, content in uploaded_videos.items():

        video_path = VIDEO_DIR / Path(filename).name

        if video_path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:

            video_path.write_bytes(content)
            video_paths.append(video_path)

            print(f"Video saved: {video_path.name}")

        else:
            print(f"Unsupported format: {filename}")
    return video_paths


def predict_videos(video_paths, conf=0.25, imgsz=640):
    if not video_paths:
        print("No videos uploaded. Run upload first.")
        return []
    model = YOLO(str(FINAL_MODEL))
    outputs = []
    for video_path in video_paths:
        run_name = "video_" + uuid4().hex[:8]
        predictions = model.predict(source=str(video_path), conf=conf, iou=0.45,
            imgsz=imgsz, device=DEVICE, save=True, stream=True,
            project=str(RESULT_DIR / "video_predictions"), name=run_name,
            exist_ok=False, verbose=False)
        frame_count = 0
        for result in predictions:
            frame_count += 1
            if frame_count % 100 == 0:
                print(f"Processed {frame_count} frames")
        folder = RESULT_DIR / "video_predictions" / run_name
        outputs.extend(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in {".avi", ".mp4", ".mov", ".mkv"})
        print(video_path.name, "frames:", frame_count)
    return outputs


def play_videos(output_videos):
    if not output_videos:
        print("No processed videos found.")
    for output_video in output_videos:
        playable_video = output_video.with_name(output_video.stem + "_playable.mp4")
        proc = subprocess.run(["ffmpeg", "-y", "-i", str(output_video), "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(playable_video)],
            capture_output=True, text=True)
        if proc.returncode:
            print(proc.stderr[-1500:])
            continue
        print("Saved:", playable_video)
        display(Video(str(playable_video), embed=True, width=800))

