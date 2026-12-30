"""Reusable inference helpers. No training or Google Colab dependencies."""
from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / 'models' / 'best.pt'
COLUMNS = ['Class', 'Confidence']


def detect_image(model, uploaded_file, confidence, iou, image_size, device):
    """Read an uploaded photo and return the original, annotated image and table."""
    original = ImageOps.exif_transpose(Image.open(uploaded_file)).convert('RGB')
    result = model.predict(source=original, conf=confidence, iou=iou,
                           imgsz=image_size, device=device, verbose=False)[0]
    annotated = Image.fromarray(cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB))
    rows = [{'Class': result.names[int(box.cls.item())],
             'Confidence': float(box.conf.item())} for box in result.boxes]
    return original, annotated, pd.DataFrame(rows, columns=COLUMNS)


def detect_video(model, uploaded_file, confidence, iou, image_size, device, on_progress):
    """Process frames sequentially, then encode a browser-compatible MP4.

    Counts are frame-level detections, not unique tracked objects. Audio is omitted.
    Temporary files are removed automatically even if processing fails.
    """
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('FFmpeg is required for video. On macOS: brew install ffmpeg')
    with tempfile.TemporaryDirectory(prefix='agrivision_') as tmp:
        folder = Path(tmp)
        source = folder / ('input' + Path(uploaded_file.name).suffix.lower())
        source.write_bytes(uploaded_file.getvalue())
        raw = folder / 'annotated.avi'
        output = folder / 'annotated.mp4'
        cap = cv2.VideoCapture(str(source))
        writer = None
        records = []
        frame_no = 0
        try:
            if not cap.isOpened():
                raise ValueError('Cannot open this video. Try an MP4 file.')
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not 0 < fps < 240:
                fps = 25.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_no += 1
                result = model.predict(source=frame, conf=confidence, iou=iou,
                                       imgsz=image_size, device=device, verbose=False)[0]
                annotated = result.plot()
                if writer is None:
                    h, w = annotated.shape[:2]
                    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*'MJPG'), fps, (w, h))
                    if not writer.isOpened():
                        raise RuntimeError('Could not initialize the video writer.')
                writer.write(annotated)
                for box in result.boxes:
                    records.append({'Frame': frame_no, 'Time (s)': round((frame_no-1)/fps, 3),
                                    'Class': result.names[int(box.cls.item())],
                                    'Confidence': float(box.conf.item())})
                if frame_no == 1 or frame_no % 10 == 0:
                    on_progress(frame_no, total)
        finally:
            cap.release()
            if writer is not None:
                writer.release()
        if frame_no == 0:
            raise ValueError('No readable video frames.')
        on_progress(frame_no, frame_no)
        process = subprocess.run([ffmpeg, '-y', '-i', str(raw), '-an', '-vf',
                                  'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264',
                                  '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output)],
                                 capture_output=True, text=True)
        if process.returncode:
            raise RuntimeError('Video conversion failed: ' + process.stderr[-1200:])
        return output.read_bytes(), pd.DataFrame(records, columns=['Frame', 'Time (s)', *COLUMNS]), frame_no
