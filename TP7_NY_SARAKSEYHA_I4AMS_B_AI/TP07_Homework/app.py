"""AgriVision — TP07 standalone Streamlit application.

Run from the homework folder: python -m streamlit run app.py
"""
from io import BytesIO
from pathlib import Path
import hashlib

import pandas as pd
import streamlit as st
import torch
from ultralytics import YOLO

from app_utils import ROOT, MODEL_PATH, detect_image, detect_video

st.set_page_config(page_title='AgriVision AI', page_icon='🌱', layout='wide')

# 1. Load the custom model once, not on every interaction.
@st.cache_resource
def load_model(path, modified_time):
    return YOLO(path)

st.title('AgriVision AI')
st.caption('Smart agriculture · Crop & produce detection · HW-TP07')
if not MODEL_PATH.is_file():
    st.error(f'Model not found: {MODEL_PATH}. Copy your homework best.pt into models/.')
    st.stop()
try:
    model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
except Exception as exc:
    st.error(f'Could not load the custom model: {exc}')
    st.stop()

# 2. Detection settings are shared by image and video modes.
device = 0 if torch.cuda.is_available() else 'cpu'
with st.sidebar:
    st.header('Detection settings')
    mode = st.radio('Input type', ['Image', 'Video'])
    confidence = st.slider('Confidence threshold', 0.05, 0.95, 0.25, 0.05,
                           help='Higher values filter more low-confidence predictions.')
    iou = st.slider('NMS IoU threshold', 0.10, 0.90, 0.45, 0.05,
                    help='Controls suppression of overlapping predicted boxes.')
    image_size = st.selectbox('Inference resolution', [640, 960, 1280], index=0)
    st.divider()
    st.subheader('Model information')
    st.write('Custom YOLO11n · best.pt')
    st.write(f'Device: {"GPU" if device == 0 else "CPU"}')
    st.write(f'Supported classes: {len(model.names)}')
    with st.expander('View classes'):
        st.write(list(model.names.values()))
    st.caption('Inference only — no retraining required.')

# 3. Show saved evaluation metrics if the CSV is available.
with st.expander('Model evaluation and limitations'):
    csv_path = ROOT / 'results' / 'test_metrics.csv'
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            values = st.columns(4)
            for col, (_, row) in zip(values, df.iterrows()):
                col.metric(str(row['Metric']), f"{float(row['Score']):.2%}")
        except Exception:
            st.caption('Evaluation CSV could not be read.')
    else:
        st.caption('Optional: copy results/test_metrics.csv to display test metrics.')
    st.write('The model detects the objects defined by its training annotations, such as corn ears and tomato fruits, not necessarily entire plants. Predictions may be wrong or missing on unfamiliar images.')

# 4. Upload, run inference on demand, and retain results across widget reruns.
allowed = ['jpg', 'jpeg', 'png', 'webp'] if mode == 'Image' else ['mp4', 'mov', 'avi', 'mkv']
uploaded = st.file_uploader(f'Upload a {mode.lower()}' if mode == 'Video' else 'Upload an image', type=allowed, key=f'upload_{mode}')
if uploaded is None:
    st.info('Choose a photo or a short video to begin.')
    st.stop()

signature = (mode, hashlib.sha256(uploaded.getvalue()).hexdigest(), confidence, iou, image_size, MODEL_PATH.stat().st_mtime_ns)
if st.button('Run detection', type='primary'):
    st.session_state.pop('detection_result', None)
    try:
        if mode == 'Image':
            with st.spinner('Detecting objects...'):
                original, annotated, table = detect_image(model, uploaded, confidence, iou, image_size, device)
            payload = (original, annotated, table)
        else:
            progress = st.progress(0, text='Processing video frames...')
            def update(frame, total):
                progress.progress(min(frame / total, 1.0) if total > 0 else 0.0,
                                  text=f'Processed {frame} frames' + (f' / {total}' if total > 0 else ''))
            with st.spinner('Processing and encoding video...'):
                payload = detect_video(model, uploaded, confidence, iou, image_size, device, update)
            progress.progress(1.0, text='Video completed.')
        st.session_state['detection_result'] = (signature, payload)
    except Exception as exc:
        st.error(f'Detection failed: {exc}')

saved = st.session_state.get('detection_result')
if saved is None or saved[0] != signature:
    if mode == 'Image':
        st.image(uploaded, caption='Input image', width=400)
    else:
        st.video(uploaded)
    st.stop()

# 5. Present and export the current detection result.
if mode == 'Image':
    original, annotated, table = saved[1]
    left, right = st.columns(2)
    left.image(original, caption='Original image', use_container_width=True)
    right.image(annotated, caption='Detection result', use_container_width=True)
    buffer = BytesIO()
    annotated.save(buffer, format='PNG')
    st.download_button('Download detected image', buffer.getvalue(), 'detected.png', 'image/png')
    st.metric('Detected objects', len(table))
else:
    video_bytes, table, frames = saved[1]
    left, right = st.columns(2)
    left.caption('Original video')
    left.video(uploaded)
    right.caption('Detection result (without audio)')
    right.video(video_bytes, format='video/mp4')
    st.download_button('Download detected video', video_bytes, 'detected.mp4', 'video/mp4')
    a, b = st.columns(2)
    a.metric('Frames processed', frames)
    b.metric('Frame-level detections', len(table))
    st.caption('Repeated detections of the same object across frames are counted separately. This is not object tracking.')

if table.empty:
    st.warning('No objects detected at this confidence threshold.')
else:
    st.metric('Mean detection confidence', f"{table['Confidence'].mean():.1%}")
    st.subheader('Detections by class')
    st.bar_chart(table['Class'].value_counts().rename('Detections'))
    st.subheader('Prediction details')
    st.dataframe(table, hide_index=True, use_container_width=True,
                 column_config={'Confidence': st.column_config.NumberColumn(format='%.3f')})
st.download_button('Download prediction CSV', table.to_csv(index=False).encode('utf-8'),
                   'predictions.csv', 'text/csv')

# python -m streamlit run app.py 