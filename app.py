import streamlit as st
import cv2
import time
import torch
from ultralytics import YOLO

from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2 import model_zoo
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog
from detectron2.layers import batched_nms

########################################
# STREAMLIT UI
########################################
st.set_page_config(layout="wide")
st.title("🧠 YOLOv8-Seg vs Mask R-CNN")
st.markdown("Aynı video kaynağı üzerinde iki segmentasyon modelinin canlı karşılaştırması")

conf = st.slider("Confidence Threshold", 0.1, 1.0, 0.3, 0.05)
source = st.radio("Video Kaynağı Seç", ["Video Yükle", "Webcam"])

########################################
# CLASS NAMES
########################################
THING_CLASSES = ["airplane", "drone", "helicopter"]  
MetadataCatalog.get("my_dataset").set(thing_classes=THING_CLASSES)

########################################
# LOAD MODELS
########################################
@st.cache_resource
def load_models():

    # ---- YOLO ----
    yolo = YOLO("models/best.pt")

    # ---- MASK R-CNN ----
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    ))
    cfg.MODEL.DEVICE = "cuda"
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 3
    cfg.MODEL.WEIGHTS = "models/model_final.pth"
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.3  # minimum güven

    predictor = DefaultPredictor(cfg)

    return yolo, predictor

yolo_model, maskrcnn_model = load_models()

########################################
# VIDEO SOURCE
########################################
cap = None

if source == "Video Yükle":
    video_file = st.file_uploader("Video yükle", type=["mp4", "avi", "mov", "gif"])
    if video_file:
        with open("temp_video", "wb") as f:
            f.write(video_file.read())
        cap = cv2.VideoCapture("temp_video")
    else:
        st.stop()
else:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("❌ Webcam bulunamadı.")
        st.stop()

########################################
# UI LAYOUT
########################################
col1, col2 = st.columns(2)
yolo_frame = col1.empty()
mask_frame = col2.empty()

yolo_info = col1.empty()
mask_info = col2.empty()

########################################
# LOOP
########################################
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 360))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ---------------- YOLO ----------------
    t0 = time.time()
    yolo_results = yolo_model(rgb, conf=conf, device="cuda", verbose=False)
    yolo_out = yolo_results[0].plot()
    yolo_time = time.time() - t0

    # ---------------- MASK R-CNN ----------------
    t1 = time.time()
    outputs = maskrcnn_model(frame)
    instances = outputs["instances"].to("cpu")

    # ----- Filter by confidence -----
    if len(instances) > 0:
        instances = instances[instances.scores > conf]

        # ----- Non-Maximum Suppression -----
        if len(instances) > 0:
            boxes = instances.pred_boxes.tensor
            scores = instances.scores
            keep_idx = batched_nms(boxes, scores, torch.zeros(len(boxes)), 0.3)  # IoU threshold 0.3
            instances = instances[keep_idx]

    # Visualizer
    v = Visualizer(frame[:, :, ::-1], MetadataCatalog.get("my_dataset"), scale=1.0)
    out = v.draw_instance_predictions(instances)
    mask_out = out.get_image()
    mask_time = time.time() - t1

    # ---------------- SHOW ----------------
    yolo_frame.image(yolo_out, channels="BGR", caption="YOLOv8-Seg")
    mask_frame.image(mask_out, channels="RGB", caption="Mask R-CNN")

    yolo_info.markdown(f"⏱ {yolo_time:.3f}s | 🎯 {len(yolo_results[0].boxes)} nesne")
    mask_info.markdown(f"⏱ {mask_time:.3f}s | 🎯 {len(instances)} nesne")

cap.release()
st.success("Video işleme tamamlandı.")
