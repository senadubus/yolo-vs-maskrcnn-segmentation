# train_yolov8_seg.py
from ultralytics import YOLO
import os

dataset_root = "/home/sena/Desktop/bm/projeler/veri-madenciligi/datasets/missile"

train_dir = os.path.join(dataset_root, "train")
val_dir   = os.path.join(dataset_root, "val")

model = YOLO("yolov8s.pt")


model.train(
    data="datasets/missile/data.yaml",
    epochs=150,         
    imgsz=640,         
    project="gokhisar_missile_detection",
    name="missile_model",
    exist_ok=True    
)
