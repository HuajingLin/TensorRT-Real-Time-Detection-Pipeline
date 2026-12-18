"""Export YOLO11n (COCO, 80 classes) to ONNX.

  python scripts/export_onnx.py              -> yolo11n.onnx, static input 1x3x640x640
  python scripts/export_onnx.py --dynamic    -> yolo11n_dyn.onnx, dynamic batch (Stage 4d)

Output tensor: [batch, 84, 8400]  (4 box values + 80 class scores, 8400 anchors).
Run:  pip install ultralytics onnx && python scripts/export_onnx.py
"""
import argparse
import shutil

from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--dynamic", action="store_true", help="dynamic batch (and H/W; build_engine fixes H/W to 640)")
args = p.parse_args()

import os

# Ultralytics always writes yolo11n.onnx; keep an existing static export safe.
backup = None
if args.dynamic and os.path.exists("yolo11n.onnx"):
    backup = "yolo11n_static_backup.onnx"
    shutil.copy("yolo11n.onnx", backup)

model = YOLO("yolo11n.pt")          # downloads weights on first run
path = model.export(
    format="onnx",
    imgsz=640,
    dynamic=args.dynamic,  # static: simpler engine. dynamic: one engine for batch 1..N
    simplify=True,         # fold constants, clean the graph
    opset=17,
    half=False,            # keep ONNX in FP32; TensorRT decides precision at build time
)
if args.dynamic:
    shutil.move(path, "yolo11n_dyn.onnx")
    path = "yolo11n_dyn.onnx"
    if backup:
        shutil.move(backup, "yolo11n.onnx")
print("exported:", path)
