"""Export YOLO11n (COCO, 80 classes) to ONNX with a static 1x3x640x640 input.

Output tensor: [1, 84, 8400]  (4 box values + 80 class scores, 8400 anchors).
Run:  pip install ultralytics onnx && python scripts/export_onnx.py
"""
from ultralytics import YOLO

model = YOLO("yolo11n.pt")          # downloads weights on first run
path = model.export(
    format="onnx",
    imgsz=640,
    dynamic=False,   # static shape -> simpler engine, our C++ code expects it
    simplify=True,   # fold constants, clean the graph
    opset=17,
    half=False,      # keep ONNX in FP32; TensorRT decides precision at build time
)
print("exported:", path)
