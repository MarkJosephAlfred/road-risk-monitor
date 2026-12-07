#!/usr/bin/env bash
# YOLOv8n -> ONNX with dynamic input size. Requires ultralytics + torch (CPU is fine).
set -euo pipefail
mkdir -p models
python - <<'PY'
from ultralytics import YOLO
YOLO("yolov8n.pt").export(format="onnx", imgsz=640, dynamic=True, opset=12)
PY
mv -f yolov8n.onnx models/yolov8n.onnx
echo "wrote models/yolov8n.onnx"
