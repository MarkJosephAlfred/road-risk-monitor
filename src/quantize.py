"""Static INT8 quantisation of the detector with a small calibration set.

    python -m src.quantize --model models/yolov8n.onnx --data /path/to/qut \
        --out models/yolov8n_int8.onnx
"""
from __future__ import annotations

import argparse
import glob
import os

import cv2
import numpy as np
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)

from src.detect import letterbox


class Frames(CalibrationDataReader):
    def __init__(self, tensors):
        self.it = iter(tensors)

    def get_next(self):
        try:
            return {"images": next(self.it)}
        except StopIteration:
            return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/yolov8n.onnx")
    ap.add_argument("--data", default="/downloads/road/data/qut")
    ap.add_argument("--out", default="models/yolov8n_int8.onnx")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--frames", type=int, default=40)
    args = ap.parse_args()

    clips = sorted(glob.glob(os.path.join(args.data, "*.mp4")))[:6]
    tensors = []
    for clip in clips:
        cap = cv2.VideoCapture(clip)
        i = 0
        while len(tensors) < args.frames:
            ok, img = cap.read()
            if not ok:
                break
            if i % 25 == 0:
                lb, _, _, _ = letterbox(img, args.size)
                tensors.append(np.ascontiguousarray(
                    lb[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0))
            i += 1
        cap.release()
        if len(tensors) >= args.frames:
            break
    print(f"calibration frames: {len(tensors)}")
    quantize_static(args.model, args.out, Frames(tensors),
                    quant_format=QuantFormat.QDQ, per_channel=False,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax)
    print(f"wrote {args.out} ({os.path.getsize(args.out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
