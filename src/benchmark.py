"""Measure per-stage latency and end-to-end throughput for FP32 and INT8 models.

    python -m src.benchmark --fp32 models/yolov8n.onnx --int8 models/yolov8n_int8.onnx
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

from src.common import save_json
from src.detect import Detector
from src.risk import RiskEngine
from src.track import Tracker


def timeit(fn, n):
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1000


def bench(model_path, size, frames, warmup=2):
    det = Detector(model_path, size=size)
    for img in frames[:warmup]:
        det(img)
    xs = [det.preprocess(img)[0] for img in frames]
    pre = timeit(lambda: det.preprocess(frames[0]), len(frames))
    inf = timeit(lambda: [det.infer(x) for x in xs], 1) / len(frames)
    outs = [det.infer(x) for x in xs]
    r, dx, dy = det.preprocess(frames[0])[1:]
    post = timeit(lambda: [det.postprocess(o, r, dx, dy, frames[0].shape[:2]) for o in outs], 1) / len(frames)
    total = pre + inf + post
    return {"size": size, "preprocess_ms": round(pre, 2), "inference_ms": round(inf, 2),
            "postprocess_ms": round(post, 2), "total_ms": round(total, 2),
            "fps_single_stream": round(1000 / total, 2),
            "model_mb": round(os.path.getsize(model_path) / 1e6, 1)}


def agreement(a_model, b_model, size, frames, iou_thr=0.5, conf=0.25):
    """Fraction of the reference model's detections that the other model reproduces."""
    from src.track import iou_matrix
    a, b = Detector(a_model, size=size), Detector(b_model, size=size)
    matched = total = 0
    for img in frames:
        da, db = a(img), b(img)
        if len(da) == 0:
            continue
        iou = iou_matrix(da[:, :4], db[:, :4]) if len(db) else np.zeros((len(da), 0))
        for i in range(len(da)):
            total += 1
            if len(db) and iou[i].max() >= iou_thr and db[iou[i].argmax(), 5] == da[i, 5]:
                matched += 1
    return round(matched / max(total, 1), 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", default="models/yolov8n.onnx")
    ap.add_argument("--int8", default="models/yolov8n_int8.onnx")
    ap.add_argument("--data", default="/downloads/road/data/qut")
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--out", default="results/benchmark.json")
    args = ap.parse_args()

    import cv2
    clip = sorted(glob.glob(os.path.join(args.data, "Near Crash*.mp4")))[0]
    cap = cv2.VideoCapture(clip)
    frames = []
    while len(frames) < args.frames:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
    cap.release()

    results = {"hardware": {"cpu_count": os.cpu_count(), "gpu": False,
                            "note": "single vCPU container, no GPU"},
               "frames_used": len(frames), "clip": os.path.basename(clip), "runs": []}
    models = [("fp32", args.fp32)] + ([("int8", args.int8)] if os.path.exists(args.int8) else [])
    for tag, path in models:
        for size in (320, 480, 640):
            r = bench(path, size, frames)
            r["model"] = tag
            results["runs"].append(r)
            print(json.dumps(r))
    if os.path.exists(args.int8):
        results["int8_detection_agreement"] = {
            "size_320": agreement(args.fp32, args.int8, 320, frames),
            "size_640": agreement(args.fp32, args.int8, 640, frames),
            "definition": "share of FP32 detections reproduced by INT8 at IoU>=0.5 with the same class",
        }
    save_json(results, args.out)
    print(json.dumps({k: v for k, v in results.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    main()
