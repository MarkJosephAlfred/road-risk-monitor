"""Run this repo's detector over the Egyptian road-scene images and save detections.

Uses src/detect.py unchanged: the same ONNX graph, the same letterbox, the same
decode and NMS. Only the confidence floor and the NMS threshold are arguments,
because scoring a model with COCO AP needs the full confidence ranking.

    python scripts/eval_egyptian.py --images DIR --out dets.jsonl \
        --size 640 --conf 0.001 --iou 0.7 --max-det 300 --seconds 100

Writes one JSON line per image:
    {"image": name, "w": W, "h": H, "dets": [[cls, conf, x1/W, y1/H, x2/W, y2/H], ...]}
which is the format the dataset repo's tools/evaluate.py reads. Resumable: images
already in the output file are skipped, and the run stops after --seconds so it
can be called repeatedly on a slow box.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.detect import Detector  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="models/yolov8n.onnx")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--seconds", type=float, default=100.0)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.images, "*.jpg")))
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["image"])
                except Exception:
                    pass
    todo = [p for p in paths if os.path.basename(p) not in done]

    det = Detector(args.model, size=args.size, conf=args.conf, iou=args.iou,
                   threads=args.threads)
    t0, n = time.time(), 0
    with open(args.out, "a") as f:
        for p in todo:
            if time.time() - t0 > args.seconds:
                break
            img = cv2.imread(p)
            if img is None:
                continue
            h, w = img.shape[:2]
            d = det(img)
            if args.max_det and len(d) > args.max_det:
                d = d[np.argsort(-d[:, 4])[: args.max_det]]
            rows = [[int(r[5]), round(float(r[4]), 4),
                     round(float(r[0]) / w, 6), round(float(r[1]) / h, 6),
                     round(float(r[2]) / w, 6), round(float(r[3]) / h, 6)]
                    for r in d]
            f.write(json.dumps({"image": os.path.basename(p), "w": w, "h": h,
                                "dets": rows}) + "\n")
            n += 1
        f.flush()
    print(f"wrote {n}, total {len(done) + n} of {len(paths)} "
          f"({time.time() - t0:.1f}s at size {args.size}, conf {args.conf}, iou {args.iou})")


if __name__ == "__main__":
    main()
