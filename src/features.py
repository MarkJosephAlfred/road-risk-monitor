"""Extract per-frame risk features for every clip, so tuning never re-runs the detector.

    python -m src.features --data /path/to/qut --out results/features --max-seconds 100

Resumable: clips already written are skipped, so a time-boxed loop makes progress.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

from src.common import open_video, save_json
from src.detect import Detector
from src.evaluate import category_of, split_of
from src.risk import RiskEngine
from src.track import Tracker


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/downloads/road/data/qut")
    ap.add_argument("--model", default="models/yolov8n.onnx")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--sample-fps", type=float, default=10.0)
    ap.add_argument("--out", default="results/features")
    ap.add_argument("--max-seconds", type=float, default=95.0)
    ap.add_argument("--only", default=None, help="comma list of categories, e.g. 'Normal'")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    clips = sorted(glob.glob(os.path.join(args.data, "*.mp4")))
    if args.only:
        want = {c.strip() for c in args.only.split(",")}
        clips = [c for c in clips if category_of(c) in want]
    det, trk = Detector(args.model, size=args.size), Tracker()
    t_start, done = time.time(), 0
    for clip in clips:
        name = os.path.basename(clip).replace(".mp4", "")
        out = os.path.join(args.out, name.replace(" ", "_") + ".npz")
        if os.path.exists(out):
            continue
        if time.time() - t_start > args.max_seconds:
            break
        det = Detector(args.model, size=args.size)
        trk = Tracker()
        eng = RiskEngine(fps=args.sample_fps)
        rows, lat = [], []
        for idx, t, img in open_video(clip, args.sample_fps):
            t0 = time.perf_counter()
            dets = det(img)
            tracks = trk.update(dets, idx)
            fr = eng.update(idx, tracks, img.shape[:2])
            lat.append((time.perf_counter() - t0) * 1000)
            f = fr["features"]
            rows.append((f["approach"], f["proximity"], f["intrusion"], f["size"],
                         len(dets), len(tracks), fr["max_risk"]))
        arr = np.asarray(rows, dtype=np.float32)
        np.savez_compressed(out, feats=arr)
        save_json({"clip": name, "category": category_of(clip), "split": split_of(name),
                   "frames": len(rows), "duration_s": round(len(rows) / args.sample_fps, 2),
                   "ms_per_frame_p50": round(float(np.percentile(lat, 50)), 1),
                   "ms_per_frame_p95": round(float(np.percentile(lat, 95)), 1),
                   "detections_per_frame": round(float(arr[:, 4].mean()), 2),
                   "tracks_created": trk.next_id - 1,
                   "columns": ["approach", "proximity", "intrusion", "size", "dets", "tracks", "risk"]},
                  out.replace(".npz", ".json"))
        done += 1
    remaining = sum(1 for c in clips if not os.path.exists(
        os.path.join(args.out, os.path.basename(c).replace(".mp4", "").replace(" ", "_") + ".npz")))
    print(json.dumps({"extracted_this_run": done, "remaining": remaining,
                      "seconds": round(time.time() - t_start, 1)}))


if __name__ == "__main__":
    main()
