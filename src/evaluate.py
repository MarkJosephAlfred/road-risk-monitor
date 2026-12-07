"""Evaluate the risk stage on a labelled clip set.

Dataset: QUT "Australian Roads Dashcam Driving" (Hugging Face), 128 clips sorted by
the dataset author into Crash / Near Crash / Normal / Outliers. Each clip is a whole
event window, so the unit of evaluation is the clip: did the pipeline raise at least
one alert, and how high did the risk score go.

    python -m src.evaluate --data /path/to/qut --out results --max-seconds 90
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import time

from src.common import save_json
from src.pipeline import run

CLASSES = ["Crash", "Near Crash", "Normal", "Outliers"]
POSITIVE = {"Crash", "Near Crash"}


def category_of(path: str) -> str:
    name = os.path.basename(path).replace(" ", "_")
    for c in sorted(CLASSES, key=len, reverse=True):
        if name.startswith(c.replace(" ", "_")):
            return c
    return "Unknown"


def split_of(name: str) -> str:
    h = int(hashlib.sha256(name.encode()).hexdigest(), 16)
    return "test" if h % 3 == 0 else "dev"


def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return round(wins / (len(pos) * len(neg)), 3)


def best_threshold(scores, labels):
    """Threshold maximising Youden's J on the development split."""
    best_t, best_j = 0.5, -1.0
    for i in range(1, 100):
        t = i / 100
        tp = sum(1 for s, y in zip(scores, labels) if y == 1 and s >= t)
        fn = sum(1 for s, y in zip(scores, labels) if y == 1 and s < t)
        fp = sum(1 for s, y in zip(scores, labels) if y == 0 and s >= t)
        tn = sum(1 for s, y in zip(scores, labels) if y == 0 and s < t)
        j = tp / max(tp + fn, 1) - fp / max(fp + tn, 1)
        if j > best_j:
            best_j, best_t = j, t
    return best_t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/downloads/road/data/qut")
    ap.add_argument("--model", default="models/yolov8n.onnx")
    ap.add_argument("--size", type=int, default=480)
    ap.add_argument("--sample-fps", type=float, default=10.0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--max-seconds", type=float, default=90.0)
    ap.add_argument("--only", default=None)
    ap.add_argument("--limit-per-class", type=int, default=0)
    args = ap.parse_args()

    clip_dir = os.path.join(args.out, "clips")
    os.makedirs(clip_dir, exist_ok=True)
    clips = sorted(glob.glob(os.path.join(args.data, "*.mp4")))
    if args.only:
        want = {c.strip() for c in args.only.split(",")}
        clips = [c for c in clips if category_of(c) in want]
    if args.limit_per_class:
        kept, seen = [], {}
        for c in clips:
            cat = category_of(c)
            if seen.get(cat, 0) < args.limit_per_class:
                kept.append(c)
                seen[cat] = seen.get(cat, 0) + 1
        clips = kept

    t_start = time.time()
    done_now = 0
    for clip in clips:
        name = os.path.basename(clip).replace(".mp4", "")
        out = os.path.join(clip_dir, name + ".json")
        if os.path.exists(out):
            continue
        if time.time() - t_start > args.max_seconds:
            break
        s = run(clip, args.model, args.size, args.sample_fps)
        rec = {
            "clip": name,
            "category": category_of(clip),
            "split": split_of(name),
            "frames": s["frames"],
            "duration_s": s["duration_s"],
            "max_risk": s["max_risk"],
            "event_count": s["event_count"],
            "first_alert_t": min((e["start_t"] for e in s["events"]), default=None),
            "peak_ttc": min((e["peak_ttc"] for e in s["events"]), default=None),
            "detections_per_frame": s["detections_per_frame"],
            "tracks_created": s["tracks_created"],
            "ms_per_frame_p50": s["ms_per_frame_p50"],
            "events": s["events"],
        }
        save_json(rec, out)
        done_now += 1

    records = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(clip_dir, "*.json")))]
    remaining = sum(1 for c in clips if not os.path.exists(
        os.path.join(clip_dir, os.path.basename(c).replace(".mp4", "") + ".json")))
    by_class = {}
    for c in CLASSES:
        rows = [r for r in records if r["category"] == c]
        if not rows:
            continue
        by_class[c] = {
            "n": len(rows),
            "mean_max_risk": round(sum(r["max_risk"] for r in rows) / len(rows), 3),
            "alert_rate": round(sum(1 for r in rows if r["event_count"] > 0) / len(rows), 3),
            "mean_events": round(sum(r["event_count"] for r in rows) / len(rows), 2),
        }

    def split_stats(split):
        rows = [r for r in records
                if r["split"] == split and r["category"] in POSITIVE | {"Normal"}]
        if not rows:
            return None
        return {"n": len(rows),
                "positives": sum(1 for r in rows if r["category"] in POSITIVE),
                "auc": auc([r["max_risk"] for r in rows],
                           [1 if r["category"] in POSITIVE else 0 for r in rows]),
                "scores": [r["max_risk"] for r in rows],
                "labels": [1 if r["category"] in POSITIVE else 0 for r in rows]}

    dev, test = split_stats("dev"), split_stats("test")
    threshold = best_threshold(dev["scores"], dev["labels"]) if dev else 0.5
    test_conf = None
    if test:
        tp = sum(1 for s, y in zip(test["scores"], test["labels"]) if y == 1 and s >= threshold)
        fn = sum(1 for s, y in zip(test["scores"], test["labels"]) if y == 1 and s < threshold)
        fp = sum(1 for s, y in zip(test["scores"], test["labels"]) if y == 0 and s >= threshold)
        tn = sum(1 for s, y in zip(test["scores"], test["labels"]) if y == 0 and s < threshold)
        test_conf = {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
                     "recall": round(tp / max(tp + fn, 1), 3),
                     "precision": round(tp / max(tp + fp, 1), 3)}

    lat = sorted(r["ms_per_frame_p50"] for r in records if r["ms_per_frame_p50"])
    metrics = {
        "config": {"model": os.path.basename(args.model), "input_size": args.size,
                   "sample_fps": args.sample_fps},
        "clips_evaluated": len(records),
        "clips_remaining": remaining,
        "clips_this_run": done_now,
        "this_run_seconds": round(time.time() - t_start, 1),
        "by_class": by_class,
        "auc_dev": dev["auc"] if dev else None,
        "auc_test": test["auc"] if test else None,
        "threshold_from_dev": threshold,
        "test_at_threshold": test_conf,
        "dev": {k: v for k, v in dev.items() if k not in ("scores", "labels")} if dev else None,
        "test": {k: v for k, v in test.items() if k not in ("scores", "labels")} if test else None,
        "ms_per_frame_p50_median": lat[len(lat) // 2] if lat else None,
    }
    save_json(metrics, os.path.join(args.out, "metrics.json"))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
