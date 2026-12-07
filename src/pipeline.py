"""Run detection -> tracking -> risk scoring over a video and render the result.

    python -m src.pipeline --video clip.mp4 --out-video demo.mp4 --out-events events.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import cv2

from src.common import (colour_for, draw_risk_frame, finish_video, open_video, save_json,
                        video_meta)
from src.detect import Detector
from src.risk import CORRIDOR, RiskEngine, merge_alerts
from src.track import Tracker

CLS_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def run(video: str, model: str, size: int = 640, sample_fps: float = 15.0,
        render: str | None = None, out_events: str | None = None) -> dict:
    det = Detector(model, size=size)
    trk = Tracker()
    meta = video_meta(video)
    fps = sample_fps or meta["fps"]
    risk = RiskEngine(fps=fps)

    writer = None
    tmp_path = None
    if render:
        tmp_path = render.replace(".mp4", "_tmp.mp4")
        writer = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (meta["width"], meta["height"]))

    all_alerts, per_frame, latencies = [], [], []
    n_dets, max_tracks, frames = 0, 0, 0
    for idx, t, img in open_video(video, sample_fps):
        t0 = time.perf_counter()
        dets = det(img)
        tracks = trk.update(dets, idx)
        fr = risk.update(idx, tracks, img.shape[:2])
        latencies.append((time.perf_counter() - t0) * 1000)
        n_dets += len(dets)
        max_tracks = max(max_tracks, len(tracks))
        frames += 1
        for r in fr["risks"]:
            r.cls_name = CLS_NAMES.get(r.cls, str(r.cls))
        all_alerts.extend(fr["alerts"])
        per_frame.append({"frame": idx, "t": round(t, 2), "max_risk": fr["max_risk"],
                          "tracks": fr["tracks"], "dets": len(dets),
                          "alerts": len(fr["alerts"])})
        if writer is not None:
            writer.write(draw_risk_frame(img, fr["risks"], fr, CORRIDOR, fps, idx, len(dets),
                                         latencies[-1]))

    if writer is not None:
        finish_video(writer, tmp_path, render)

    events = merge_alerts(all_alerts)
    lat = sorted(latencies)
    summary = {
        "video": os.path.basename(video),
        "frames": frames,
        "sample_fps": fps,
        "duration_s": round(frames / fps, 2),
        "detections_total": n_dets,
        "detections_per_frame": round(n_dets / max(frames, 1), 2),
        "max_concurrent_tracks": max_tracks,
        "tracks_created": trk.next_id - 1,
        "events": events,
        "event_count": len(events),
        "max_risk": max((f["max_risk"] for f in per_frame), default=0.0),
        "ms_per_frame_p50": round(lat[len(lat) // 2], 1) if lat else None,
        "ms_per_frame_p95": round(lat[max(int(len(lat) * 0.95) - 1, 0)], 1) if lat else None,
        "fps_end_to_end": round(1000 / (sum(lat) / len(lat)), 2) if lat else None,
    }
    if out_events:
        save_json({"summary": summary, "per_frame": per_frame}, out_events)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="detect -> track -> risk over one video")
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", default="models/yolov8n.onnx")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--sample-fps", type=float, default=15.0)
    ap.add_argument("--out-video", default=None)
    ap.add_argument("--out-events", default=None)
    args = ap.parse_args()
    s = run(args.video, args.model, args.size, args.sample_fps, args.out_video, args.out_events)
    print(json.dumps({k: v for k, v in s.items() if k != "events"}, indent=2))
    for e in s["events"][:10]:
        print(f"  {e['kind']:16s} ids={e['ids']} t={e['start_t']}-{e['end_t']}s "
              f"peak_ttc={e['peak_ttc']}s score={e['peak_score']}")


if __name__ == "__main__":
    main()
