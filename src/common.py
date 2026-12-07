"""Video reading, drawing and IO helpers shared by the scripts."""
from __future__ import annotations

import json
import os
import subprocess

import cv2
import numpy as np

NORMAL = (90, 175, 80)
WARN = (0, 165, 255)
ALERT = (60, 60, 220)
PANEL = (32, 32, 32)


def open_video(path: str, sample_fps: float | None = None):
    """Yield (frame_index, seconds, image) at the requested sampling rate."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / sample_fps))) if sample_fps else 1
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield i // step, i / src_fps, img
        i += 1
    cap.release()


def video_meta(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    meta = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return meta


def finish_video(writer, tmp_path: str, out_path: str) -> None:
    writer.release()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp_path,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out_path], check=True)
    if os.path.exists(tmp_path):
        os.remove(tmp_path)


def colour_for(score: float) -> tuple[int, int, int]:
    if score >= 0.5:
        return ALERT
    if score >= 0.25:
        return WARN
    return NORMAL


def draw_risk_frame(img, risks, frame_risk, corridor, fps, frame_index, dets, latency_ms):
    h, w = img.shape[:2]
    poly = np.array([[int(x * w), int(y * h)] for x, y in corridor], dtype=np.int32)
    overlay = img.copy()
    cv2.fillPoly(overlay, [poly], (255, 255, 255))
    cv2.addWeighted(overlay, 0.06, img, 0.94, 0, img)

    worst = max(risks, key=lambda r: r.score) if risks else None
    for r in risks:
        x1, y1, x2, y2 = [int(v) for v in r.box]
        # the box that carries the frame's risk is drawn in the frame's colour
        c = colour_for(frame_risk["max_risk"]) if r is worst else colour_for(r.score)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        label = f"#{r.track_id} {getattr(r, 'cls_name', r.cls)}"
        if np.isfinite(r.ttc) and r.ttc < 5:
            label += f"  ttc {r.ttc:.1f}s"
        cv2.putText(img, label, (x1 + 2, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, c, 1, cv2.LINE_AA)

    bar_w = int(240 * min(frame_risk["max_risk"], 1.0))
    cv2.rectangle(img, (16, 16), (16 + 240, 34), PANEL, -1)
    cv2.rectangle(img, (16, 16), (16 + bar_w, 34), colour_for(frame_risk["max_risk"]), -1)
    cv2.putText(img, f"risk {frame_risk['max_risk']:.2f}", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    hud = f"t={frame_index / fps:5.1f}s  tracks={frame_risk['tracks']:2d}  dets={dets:2d}  {latency_ms:.0f} ms/frame"
    cv2.putText(img, hud, (270, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    if frame_risk["alerts"]:
        kinds = sorted({a["kind"] for a in frame_risk["alerts"]})
        cv2.rectangle(img, (16, 44), (16 + 90 + 9 * len(kinds[0]), 62), ALERT, -1)
        cv2.putText(img, "ALERT " + ",".join(kinds), (20, 58), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _json_default(o):
    """numpy scalars leak into the event records; keep the writer tolerant."""
    try:
        return float(o)
    except Exception:
        return str(o)


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
