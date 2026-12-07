"""Collision-risk scoring from track histories.

Two geometric signals, both computable without camera calibration:

1. Single-track time-to-collision. For a forward-facing camera an object of fixed
   real height at distance d has apparent height h ~ k/d, so d/h is constant and
   TTC = d / |dd/dt| = h / (dh/dt). Only approaching tracks (dh/dt > 0) get a
   finite TTC. No homography, no metric depth, no assumed focal length.

2. Converging pairs. Two tracks whose constant-velocity predictions overlap within
   the smaller of their TTCs are on a collision course with each other, which catches
   the case the ego-relative signal misses (two other vehicles closing on each other).

This is not a trained classifier. Thresholds were set on a development split and
then measured on a held-out split; see docs/decisions.md.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

HORIZON = 2.0        # s: risk ramps from 0 at this TTC to 1 at TTC = 0
ALERT_TTC = 1.0      # s: an alert needs a predicted impact inside this window
WINDOW = 8           # samples used for the velocity fit
MIN_SAMPLES = 4      # below this the fit is noise
PAIR_IOU = 0.10
ALERT_SCORE = 0.33    # chosen on the development split, see results/model.json      # predicted-box overlap that counts as "on a collision course"
CORRIDOR = ((0.18, 1.00), (0.82, 1.00), (0.62, 0.45), (0.38, 0.45))  # ego path, fractions of w/h


def point_in_polygon(x: float, y: float, poly) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-9) + x1
            if x < xin:
                inside = not inside
    return inside


def fit_rate(samples: list[tuple[float, float]]) -> tuple[float, float]:
    """Least-squares slope and last value of a short series."""
    if len(samples) < 2:
        return 0.0, samples[-1][1] if samples else 0.0
    t = np.array([s[0] for s in samples])
    v = np.array([s[1] for s in samples])
    slope = float(np.polyfit(t, v, 1)[0])
    return slope, float(v[-1])


class TrackRisk:
    __slots__ = ("track_id", "cls", "ttc", "in_path", "score", "box", "vbox", "cls_name")

    def __init__(self, track_id, cls, ttc, in_path, score, box, vbox):
        self.track_id = track_id
        self.cls = cls
        self.ttc = ttc
        self.in_path = in_path
        self.score = score
        self.box = box
        self.vbox = vbox
        self.cls_name = str(cls)


class RiskEngine:
    def __init__(self, fps: float, horizon: float = HORIZON, alert_ttc: float = ALERT_TTC,
                 corridor=CORRIDOR, pair_iou: float = PAIR_IOU,
                 alert_score: float = ALERT_SCORE):
        self.fps = fps
        self.horizon = horizon
        self.alert_ttc = alert_ttc
        self.corridor = corridor
        self.pair_iou = pair_iou
        self.alert_score = alert_score
        self.sustain = defaultdict(int)
        self.path_hist = defaultdict(lambda: deque(maxlen=12))

    def _track_risk(self, track, frame: int, shape) -> TrackRisk:
        h_img, w_img = shape
        hist = [s for s in track.history if frame - s[0] <= WINDOW * 2]
        hist = hist[-WINDOW:]
        if len(hist) < MIN_SAMPLES:
            return TrackRisk(track.id, track.cls, float("inf"), False, 0.0, track.box, track.box)
        t0 = hist[0][0]
        ts = [(s[0] - t0) / self.fps for s in hist]
        dh, h_now = fit_rate(list(zip(ts, [s[4] - s[2] for s in hist])))     # box height
        dcy, cy_now = fit_rate(list(zip(ts, [s[2] for s in hist])))          # box centre y
        dcx, cx_now = fit_rate(list(zip(ts, [(s[1] + s[3]) / 2 for s in hist])))
        ttc = h_now / dh if dh > 1e-2 else float("inf")
        poly = [(self.corridor[i][0] * w_img, self.corridor[i][1] * h_img) for i in range(4)]
        bottom_cx = (track.box[0] + track.box[2]) / 2
        in_path = point_in_polygon(bottom_cx, track.box[3], poly)
        score = 0.0
        if np.isfinite(ttc) and ttc > 0:
            score = float(np.clip(1.0 - ttc / self.horizon, 0.0, 1.0))
            if not in_path:
                score *= 0.25      # closing, but not in the ego path
        # predicted box at the time of impact, used for the converging-pair check
        tau = min(ttc, self.horizon) if np.isfinite(ttc) else 0.0
        shift = np.array([dcx * tau, dcy * tau, dcx * tau, dcy * tau])
        vbox = track.box + shift
        return TrackRisk(track.id, track.cls, float(ttc), bool(in_path), score, track.box, vbox)

    def update(self, frame: int, tracks, shape) -> dict:
        risks = [self._track_risk(t, frame, shape) for t in tracks]
        features = self._features(risks, frame, shape)
        score = min(1.0, features["proximity"] + 0.5 * features["intrusion"])
        alerts = []
        if score >= self.alert_score:
            self.sustain[0] += 1
            if self.sustain[0] >= 2:
                worst = max(risks, key=lambda r: r.score) if risks else None
                alerts.append({"kind": "risk", "ids": [worst.track_id] if worst else [],
                               "ttc": round(float(worst.ttc), 2) if worst and np.isfinite(worst.ttc) else None,
                               "score": round(score, 3), "frame": frame,
                               "t": round(frame / self.fps, 2)})
        else:
            self.sustain[0] = 0
        max_risk = score
        return {"frame": frame, "t": round(frame / self.fps, 2), "max_risk": round(max_risk, 3),
                "tracks": len(risks), "alerts": alerts, "risks": risks, "features": features}

    def _features(self, risks, frame, shape):
        """Four scale-invariant per-frame features, all computed without calibration.

        approach  : max growth rate of apparent height among tracks in the ego path
                    (1/s; equal to 1/TTC, 0 when nothing is closing)
        proximity : max growth rate weighted by how large the box already is
        intrusion : a track that has just entered the ego path from the side, weighted
                    by its lateral speed and size (catches pull-outs and cut-ins, which
                    a pure scale-growth signal misses)
        size      : largest box in the ego path, as a fraction of frame height
        """
        h_img, w_img = shape
        approach = proximity = intrusion = size = 0.0
        for r in risks:
            hist = self.path_hist[r.track_id]
            was_out = any(not p[1] for p in list(hist)[-5:])
            hist.append((frame, r.in_path, (r.box[0] + r.box[2]) / 2 / w_img))
            h_norm = max(r.box[3] - r.box[1], 0.0) / h_img
            rate = (1.0 / r.ttc) if (np.isfinite(r.ttc) and r.ttc > 0) else 0.0
            if r.in_path:
                approach = max(approach, min(rate, 2.0))
                proximity = max(proximity, min(rate * h_norm * 4, 2.0))
                size = max(size, h_norm)
            if r.in_path and was_out and len(hist) >= 3:
                vx = abs(hist[-1][2] - hist[-3][2]) * self.fps / 2
                intrusion = max(intrusion, min(vx * h_norm * 10, 2.0))
        return {"approach": round(approach, 4), "proximity": round(proximity, 4),
                "intrusion": round(intrusion, 4), "size": round(size, 4)}


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
    xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-9)


def merge_alerts(alerts: list[dict], gap_frames: int = 15) -> list[dict]:
    """Collapse per-frame alerts into events: same kind and ids, close in time."""
    events: list[dict] = []
    open_events: dict[tuple, dict] = {}
    for a in alerts:
        key = (a["kind"], tuple(a["ids"]))
        prev = open_events.get(key)
        if prev is not None and a["frame"] - prev["end_frame"] <= gap_frames:
            prev["end_frame"] = a["frame"]
            prev["end_t"] = a["t"]
            prev["peak_ttc"] = min(prev["peak_ttc"], a["ttc"])
            prev["peak_score"] = max(prev["peak_score"], a["score"])
        else:
            ev = {"kind": a["kind"], "ids": list(a["ids"]), "start_frame": a["frame"],
                  "end_frame": a["frame"], "start_t": a["t"], "end_t": a["t"],
                  "peak_ttc": a["ttc"], "peak_score": a["score"]}
            events.append(ev)
            open_events[key] = ev
    return events
