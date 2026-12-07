"""Unit tests for the geometry and scoring code. No model, no video needed.

    python tests/test_core.py
"""
from __future__ import annotations

import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detect import letterbox, nms
from src.risk import RiskEngine, fit_rate, merge_alerts, point_in_polygon
from src.track import KalmanBox, Track, iou_matrix

FAILS = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol


def test_letterbox():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    out, r, dx, dy = letterbox(img, 640)
    check("letterbox output is square", out.shape == (640, 640, 3))
    check("letterbox scale keeps the long side", close(r, 0.5))
    check("letterbox pads vertically only", dx == 0 and dy == 140)


def test_nms():
    boxes = np.array([[0, 0, 100, 100], [5, 5, 105, 105], [300, 300, 400, 400]], dtype=float)
    scores = np.array([0.9, 0.8, 0.7])
    keep = nms(boxes, scores, 0.45)
    check("nms collapses overlapping boxes", len(keep) == 2)
    check("nms keeps the highest score of a cluster", keep[0] == 0)


def test_iou():
    a = np.array([[0.0, 0, 10, 10]])
    b = np.array([[0.0, 0, 10, 10], [10.0, 0, 20, 10]])
    m = iou_matrix(a, b)
    check("iou of identical boxes is 1", close(m[0, 0], 1.0))
    check("iou of touching boxes is 0", close(m[0, 1], 0.0))
    check("iou against an empty set is empty", iou_matrix(a, np.zeros((0, 4))).shape == (1, 0))


def test_kalman_constant_velocity():
    kf = KalmanBox(np.array([0.0, 0.0, 100.0, 100.0]))
    for i in range(1, 11):
        kf.predict()
        kf.update(np.array([10.0 * i, 0.0, 100.0 + 10.0 * i, 100.0]))
    check("kalman tracks a constant velocity in x", close(kf.mean[4], 10.0, 1.0))


def test_fit_rate():
    samples = [(t * 0.1, 100.0 + 20.0 * t * 0.1) for t in range(10)]
    slope, last = fit_rate(samples)
    check("fit_rate recovers a known slope", close(slope, 20.0, 1e-3))
    check("fit_rate returns the last value", close(last, 100.0 + 20.0 * 0.9, 1e-6))


def test_ttc_identity():
    """h = k/d, so a true approach gives TTC = h / (dh/dt) = (d0 - v t) / v.

    The estimator fits a straight line over a window and h(t) is not linear, so the
    estimate lags the instantaneous value. The test bounds that lag instead of
    pretending the fit is exact: the score is a risk band, not a stopwatch.
    """
    k, d0, v = 4000.0, 60.0, 12.0
    samples = [(t * 0.1, k / (d0 - v * t * 0.1)) for t in range(8)]
    slope, last = fit_rate(samples)
    estimated = last / slope
    true_now = (d0 - v * 0.7) / v
    check("ttc estimate is within 30% of the true instantaneous ttc",
          abs(estimated - true_now) / true_now < 0.30)


def test_point_in_polygon():
    poly = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    check("point inside polygon", point_in_polygon(5, 5, poly))
    check("point outside polygon", not point_in_polygon(15, 5, poly))


def _track(tid, box, cls=2, hits=3):
    t = Track(tid, np.array(box, dtype=np.float32), 0.9, cls, frame=0)
    t.hits = hits
    t.confirmed = True
    return t


def test_engine_scores_an_approaching_object():
    """A car whose box grows inside the ego corridor must score above a static one."""
    eng = RiskEngine(fps=10.0)
    shape = (720, 1280)
    growing = _track(1, [560, 300, 720, 460])
    growing.history = deque(
        [(i, 560 - 6 * i, 300 - 6 * i, 720 + 6 * i, 460 + 6 * i) for i in range(8)], maxlen=32)
    fr = eng.update(7, [growing], shape)
    check("approaching track produces a positive score", fr["max_risk"] > 0.2)
    check("approaching track reports a finite ttc", np.isfinite(fr["risks"][0].ttc))

    eng2 = RiskEngine(fps=10.0)
    static = _track(2, [560, 300, 720, 460])
    static.history = deque([(i, 560, 300, 720, 460) for i in range(8)], maxlen=32)
    fr2 = eng2.update(7, [static], shape)
    check("static track scores zero", fr2["max_risk"] < 0.05)


def test_engine_flags_a_corridor_intrusion():
    """Intrusion needs the track to have been seen outside the path first."""
    eng = RiskEngine(fps=10.0)
    shape = (720, 1280)
    entering = _track(3, [100.0, 300.0, 260.0, 460.0])
    xs = [100.0, 240.0, 420.0, 600.0]
    fr = None
    for i, x in enumerate(xs):
        entering.box = np.array([x, 300.0, x + 160.0, 460.0], dtype=np.float32)
        # the risk stage needs a few samples before it judges a track at all
        entering.history = deque([(j, xs[j], 300.0, xs[j] + 160.0, 460.0) for j in range(i + 1)],
                                 maxlen=32)
        fr = eng.update(i, [entering], shape)
    check("side entry produces intrusion", fr["features"]["intrusion"] > 0)


def test_merge_alerts():
    raw = [
        {"kind": "risk", "ids": [1], "ttc": 0.9, "score": 0.6, "frame": 10, "t": 1.0},
        {"kind": "risk", "ids": [1], "ttc": 0.7, "score": 0.7, "frame": 15, "t": 1.5},
        {"kind": "risk", "ids": [1], "ttc": 0.6, "score": 0.8, "frame": 200, "t": 20.0},
    ]
    events = merge_alerts(raw, gap_frames=15)
    check("close alerts merge into one event", len(events) == 2)
    check("merged event keeps the worst ttc", close(events[0]["peak_ttc"], 0.7))
    check("merged event spans both frames", events[0]["start_frame"] == 10 and events[0]["end_frame"] == 15)


if __name__ == "__main__":
    for fn in [v for k, v in sorted(globals().items()) if k.startswith("test_")]:
        fn()
    print()
    if FAILS:
        print(f"{len(FAILS)} failing: {FAILS}")
        sys.exit(1)
    print("all tests passed")
