"""Multi-object tracking: Kalman filter + two-stage association (ByteTrack style).

Implemented directly on numpy/scipy rather than pulling a tracking library, so the
association logic is readable and every threshold is visible.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between two sets of boxes given as x1,y1,x2,y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    xx1 = np.maximum(ax1, bx1)
    yy1 = np.maximum(ay1, by1)
    xx2 = np.minimum(ax2, bx2)
    yy2 = np.minimum(ay2, by2)
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / np.clip(area_a + area_b - inter, 1e-9, None)


class KalmanBox:
    """Constant-velocity Kalman filter on (cx, cy, aspect, height) + their rates."""

    def __init__(self, box: np.ndarray):
        z = self._to_z(box)
        self.mean = np.zeros(8, dtype=np.float64)
        self.mean[:4] = z
        self.cov = np.eye(8) * 10.0
        self.cov[4:, 4:] *= 100.0
        f = np.eye(8)
        for i in range(4):
            f[i, i + 4] = 1.0
        self.f = f
        self.h = np.eye(4, 8)
        self.q = np.eye(8) * 0.01
        self.q[4:, 4:] *= 0.1
        self.r = np.eye(4) * 1.0

    @staticmethod
    def _to_z(box: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = box
        w = max(x2 - x1, 1.0)
        h = max(y2 - y1, 1.0)
        return np.array([x1 + w / 2, y1 + h / 2, w / h, h], dtype=np.float64)

    @staticmethod
    def _to_box(mean: np.ndarray) -> np.ndarray:
        cx, cy, a, h = mean[:4]
        w = max(a * h, 1.0)
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])

    def predict(self) -> np.ndarray:
        self.mean = self.f @ self.mean
        self.cov = self.f @ self.cov @ self.f.T + self.q
        return self._to_box(self.mean)

    def update(self, box: np.ndarray) -> None:
        z = self._to_z(box)
        y = z - self.h @ self.mean
        s = self.h @ self.cov @ self.h.T + self.r
        k = self.cov @ self.h.T @ np.linalg.inv(s)
        self.mean = self.mean + k @ y
        self.cov = (np.eye(8) - k @ self.h) @ self.cov


class Track:
    def __init__(self, track_id: int, box: np.ndarray, score: float, cls: int, frame: int):
        self.id = track_id
        self.kf = KalmanBox(box)
        self.box = box.astype(np.float32)
        self.score = float(score)
        self.cls = int(cls)
        self.hits = 1
        self.age = 0
        self.since_update = 0
        self.start_frame = frame
        self.confirmed = False
        # short history used by the risk stage
        self.history = deque(maxlen=32)
        self.history.append((frame, *self.box))

    def predict(self) -> np.ndarray:
        self.box = self.kf.predict()
        self.age += 1
        self.since_update += 1
        return self.box

    def update(self, box: np.ndarray, score: float, frame: int) -> None:
        self.kf.update(box)
        self.box = box.astype(np.float32)
        self.score = float(score)
        self.hits += 1
        self.since_update = 0
        self.history.append((frame, *self.box))
        if self.hits >= 2:
            self.confirmed = True


class Tracker:
    """Two-stage IoU association: confident detections first, then low-score ones."""

    def __init__(self, high_thr: float = 0.5, low_thr: float = 0.1,
                 match_iou: float = 0.3, low_match_iou: float = 0.5,
                 max_lost: int = 30):
        self.high_thr = high_thr
        self.low_thr = low_thr
        self.match_iou = match_iou
        self.low_match_iou = low_match_iou
        self.max_lost = max_lost
        self.tracks: list[Track] = []
        self.next_id = 1

    def update(self, dets: np.ndarray, frame: int) -> list[Track]:
        """dets: (N, 6) x1,y1,x2,y2,score,class. Returns tracks updated this frame."""
        high = dets[dets[:, 4] >= self.high_thr] if len(dets) else dets
        low = dets[(dets[:, 4] >= self.low_thr) & (dets[:, 4] < self.high_thr)] if len(dets) else dets

        for t in self.tracks:
            t.predict()

        matched_track_ids = set()
        matched_det_ids = set()

        # stage 1: tracks vs confident detections
        if len(self.tracks) and len(high):
            tb = np.stack([t.box for t in self.tracks])
            iou = iou_matrix(tb, high[:, :4])
            rows, cols = linear_sum_assignment(-iou)
            for r, c in zip(rows, cols):
                if iou[r, c] >= self.match_iou:
                    self.tracks[r].update(high[c, :4], high[c, 4], frame)
                    matched_track_ids.add(r)
                    matched_det_ids.add(c)

        # stage 2: unmatched tracks vs low-score detections (ByteTrack's second pass)
        rest_tracks = [i for i in range(len(self.tracks)) if i not in matched_track_ids]
        rest_dets = [i for i in range(len(high)) if i not in matched_det_ids]
        if rest_tracks and len(low):
            tb = np.stack([self.tracks[i].box for i in rest_tracks])
            iou = iou_matrix(tb, low[:, :4])
            rows, cols = linear_sum_assignment(-iou)
            for r, c in zip(rows, cols):
                if iou[r, c] >= self.low_match_iou:
                    self.tracks[rest_tracks[r]].update(low[c, :4], low[c, 4], frame)
                    matched_track_ids.add(rest_tracks[r])
                    matched_det_ids.add(len(high) + c)

        # unmatched confident detections start new tracks
        for i in range(len(high)):
            if i not in matched_det_ids:
                self.tracks.append(Track(self.next_id, high[i, :4], high[i, 4], int(high[i, 5]), frame))
                self.next_id += 1

        self.tracks = [t for t in self.tracks if t.since_update <= self.max_lost]
        return [t for t in self.tracks if t.since_update == 0 and t.confirmed]
