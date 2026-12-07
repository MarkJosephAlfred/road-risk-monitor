"""YOLOv8n (COCO) detection in ONNX Runtime.

The detector is pretrained on COCO and used as-is. Nothing here trains it.
Everything downstream (tracking, risk scoring, evaluation) is written in this repo.
"""
from __future__ import annotations

import cv2
import numpy as np
import onnxruntime as ort

# COCO ids worth tracking on a road scene.
KEEP = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def letterbox(img: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Resize keeping aspect ratio and pad to a square. Returns image, scale, dx, dy."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = resized
    return canvas, r, dx, dy


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Greedy non-maximum suppression. boxes are x1,y1,x2,y2."""
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a1 = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a2 = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.clip(a1 + a2 - inter, 1e-9, None)
        order = rest[iou <= iou_thr]
    return np.array(keep, dtype=int)


class Detector:
    """Thin wrapper over the ONNX graph: preprocess, run, decode, NMS."""

    def __init__(self, model_path: str, size: int = 640, conf: float = 0.25,
                 iou: float = 0.45, threads: int = 0):
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.size = size
        self.conf = conf
        self.iou = iou

    def preprocess(self, img: np.ndarray):
        lb, r, dx, dy = letterbox(img, self.size)
        x = lb[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        return np.ascontiguousarray(x), r, dx, dy

    def infer(self, x: np.ndarray) -> np.ndarray:
        return self.sess.run(None, {self.input_name: x})[0]

    def postprocess(self, out: np.ndarray, r: float, dx: int, dy: int,
                    shape: tuple[int, int]) -> np.ndarray:
        """out is (1, 4 + n_classes, n_boxes). Returns (N, 6): x1,y1,x2,y2,score,class."""
        pred = out[0].T
        cls_scores = pred[:, 4:]
        cls_ids = cls_scores.argmax(1)
        scores = cls_scores[np.arange(pred.shape[0]), cls_ids]
        keep_mask = (scores >= self.conf) & np.isin(cls_ids, list(KEEP))
        if not keep_mask.any():
            return np.zeros((0, 6), dtype=np.float32)
        p, s, c = pred[keep_mask], scores[keep_mask], cls_ids[keep_mask]
        cx, cy, bw, bh = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
        # undo letterbox padding and scaling
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - dx) / r
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - dy) / r
        h, w = shape
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)
        out_rows = []
        for cid in np.unique(c):
            idx = np.where(c == cid)[0]
            for k in nms(boxes[idx], s[idx], self.iou):
                j = idx[k]
                out_rows.append([*boxes[j], s[j], cid])
        if not out_rows:
            return np.zeros((0, 6), dtype=np.float32)
        return np.asarray(out_rows, dtype=np.float32)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        x, r, dx, dy = self.preprocess(img)
        return self.postprocess(self.infer(x), r, dx, dy, img.shape[:2])
