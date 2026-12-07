#!/usr/bin/env python3
"""Two local-GPU jobs for the Egyptian road-safety work.

JOB A  labels : YOLOv8x at 1280 px over the Egyptian image set, written as YOLO
                label files in the same format the dataset repo already uses, so
                they drop in as better pre-labels to hand-correct.

JOB B  sweep  : 4 detector sizes x 2 input sizes x 6 size-drop thresholds over
                the 108 labelled QUT clips. Detection runs once per (model,
                imgsz) and is cached; the threshold sweep replays the cache
                through the road-risk-monitor tracker and risk engine.

This file lives at tools/run_gpu_jobs.py inside road-risk-monitor. Run it from the
root of that checkout (Windows or Linux, same commands):

    python tools/run_gpu_jobs.py doctor
    python tools/run_gpu_jobs.py labels --data-repo ../egyptian-road-scene-dataset
    python tools/run_gpu_jobs.py sweep

--risk-repo defaults to the checkout this file lives in, --data to <risk-repo>/data/qut
and --data-repo to ../egyptian-road-scene-dataset next to it.

Every step is resumable: re-running a command skips work already on disk.
Nothing here writes to either repository; output goes to --out.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

SCRIPT_VERSION = "1.0"
# The road-risk-monitor checkout this file lives in, so the defaults work from any
# working directory instead of assuming the tool was dropped next to the repos.
REPO_ROOT = Path(__file__).resolve().parents[1]
# COCO class ids that actually have instances in the Egyptian label set:
# bicycle, car, motorcycle, bus, truck (see data/data.yaml in that repo).
CLASSES = [1, 2, 3, 5, 7]
CLASS_NAMES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
# The published alert threshold in road-risk-monitor (results/model.json).
ALERT_SCORE = 0.33


# --------------------------------------------------------------------------- io
def say(msg: str = "") -> None:
    print(msg, flush=True)


def die(msg: str, hint: str | None = None) -> None:
    say("")
    say("ERROR: " + msg)
    if hint:
        say("WHAT TO DO: " + hint)
    raise SystemExit(2)


def safe_name(s: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in s)


def hms(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, m, s = seconds // 3600, (seconds % 3600) // 60, seconds % 60
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


# ------------------------------------------------------------------- device io
def import_torch():
    try:
        import torch
    except ImportError:
        die("PyTorch is not installed in this Python.",
            "run the pip line in README.md, then try again.")
    return torch


def import_ultralytics():
    try:
        from ultralytics import YOLO
    except ImportError:
        die("ultralytics is not installed in this Python.",
            "run the pip line in README.md, then try again.")
    except Exception as exc:                      # broken torch install, bad CUDA, ...
        die(f"ultralytics failed to import: {exc}",
            "the pip install is probably incomplete; re-run the pip line.")
    return YOLO


def pick_device(want: str = "auto"):
    """Return (device string for ultralytics, human description, is_gpu)."""
    torch = import_torch()
    if want == "cpu":
        return "cpu", "CPU (forced)", False
    if want != "auto":
        return want, f"device {want} (forced)", True
    if not torch.cuda.is_available():
        return "cpu", "CPU (no CUDA device found)", False
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    desc = f"{name}, {vram:.1f} GB, compute {cap[0]}.{cap[1]}"
    if cap[0] < 8:
        say("")
        say(f"NOTE: this GPU is a {name} (compute {cap[0]}.{cap[1]}).")
        say("      It has no tensor cores, so fp16 inference runs several times")
        say("      slower than on the RTX 4060 these defaults are sized for.")
        say("      The run will still work, it will just take longer.")
    if vram < 6.5:
        say("")
        say(f"NOTE: only {vram:.1f} GB of VRAM. Batch sizes will drop automatically.")
    return "0", desc, True


def precision_kwargs(on_gpu: bool) -> dict:
    """fp16 on the GPU: ultralytics 8.4 renamed `half` to `quantize=16`."""
    if not on_gpu:
        return {}
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16}
    except Exception:
        pass
    return {"half": True}


def is_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "cuda error" in text and "memory" in text


def free_vram():
    torch = import_torch()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------- doctor
def cmd_doctor(args) -> None:
    say("=" * 68)
    say("ENVIRONMENT CHECK")
    say("=" * 68)
    say(f"python        {sys.version.split()[0]}  ({platform.system()} {platform.machine()})")
    torch = import_torch()
    say(f"torch         {torch.__version__}  (cuda build: {torch.version.cuda or 'none, CPU only'})")
    try:
        import ultralytics
        say(f"ultralytics   {ultralytics.__version__}")
    except Exception as exc:
        say(f"ultralytics   MISSING ({exc})")
    for mod in ("cv2", "numpy", "scipy"):
        try:
            m = __import__(mod)
            say(f"{mod:<13} {getattr(m, '__version__', '?')}")
        except Exception as exc:
            say(f"{mod:<13} MISSING ({exc})")
    say("")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        say(f"GPU           {torch.cuda.get_device_name(0)}")
        say(f"  VRAM        {p.total_memory / 1e9:.1f} GB")
        say(f"  capability  {p.major}.{p.minor}")
        say(f"  torch sees  {torch.cuda.device_count()} device(s)")
    else:
        say("GPU           none visible to torch. Both jobs will run on the CPU,")
        say("              which works but is roughly 50-150x slower.")
    say("")
    say("DATA")
    risk = Path(args.risk_repo)
    data = Path(args.data)
    dset = Path(args.data_repo)
    say(f"  risk repo   {risk}  {'ok' if (risk / 'src' / 'risk.py').exists() else 'NOT FOUND'}")
    say(f"  clip dir    {data}  {'ok' if data.is_dir() else 'NOT FOUND'}")
    if data.is_dir():
        say(f"              {len(glob.glob(str(data / '*.mp4')))} mp4 clips")
    say(f"  image repo  {dset}  {'ok' if (dset / 'data').is_dir() else 'NOT FOUND'}")
    if (dset / "data" / "images").is_dir():
        say(f"              {len(glob.glob(str(dset / 'data' / 'images' / '*.jpg')))} images")
    say("")
    say("If a line above says NOT FOUND, pass the right path with --risk-repo,")
    say("--data or --data-repo. Nothing is written by this command.")
    say("=" * 68)


# --------------------------------------------------------- job A: pre-labels
def _existing_label_counts(labels_dir: Path, stems) -> dict:
    """How many boxes the shipped machine labels have, for comparison."""
    counts = {c: 0 for c in CLASSES}
    files = 0
    for stem in stems:
        p = labels_dir / (stem + ".txt")
        if not p.exists():
            continue
        files += 1
        for line in p.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5:
                try:
                    counts[int(parts[0])] = counts.get(int(parts[0]), 0) + 1
                except ValueError:
                    pass
    return {"label_files": files, "boxes_per_class": counts,
            "boxes_total": sum(counts.values())}


def cmd_labels(args) -> None:
    YOLO = import_ultralytics()
    import torch

    images_dir = Path(args.images)
    if not images_dir.is_dir():
        die(f"image folder not found: {images_dir}",
            "run `python tools/download_data.py` inside the egyptian-road-scene-dataset "
            "repo first (224 MB), or pass --images to a folder of jpgs.")
    images = sorted(glob.glob(str(images_dir / "*.jpg")))
    if not images:
        die(f"no .jpg files in {images_dir}",
            "run `python tools/download_data.py` inside the dataset repo.")
    if args.limit:
        images = images[: args.limit]

    out = Path(args.out) / "labels_1280"
    label_dir = out / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)

    device, desc, on_gpu = pick_device(args.device)
    say(f"JOB A: {args.weights} at {args.imgsz} px over {len(images)} images")
    say(f"device: {desc}")
    say(f"output: {label_dir}")
    say("")

    say(f"loading {args.weights} (downloads ~130 MB the first time)...")
    try:
        model = YOLO(args.weights)
    except Exception as exc:
        die(f"could not load {args.weights}: {exc}",
            "check the internet connection, or pass --weights with a local .pt file.")

    batch = args.batch
    done = 0
    t0 = time.time()
    records = []
    per_class = {c: 0 for c in CLASSES}
    i = 0
    while i < len(images):
        chunk = images[i: i + batch]
        try:
            results = model.predict(chunk, imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                    max_det=300, classes=CLASSES, device=device,
                                    verbose=False, **precision_kwargs(on_gpu))
        except Exception as exc:
            if is_oom(exc) and batch > 1:
                batch = max(1, batch // 2)
                free_vram()
                say(f"  out of VRAM at batch {batch * 2}: dropping to batch {batch} and retrying")
                continue
            die(f"inference failed: {exc}",
                "if this is a CUDA error, try again with --device cpu to confirm the "
                "model itself is fine, then reinstall the CUDA build of torch.")
        for path, r in zip(chunk, results):
            h, w = r.orig_shape
            boxes = []
            for b in r.boxes:
                x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
                cls = int(b.cls[0])
                boxes.append({"cls": cls, "conf": round(float(b.conf[0]), 4),
                              "xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                              "cx": round((x1 + x2) / 2 / w, 6), "cy": round((y1 + y2) / 2 / h, 6),
                              "bw": round((x2 - x1) / w, 6), "bh": round((y2 - y1) / h, 6)})
                per_class[cls] = per_class.get(cls, 0) + 1
            stem = Path(path).stem
            with open(label_dir / (stem + ".txt"), "w", encoding="utf-8") as f:
                for b in boxes:
                    f.write(f"{b['cls']} {b['cx']:.6f} {b['cy']:.6f} {b['bw']:.6f} {b['bh']:.6f}\n")
            records.append({"image": Path(path).name, "w": w, "h": h,
                            "n_boxes": len(boxes), "boxes": boxes})
        i += len(chunk)
        done += len(chunk)
        rate = done / max(time.time() - t0, 1e-6)
        eta = (len(images) - done) / rate if rate else 0
        say(f"  {done}/{len(images)} images  {rate:.1f} img/s  eta {hms(eta)}  batch {batch}")

    elapsed = time.time() - t0
    ref = {}
    ref_dir = Path(args.data_repo) / "data" / "labels"
    if ref_dir.is_dir():
        ref = _existing_label_counts(ref_dir, [Path(p).stem for p in images])

    summary = {
        "job": "labels",
        "script_version": SCRIPT_VERSION,
        "config": {"weights": args.weights, "imgsz": args.imgsz, "conf": args.conf,
                   "iou": args.iou, "max_det": 300, "classes": CLASSES,
                   "device": desc, "batch_final": batch, "limit": args.limit,
                   "ultralytics": _version("ultralytics"), "torch": _version("torch"),
                   "images_dir": str(images_dir)},
        "images": len(records),
        "boxes_total": sum(per_class.values()),
        "boxes_per_class": per_class,
        "seconds": round(elapsed, 1),
        "images_per_second": round(len(records) / max(elapsed, 1e-6), 2),
        "shipped_machine_labels_same_images": ref,
        "per_image": records,
    }
    write_json(summary, out / "labels_1280.json")
    say("")
    say(f"wrote {len(records)} label files and labels_1280.json in {hms(elapsed)}")
    say("boxes by class: " + ", ".join(f"{CLASS_NAMES.get(c, c)} {n}" for c, n in per_class.items()))
    if ref:
        say("the shipped machine labels for the same images: "
            + ", ".join(f"{CLASS_NAMES.get(c, c)} {n}" for c, n in ref["boxes_per_class"].items())
            + f" (total {ref['boxes_total']})")
    say("")
    say("Next: point your annotator at data/labels and correct these instead of drawing")
    say("from scratch. Keep the shipped folder untouched so the two can be compared.")


def _version(mod: str) -> str:
    try:
        return getattr(__import__(mod), "__version__", "?")
    except Exception:
        return "missing"


# ------------------------------------------------- job B: frame + det caches
def load_risk_modules(risk_repo: Path):
    """Import the repo's own tracker and risk engine. Nothing is reimplemented."""
    root = str(risk_repo.resolve())
    if not (Path(root) / "src" / "risk.py").exists():
        die(f"{root}/src/risk.py not found",
            "pass --risk-repo pointing at your clone of road-risk-monitor.")
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from src.track import Tracker
        from src.risk import RiskEngine, merge_alerts
        from src.common import open_video
    except ImportError as exc:
        die(f"could not import the repo's pipeline: {exc}",
            "run the pip line in README.md from the same Python you are using here.")
    return Tracker, RiskEngine, merge_alerts, open_video


def category_of(path) -> str:
    """Copy of the repo's filename parser (src/evaluate.py), kept local so this
    script does not need onnxruntime, which the risk code itself does not use."""
    name = Path(path).name.replace(" ", "_")
    for c in ("Near_Crash", "Outliers", "Normal", "Crash"):
        if name.startswith(c):
            return c.replace("_", " ")
    return "Unknown"


def _boxes_from_result(r):
    """ultralytics result -> (N, 6) array x1,y1,x2,y2,score,class."""
    import numpy as np
    rows = [[float(v) for v in b.xyxy[0]] + [float(b.conf[0]), int(b.cls[0])] for b in r.boxes]
    return np.asarray(rows, dtype=np.float32).reshape(-1, 6)


def torch_runner(model, imgsz, conf, iou, device, on_gpu):
    """Detection through ultralytics PyTorch weights: batched, GPU, fast."""
    def run(imgs):
        res = model.predict(imgs, imgsz=imgsz, conf=conf, iou=iou, max_det=300,
                            classes=CLASSES, device=device, verbose=False,
                            **precision_kwargs(on_gpu))
        return [_boxes_from_result(r) for r in res]
    return run


def onnx_runner(onnx_path, imgsz, conf, iou):
    """Detection through the repo's own src/detect.py, the path the published
    numbers came from. Slower, but reproduces results/clip_scores.csv."""
    try:
        from src.detect import Detector
    except ImportError as exc:
        die(f"could not import the repo's src/detect.py: {exc}",
            "install onnxruntime and onnx (both are in the pip line) and point "
            "--risk-repo at the road-risk-monitor clone.")
    det = Detector(str(onnx_path), size=imgsz, conf=conf, iou=iou)

    def run(imgs):
        return [det(img) for img in imgs]
    return run


def export_onnx(weights: Path, out_dir: Path) -> Path:
    """One dynamic-input ONNX graph per model, so src/detect.py can run at any size."""
    out = out_dir / (Path(weights).stem + ".onnx")
    if out.exists():
        return out
    out_dir.mkdir(parents=True, exist_ok=True)
    say(f"exporting {Path(weights).name} to ONNX (dynamic input size, a minute or two)...")
    import shutil
    try:
        from ultralytics import YOLO
        exported = YOLO(str(weights)).export(format="onnx", imgsz=640, dynamic=True, opset=12)
    except Exception as exc:
        die(f"ONNX export of {Path(weights).name} failed: {exc}",
            "the `onnx` package is the usual cause; re-run the pip line in README.md.")
    shutil.move(str(exported), str(out))
    return out


def detect_clip(run_batch, clip: Path, clip_cache: Path, imgsz: int, batch: int, key: str,
                sample_fps: float, open_video, say_prefix: str = "") -> tuple[int, float, int]:
    """Run one (model, imgsz) over one clip and cache the raw detections.

    Frames are decoded from the video and never written to disk, so the cached
    boxes are the ones the repo would produce, not boxes found in a re-encoded
    copy of the clip. run_batch(images) returns one (N, 6) array per image:
    x1, y1, x2, y2, score, class. Returns (frames, seconds_spent, working_batch).
    """
    import numpy as np
    out = clip_cache / f"dets_{key}.npz"
    if out.exists():
        try:
            return int(len(np.load(out)["frames"])), 0.0, batch
        except Exception:
            out.unlink()                      # half-written by a killed run
    clip_cache.mkdir(parents=True, exist_ok=True)
    rows, idxs, times, hws = [], [], [], []
    t0 = time.time()

    def run_buffer(buf):
        outs = run_batch([b[2] for b in buf])
        for (idx, t, img), boxes in zip(buf, outs):
            idxs.append(int(idx))
            times.append(round(float(t), 4))
            hws.append([int(img.shape[0]), int(img.shape[1])])
            for b in boxes:
                rows.append((int(idx), float(b[0]), float(b[1]), float(b[2]),
                             float(b[3]), float(b[4]), int(b[5])))

    def process(chunk) -> bool:
        nonlocal batch
        try:
            run_buffer(chunk)
            return True
        except Exception as exc:
            if is_oom(exc) and batch > 1:
                batch = max(1, batch // 2)
                free_vram()
                say(f"{say_prefix}  out of VRAM: batch -> {batch}")
                return False
            die(f"detection failed on {clip.name}: {exc}",
                "if this is a CUDA error, try --device cpu on one clip to confirm "
                "the model runs, then fix the torch/CUDA install.")

    buf = []
    for idx, t, img in open_video(str(clip), sample_fps):
        buf.append((idx, t, img))
        while len(buf) >= batch:
            if not process(buf[:batch]):
                continue
            del buf[:batch]
    while buf:
        if not process(buf[:batch]):
            continue
        del buf[:batch]
    arr = np.asarray(rows, dtype=np.float32).reshape(-1, 7)
    np.savez_compressed(out, dets=arr,
                        frames=np.asarray(idxs, dtype=np.int32),
                        times=np.asarray(times, dtype=np.float32),
                        hw=np.asarray(hws, dtype=np.int32).reshape(-1, 2))
    return len(idxs), time.time() - t0, batch


# --------------------------------------------------------- job B: replay sweep
def replay_clip(clip_name: str, clip_cache: Path, key: str, drop_px: float,
                sample_fps: float, Tracker, RiskEngine, merge_alerts) -> dict:
    """Feed cached detections back through the repo's tracker and risk engine.

    Detections whose box height is below drop_px are removed before tracking,
    which is what a weaker detector would have produced: no detection means no
    track, and the track dies after the tracker's own max_lost frames.
    """
    import numpy as np
    from collections import defaultdict
    path = clip_cache / f"dets_{key}.npz"
    if not path.exists():
        return {}
    data = np.load(path)
    arr, frames, hw = data["dets"], data["frames"], data["hw"]
    by_frame = defaultdict(list)
    for row in arr:
        by_frame[int(row[0])].append(row)
    trk = Tracker()
    eng = RiskEngine(fps=sample_fps)
    scores, alerts, n_dets = [], [], 0
    for k, frame_index in enumerate(frames):
        idx = int(frame_index)
        keep = [r for r in by_frame.get(idx, []) if (r[4] - r[2]) >= drop_px]
        n_dets += len(keep)
        dets = (np.asarray(keep, dtype=np.float32)[:, 1:7] if keep
                else np.zeros((0, 6), dtype=np.float32))
        tracks = trk.update(dets, idx)
        out = eng.update(idx, tracks, (int(hw[k][0]), int(hw[k][1])))
        feats = out["features"]
        scores.append(feats["proximity"] + 0.5 * feats["intrusion"])
        alerts.extend(out["alerts"])
    events = merge_alerts(alerts)
    peak_i = int(max(range(len(scores)), key=lambda k: scores[k])) if scores else 0
    duration = len(scores) / sample_fps
    first_t = min((e["start_t"] for e in events), default=None)
    score = float(max(scores)) if scores else 0.0
    return {
        "clip": clip_name,
        "category": category_of(clip_name),
        "frames": len(scores),
        "duration_s": round(duration, 2),
        "score": round(score, 4),
        "max_risk": round(min(1.0, score), 4),
        "alerted": bool(score >= ALERT_SCORE),
        "event_count": len(events),
        "alerted_event": bool(events),
        "first_alert_t": first_t,
        "peak_t": round(peak_i / sample_fps, 2),
        "lead_to_clip_end_s": round(duration - first_t, 2) if first_t is not None else None,
        "lead_to_peak_s": round(peak_i / sample_fps - first_t, 2) if first_t is not None else None,
        "dets_per_frame": round(n_dets / max(len(scores), 1), 2),
        "tracks_created": trk.next_id - 1,
    }


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    m = len(xs) // 2
    return round(xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2, 2)


def auc_of(scores, labels) -> float | None:
    """Same definition as the repo's src/evaluate.py: ties count half."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 3)


def summarise(rows) -> dict:
    labelled = [r for r in rows if r["category"] in ("Crash", "Near Crash", "Normal")]
    pos = [r for r in labelled if r["category"] != "Normal"]
    neg = [r for r in labelled if r["category"] == "Normal"]
    by_cat = {}
    for cat in ("Near Crash", "Crash", "Normal"):
        sub = [r for r in labelled if r["category"] == cat]
        if sub:
            by_cat[cat] = {"n": len(sub), "alert_rate": _mean([1.0 if r["alerted"] else 0.0 for r in sub]),
                           "mean_score": _mean([r["score"] for r in sub])}
    alerted_pos = [r for r in pos if r["alerted"]]
    return {
        "n_clips": len(labelled),
        "n_positive": len(pos),
        "n_negative": len(neg),
        "auc": auc_of([r["score"] for r in labelled],
                      [1 if r["category"] != "Normal" else 0 for r in labelled]),
        "alert_rate_near_crash": by_cat.get("Near Crash", {}).get("alert_rate"),
        "alert_rate_crash": by_cat.get("Crash", {}).get("alert_rate"),
        "alert_rate_normal": by_cat.get("Normal", {}).get("alert_rate"),
        "alert_rate_positives": _mean([1.0 if r["alerted"] else 0.0 for r in pos]),
        "alert_rate_positives_events": _mean([1.0 if r["alerted_event"] else 0.0 for r in pos]),
        "mean_score_normal": by_cat.get("Normal", {}).get("mean_score"),
        "mean_score_positives": _mean([r["score"] for r in pos]),
        "median_lead_to_clip_end_s": _median([r["lead_to_clip_end_s"] for r in alerted_pos]),
        "median_lead_to_peak_s": _median([r["lead_to_peak_s"] for r in alerted_pos]),
        "n_alerted_positives": len(alerted_pos),
        "dets_per_frame": _mean([r["dets_per_frame"] for r in rows]),
        "tracks_per_clip": _mean([r["tracks_created"] for r in rows]),
    }


CSV_COLUMNS = [
    "model", "imgsz", "drop_px", "n_clips", "auc",
    "alert_rate_near_crash", "alert_rate_crash", "alert_rate_normal",
    "alert_rate_positives", "alert_rate_positives_events",
    "median_lead_to_clip_end_s", "median_lead_to_peak_s", "n_alerted_positives",
    "mean_score_normal", "mean_score_positives", "dets_per_frame", "tracks_per_clip",
    "detect_seconds", "detect_fps", "sample_fps", "conf", "iou", "max_det",
    "device", "ultralytics", "torch", "script_version",
]


def print_summary(cells, drops) -> None:
    base = [c for c in cells if c["drop_px"] == drops[0] and c["auc"] is not None]
    if not base:
        say("no cells with a valid AUC: check that the clip set has both categories.")
        return
    best = max(base, key=lambda c: c["auc"])
    say("")
    say("=" * 78)
    say(f"BEST CONFIGURATION AT NO DROPPING: {best['model']} @ {best['imgsz']}  "
        f"AUC {best['auc']:.3f}")
    say("=" * 78)
    say(f"{'drop (px)':>10} {'AUC':>6} {'near-crash alert':>17} {'normal alert':>13} "
        f"{'lead to end':>12}")
    mine = [c for c in cells if c["model"] == best["model"] and c["imgsz"] == best["imgsz"]]
    mine.sort(key=lambda c: c["drop_px"])

    def fmt(x, nd=2):
        return "-" if x is None else f"{x:.{nd}f}"

    for c in mine:
        lead = c["median_lead_to_clip_end_s"]
        say(f"{c['drop_px']:>10} {fmt(c['auc'], 3):>6} {fmt(c['alert_rate_near_crash']):>17} "
            f"{fmt(c['alert_rate_normal']):>13} {fmt(lead, 1) + ' s' if lead is not None else '-':>12}")
    say("")
    say("AUC by model, at the two thresholds that matter")
    say(f"{'model @ imgsz':<20} " + " ".join(f"{'drop ' + str(d):>9}" for d in drops))
    for model in sorted({c["model"] for c in cells}):
        for imgsz in sorted({c["imgsz"] for c in cells if c["model"] == model}):
            row = {c["drop_px"]: c["auc"] for c in cells
                   if c["model"] == model and c["imgsz"] == imgsz}
            say(f"{model + ' @ ' + str(imgsz):<20} "
                + " ".join(f"{fmt(row.get(d), 3):>9}" for d in drops))
    a0 = best["auc"]
    for d in drops[1:]:
        cell = next((c for c in mine if c["drop_px"] == d), None)
        if cell and cell["auc"] is not None:
            say(f"  dropping boxes under {d} px moves AUC from {a0:.3f} to {cell['auc']:.3f} "
                f"({cell['auc'] - a0:+.3f})")
    say("")
    say("lead to end = seconds between the first alert and the end of the clip, which is")
    say("a proxy: the QUT set labels whole clips, not the instant of the event.")


def cmd_sweep(args) -> None:
    import torch
    YOLO = import_ultralytics()
    risk_repo = Path(args.risk_repo)
    Tracker, RiskEngine, merge_alerts, open_video = load_risk_modules(risk_repo)

    data = Path(args.data)
    if not data.is_dir():
        die(f"clip folder not found: {data}",
            "run `bash scripts/download_data.sh` inside road-risk-monitor first "
            "(570 MB), or pass --data to where the QUT mp4s are.")
    clips = sorted(Path(p) for p in glob.glob(str(data / "*.mp4")))
    if args.only:
        want = {c.strip().replace("_", " ") for c in args.only.split(",")}
        clips = [c for c in clips if category_of(c) in want]
    if args.limit_clips:
        clips = clips[: args.limit_clips]
    if not clips:
        die(f"no mp4 clips in {data}",
            "run `bash scripts/download_data.sh` inside road-risk-monitor.")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    drops = [float(d) for d in args.drops.split(",") if d.strip()]
    out = Path(args.out)
    cache_root = out / "cache"
    weights_dir = Path(args.weights_dir) if args.weights_dir else out / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    device, desc, on_gpu = pick_device(args.device)

    say("JOB B: degradation sweep")
    say(f"device:      {desc}")
    say(f"clips:       {len(clips)} in {data}")
    say(f"grid:        {len(models)} models x {len(sizes)} input sizes x {len(drops)} thresholds "
        f"= {len(models) * len(sizes) * len(drops)} cells, {len(models) * len(sizes)} detection passes")
    say(f"output:      {out.resolve()}")
    say("")

    # ---- phase 1: one detection pass per (model, imgsz), cached to disk
    pass_stats = {}
    for model_name in models:
        weights = weights_dir / f"{model_name}.pt"
        model, onnx_path = None, None
        if args.detector == "onnx":
            onnx_path = export_onnx(weights, cache_root / "onnx")
        else:
            say(f"loading {weights.name} (downloads the first time it is needed)...")
            try:
                model = YOLO(str(weights))
            except Exception as exc:
                die(f"could not load {weights}: {exc}",
                    "check the internet connection, or put the .pt file in --weights-dir.")
        for imgsz in sizes:
            tag = f"{model_name}@{imgsz}"
            key = f"{args.detector}_{imgsz}"
            if args.detector == "onnx":
                runner, batch = onnx_runner(onnx_path, imgsz, args.conf, args.iou), 1
            else:
                runner = torch_runner(model, imgsz, args.conf, args.iou, device, on_gpu)
                batch = args.batch
            todo = [c for c in clips
                    if not (cache_root / safe_name(c.name) / f"dets_{key}.npz").exists()]
            say(f"[{tag}] {len(clips) - len(todo)}/{len(clips)} clips already cached, "
                f"{len(todo)} to run")
            t0, frames_done = time.time(), 0
            for k, clip in enumerate(todo, 1):
                n, secs, batch = detect_clip(runner, clip, cache_root / safe_name(clip.name),
                                             imgsz, batch, key, args.sample_fps, open_video,
                                             say_prefix=f"[{tag}]")
                frames_done += n
                elapsed = time.time() - t0
                fps = frames_done / max(elapsed, 1e-6)
                eta = (len(todo) - k) * (frames_done / max(k, 1)) / max(fps, 1e-6)
                say(f"[{tag}] {k}/{len(todo)} {clip.name[:46]:<46} {n:4d} frames  "
                    f"{fps:5.1f} frames/s  eta {hms(eta)}")
            elapsed = time.time() - t0
            pass_stats[tag] = {"seconds": round(elapsed, 1), "frames": frames_done,
                               "frames_per_second": round(frames_done / max(elapsed, 1e-6), 2)}
            if frames_done:
                say(f"[{tag}] pass done in {hms(elapsed)} "
                    f"({pass_stats[tag]['frames_per_second']} frames/s)")
        if model is not None:
            del model
        free_vram()

    # ---- phase 2: replay the cache through tracker + risk engine
    say("")
    say("replaying cached detections through the repo's tracker and risk engine")
    cells, clip_rows = [], []
    for model_name in models:
        for imgsz in sizes:
            key = f"{args.detector}_{imgsz}"
            tag = f"{model_name}@{imgsz}"
            for drop in drops:
                rows = []
                for clip in clips:
                    r = replay_clip(clip.name, cache_root / safe_name(clip.name), key, drop,
                                    args.sample_fps, Tracker, RiskEngine, merge_alerts)
                    if r:
                        rows.append(r)
                        clip_rows.append({"model": model_name, "imgsz": imgsz,
                                          "drop_px": drop, **r})
                stats = summarise(rows)
                cell = {"model": model_name, "imgsz": imgsz, "drop_px": drop,
                        "detect_seconds": pass_stats.get(tag, {}).get("seconds"),
                        "detect_fps": pass_stats.get(tag, {}).get("frames_per_second"), **stats}
                cells.append(cell)
                say(f"  {tag:<14} drop<{int(drop):>2} px  AUC {stats['auc']}  "
                    f"normal {stats['alert_rate_normal']}  "
                    f"near-crash {stats['alert_rate_near_crash']}")

    config = {
        "job": "sweep", "script_version": SCRIPT_VERSION,
        "device": desc, "sample_fps": args.sample_fps, "conf": args.conf, "iou": args.iou,
        "max_det": 300, "classes": CLASSES, "models": models, "sizes": sizes, "drops": drops,
        "alert_score": ALERT_SCORE, "clips": len(clips), "clip_dir": str(data.resolve()),
        "detector": args.detector,
        "risk_repo": str(risk_repo.resolve()),
        "ultralytics": _version("ultralytics"), "torch": _version("torch"),
        "pass_stats": pass_stats,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "notes": [
            "clip score = max over sampled frames of (proximity + 0.5 * intrusion), "
            "the same rule as results/clip_scores.csv",
            "alerted = clip score >= 0.33, the published threshold",
            "AUC over Crash + Near Crash (positive) vs Normal (negative); Outliers excluded",
            "lead_to_clip_end_s = clip duration - first alert time; the QUT set has no "
            "event timestamp, so this is a proxy, not the true time before the event",
        ],
    }
    write_json({"config": config, "cells": cells}, out / "sweep_cells.json")
    write_json({"config": config, "rows": clip_rows}, out / "sweep_clips.json")
    with open(out / "sweep_cells.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for c in cells:
            w.writerow({**c, "sample_fps": args.sample_fps, "conf": args.conf, "iou": args.iou,
                        "max_det": 300, "device": desc,
                        "ultralytics": config["ultralytics"], "torch": config["torch"],
                        "script_version": SCRIPT_VERSION})
    print_summary(cells, drops)
    say("")
    say(f"wrote {out / 'sweep_cells.csv'}, sweep_cells.json and sweep_clips.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("doctor", help="print what this machine can do, change nothing")
    d.add_argument("--risk-repo", default=str(REPO_ROOT))
    d.add_argument("--data", default=str(REPO_ROOT / "data" / "qut"))
    d.add_argument("--data-repo", default=str(REPO_ROOT.parent / "egyptian-road-scene-dataset"))
    d.set_defaults(func=cmd_doctor)

    a = sub.add_parser("labels", help="job A: YOLOv8x pre-labels for the Egyptian images")
    a.add_argument("--data-repo", default=str(REPO_ROOT.parent / "egyptian-road-scene-dataset"))
    a.add_argument("--images", default=None, help="default: <data-repo>/data/images")
    a.add_argument("--out", default="road-gpu-results")
    a.add_argument("--weights", default="yolov8x.pt")
    a.add_argument("--imgsz", type=int, default=1280)
    a.add_argument("--conf", type=float, default=0.15, help="0.15, the shipped labels' setting")
    a.add_argument("--iou", type=float, default=0.7, help="0.7, the repo's protocol")
    a.add_argument("--batch", type=int, default=4)
    a.add_argument("--device", default="auto")
    a.add_argument("--limit", type=int, default=0, help="only the first N images (smoke test)")
    a.set_defaults(func=cmd_labels)

    s = sub.add_parser("sweep", help="job B: degradation sweep over the labelled clips")
    s.add_argument("--risk-repo", default=str(REPO_ROOT))
    s.add_argument("--data", default=None, help="default: <risk-repo>/data/qut")
    s.add_argument("--out", default="road-gpu-results")
    s.add_argument("--models", default="yolov8n,yolov8s,yolov8m,yolov8x")
    s.add_argument("--sizes", default="640,1280")
    s.add_argument("--drops", default="0,16,24,32,48,64")
    s.add_argument("--sample-fps", type=float, default=10.0)
    s.add_argument("--conf", type=float, default=0.25, help="0.25, the deployed threshold")
    s.add_argument("--iou", type=float, default=0.45)
    s.add_argument("--batch", type=int, default=8)
    s.add_argument("--device", default="auto")
    s.add_argument("--weights-dir", default=None,
                   help="default: <out>/weights, so downloaded .pt files stay with the results")
    s.add_argument("--detector", default="torch", choices=["torch", "onnx"],
                   help="torch: ultralytics on the GPU, fast (default). "
                        "onnx: the repo's own src/detect.py, reproduces the published numbers, CPU only")
    s.add_argument("--only", default=None, help="comma list of categories, e.g. 'Normal,Near Crash'")
    s.add_argument("--limit-clips", type=int, default=0)
    s.set_defaults(func=cmd_sweep)

    args = ap.parse_args()
    if getattr(args, "images", "x") is None:
        args.images = str(Path(args.data_repo) / "data" / "images")
    if getattr(args, "data", "x") is None:
        args.data = str(Path(args.risk_repo) / "data" / "qut")
    try:
        args.func(args)
    except KeyboardInterrupt:
        say("")
        say("stopped. Everything finished so far is on disk; run the same command again")
        say("and it will carry on from where it stopped.")
    except SystemExit:
        raise
    except Exception:
        say("")
        say("UNEXPECTED FAILURE. The last lines of the traceback say where:")
        traceback.print_exc()
        say("")
        say("Send that traceback, the command you ran, and the first line of")
        say("`python run_gpu_jobs.py doctor` output.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
