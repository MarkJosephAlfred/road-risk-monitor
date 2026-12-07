# Road Risk Monitor

Near-miss detection on dashcam video: detect vehicles, track them, and score how close
the scene came to a collision. Built to run on cheap CPU hardware, not a GPU workstation.

This is the engineering half of a university project on machine vision for road safety.
The wider project targets Egyptian roads; this repository is the reproducible core of it,
evaluated on a public Australian dashcam set because no Egyptian dashcam dataset with
event labels exists.

```
video -> YOLOv8n detection (ONNX) -> multi-object tracking -> risk score -> events + annotated video
```

## What is measured, and on what

**Evaluation set.** [QUT Australian Roads Dashcam Driving](https://huggingface.co/datasets/qutegocentric/Australian_Roads_Dashcam_Driving),
128 clips at 1280x720 / 60 fps, sorted by the dataset author into `Crash`, `Near Crash`,
`Normal` and `Outliers`. 97 of them were processed here: 17 Crash, 64 Near Crash, 16 Normal.
The remaining 11 Near Crash clips and 20 Outliers were not run.

**Detection.** YOLOv8n, COCO-pretrained, exported to ONNX by me with dynamic height/width
so one graph serves every input size. **I did not train it.** No mAP is reported because the
dataset ships no bounding-box labels; detection quality is only measured indirectly through
the tracking and event numbers below.

**Risk scoring.** Two geometric signals, both calibration-free:

1. *Scale-growth TTC.* For a forward-facing camera an object of fixed height at distance `d`
   has apparent height `h ~ k/d`, so `TTC = d / |dd/dt| = h / (dh/dt)`. No homography, no focal
   length, no metric depth.
2. *Corridor intrusion.* A track that has just entered the ego path from the side, weighted by
   lateral speed and box size. This catches pull-outs and cut-ins, which a pure closing-speed
   signal misses entirely.

The frame score is `min(1, proximity + 0.5 * intrusion)`, where `proximity` is the scale-growth
rate weighted by how large the box already is. Alert threshold 0.33, set on a development split.

### Results

| | value |
|---|---|
| Clip-level ROC AUC, 5-fold cross-validation (97 clips, 81 positive / 16 negative) | **0.69** |
| Near Crash clips that raise an alert (threshold 0.33) | **64%** (41/64) |
| Crash clips that raise an alert | **47%** (8/17) |
| Normal clips that raise a false alert | **25%** (4/16) |
| Held-out split: recall / precision / false-alarm rate | 0.455 / 0.769 / 0.429 |

Read that as: it catches roughly two thirds of near misses and one in four normal drives
triggers an alert. That is a usable prototype and a weak detector. The honest limit is that
clip-level labels are all this dataset has, so a "miss" may be a real failure of the score or
a clip where the event was never in the ego camera's view; the two are not separable without
frame-level annotation.

### Latency (single vCPU container, no GPU, ONNX Runtime CPU)

| input | preprocess | inference | post-process | total | single-stream |
|---|---|---|---|---|---|
| 320 | 0.97 ms | 24.1 ms | 0.57 ms | 25.6 ms | **39.1 fps** |
| 480 | 2.28 ms | 52.5 ms | 1.48 ms | 56.3 ms | 17.8 fps |
| 640 | 3.60 ms | 95.8 ms | 1.29 ms | 100.7 ms | 9.9 fps |

That 320 figure is the point of the project: 39 frames per second on one CPU core is a
camera that could sit on a pole in Benha. The demo video is rendered at 640, which is why it
plays at about 10 fps.

### INT8 quantisation: attempted, not working yet

Static QDQ quantisation (per-channel off, 40 calibration frames, MinMax) produced a 3.5 MB
model from 12.7 MB and roughly halved inference latency (11.2 ms at 320, 44.3 ms at 640).
**But it returns no usable detections**: agreement with the FP32 model at IoU 0.5 is 0.0 at both
320 and 640. The speed number is therefore not a result yet. Likely causes: the graph was
exported at opset 12 while QDQ wants 13+, and the YOLO head concatenation is a bad place to
quantise. Next step is re-export at opset 13 and re-run the agreement check before quoting
any INT8 speedup.

## What did not work

- **A logistic regression on the four features, cross-validated the same way: AUC 0.59.**
  Worse than the hand-set rule on the same features, with 97 clips and 16 negatives. Not
  shipped. The weights are still printed by `src/train.py` for the record.
- **TTC alone.** A first version alerted only on scale-growth TTC inside the ego corridor. It
  fired zero alerts on every Crash clip: the events in this set are mostly lateral (a car
  pulling out of a side street), which a closing-speed signal cannot see. That is why the
  intrusion term exists.
- **ONNX graph simplification.** `onnxslim` was unavailable in the build environment, so the
  exported graph was not simplified. Numbers above are for the unsimplified graph.

## Layout

```
src/detect.py     letterbox, ONNX session, decode, NMS
src/track.py      Kalman filter + two-stage IoU association (ByteTrack style)
src/risk.py       TTC, corridor intrusion, per-frame score, event merging
src/pipeline.py   video -> annotated video + events.json
src/features.py   extract per-frame features for every clip (resumable)
src/train.py      score definition, 5-fold cross-validation, threshold selection
src/benchmark.py  per-stage latency, FP32 vs INT8, detection agreement
src/quantize.py   static QDQ quantisation with a calibration set
```

## Run it

```bash
pip install -r requirements.txt
bash scripts/download_model.sh          # YOLOv8n -> ONNX (needs ultralytics + torch)
python -m src.pipeline --video clip.mp4 --size 640 \
    --out-video demo.mp4 --out-events demo.json
```

Evaluation and benchmarking:

```bash
bash scripts/download_data.sh           # QUT clip set (~570 MB)
python -m src.features --data data/qut --size 320 --sample-fps 10 --max-seconds 100
python -m src.train --features results/features
python -m src.benchmark
```

`src/features.py` is resumable and time-boxed, so it can be run repeatedly until every clip
is done without repeating work.

## Limits I would state to a supervisor

- No Egyptian footage has been run through this. Lighting, lane discipline, vehicle mix and
  camera mounting all differ, and the thresholds were set on Australian suburban and highway
  driving.
- Distances are never metric. Everything is scale-relative, which is what makes it
  calibration-free and also what stops it reporting "impact in 0.8 s at 40 m".
- Clip-level labels only, no frame-level ground truth, so the operating point is chosen on a
  weak signal.
- The 320-input latency is a CPU container, not a Raspberry Pi or a Jetson. No measurement
  has been made on the hardware this is meant to run on.
- Night driving is untested. Detection recall at night is the first thing I would expect to
  break.
