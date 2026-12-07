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

![A near miss in the demo clip](docs/demo_preview.gif)

A near miss in the demo clip: the blue car pulls across the ego path, the track is scored 1.00
and the alert fires at t = 5.1 s with a predicted time to collision of 1.5 s. Boxes are coloured
by risk and the bar at the top left is the frame score. The full 11-second clip is
[results/demo_near_miss.mp4](results/demo_near_miss.mp4) (1.1 MB, downloads rather than playing
inline on GitHub, which is why the preview above exists).

## What is measured, and on what

**Evaluation set.** [QUT Australian Roads Dashcam Driving](https://huggingface.co/datasets/qutegocentric/Australian_Roads_Dashcam_Driving),
128 clips at 1280x720 / 60 fps, sorted by the dataset author into `Crash`, `Near Crash`,
`Normal` and `Outliers`. All 128 were processed here: 17 Crash, 75 Near Crash, 16 Normal and
20 Outliers. The 20 Outliers carry no label (the dataset author could not sort them), so they are
excluded from every number below; 108 labelled clips remain.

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
| Clip-level ROC AUC, 5-fold cross-validation (108 clips, 92 positive / 16 negative) | **0.69** |
| Near Crash clips that raise an alert (threshold 0.33) | **64%** (48/75) |
| Crash clips that raise an alert | **47%** (8/17) |
| Normal clips that raise a false alert | **25%** (4/16) |
| Held-out split: recall / precision / false-alarm rate | 0.50 / 0.80 / 0.43 |

![Clip risk score by category](docs/score_by_category.png)

The black bar is the median of each group and the dashed line is the alert threshold. Every
clip's score is in `results/clip_scores.csv` if you want to check any of these numbers.

Read that as: it catches roughly two thirds of near misses and one in four normal drives
triggers an alert. That is a usable prototype and a weak detector. The honest limit is that
clip-level labels are all this dataset has, so a "miss" may be a real failure of the score or
a clip where the event was never in the ego camera's view; the two are not separable without
frame-level annotation.

### Latency (single vCPU container, no GPU, ONNX Runtime CPU)

| input | preprocess | inference | post-process | total | single-stream |
|---|---|---|---|---|---|
| 320 | 0.94 ms | 23.8 ms | 0.56 ms | 25.2 ms | **39.6 fps** |
| 480 | 2.10 ms | 52.2 ms | 1.41 ms | 55.8 ms | **17.9 fps** |
| 640 | 3.38 ms | 96.1 ms | 1.26 ms | 100.7 ms | **9.9 fps** |

That 320 figure is the point of the project: 40 frames per second on one CPU core is a camera that could sit on a pole in Benha. The demo video is rendered at 640, the slowest of the three sizes.

## What did not work

- **A logistic regression on the four features, cross-validated the same way: AUC 0.56.**
  Worse than the hand-set rule on the same features, with 108 clips and 16 negatives. Not
  shipped. The weights are still printed by `src/train.py` for the record.
- **TTC alone.** A first version alerted only on scale-growth TTC inside the ego corridor. It
  fired zero alerts on every Crash clip: the events in this set are mostly lateral (a car
  pulling out of a side street), which a closing-speed signal cannot see. That is why the
  intrusion term exists.
- **INT8 quantisation.** Attempted three ways and abandoned: static QDQ with per-channel
  quantisation, static QDQ without it, and dynamic weight-only quantisation. The first two
  load but return zero detections at both 320 and 640 (agreement 0.0 against FP32); the third
  fails to run at all (`ConvInteger` has no CPU kernel). The YOLO head concatenates box
  coordinates in pixel units with class probabilities in the same tensor, which is a bad
  tensor to quantise. Every number above is FP32. No quantisation claim is made.
- **ONNX graph simplification.** `onnxslim` was unavailable in the build environment, so the
  exported graph was not simplified. Numbers above are for the unsimplified graph.

## Layout

```
src/detect.py     letterbox, ONNX session, decode, NMS
src/track.py      Kalman filter + two-stage IoU association (ByteTrack style)
src/risk.py       TTC, corridor intrusion, per-frame score, event merging
src/pipeline.py   video -> annotated video + events.json
src/features.py   extract per-frame features for every clip (resumable)
src/evaluate.py   clip-level run of the full pipeline, with category and split helpers
src/train.py      score definition, 5-fold cross-validation, threshold selection
src/benchmark.py  per-stage latency and end-to-end throughput
tests/test_core.py  unit tests for letterbox, NMS, IoU, Kalman, TTC, scoring, event merging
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

The geometry and scoring code has unit tests that need no model and no video:

```bash
python tests/test_core.py
```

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
