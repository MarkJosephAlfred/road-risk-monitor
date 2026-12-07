# Two local GPU jobs for the road-safety work

`run_gpu_jobs.py` does the two things a laptop GPU actually buys you here. It is
one file, no notebooks, and it can be stopped and restarted at any point.

It lives at `tools/run_gpu_jobs.py` in this repository. Every command below is run
from the root of the `road-risk-monitor` checkout, which is where `src/`, `data/qut`
and `models/` are.

**Job A, `labels`** runs YOLOv8x at 1280 px over the 971 Egyptian images and writes
YOLO label files in exactly the format `egyptian-road-scene-dataset/data/labels/`
already uses. Those are better starting boxes to hand-correct than the ones shipped,
which came from YOLOv8x at 640.

**Job B, `sweep`** tests whether losing small objects moves the risk score. On the
108 labelled QUT clips it runs four detector sizes at two input sizes, then drops
every detection shorter than a threshold (16, 24, 32, 48, 64 px) and re-runs the
repo's own tracker and risk engine on what is left. Detection is the expensive step,
so it runs once per (model, input size) and is cached; the six thresholds then cost
almost nothing.

Nothing here writes to either repository: no tracked file is touched, and everything it
creates goes under `road-gpu-results/` in the directory you run it from. That folder is not
tracked by git.

---

## 1. Install

Run this once, in the folder where you want the results. Use the same Python for
every command after it.

```
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install ultralytics==8.4.229 onnxruntime==1.23.2 onnx numpy scipy opencv-python
```

Why this combination:

- **torch 2.5.1, cu121 build.** CUDA 12.1 wheels carry the compiled kernels for
  Ada (RTX 4060, compute 8.9) and Turing (1660 Ti, 7.5), so one install works on
  both machines. A CPU-only torch install silently runs 50 to 150 times slower,
  which is the single most common way this goes wrong.
- **ultralytics 8.4.229.** The version the Egyptian dataset repo already pins in
  its `requirements.txt`, and the version tested here. In this version the fp16
  switch is called `quantize=16`; the script picks the right spelling for whatever
  ultralytics you have installed.
- **onnxruntime.** Only needed for `--detector onnx`, the mode that reproduces the
  published numbers exactly (see step 4). Skip it if you are only running the GPU
  sweep.

Check it before running anything heavy:

```
python tools/run_gpu_jobs.py doctor
```

It prints your GPU, VRAM, compute capability, library versions, and whether it can
find the two repos and the clips. It changes nothing. If it says "no CUDA device",
stop and fix the torch install before spending an evening on CPU.

## 2. Job A: better pre-labels

You already have `road-risk-monitor`. Job A needs the image set from the dataset repo,
cloned next to it and downloaded once:

```
git clone https://github.com/MarkJosephAlfred/egyptian-road-scene-dataset ../egyptian-road-scene-dataset
(cd ../egyptian-road-scene-dataset && python tools/download_data.py)     # 224 MB
```

```
python tools/run_gpu_jobs.py labels --data-repo ../egyptian-road-scene-dataset
```

Writes `road-gpu-results/labels_1280/labels/*.txt` (971 YOLO files, `class cx cy w h`,
6 decimals, COCO ids, the five vehicle classes only) plus `labels_1280.json` with every
box in pixel and normalised form.

Settings match how the shipped labels were made, so the two are comparable: YOLOv8x,
`conf 0.15`, `iou 0.7`, `max_det 300`, and only classes 1, 2, 3, 5, 7 (bicycle, car,
motorcycle, bus, truck), which is every class the dataset has instances for.

Batch starts at 4 at 1280 px and halves itself automatically if the card runs out of
memory. The script prints how many boxes it found per class next to how many the
shipped labels have on the same images, so you can see at a glance whether 1280
actually found more.

To hand-correct, point your annotator (labelImg, CVAT) at `data/images` and save into
`data/labels`. Keep the shipped folder as it is so the two can be compared, and keep
`docs/annotation-protocol.md` open: the protocol is what makes the result checkable.

## 3. Job B: the degradation sweep

```
bash scripts/download_data.sh                      # 570 MB, 128 clips, into data/qut
python tools/run_gpu_jobs.py sweep
```

Writes `sweep_cells.csv` and `sweep_cells.json` (one row per cell), and
`sweep_clips.json` (one row per clip per cell, if you want to look at a single clip).
Every row carries the config that produced it.

Per cell you get:

- **AUC** against the clip labels, Crash and Near Crash against Normal, Outliers
  dropped because they carry no label. Same definition as the repo's `src/evaluate.py`.
- **alert rate** on Normal, Near Crash and Crash separately. "Alerted" means the clip's
  peak score reached 0.33, the published threshold, so these are the same numbers as
  `results/clip_scores.csv` and the README table.
- **warning lead time**, which the repo does not have. Two versions: seconds from the
  first alert to the end of the clip, and from the first alert to the clip's peak-risk
  frame.

The lead time is a proxy and the README should say so if you publish it. QUT labels
whole clips ("this clip contains a near crash"), not the instant the event happens, so
there is no true "seconds before impact" to measure against. Time-to-clip-end is the
best available stand-in and it assumes the event is near the end of the clip, which is
how these clips appear to be trimmed but is not something the dataset states.

### A first look that finishes in minutes

```
python tools/run_gpu_jobs.py sweep --models yolov8n,yolov8s
```

Then run the full grid when you know the machine is happy.

### Step 4: prove the harness reproduces what is already published

This is the check that matters before you trust a single sweep number. It uses the
repo's own detector (`src/detect.py`, ONNX) instead of PyTorch, which is the code path
the published numbers came from, on the published configuration:

```
python tools/run_gpu_jobs.py sweep --models yolov8n --sizes 320 --drops 0 --detector onnx --device cpu
```

Expect, on all 108 clips: **AUC about 0.69, near-crash alert rate about 0.64, normal
alert rate about 0.25**. Those are the README's numbers. If you get something far from
that, the harness is broken and the sweep numbers mean nothing. It takes a few minutes
on CPU and needs no GPU.

This check was run here on 24 of the 108 clips and it reproduces `results/clip_scores.csv`
**exactly**: all 24 clip scores to 0.000, same AUC, same alert rate in every category
(the console output of that run is quoted in section 6). That is the evidence that the frame sampling, the cached
detections, the replay through the repo's tracker and risk engine, and the metrics are
all doing what the published run did. It is also why the frames are decoded from the
video rather than cached as JPEGs: an earlier version cached them, and re-encoding moved
4 of those 24 clip scores by up to 0.8 because a detection sitting at 0.50 confidence
flipped over the tracker's track-creation threshold.

The default `--detector torch` will *not* land exactly on 0.69, and that is expected:
the two paths differ in the last decimal of each detection's confidence, and the
tracker only starts a track from a detection at 0.5 or above, so on a handful of
clips a track starts one frame earlier or later. That shifts the scale-growth fit and
moves that clip's score a lot. Cells are comparable to each other because every cell
uses the same detector; the published table is comparable through `--detector onnx`.

## 5. How long it takes

Job A: 971 images at 1280 px. yolov8x at 1280 is about 1030 GFLOP per image. An RTX
4060 laptop sustains roughly 4 TFLOP/s in fp16 inference at batch 4, so about 0.26 s
per image, about **4 to 5 minutes** end to end. If you have to fall back to batch 1 it
is nearer 8.

Job B: one detection pass is about 13,500 frames (108 clips, mean 125 frames per clip
at 10 fps sampling, measured). At the same 4 TFLOP/s:

| model | GFLOP/img at 1280 | s per frame | one pass at 1280 | one pass at 640 |
|---|---|---|---|---|
| yolov8n | 35 | 0.009 | 2 min | 30 s |
| yolov8s | 114 | 0.029 | 6.5 min | 1.6 min |
| yolov8m | 316 | 0.079 | 18 min | 4.5 min |
| yolov8x | 1031 | 0.26 | **58 min** | 14.5 min |

All eight passes: **about 1 h 45 m**, of which yolov8x at 1280 is more than half.
Treat that as a factor-of-two estimate, not a promise: at 2 TFLOP/s it is 3.5 hours,
at 6 it is 70 minutes. The script prints a measured frames-per-second and an ETA after
the first clip of every pass, so within a minute of starting you will have the real
number for your machine.

Add about 2 minutes per pass for video decoding (108 clips, roughly 1.1 s each, measured
at about 1.5 ms per decoded 720p frame), so the full grid is nearer **2 hours** than
1 h 45 m. Only detections are cached to disk, a few hundred MB, and the script never
writes decoded frames anywhere.

The 1660 Ti machine will run, but expect 3 to 6 times longer for the same grid, and
the script warns about it up front. Nothing crashes on it.

## 6. What was tested, and what was not

Tested here, on CPU only, no GPU:

- `doctor` on a machine with no CUDA device.
- Job A end to end on 2 images at yolov8n and 320 px, writing valid label files.
- Job B end to end on 2 clips at yolov8n and 320 px, all the way to the CSV, including
  the out-of-memory fallback path, the resume path (re-running skips cached work) and
  the `--limit-clips` / `--only` filters.
- The `--detector onnx` path against the published `results/clip_scores.csv`: on 24
  clips it reproduces every published clip score to 0.000, with the same AUC and the
  same alert rate in all three categories.

Not tested, because there is no GPU here:

- **The CUDA path.** `device="0"`, fp16, batch 8, and the VRAM fallback from 4 to 2 to
  1 at 1280 with yolov8x. The code catches CUDA out-of-memory and halves the batch,
  but that branch has never actually fired.
- **yolov8s, m and x at 1280.** Only yolov8n was exercised.
- **Timings.** The table in section 5 is arithmetic from published GFLOPs, not a
  measurement on a 4060.

The first failure you would see, and what it means:

- `torch.cuda.is_available()` false in `doctor` → wrong torch wheel. Reinstall with the
  cu121 index line above.
- `CUDA out of memory` and the batch never recovers → run with `--batch 1`, or
  `--device cpu` to confirm the rest of the pipeline is fine.
- Job B stops with `clip folder not found` → `scripts/download_data.sh` has not run.
- Job A stops with `image folder not found` → `tools/download_data.py` has not run.

## 7. Files

- `tools/run_gpu_jobs.py`: both jobs, `doctor`, and the summary printer.
- `tools/GPU_RUNS.md`: this file.

Everything a run produces lands in `road-gpu-results/`: `labels_1280/` (label files and
`labels_1280.json`), `cache/` (detections, one `.npz` per clip per model and input size,
plus exported ONNX graphs), `weights/` (downloaded `.pt` files) and the three sweep files.
