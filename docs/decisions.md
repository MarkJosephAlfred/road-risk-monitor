# Design decisions, and what would change each one

Short notes on why the pipeline looks the way it does. Each entry states the condition under
which I would change the decision, because a decision without one is just a habit.

## Pretrained YOLOv8n, no fine-tuning

The detector is COCO-pretrained and unmodified. Fine-tuning needs box labels on dashcam frames
and a GPU; neither exists here. **Would change if:** a labelled set of a few thousand Egyptian
frames appeared, or if night-time recall measured poorly enough that a fine-tune paid for itself.

## ONNX Runtime instead of PyTorch at inference

The deployment target is a CPU box on a pole. ONNX Runtime with a 12.7 MB graph is a realistic
thing to ship; a full PyTorch install is not. **Would change if:** the target turned out to have
a supported accelerator (Jetson, Coral) where a different runtime is better.

## Dynamic input size instead of a fixed 640 graph

One graph serves 320/480/640, so the latency table is a real trade-off rather than three
separate exports. **Would change if:** a fixed shape turned out to be meaningfully faster on
the target hardware after its own optimisation pass.

## Tracking written here rather than imported

ByteTrack's association logic is about 150 lines and every threshold in it matters for the
risk stage downstream. Having it in the repository means the failure modes are inspectable.
**Would change if:** the pipeline needed identity persistence across long occlusions, which is
where a mature library (BoT-SORT with camera motion compensation) earns its keep.

## TTC from apparent height, not from a homography

`TTC = h / (dh/dt)` needs no camera calibration, which matters because the footage comes from
unknown cameras. The cost is that nothing is in metres. **Would change if:** camera intrinsics
and mounting height were known per installation, in which case a ground-plane homography gives
real distances and much better thresholds.

## Hand-set score instead of the learned model

The logistic regression on the same features scored worse under cross-validation (0.59 vs 0.69).
With 16 negative clips, fitting four weights is not a reliable operation. **Would change if:**
the negative set grew to a few hundred clips, at which point a small learned model would
probably beat a hand-set rule and would be worth the opacity.

## Clip-level evaluation

The dataset labels whole clips, so the unit of evaluation is the clip. This is a weaker claim
than frame-level precision/recall and it is the strongest one the labels support. **Would change
if:** a few hundred frames were annotated by hand around events, which would let the score be
calibrated as a per-frame detector.

## TTC is an instantaneous estimate, not a stopwatch

`TTC = h / (dh/dt)` is exact for a single instant, but `h(t)` is not linear: as an object gets
closer, its apparent height grows faster and faster. Fitting a straight line over an eight-sample
window therefore lags the true time to collision, and the lag grows as the object approaches.
The unit test in `tests/test_core.py` bounds that error at 30% on a synthetic approach and the
score is used as a risk band with a hand-set threshold, never as a predicted impact time.
**Would change if:** a calibrated camera made real distances available, at which point TTC would
be computed from metric closing speed instead.
