# The detector on Egyptian roads: 971 images, and what they show

*Measured December 2026. Every number here comes from a run described below; the commands
are in this repository and the reference images are public.*

## The question

This project's detector had never been run on an Egyptian road scene. The README said so, and
said why: no Egyptian dashcam dataset with event labels existed. That is still true of video
with event labels, but it is no longer true of Egyptian road images. The
[egyptian-road-scene-dataset](https://github.com/MarkJosephAlfred/egyptian-road-scene-dataset)
now holds 971 openly licensed photographs of Egyptian streets with 6,365 vehicle boxes over
the five COCO vehicle classes.

So the question this note answers is narrow and answerable: **when this repository's detector
looks at an Egyptian street, what does it find, and what does it miss?** It does not answer
whether the near-miss score still works on Egyptian roads. That needs Egyptian video with
event labels, and no such set exists.

## What was run

- **The detector from this repository, unchanged.** `scripts/download_model.sh` exports
  YOLOv8n to ONNX; `src/detect.py` loads that graph and does its own letterbox, decode and
  NMS. Nothing in the measurement path is a second implementation of the detector.
- **All 971 images** from the dataset's v1.0 release, at their shipped 1024 px size.
- **Scored with the dataset repository's `tools/evaluate.py`, unmodified**: COCO-style AP,
  101-point interpolation, greedy matching by confidence, confidence floor 0.001, NMS IoU 0.7,
  `max_det` 300. That is the same protocol as the dataset's own benchmark table, so the numbers
  are comparable with it.
- **Also run at the setting the pipeline actually uses** (`conf 0.25`, NMS IoU 0.45, 640 px),
  and at 416 and 320, because those are the sizes the latency table sells.

Commands, from a checkout of this repository with `data/images` filled from the dataset:

```
python scripts/eval_egyptian.py --images ../egyptian-road-scene-dataset/data/images \
    --out /tmp/dets_640.jsonl --size 640 --conf 0.001 --iou 0.7 --max-det 300
python ../egyptian-road-scene-dataset/tools/evaluate.py /tmp/dets_640.jsonl \
    ../egyptian-road-scene-dataset/data/labels 1,2,3,5,7
```

## The finding: recall falls away with object size

At the confidence the pipeline runs (`0.25`), against the reference boxes, by reference box
height in pixels:

| reference box height | boxes | found | recall |
|---|---|---|---|
| under 24 px | 1,396 | 315 | **0.226** |
| 24-48 px | 1,529 | 667 | 0.436 |
| 48-96 px | 1,453 | 843 | 0.580 |
| 96-192 px | 1,098 | 765 | 0.697 |
| over 192 px | 889 | 680 | 0.765 |

This matters here more than it would in a generic detector benchmark, because of what the risk
stage does with the boxes. The first signal is scale-growth time-to-collision,
`TTC = h / (dh/dt)`, computed from the apparent height of a vehicle and how fast that height
grows. That estimate is only available for a vehicle while it is **small and far away**; by
the time a car fills a quarter of the frame the event is already happening. The band where
this detector recovers 23% of vehicles is exactly the band where the risk score needs a stable
track. A near-miss monitor built on this will score events late, on the vehicles it can still
see, and stay silent on the ones that approach from distance.

Where the detector does find a vehicle, the box is good: across 3,270 matched pairs the median
ratio of detected to reference height is **1.002** and 94% agree within 20%. So this is a
recall problem, not a localization problem, and it is not a bias that a threshold change would
fix.

## The numbers

| input | mAP@50 | mAP@50-95 | precision | recall |
|---|---|---|---|---|
| 640 | 0.529 | 0.383 | 0.649 | 0.487 |
| 416 | 0.385 | 0.260 | 0.598 | 0.367 |
| 320 | 0.302 | 0.198 | 0.521 | 0.303 |

Per class at 640, AP@50: car 0.713, motorcycle 0.570, bicycle 0.504, truck 0.462, bus 0.399.

At the deployed operating point (`conf 0.25`, NMS IoU 0.45, 640 px), scored by the dataset
repository's evaluator, which averages the five classes equally: **precision 0.741, recall
0.437**. Per-class recall: car 0.545, bicycle 0.446, motorcycle 0.456, truck 0.394, bus 0.354.
Fifteen of the 971 images come back with no detections at all. (Pooled over all boxes instead
of averaged per class, the same run gives precision 0.49 and recall 0.52, because the car-heavy
class mix then dominates; the two are the same detections counted two ways.)

**These are agreement numbers, not accuracy.** The reference boxes were produced by YOLOv8x at
`conf 0.15` and have not been corrected by a human, so what is measured here is how closely a
small model's output agrees with a large model's output on Egyptian scenes. YOLOv8n cannot
score above that ceiling, and where the reference is wrong the model is punished for being
right. One clear case: `egr-00915`, a close-up pickup that fills the frame, carries **both** a
truck and a bus reference box on the same vehicle. The detector emits one truck at 0.54, so
one of those two reference boxes can never be matched and is counted as a miss.

![A close-up pickup carrying both a truck and a bus reference box](egyptian-label-vs-detection.png)

The same detector scored against a person-drawn box would move, and probably down.

## Cross-check: two implementations of the same detector agree

The dataset repository measures its own yolov8n through ultralytics. This repository measures
the same weights through ONNX Runtime and hand-written pre/post-processing. Run over the same
971 images with the same protocol they agree to within 0.003 mAP:

| | mAP@50 | mAP@50-95 | precision | recall |
|---|---|---|---|---|
| dataset repo, ultralytics yolov8n @640 | 0.532 | 0.387 | 0.656 | 0.491 |
| this repo, ONNX yolov8n @640 | 0.529 | 0.383 | 0.649 | 0.487 |
| dataset repo, ultralytics yolov8n @416 | 0.387 | 0.261 | 0.584 | 0.377 |
| this repo, ONNX yolov8n @416 | 0.385 | 0.260 | 0.598 | 0.367 |

That is worth having independently of the Egyptian question: the deployed ONNX path is not
quietly worse than the PyTorch path it was exported from.

## What the 320 px setting costs

The latency table is the reason to choose 320: 39.6 fps on one vCPU against 9.9 fps at 640.
On Egyptian scenes that speed costs **43% of the mAP@50** (0.302 against 0.529) and 48% of
mAP@50-95. The recall-by-size problem is worse there too, since a 24 px vehicle becomes a 12 px
one. A system advertised on its frame rate should state what the frame rate buys and what it
costs; this is the cost, on this data.

## What visibly differs

- **Class confusion among large vehicles.** Of the reference boxes the detector failed to match
  at `conf 0.25`, 123 trucks were detected but labelled car, 33 buses labelled car, 24 buses
  labelled truck, 22 trucks labelled bus. Motorcycles were sometimes read as people (18) or
  bicycles (10). The risk stage treats all of these as "a vehicle" and mostly does not care, but
  a per-class claim about trucks or buses on Egyptian roads would be measuring the wrong thing.
- **Dense, distant traffic.** `docs/egyptian-dense-traffic.png` is one frame with 49 reference
  boxes and 22 detections at `conf 0.25`: the far lanes and the rows of parked vehicles keep
  their reference box and lose their detection, while the near vehicles are all found. Green is
  a reference box, red a detection at the deployed threshold.

  ![Dense Cairo traffic: reference boxes with no detection](egyptian-dense-traffic.png)
- **Vehicles COCO cannot name.** Three-wheeled tuk-tuks and microbuses are ordinary Egyptian
  traffic and COCO has no class for either. In this protocol they can only ever be scored if a
  model happens to call them car or truck, so their detection rate is not measurable here at
  all. That gap is real and this measurement cannot close it.

## A cheaper operating point, if it is wanted

Pooled over all five classes (micro-average), same-class matching at IoU 0.5, from the 640 px
run with the dataset protocol (NMS IoU 0.7):

| confidence | precision | recall |
|---|---|---|
| 0.05 | 0.233 | 0.751 |
| 0.10 | 0.332 | 0.671 |
| 0.15 | 0.401 | 0.608 |
| 0.25 (current) | 0.493 | 0.520 |
| 0.40 | 0.546 | 0.390 |

Dropping to 0.10 buys 15 points of recall for 16 points of precision. Whether that is a good
trade is a question for the alert rate, which can only be answered on Egyptian video with
event labels. The table is here so the trade is visible rather than assumed.

## Region check

The dataset splits by region and holds out Upper Egypt. For a zero-shot model that split says
nothing about training, but it does say whether some Egyptian regions are harder than others:
the 374 training-region images score 0.487 mAP@50, the 439 stated-city images 0.489, and the 65
held-out Upper Egypt images 0.505. At this sample size there is no regional drop to report, and
65 images is not enough to claim there is none.

## What would fix it

1. **Hand-label a few hundred Australian frames** with these five classes and run this same
   detector and evaluator on them. That turns the two numbers into a real gap: same detector,
   same protocol, two countries. It is a weekend of labelling, and it is the only way to answer
   the question the project actually cares about with detection numbers.
2. **Hand-correct a sample of the Egyptian boxes.** The dataset repository's
   `docs/annotation-protocol.md` exists for this. Fifty corrected images would tell us how much
   of the 0.437 recall is the detector and how much is the reference.
3. **Fine-tune on the 374 training-region images** and evaluate on the 65 held-out Upper Egypt
   images. That measures how much agreement with the YOLOv8x reference drops on an unseen
   region; it is not an accuracy result, for the same label reason.
4. **Add tuk-tuk and microbus classes.** Until a person draws those boxes, no COCO model can be
   scored on the vehicles that make Egyptian traffic what it is.
5. **Score on Egyptian video.** Nothing here replaces the clip-level measurement. It needs a
   set of Egyptian clips with near-miss labels, which does not exist and is the next thing to
   build, not the next thing to scrape.
