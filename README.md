# DroneTrack

Detect and track objects in drone video: a YOLOv8s detector fine-tuned on VisDrone,
followed by a Kalman filter + ByteTrack tracker.

## Status
- [x] Detection: YOLOv8s fine-tuned on VisDrone-DET (trained on Colab T4)
- [x] Tracking: Kalman filter + ByteTrack core (synthetic test passed)
- [x] Tracking evaluation on VisDrone-MOT-val (7 sequences)
- [x] Demo video (`scripts/make_demo.py`)

ROS 2 detection and tracking nodes are included but have not been tested.

## Results so far

Detection: YOLOv8s, 50 epochs, imgsz 960, trained on VisDrone2019-DET train (6471 images).

| Split | Images | mAP50 | mAP50-95 |
|---|---|---|---|
| Val (used to pick best.pt) | 548 | 0.493 | 0.295 |
| **Test-dev (held out)** | 1610 | **0.399** | **0.232** |

Strongest classes on test-dev: car (0.792 mAP50), bus (0.616). Weakest: people (0.207), bicycle (0.174), awning-tricycle (0.244).

Speed has not been properly benchmarked.

Tracking: detector + ByteTrack on VisDrone2019-MOT-val, all frames (stride 1), imgsz 960.

| Sequence | MOTA | IDF1 | ID switches |
|---|---|---|---|
| uav0000086_00000_v | 0.543 | 0.691 | 67 |
| uav0000117_02622_v | 0.403 | 0.509 | 287 |
| uav0000137_00458_v | 0.478 | 0.604 | 671 |
| uav0000182_00000_v | 0.178 | 0.518 | 171 |
| uav0000268_05773_v | 0.130 | 0.314 | 8 |
| uav0000305_00000_v | 0.141 | 0.605 | 259 |
| uav0000339_00001_v | 0.487 | 0.549 | 112 |
| **Overall** | **0.374** | **0.564** | **1575** |

These come from `scripts/eval_tracking.py`, not the official VisDrone toolkit: all 10 classes,
class-agnostic matching at IoU 0.5, and tracks mostly inside ignored regions are dropped.
Do not compare them directly with published leaderboard numbers.

## Datasets
| Purpose | Dataset | Notes |
|---|---|---|
| Detection + tracking | **VisDrone** (DET + MOT) | drone-shot, 10 classes, tracking IDs |

## Repo layout
```
scripts/        setup_windows.ps1, train_detector.py, eval_detector.py, eval_tracking.py, make_demo.py
src/
  dronetrack_detection/   ROS 2 YOLO node
  dronetrack_tracking/    ByteTrack + Kalman core (tracker.py) and ROS 2 node
```
Data, weights and run outputs are git-ignored; see below for how to get them.

## Reproduce

Windows setup (venv and caches stay in the project folder):
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
.\.venv\Scripts\Activate.ps1
```

Train on Colab (T4 GPU):
```python
!pip install ultralytics
!python train_detector.py --data-dir /content/data --project /content/drive/MyDrive/dronetrack/runs --epochs 50
```
Copy `best.pt` to `weights/best.pt`. VisDrone-DET downloads automatically.
Download VisDrone2019-MOT-val from the VisDrone GitHub page into `data/`.

Evaluate tracking:
```powershell
python scripts\eval_tracking.py --weights weights\best.pt --root data\VisDrone2019-MOT-val\VisDrone2019-MOT-val --stride 1
```
## Demo


https://github.com/user-attachments/assets/d39a78f4-ce96-44f1-ade2-c79a489e4462


## Known issues
- `motmetrics` calls `np.asfarray` (removed in NumPy 2); `eval_tracking.py` avoids it by computing IoU itself.
  Other incompatibilities in `motmetrics` are possible.
- IoU-only association can swap IDs when two objects overlap (seen in a synthetic test); appearance
  features (DeepSORT-style) would address it.

## Possible extensions
Visual odometry, sensor fusion and an ONNX speed benchmark.
