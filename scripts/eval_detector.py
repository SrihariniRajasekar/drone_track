"""Report detection mAP on VisDrone. Usage: eval_detector.py [weights] [imgsz] [val|test]"""
import sys
from ultralytics import YOLO

weights = sys.argv[1] if len(sys.argv) > 1 else "weights/best.pt"
imgsz = int(sys.argv[2]) if len(sys.argv) > 2 else 960

split = sys.argv[3] if len(sys.argv) > 3 else "val"  # "test" = test-dev

m = YOLO(weights).val(data="VisDrone.yaml", imgsz=imgsz, split=split)
print(f"mAP50     : {m.box.map50:.4f}")
print(f"mAP50-95  : {m.box.map:.4f}")
print(f"precision : {m.box.mp:.4f}")
print(f"recall    : {m.box.mr:.4f}")
