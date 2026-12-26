"""Render detector + ByteTrack output on a VisDrone sequence to an MP4."""
import argparse, glob, os, sys
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src", "dronetrack_tracking"))
from dronetrack_tracking.tracker import ByteTracker  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, help="folder of .jpg frames")
    ap.add_argument("--weights", default=os.path.join(ROOT, "weights", "best.pt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "demo", "demo.mp4"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--fps", type=float, default=20)
    ap.add_argument("--max-frames", type=int, default=300)
    a = ap.parse_args()

    frames = sorted(glob.glob(os.path.join(a.seq, "*.jpg")))[: a.max_frames]
    if not frames:
        sys.exit("No .jpg frames found in " + a.seq)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    model, tracker, video = YOLO(a.weights), ByteTracker(), None
    for i, path in enumerate(frames, 1):
        img = cv2.imread(path)
        r = model.predict(img, imgsz=960, conf=0.1, device=a.device, verbose=False, max_det=1000)[0]
        dets = np.hstack([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None],
                          r.boxes.cls.cpu().numpy()[:, None]]) if len(r.boxes) else np.zeros((0, 6))
        for tid, box, _, cls in tracker.update(dets):
            x1, y1, x2, y2 = (int(v) for v in box)
            color = tuple(int(v) for v in np.random.default_rng(tid).integers(60, 256, 3))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, f"{r.names[cls]} {tid}", (x1, max(y1 - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        h, w = img.shape[:2]
        scale = min(1.0, 1280 / w)
        size = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)
        if video is None:
            video = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, size)
            if not video.isOpened():
                sys.exit("Could not create " + a.out)
        video.write(cv2.resize(img, size))
        if i % 50 == 0:
            print(f"frame {i}/{len(frames)}", flush=True)

    video.release()
    print("saved", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
