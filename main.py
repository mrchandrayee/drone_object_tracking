import argparse
import csv
import time
from pathlib import Path
import cv2
from drone_tracker.config import TrackerConfig
from drone_tracker.engine import DroneObjectTracker

def parse_args():
    p = argparse.ArgumentParser(description="Drone aerial-footage object detection and tracking")
    p.add_argument("--source", default="0", help="Video path, RTSP URL, or camera index (default: 0)")
    p.add_argument("--output", default="runs/tracked_output.mp4", help="Annotated video output path")
    p.add_argument("--model", default="yolov8n.pt", help="Ultralytics model/weights path")
    p.add_argument("--conf", type=float, default=0.30)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--device", default="", help='"" for auto, "0" for first CUDA GPU, "cpu" for CPU')
    p.add_argument("--all-classes", action="store_true", help="Track all model classes, not just vehicles")
    p.add_argument("--no-display", action="store_true")
    p.add_argument("--no-trails", action="store_true")
    return p.parse_args()

def main():
    args = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps < 1:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        raise SystemExit(f"Could not create output video: {output_path}")

    cfg = TrackerConfig(model=args.model, confidence=args.conf,
                        image_size=args.imgsz, device=args.device,
                        classes=[] if args.all_classes else [2, 3, 5, 7],
                        show_trails=not args.no_trails)
    tracker = DroneObjectTracker(cfg)
    csv_path = output_path.with_suffix(".csv")
    frame_no = 0
    started = time.time()

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        log = csv.writer(f)
        log.writerow(["frame", "track_id", "class", "confidence", "x1", "y1", "x2", "y2"])
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                annotated, detections = tracker.process(frame)
                writer.write(annotated)
                for tid, label, conf, (x1, y1, x2, y2) in detections:
                    log.writerow([frame_no, tid, label, f"{conf:.4f}", x1, y1, x2, y2])
                frame_no += 1

                if not args.no_display:
                    cv2.imshow("Drone Object Tracking - press Q to quit", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if frame_no % 100 == 0:
                    elapsed = max(time.time() - started, 0.001)
                    print(f"Processed {frame_no} frames | {frame_no / elapsed:.1f} FPS")

        finally:
            cap.release()
            writer.release()
            cv2.destroyAllWindows()

    print(f"Saved annotated video: {output_path}")
    print(f"Saved detection log:   {csv_path}")
    print(f"Unique track IDs:      {len(tracker.seen_ids)}")

if __name__ == "__main__":
    main()
