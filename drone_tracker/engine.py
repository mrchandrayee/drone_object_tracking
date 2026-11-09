from collections import defaultdict, deque
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

class DroneObjectTracker:
    def __init__(self, config):
        self.cfg = config
        self.model = YOLO(config.model)
        self.trails = defaultdict(lambda: deque(maxlen=config.trail_length))
        self.seen_ids = set()
        self.frame_index = 0

    def process(self, frame):
        kwargs = dict(
            source=frame,
            persist=True,
            conf=self.cfg.confidence,
            iou=self.cfg.iou,
            imgsz=self.cfg.image_size,
            classes=self.cfg.classes or None,
            tracker=self.cfg.tracker,
            verbose=False,
        )
        if self.cfg.device:
            kwargs["device"] = self.cfg.device

        result = self.model.track(**kwargs)[0]
        annotated = frame.copy()
        current = []

        if result.boxes is not None and len(result.boxes):
            boxes = result.boxes.xyxy.cpu().numpy().astype(int)
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)
            confs = result.boxes.conf.cpu().numpy()
            ids = (result.boxes.id.cpu().numpy().astype(int)
                   if result.boxes.id is not None else [-1] * len(boxes))

            names = result.names
            for (x1, y1, x2, y2), cls_id, conf, track_id in zip(boxes, cls_ids, confs, ids):
                label = names.get(int(cls_id), str(cls_id))
                track_id = int(track_id)
                color = self._color(track_id if track_id >= 0 else int(cls_id))
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color,
                              self.cfg.line_thickness)
                text = f"{label.upper()}  ID:{track_id}  {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                top = max(0, y1 - th - 9)
                cv2.rectangle(annotated, (x1, top), (x1 + tw + 8, top + th + 8), color, -1)
                cv2.putText(annotated, text, (x1 + 4, top + th + 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 15, 15), 1, cv2.LINE_AA)

                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                if track_id >= 0:
                    self.trails[track_id].append((cx, cy))
                    self.seen_ids.add(track_id)
                    if self.cfg.show_trails and len(self.trails[track_id]) > 1:
                        pts = np.array(self.trails[track_id], dtype=np.int32).reshape((-1, 1, 2))
                        cv2.polylines(annotated, [pts], False, color, 2, cv2.LINE_AA)
                current.append((track_id, label, float(conf), (x1, y1, x2, y2)))

        self.frame_index += 1
        self._draw_hud(annotated, len(current))
        return annotated, current

    @staticmethod
    def _color(seed):
        # Deterministic, high-contrast per-track color.
        return (int((seed * 67 + 80) % 200 + 55),
                int((seed * 113 + 40) % 200 + 55),
                int((seed * 173 + 20) % 200 + 55))

    def _draw_hud(self, frame, visible):
        h, w = frame.shape[:2]
        panel_h = min(72, max(56, h // 8))
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, panel_h), (10, 18, 22), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        cv2.putText(frame, "DRONE OBJECT TRACKING", (14, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (60, 255, 90), 2, cv2.LINE_AA)
        cv2.putText(frame, f"VISIBLE: {visible}   UNIQUE TRACK IDS: {len(self.seen_ids)}",
                    (14, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 245, 245), 1, cv2.LINE_AA)
        cv2.putText(frame, f"FRAME {self.frame_index}", (max(10, w - 125), 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 220, 255), 1, cv2.LINE_AA)
