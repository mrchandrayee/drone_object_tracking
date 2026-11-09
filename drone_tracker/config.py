from dataclasses import dataclass, field

@dataclass
class TrackerConfig:
    model: str = "yolov8n.pt"
    confidence: float = 0.30
    iou: float = 0.50
    image_size: int = 960
    tracker: str = "bytetrack.yaml"
    device: str = ""                 # e.g. "0" for CUDA GPU; empty = auto
    classes: list[int] = field(default_factory=lambda: [2, 3, 5, 7])
    # COCO IDs: car=2, motorcycle=3, bus=5, truck=7
    show_trails: bool = True
    trail_length: int = 30
    line_thickness: int = 2
