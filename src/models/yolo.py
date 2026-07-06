from __future__ import annotations

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover - optional dependency
    YOLO = None


def create_model(num_classes: int, pretrained: bool = True, variant: str = "yolov8n.pt", **_: object):
    _ = num_classes
    if YOLO is None:
        raise ImportError("ultralytics is required for YOLO models. Install it from requirements.txt.")
    weights = variant if pretrained else variant
    return YOLO(weights)
