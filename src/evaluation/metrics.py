from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import torch

try:
    from torchmetrics.detection.mean_ap import MeanAveragePrecision
except ImportError:  # pragma: no cover - optional dependency
    MeanAveragePrecision = None


@dataclass
class DetectionEvaluator:
    metric: object = field(init=False)

    def __post_init__(self) -> None:
        if MeanAveragePrecision is None:
            raise ImportError("torchmetrics is required for evaluation. Install it from requirements.txt.")
        self.metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")

    def update(self, predictions: List[Dict[str, torch.Tensor]], targets: List[Dict[str, torch.Tensor]]) -> None:
        self.metric.update(predictions, targets)

    def _to_python(self, value) -> float | list:
        if torch.is_tensor(value):
            if value.numel() == 1:
                return value.item()
            return value.detach().cpu().tolist()
        return value


    def compute(self) -> Dict[str, float]:
        result = self.metric.compute()

        return {
            "map": result["map"].item(),
            "map_50": result["map_50"].item(),
            "map_75": result["map_75"].item(),
            "mar_100": result.get("mar_100", torch.tensor(float("nan"))).item(),
        }
    
    def reset(self) -> None:
        self.metric.reset()
