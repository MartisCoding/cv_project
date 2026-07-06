from __future__ import annotations

from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.models.mobilenetv3 import MobileNet_V3_Large_Weights
def create_model(num_classes: int, pretrained: bool = False, **_: object):
    weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    model = ssdlite320_mobilenet_v3_large(
        weights=None,
        weights_backbone=weights, 
        num_classes=num_classes
        )
    model = model.eval()
    return model
