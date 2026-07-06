from __future__ import annotations

from torchvision.models.detection import ssd300_vgg16
from torchvision.models.vgg import VGG16_Weights

def create_model(num_classes: int, pretrained: bool = False, **_: object):
    weights = VGG16_Weights.DEFAULT if pretrained else None
    return ssd300_vgg16(
        weights=None, 
        weights_backbone=weights, 
        num_classes=num_classes
    )
