from __future__ import annotations

from torchvision.models.detection import retinanet_resnet50_fpn
from torchvision.models.resnet import ResNet50_Weights

def create_model(num_classes: int, pretrained: bool = False, **_: object):
    weights = ResNet50_Weights.DEFAULT if pretrained else None
    return retinanet_resnet50_fpn(
        weights=None, 
        weights_backbone=weights, 
        num_classes=num_classes
        )
