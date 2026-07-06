from .faster_rcnn import create_model as create_faster_rcnn
from .ssdlite import create_model as create_ssdlite
from .retinanet import create_model as create_retinanet
from .ssd import create_model as create_ssd
from .yolo import create_model as create_yolo

MODEL_BUILDERS = {
    "faster_rcnn": create_faster_rcnn,
    "retinanet": create_retinanet,
    "ssd": create_ssd,
    "yolo": create_yolo,
    "ssdlite": create_ssdlite
}


def build_model(model_name: str, num_classes: int, **kwargs):
    try:
        builder = MODEL_BUILDERS[model_name]
    except KeyError as exc:
        available_models = ", ".join(sorted(MODEL_BUILDERS))
        raise ValueError(f"Unknown model '{model_name}'. Available models: {available_models}") from exc
    return builder(num_classes=num_classes, **kwargs)


def list_available_models() -> list[str]:
    return sorted(MODEL_BUILDERS)
