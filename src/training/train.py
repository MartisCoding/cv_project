from __future__ import annotations

from dataclasses import dataclass, field
from time import time
from typing import Any, Dict, List
from pathlib import Path

# from rich.prompt import result
import torch
from torch import optim

from src.dataset.dataset import build_detection_dataloaders as build_coco_dataloaders
from src.dataset.kitti import build_detection_dataloaders as build_kitti_dataloaders
from src.evaluation.metrics import DetectionEvaluator
from src.models import build_model, list_available_models
from src.utils.utils import ensure_dir, get_device, plot_history, save_json


@dataclass
class ExperimentResult:
    model_name: str
    history: List[Dict[str, float]] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)


def _move_to_device(targets: List[Dict[str, torch.Tensor]], device: torch.device) -> List[Dict[str, torch.Tensor]]:
    moved_targets: List[Dict[str, torch.Tensor]] = []
    for target in targets:
        moved_targets.append({key: value.to(device) if torch.is_tensor(value) else value for key, value in target.items()})
    return moved_targets


def _build_optimizer(model: torch.nn.Module, config: Dict[str, Any]) -> optim.Optimizer:
    training_config = config.get("training", {})
    learning_rate = float(training_config.get("learning_rate", 1e-4))
    weight_decay = float(training_config.get("weight_decay", 5e-4))
    optimizer_name = str(training_config.get("optimizer", "adam")).lower()

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if optimizer_name == "sgd":
        return optim.SGD(parameters, lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
    return optim.Adam(parameters, lr=learning_rate, weight_decay=weight_decay)


def _train_one_epoch(model: torch.nn.Module, data_loader, optimizer: optim.Optimizer, device: torch.device, use_amp: bool) -> float:
    model.train()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and device.type == "cuda")
    running_loss = 0.0
    total_batches = 0

    for batch_idx, (images, targets) in enumerate(data_loader, start=1):
        batch_start = time()
    
        images = [image.to(device) for image in images]
        targets = _move_to_device(targets, device)

        data_loaded_time = time()

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
            loss_dict = model(images, targets)
            loss = sum(loss_value for loss_value in loss_dict.values())

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_end = time()

        if batch_idx % 5 == 0:
            print(
                f"Batch {batch_idx}/{len(data_loader)} | "
                f"Data: {data_loaded_time - batch_start:.2f}s | "
                f"Train: {batch_end - data_loaded_time:.2f}s | "
                f"Total: {batch_end - batch_start:.2f}s | "
                f"Loss: {loss:.4f}",
                flush=True,
            )

        running_loss += float(loss.detach().cpu())
        total_batches += 1

    return running_loss / max(total_batches, 1)


@torch.no_grad()
def _evaluate(model: torch.nn.Module, data_loader, device: torch.device) -> Dict[str, float]:
    model.eval()
    evaluator = DetectionEvaluator()

    for images, targets in data_loader:
        images = [image.to(device) for image in images]
        targets = _move_to_device(targets, device)
        predictions = model(images)
        formatted_predictions = []
        for prediction in predictions:
            formatted_predictions.append(
                {
                    "boxes": prediction["boxes"].detach().cpu(),
                    "scores": prediction["scores"].detach().cpu(),
                    "labels": prediction["labels"].detach().cpu(),
                }
            )
        formatted_targets = []
        for target in targets:
            formatted_targets.append(
                {
                    "boxes": target["boxes"].detach().cpu(),
                    "labels": target["labels"].detach().cpu(),
                }
            )
        evaluator.update(formatted_predictions, formatted_targets)

    metrics = evaluator.compute()
    evaluator.reset()
    return metrics


def _train_torchvision_model(model_name: str, config: Dict[str, Any]) -> ExperimentResult:
    dataset_config = config.get("dataset", {})
    training_config = config.get("training", {})
    model_params = config.get("model_params", {})
    dataset_name = str(dataset_config.get("name", "coco")).lower()

    device = get_device(config.get("device"))
    batch_size = int(training_config.get("batch_size", 4))
    num_workers = int(dataset_config.get("num_workers", 0))
    epochs = int(training_config.get("epochs", 1))
    use_amp = bool(training_config.get("amp", True))

    print(f"TRAIN STARTED: {model_name}", flush=True)
    print(f"Device: {device}", flush=True)
    print(f"Dataset: {dataset_name}", flush=True)
    print(f"Batch size: {batch_size}", flush=True)
    print(f"Epochs: {epochs}", flush=True)

    if dataset_name == "kitti":
        if model_name == "ssdlite":
            train_loader, val_loader, _, dataset = build_kitti_dataloaders(
                images_dir=dataset_config.get("images_dir", "data/raw/kitti/training/image_2"),
                labels_dir=dataset_config.get("labels_dir", "data/raw/kitti/training/label_2"),
                batch_size=batch_size,
                num_workers=num_workers,
                seed=int(config.get("seed", 42)),
                drop_last=True
            )
            print(f"[{model_name}] Using drop_last=True for SSDLite on KITTI dataset", flush=True)
        else:
            train_loader, val_loader, _, dataset = build_kitti_dataloaders(
                images_dir=dataset_config.get("images_dir", "data/raw/kitti/training/image_2"),
                labels_dir=dataset_config.get("labels_dir", "data/raw/kitti/training/label_2"),
                batch_size=batch_size,
                num_workers=num_workers,
                seed=int(config.get("seed", 42)),
                drop_last=False
            ) 
            print(f"[{model_name}] Using drop_last=False for {model_name} on KITTI dataset", flush=True)
    else:
        train_loader, val_loader, _, dataset = build_coco_dataloaders(
            images_dir=dataset_config.get("images_dir", "data/raw/images"),
            annotations_file=dataset_config.get("annotations_file", "data/raw/annotations.json"),
            batch_size=batch_size,
            num_workers=num_workers,
            seed=int(config.get("seed", 42)),
        )

    num_classes = dataset.num_classes
    builder_kwargs: Dict[str, Any] = {
        "pretrained": bool(model_params.get("pretrained", False)),
    }


    print(f"[{model_name}] Building model with params: {builder_kwargs}, num_classes: {num_classes}", flush=True)

    model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        **builder_kwargs,
    )
    if hasattr(model, "to"):
        model = model.to(device)

    print(f"[{model_name}] Model moved to {device}", flush=True)

    optimizer = _build_optimizer(model, config)
    history: List[Dict[str, float]] = []

    print(
        f"[{model_name}] Optimizer: {optimizer.__class__.__name__}",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        print(
            f"\n[{model_name}] Starting epoch {epoch}/{epochs}",
            flush=True,
        )
        epoch_start = time()

        train_loss = _train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            use_amp=use_amp,
        )

        epoch_time = time() - epoch_start

        record: Dict[str, float] = {
            "epoch": float(epoch),
            "train_loss": float(train_loss),
        }

        print(
            f"[{model_name}] "
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Time: {epoch_time:.1f}s"
        )

        if epoch % int(training_config.get("validate_every", 1)) == 0:
            metrics = _evaluate(model, val_loader, device)

            record["val_map"] = float(metrics.get("map", 0.0))
            record["val_loss"] = float(train_loss)

            metrics_str = " | ".join(
                f"{k}: {v:.4f}" for k, v in metrics.items()
            )

            print(
                f"[{model_name}] "
                f"Validation Epoch {epoch}/{epochs} | "
                f"{metrics_str}"
            )

        history.append(record)

    print(
        f"[{model_name}] Running validation...",
        flush=True,
    )
    print(
        f"[{model_name}] Final evaluation...",
        flush=True,
    )

    metrics = _evaluate(model, val_loader, device)

    print(
        f"[{model_name}] Training completed",
        flush=True,
    )

    for key, value in metrics.items():
        print(
            f"[{model_name}] {key}: {value:.4f}",
            flush=True,
        )

    return ExperimentResult(
        model_name=model_name,
        history=history,
        metrics=metrics,
    )


def _train_yolo_model(config: Dict[str, Any]) -> ExperimentResult:
    dataset_config = config.get("dataset", {})
    model_params = config.get("model_params", {})
    training_config = config.get("training", {})

    yolo_data_yaml = dataset_config.get("yolo_data_yaml")
    if not yolo_data_yaml:
        raise ValueError("YOLO training requires dataset.yolo_data_yaml pointing to an Ultralytics data YAML file.")

    print(f"[yolo] Building YOLO model with params: {model_params}", flush=True)

    model = build_model(
        model_name="yolo",
        num_classes=1,
        pretrained=bool(model_params.get("pretrained", True)),
        variant=model_params.get("yolo_variant", "yolov8n.pt"),
    )

    print(model.device)

    results = model.train(
        data=yolo_data_yaml,
        epochs=int(training_config.get("epochs", 1)),
        imgsz=int(dataset_config.get("image_size", 640)),
        batch=int(training_config.get("batch_size", 4)),
        device=0 , # Hardcoded to GPU 0; adjust as needed
        project=str(training_config.get("output_dir", "results")),
        name="yolo",
        verbose=True,
    )

    metrics = {}
    if hasattr(results, "results_dict"):
        metrics = {key: float(value) for key, value in results.results_dict.items() if isinstance(value, (int, float))}

    return ExperimentResult(model_name="yolo", history=[], metrics=metrics)


def run_experiment(config: Dict[str, Any], output_dir: Path, model_name: str = "all") -> List[ExperimentResult]:
    output_dir = ensure_dir(output_dir)
    plots_dir = ensure_dir(output_dir / "plots")
    logs_dir = ensure_dir(output_dir / "logs")
    
    models_to_run = list_available_models() if model_name == "all" else [model_name]
    results: List[ExperimentResult] = []

    print("run_experiment() called", flush=True)
    print(f"Output directory: {output_dir}", flush=True)
    print(f"Plots directory: {plots_dir}", flush=True)
    print(f"Logs directory: {logs_dir}", flush=True)
    print(f"Models to run: {models_to_run}", flush=True)

    for current_model in models_to_run:
        print(f"Starting experiment for {current_model}", flush=True)
        if current_model == "yolo":
            result = _train_yolo_model(config)
        else:
            result = _train_torchvision_model(current_model, config)

        print(f"Finished experiment for {current_model}", flush=True)
        print(f"Metrics: {result.metrics}", flush=True)

        results.append(result)
        save_json(
            {
                "model": result.model_name,
                "history": result.history,
                "metrics": result.metrics,
            },
            logs_dir / f"{result.model_name}.json",
        )
        if result.history:
            plot_history(result.history, plots_dir / f"{result.model_name}_history.png")

    save_json(
        [
            {
                "model": result.model_name,
                "metrics": result.metrics,
            }
            for result in results
        ],
        output_dir / f"{result.model_name}_summary.json",
    )
    return results
