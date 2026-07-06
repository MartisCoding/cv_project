from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_yaml(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as file_handle:
        content = yaml.safe_load(file_handle)
    return content or {}


def save_json(data: Any, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file_handle:
        json.dump(data, file_handle, ensure_ascii=False, indent=2)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(requested: str | None = None) -> torch.device:
    if requested and requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def plot_history(history: Sequence[Mapping[str, float]], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = [item.get("epoch", index + 1) for index, item in enumerate(history)]
    train_loss = [item.get("train_loss") for item in history if item.get("train_loss") is not None]
    val_loss = [item.get("val_loss") for item in history if item.get("val_loss") is not None]
    map_scores = [item.get("map") for item in history if item.get("map") is not None]

    plt.figure(figsize=(10, 6))
    if train_loss:
        plt.plot(epochs[: len(train_loss)], train_loss, label="train_loss")
    if val_loss:
        plt.plot(epochs[: len(val_loss)], val_loss, label="val_loss")
    if map_scores:
        plt.plot(epochs[: len(map_scores)], map_scores, label="mAP")

    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title("Training history")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
