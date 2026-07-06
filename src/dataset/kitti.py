from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import functional as F


KITTI_CLASS_NAMES = ["car", "van", "truck", "pedestrian", "person_sitting", "cyclist", "tram", "misc"]
KITTI_LABEL_TO_INDEX = {name: index + 1 for index, name in enumerate(KITTI_CLASS_NAMES)}


@dataclass
class KittiSample:
    image: torch.Tensor
    target: Dict[str, torch.Tensor]


class DetectionTransform:
    def __init__(self, train: bool = True, horizontal_flip_prob: float = 0.5) -> None:
        self.train = train
        self.horizontal_flip_prob = horizontal_flip_prob

    def __call__(self, image: Image.Image, target: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        width, _ = image.size
        if self.train and random.random() < self.horizontal_flip_prob:
            image = F.hflip(image)
            boxes = target["boxes"].clone()
            if boxes.numel() > 0:
                x_min = boxes[:, 0].clone()
                x_max = boxes[:, 2].clone()
                boxes[:, 0] = width - x_max
                boxes[:, 2] = width - x_min
                target["boxes"] = boxes

        image_tensor = F.to_tensor(image)
        return image_tensor, target


class KittiDetectionDataset(Dataset):
    def __init__(
        self,
        images_dir: str | Path,
        labels_dir: str | Path,
        transforms: Optional[Callable[[Image.Image, Dict[str, torch.Tensor]], Tuple[torch.Tensor, Dict[str, torch.Tensor]]]] = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.transforms = transforms
        self.image_paths = sorted(
            [*self.images_dir.glob("*.png"), *self.images_dir.glob("*.jpg"), *self.images_dir.glob("*.jpeg")]
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_labels(self, label_path: Path) -> Tuple[List[List[float]], List[int]]:
        boxes: List[List[float]] = []
        labels: List[int] = []

        if not label_path.exists():
            return boxes, labels

        with label_path.open("r", encoding="utf-8") as file_handle:
            for line in file_handle:
                parts = line.strip().split()
                if len(parts) < 15:
                    continue

                class_name = parts[0].lower()
                if class_name not in KITTI_LABEL_TO_INDEX:
                    continue

                truncated = float(parts[1])
                occluded = int(float(parts[2]))
                alpha = float(parts[3])
                bbox_left = float(parts[4])
                bbox_top = float(parts[5])
                bbox_right = float(parts[6])
                bbox_bottom = float(parts[7])
                dimensions = [float(parts[8]), float(parts[9]), float(parts[10])]
                location = [float(parts[11]), float(parts[12]), float(parts[13])]
                rotation_y = float(parts[14])

                _ = (truncated, occluded, alpha, dimensions, location, rotation_y)

                if bbox_right <= bbox_left or bbox_bottom <= bbox_top:
                    continue

                boxes.append([bbox_left, bbox_top, bbox_right, bbox_bottom])
                labels.append(KITTI_LABEL_TO_INDEX[class_name])

        return boxes, labels

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        label_path = self.labels_dir / f"{image_path.stem}.txt"
        boxes, labels = self._load_labels(label_path)

        if boxes:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.int64)
            areas_tensor = (boxes_tensor[:, 2] - boxes_tensor[:, 0]) * (boxes_tensor[:, 3] - boxes_tensor[:, 1])
            iscrowd_tensor = torch.zeros((len(labels),), dtype=torch.int64)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
            areas_tensor = torch.zeros((0,), dtype=torch.float32)
            iscrowd_tensor = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([index]),
            "area": areas_tensor,
            "iscrowd": iscrowd_tensor,
        }

        if self.transforms is not None:
            image, target = self.transforms(image, target)
        else:
            image = F.to_tensor(image)

        return image, target

    @property
    def num_classes(self) -> int:
        return len(KITTI_CLASS_NAMES) + 1

    @property
    def category_names(self) -> List[str]:
        return KITTI_CLASS_NAMES


def detection_collate_fn(batch: List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]) -> Tuple[List[torch.Tensor], List[Dict[str, torch.Tensor]]]:
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_detection_dataloaders(
    images_dir: str | Path,
    labels_dir: str | Path,
    batch_size: int,
    num_workers: int = 0,
    val_fraction: float = 0.2,
    test_fraction: float = 0.1,
    seed: int = 42,
    drop_last: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, KittiDetectionDataset]:
    base_dataset = KittiDetectionDataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        transforms=DetectionTransform(train=True),
    )

    total_size = len(base_dataset)
    if total_size == 0:
        raise ValueError(f"No KITTI images found in {images_dir}")

    test_size = max(1, int(total_size * test_fraction)) if total_size > 2 else 0
    val_size = max(1, int(total_size * val_fraction)) if total_size > 2 else 0
    train_size = max(1, total_size - val_size - test_size)
    if train_size + val_size + test_size > total_size:
        val_size = max(0, total_size - train_size - test_size)

    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(total_size, generator=generator).tolist()
    train_indices = permutation[:train_size]
    val_indices = permutation[train_size : train_size + val_size]
    test_indices = permutation[train_size + val_size : train_size + val_size + test_size]

    train_dataset = Subset(
        KittiDetectionDataset(images_dir=images_dir, labels_dir=labels_dir, transforms=DetectionTransform(train=True)),
        train_indices,
    )
    val_dataset = Subset(
        KittiDetectionDataset(images_dir=images_dir, labels_dir=labels_dir, transforms=DetectionTransform(train=False)),
        val_indices,
    )
    test_dataset = Subset(
        KittiDetectionDataset(images_dir=images_dir, labels_dir=labels_dir, transforms=DetectionTransform(train=False)),
        test_indices,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=detection_collate_fn, drop_last=drop_last)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=detection_collate_fn, drop_last=drop_last)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=detection_collate_fn, drop_last=drop_last)

    return train_loader, val_loader, test_loader, base_dataset
