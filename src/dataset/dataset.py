from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

try:
    from pycocotools.coco import COCO
except ImportError:  # pragma: no cover - optional dependency
    COCO = None

from torchvision.transforms import functional as F


@dataclass
class DetectionSample:
    image: torch.Tensor
    target: Dict[str, torch.Tensor]


class DetectionTransform:
    def __init__(self, train: bool = True, horizontal_flip_prob: float = 0.5) -> None:
        self.train = train
        self.horizontal_flip_prob = horizontal_flip_prob

    def __call__(self, image: Image.Image, target: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        width, height = image.size
        if self.train and random.random() < self.horizontal_flip_prob:
            image = F.hflip(image)
            boxes = target["boxes"].clone()
            x_min = boxes[:, 0].clone()
            x_max = boxes[:, 2].clone()
            boxes[:, 0] = width - x_max
            boxes[:, 2] = width - x_min
            target["boxes"] = boxes

        image_tensor = F.to_tensor(image)
        return image_tensor, target


class CocoDetectionDataset(Dataset):
    def __init__(
        self,
        images_dir: str | Path,
        annotations_file: str | Path,
        transforms: Optional[Callable[[Image.Image, Dict[str, torch.Tensor]], Tuple[torch.Tensor, Dict[str, torch.Tensor]]]] = None,
    ) -> None:
        if COCO is None:
            raise ImportError("pycocotools is required for COCO datasets. Install it from requirements.txt.")

        self.images_dir = Path(images_dir)
        self.annotations_file = Path(annotations_file)
        self.transforms = transforms
        self.coco = COCO(str(self.annotations_file))
        self.image_ids = sorted(self.coco.imgs.keys())
        category_ids = self.coco.getCatIds()
        self.categories = self.coco.loadCats(category_ids)
        self.category_id_to_label = {category_id: index + 1 for index, category_id in enumerate(sorted(category_ids))}
        self.label_to_category_id = {label: category_id for category_id, label in self.category_id_to_label.items()}

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        image_id = self.image_ids[index]
        image_info = self.coco.loadImgs(image_id)[0]
        image_path = self.images_dir / image_info["file_name"]
        image = Image.open(image_path).convert("RGB")

        annotation_ids = self.coco.getAnnIds(imgIds=image_id)
        annotations = self.coco.loadAnns(annotation_ids)

        boxes: List[List[float]] = []
        labels: List[int] = []
        areas: List[float] = []
        iscrowd: List[int] = []

        for annotation in annotations:
            if int(annotation.get("iscrowd", 0)):
                continue
            x, y, w, h = annotation["bbox"]
            if w <= 0 or h <= 0:
                continue
            boxes.append([float(x), float(y), float(x + w), float(y + h)])
            labels.append(self.category_id_to_label[int(annotation["category_id"])] )
            areas.append(float(annotation.get("area", w * h)))
            iscrowd.append(int(annotation.get("iscrowd", 0)))

        if boxes:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.int64)
            areas_tensor = torch.tensor(areas, dtype=torch.float32)
            iscrowd_tensor = torch.tensor(iscrowd, dtype=torch.int64)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
            areas_tensor = torch.zeros((0,), dtype=torch.float32)
            iscrowd_tensor = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([image_id]),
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
        return len(self.categories) + 1

    @property
    def category_names(self) -> List[str]:
        return [category["name"] for category in self.categories]


def detection_collate_fn(batch: List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]) -> Tuple[List[torch.Tensor], List[Dict[str, torch.Tensor]]]:
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_detection_dataloaders(
    images_dir: str | Path,
    annotations_file: str | Path,
    batch_size: int,
    num_workers: int = 0,
    val_fraction: float = 0.2,
    test_fraction: float = 0.1,
    seed: int = 42,
    drop_last: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, CocoDetectionDataset]:
    base_dataset = CocoDetectionDataset(
        images_dir=images_dir,
        annotations_file=annotations_file,
        transforms=DetectionTransform(train=True),
    )

    total_size = len(base_dataset)
    test_size = int(total_size * test_fraction)
    val_size = int(total_size * val_fraction)
    train_size = total_size - val_size - test_size

    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(total_size, generator=generator).tolist()
    train_indices = permutation[:train_size]
    val_indices = permutation[train_size : train_size + val_size]
    test_indices = permutation[train_size + val_size :]

    train_dataset = Subset(
        CocoDetectionDataset(
            images_dir=images_dir,
            annotations_file=annotations_file,
            transforms=DetectionTransform(train=True),
        ),
        train_indices,
    )
    val_dataset = Subset(
        CocoDetectionDataset(
            images_dir=images_dir,
            annotations_file=annotations_file,
            transforms=DetectionTransform(train=False),
        ),
        val_indices,
    )
    test_dataset = Subset(
        CocoDetectionDataset(
            images_dir=images_dir,
            annotations_file=annotations_file,
            transforms=DetectionTransform(train=False),
        ),
        test_indices,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=detection_collate_fn, drop_last=drop_last)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=detection_collate_fn, drop_last=drop_last)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=detection_collate_fn, drop_last=drop_last)

    return train_loader, val_loader, test_loader, base_dataset


def infer_num_classes(annotations_file: str | Path) -> int:
    if COCO is None:
        raise ImportError("pycocotools is required to infer the number of classes.")
    coco = COCO(str(annotations_file))
    return len(coco.getCatIds()) + 1
