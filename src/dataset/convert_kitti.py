from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import yaml

KITTI_CLASS_NAMES = ["car", "van", "truck", "pedestrian", "person_sitting", "cyclist", "tram", "misc"]
KITTI_CLASS_TO_INDEX = {name: index for index, name in enumerate(KITTI_CLASS_NAMES)}


def _read_kitti_lines(label_file: Path) -> List[Tuple[str, float, float, float, float, float, float, float, float, float, float, float, float, float]]:
    annotations = []
    if not label_file.exists():
        return annotations

    with label_file.open("r", encoding="utf-8") as file_handle:
        for line in file_handle:
            parts = line.strip().split()
            if len(parts) < 15:
                continue
            class_name = parts[0].lower()
            if class_name not in KITTI_CLASS_TO_INDEX:
                continue
            annotations.append(
                (
                    class_name,
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3]),
                    float(parts[4]),
                    float(parts[5]),
                    float(parts[6]),
                    float(parts[7]),
                    float(parts[8]),
                    float(parts[9]),
                    float(parts[10]),
                    float(parts[11]),
                    float(parts[12]),
                    float(parts[13]),
                    float(parts[14]),
                )
            )
    return annotations


def _convert_box_to_yolo(width: int, height: int, left: float, top: float, right: float, bottom: float) -> Tuple[float, float, float, float]:
    box_width = max(right - left, 0.0)
    box_height = max(bottom - top, 0.0)
    center_x = left + box_width / 2.0
    center_y = top + box_height / 2.0
    return center_x / width, center_y / height, box_width / width, box_height / height


def _get_image_size(image_path: Path) -> Tuple[int, int]:
    from PIL import Image

    with Image.open(image_path) as image:
        return image.size


def _split_items(items: Sequence[Path], val_fraction: float, test_fraction: float, seed: int) -> Tuple[List[Path], List[Path], List[Path]]:
    import random

    shuffled = list(items)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    total = len(shuffled)
    test_size = int(total * test_fraction)
    val_size = int(total * val_fraction)
    train_size = total - val_size - test_size

    return (
        shuffled[:train_size],
        shuffled[train_size : train_size + val_size],
        shuffled[train_size + val_size : train_size + val_size + test_size],
    )


def prepare_kitti_yolo_dataset(
    images_dir: str | Path,
    labels_dir: str | Path,
    output_dir: str | Path,
    val_fraction: float = 0.2,
    test_fraction: float = 0.1,
    seed: int = 42,
) -> Path:
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    output_dir = Path(output_dir)

    image_paths = sorted([*images_dir.glob("*.png"), *images_dir.glob("*.jpg"), *images_dir.glob("*.jpeg")])
    if not image_paths:
        raise ValueError(f"No KITTI images found in {images_dir}")

    train_images, val_images, test_images = _split_items(image_paths, val_fraction=val_fraction, test_fraction=test_fraction, seed=seed)

    for split_name in ("train", "val", "test"):
        (output_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    split_map = {
        "train": train_images,
        "val": val_images,
        "test": test_images,
    }

    for split_name, split_images in split_map.items():
        for image_path in split_images:
            label_path = labels_dir / f"{image_path.stem}.txt"
            destination_image = output_dir / "images" / split_name / image_path.name
            destination_label = output_dir / "labels" / split_name / f"{image_path.stem}.txt"
            shutil.copy2(image_path, destination_image)

            width, height = _get_image_size(image_path)
            yolo_lines: List[str] = []
            for annotation in _read_kitti_lines(label_path):
                class_name = annotation[0]
                left, top, right, bottom = annotation[4], annotation[5], annotation[6], annotation[7]
                normalized = _convert_box_to_yolo(width, height, left, top, right, bottom)
                yolo_lines.append(
                    f"{KITTI_CLASS_TO_INDEX[class_name]} {normalized[0]:.6f} {normalized[1]:.6f} {normalized[2]:.6f} {normalized[3]:.6f}"
                )

            destination_label.write_text("\n".join(yolo_lines), encoding="utf-8")

    yaml_path = output_dir / "kitti.yaml"
    yaml_data = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": KITTI_CLASS_NAMES,
    }
    yaml_path.write_text(yaml.safe_dump(yaml_data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return yaml_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare KITTI dataset for YOLO training")
    parser.add_argument("--images-dir", type=str, default="data/raw/kitti/training/image_2", help="Path to KITTI images")
    parser.add_argument("--labels-dir", type=str, default="data/raw/kitti/training/label_2", help="Path to KITTI labels")
    parser.add_argument("--output-dir", type=str, default="data/processed/kitti_yolo", help="Output directory for YOLO-formatted dataset")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Validation split fraction")
    parser.add_argument("--test-fraction", type=float, default=0.1, help="Test split fraction")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    yaml_path = prepare_kitti_yolo_dataset(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        output_dir=args.output_dir,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    print(f"Created YOLO configuration at {yaml_path}")


if __name__ == "__main__":
    main()
