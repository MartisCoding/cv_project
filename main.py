from __future__ import annotations

import argparse
from pathlib import Path

from src.training.train import run_experiment
from src.utils.utils import load_yaml, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CV project training entry point")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--model", type=str, default="all", help="Model name or 'all'")
    parser.add_argument("--compare", action="store_true", help="Run all configured models")
    parser.add_argument("--device", type=str, default=None, help="Override device (cpu/cuda/mps)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    config = load_yaml(config_path)

    set_seed(int(config.get("seed", 42)))

    if args.device:
        config["device"] = args.device

    model_name = args.model
    if args.compare:
        model_name = "all"

    run_experiment(config=config, model_name=model_name)


if __name__ == "__main__":
    main()
