#!/usr/bin/env python3
"""Render an AFM train/validation loss curve from a completed run history."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_cnn_afm_mlp import save_component_loss_curve, save_loss_curve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Directory for rendered curves; defaults to run-dir.")
    args = parser.parse_args()
    history_path = args.run_dir / "history.json"
    history = json.loads(history_path.read_text(encoding="utf-8"))
    if not history:
        raise ValueError(f"No epochs recorded in {history_path}")
    output_dir = args.output_dir if args.output_dir else args.run_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "loss_curve.png"
    save_loss_curve(history, output_path)
    component_keys = {"train_velocity_mse", "val_velocity_mse", "train_encoder_penalty", "val_encoder_penalty", "sigma_z"}
    if component_keys.issubset(history[0]):
        save_component_loss_curve(history, output_dir / "component_loss_curve.png")
    print(f"[done] {output_path}")


if __name__ == "__main__":
    main()
