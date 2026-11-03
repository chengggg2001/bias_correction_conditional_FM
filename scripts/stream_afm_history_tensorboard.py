#!/usr/bin/env python3
"""Continuously export an AFM history.json file to TensorBoard scalars."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


def load_history(path: Path) -> list[dict[str, object]]:
    """Read an atomically replaced history file, tolerating a transient rewrite."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return []
    return value if isinstance(value, list) else []


def load_last_epoch(path: Path) -> int:
    try:
        return int(json.loads(path.read_text(encoding="utf-8")).get("last_epoch", 0))
    except (FileNotFoundError, json.JSONDecodeError, TypeError, ValueError):
        return 0


def write_last_epoch(path: Path, epoch: int) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"last_epoch": epoch}), encoding="utf-8")
    temporary.replace(path)


def scalar(writer: SummaryWriter, tag: str, row: dict[str, object], key: str, epoch: int) -> None:
    value = row.get(key)
    if value is not None:
        writer.add_scalar(tag, float(value), epoch)


def export_row(writer: SummaryWriter, row: dict[str, object]) -> None:
    epoch = int(row["epoch"])
    for tag, key in (
        ("objective/train_batch", "train_total_loss"),
        ("objective/train_mc", "fair_train_total_loss"),
        ("objective/validation_mc", "fair_val_total_loss"),
        ("velocity/train_batch", "train_velocity_mse"),
        ("velocity/train_mc", "fair_train_velocity_mse"),
        ("velocity/validation_mc", "fair_val_velocity_mse"),
        ("encoder_penalty/train_batch", "train_encoder_penalty"),
        ("encoder_penalty/train_mc", "fair_train_encoder_penalty"),
        ("encoder_penalty/validation_mc", "fair_val_encoder_penalty"),
        ("scheduler/sigma_z", "sigma_z"),
    ):
        scalar(writer, tag, row, key, epoch)

    sigma = row.get("sigma_z")
    if sigma is not None:
        sigma_squared = float(sigma) ** 2
        for tag, key in (
            ("exact_difference/train_mc", "fair_train_encoder_penalty"),
            ("exact_difference/validation_mc", "fair_val_encoder_penalty"),
        ):
            value = row.get(key)
            if value is not None:
                writer.add_scalar(tag, float(value) * sigma_squared, epoch)
    if row.get("elapsed_seconds") is not None:
        writer.add_scalar("training/elapsed_hours", float(row["elapsed_seconds"]) / 3600.0, epoch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="AFM experiment directory containing history.json.")
    parser.add_argument("--log-dir", type=Path, help="TensorBoard event directory; defaults to RUN_DIR/tensorboard_history.")
    parser.add_argument("--poll-seconds", type=float, default=15.0, help="Polling interval while watching history.json.")
    parser.add_argument("--once", action="store_true", help="Export currently available epochs once, then exit.")
    args = parser.parse_args()
    if args.poll_seconds <= 0.0:
        parser.error("--poll-seconds must be positive")

    run_dir = args.run_dir.resolve()
    history_path = run_dir / "history.json"
    if not history_path.is_file():
        parser.error(f"history file not found: {history_path}")
    log_dir = (args.log_dir or run_dir / "tensorboard_history").resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    state_path = log_dir / ".history_stream_state.json"
    last_epoch = load_last_epoch(state_path)
    writer = SummaryWriter(log_dir=str(log_dir))
    print(f"[watch] history={history_path} log_dir={log_dir} last_epoch={last_epoch}", flush=True)

    try:
        while True:
            history = load_history(history_path)
            new_rows = [row for row in history if int(row.get("epoch", 0)) > last_epoch]
            if new_rows:
                for row in new_rows:
                    export_row(writer, row)
                last_epoch = int(new_rows[-1]["epoch"])
                writer.flush()
                write_last_epoch(state_path, last_epoch)
                print(f"[export] epochs {new_rows[0]['epoch']}..{last_epoch}", flush=True)
            if args.once:
                break
            time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        print("\n[stop] watcher stopped", flush=True)
    finally:
        writer.close()


if __name__ == "__main__":
    main()
