#!/usr/bin/env python3
"""Preview or explicitly execute the five-family AFM hyperparameter grid.

Uses only the Python standard library. Training runs in the existing project;
previewing neither imports training dependencies nor creates result directories.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import itertools
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

VARIANTS = (
    ("wrf", "none"),
    ("wrf", "wrf"),
    ("wrf_encoder", "none"),
    ("wrf_encoder", "wrf"),
    ("noise", "wrf"),
)
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/afm.comparison_grid.json"
COMMON_DEFAULTS = {
    "wrf_input": "wrf_regridded",
    "wrf_rain_transform": "log",
    "velocity_model": "cnn",
    "encoder_base_channels": 16,
    "velocity_base_channels": 64,
    "depth": 4,
    "epochs": 3000,
    "batch_size": 32,
    "num_workers": 4,
    "train_time_samples": 8,
    "learning_rate": 0.001,
    "encoder_learning_rate": 0.001,
    "lr_decay": "cosine",
    "lr_min_ratio": 0.01,
    "sigma_update_interval": 10000,
    "fair_eval_interval": 1,
    "mc_eval_samples": 8,
    "seed": 42,
    "sampler": "rk4",
    "steps": 100,
    "inference_next": True,
}
TRAINING_FILES = (
    "dates.npy",
    "tccip_005_vector.npy",
    "tccip_005_valid_mask.npy",
    "wrf_21ch_xesmf_bilinear_float16.npy",
)
INFERENCE_FILES = (
    "tccip_005_lat.npy",
    "tccip_005_lon.npy",
    "wrf_regridded_full_grid.npy",
)


def number(value, label, *, minimum=0.0, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    value = float(value)
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{label} must be finite and at least {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} must be at most {maximum}")
    return value


def values(value, label, *, dropout=False):
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a non-empty list")
    result = [number(item, label) for item in value]
    if dropout and any(item >= 1.0 for item in result):
        raise ValueError(f"{label} must contain dropout values in [0, 1)")
    if len(set(result)) != len(result):
        raise ValueError(f"{label} contains duplicate values")
    return result


def tag(value):
    return f"{value:g}"


def common_options(config):
    supplied = config.get("common", {})
    if not isinstance(supplied, dict):
        raise ValueError("common must be an object")
    unknown = set(supplied) - COMMON_DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unsupported common options: {sorted(unknown)}")
    result = {**COMMON_DEFAULTS, **supplied}
    for name in (
        "encoder_base_channels", "velocity_base_channels", "depth", "epochs",
        "batch_size", "train_time_samples", "fair_eval_interval",
        "mc_eval_samples", "steps",
    ):
        if type(result[name]) is not int or result[name] < 1:
            raise ValueError(f"common.{name} must be a positive integer")
    for name in ("num_workers", "sigma_update_interval", "seed"):
        if type(result[name]) is not int or result[name] < 0:
            raise ValueError(f"common.{name} must be a non-negative integer")
    for name in ("learning_rate", "encoder_learning_rate"):
        if number(result[name], f"common.{name}") <= 0:
            raise ValueError(f"common.{name} must be positive")
    number(result["lr_min_ratio"], "common.lr_min_ratio", maximum=1.0)
    for name, choices in {
        "wrf_input": ("wrf_regridded",),
        "wrf_rain_transform": ("log", "standard"),
        "velocity_model": ("cnn", "mlp"),
        "sampler": ("euler", "rk4"),
        "lr_decay": ("none", "cosine"),
    }.items():
        if result[name] not in choices:
            raise ValueError(f"common.{name} must be one of {choices}")
    if type(result["inference_next"]) is not bool:
        raise ValueError("common.inference_next must be a boolean")
    return result


def build_plan(config, python="python", *, config_dir=None):
    common = common_options(config)
    beta = number(config["sigma_ema_beta"], "sigma_ema_beta", maximum=1.0)
    fixed = config["fixed_initial"]
    learned = config["learned_initial"]
    fixed_penalty = number(fixed["encoder_penalty_lambda"], "fixed penalty")
    if fixed_penalty != 0.0:
        raise ValueError("Fixed WRF/noise initials require penalty lambda=0")
    fixed_dropouts = values(
        fixed["velocity_dropout"], "fixed velocity dropout", dropout=True
    )
    penalties = values(learned["encoder_penalty_lambda"], "learned penalty")
    encoder_dropouts = values(
        learned["encoder_dropout"], "encoder dropout", dropout=True
    )
    velocity_dropouts = values(
        learned["velocity_dropout"], "learned velocity dropout", dropout=True
    )
    project = Path(config["project_dir"]).expanduser()
    if not project.is_absolute():
        project = (Path(config_dir) if config_dir is not None else DEFAULT_CONFIG.parent) / project
    paths = {"project_dir": project.resolve()}
    for name in ("arrays_dir", "output_root"):
        path = Path(config[name]).expanduser()
        paths[name] = (path if path.is_absolute() else paths["project_dir"] / path).resolve()
    custom_trainer = config.get("trainer_script")
    trainer = (
        (paths["project_dir"] / Path(custom_trainer).expanduser()).resolve()
        if custom_trainer else paths["project_dir"] / "scripts/train_cnn_afm_mlp.py"
    )
    shared_args = []
    for name, value in common.items():
        flag = "--" + name.replace("_", "-")
        if type(value) is bool:
            shared_args.append(flag if value else "--no-" + name.replace("_", "-"))
        else:
            shared_args.extend((flag, str(value)))
    runs = []
    for initial, condition in VARIANTS:
        group = f"{initial}_condition_{condition}"
        grid = (
            itertools.product(penalties, encoder_dropouts, velocity_dropouts)
            if initial == "wrf_encoder"
            else ((0.0, None, dropout) for dropout in fixed_dropouts)
        )
        for penalty, encoder_dropout, velocity_dropout in grid:
            folder = f"beta_{tag(beta)}_lambda_{tag(penalty)}"
            if encoder_dropout is not None:
                folder += f"_encoder_dropout_{tag(encoder_dropout)}"
            folder += f"_velocity_dropout_{tag(velocity_dropout)}"
            output_dir = paths["output_root"] / group / folder
            command = [
                python, "-u", str(trainer), *shared_args,
                "--initial", initial,
                "--velocity-condition", condition,
                "--sigma-ema-beta", tag(beta),
                "--encoder-penalty-lambda", tag(penalty),
                "--velocity-dropout", tag(velocity_dropout),
                "--arrays-dir", str(paths["arrays_dir"]),
                "--output-dir", str(output_dir),
            ]
            if custom_trainer and trainer != paths["project_dir"] / "scripts/train_cnn_afm_mlp.py":
                command.extend(("--source-project-dir", str(paths["project_dir"])))
            if encoder_dropout is not None:
                command.extend((
                    "--encoder-weight", "trained",
                    "--encoder-dropout", tag(encoder_dropout),
                ))
            runs.append({
                "number": len(runs) + 1,
                "group": group,
                "initial": initial,
                "velocity_condition": condition,
                "sigma_ema_beta": beta,
                "encoder_penalty_lambda": penalty,
                "encoder_dropout": encoder_dropout,
                "velocity_dropout": velocity_dropout,
                "output_dir": str(output_dir),
                "command": command,
                "shell_command": shlex.join(command),
            })
    if len({run["output_dir"] for run in runs}) != len(runs):
        raise ValueError("Grid produces duplicate output directories")
    return {
        "schema_version": 1,
        "source_commit": os.environ.get("AFM_SOURCE_COMMIT") or source_commit(paths["project_dir"]),
        **{name: str(value) for name, value in paths.items()},
        "trainer_script": str(trainer),
        "common": common,
        "run_count": len(runs),
        "group_counts": dict(Counter(run["group"] for run in runs)),
        "runs": runs,
    }


def source_commit(project):
    result = subprocess.run(["git", "-C", str(project), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def execute_plan(plan, runs):
    project = Path(plan["project_dir"])
    trainer = Path(plan["trainer_script"])
    if not trainer.is_file():
        raise FileNotFoundError(trainer)
    required = TRAINING_FILES + (INFERENCE_FILES if plan["common"]["inference_next"] else ())
    missing = [
        name for name in required
        if not (Path(plan["arrays_dir"]) / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing data files: {', '.join(missing)}")
    # Check every selected path before starting any expensive work.
    for run in runs:
        if Path(run["output_dir"]).exists():
            raise FileExistsError(
                f"Output already exists: {run['output_dir']}. "
                "Choose a new output root or select different run numbers."
            )
    for run in runs:
        directory = Path(run["output_dir"])
        directory.mkdir(parents=True, exist_ok=False)
        write_json(directory / "run_config.json", {
            **run, "common": plan["common"],
            "project_dir": plan["project_dir"], "arrays_dir": plan["arrays_dir"],
            "trainer_script": plan["trainer_script"],
            "source_commit": plan["source_commit"],
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        })
        (directory / "command.txt").write_text(
            run["shell_command"] + "\n", encoding="utf-8"
        )
        started = datetime.now(timezone.utc).isoformat()
        status = {"state": "running", "started_at_utc": started}
        write_json(directory / "run_status.json", status)
        print(f"[run {run['number']}/{plan['run_count']}] {directory}", flush=True)
        try:
            with (directory / "train.log").open("x", encoding="utf-8") as log:
                with subprocess.Popen(
                    run["command"], cwd=project, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, bufsize=1,
                ) as process:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    code = process.wait()
        except BaseException as error:
            write_json(directory / "run_status.json", {
                **status, "state": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                "error": str(error), "ended_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            raise
        write_json(directory / "run_status.json", {
            **status, "state": "completed" if code == 0 else "failed",
            "exit_code": code, "ended_at_utc": datetime.now(timezone.utc).isoformat(),
        })
        if code:
            raise RuntimeError(
                f"Run {run['number']} failed with exit code {code}; see {directory / 'train.log'}"
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--project-dir", type=Path)
    parser.add_argument("--trainer-script", type=Path)
    parser.add_argument("--arrays-dir", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--python", default=sys.executable, help="Python in the training environment")
    parser.add_argument("--run-id", type=int, nargs="+", help="Select run numbers, e.g. --run-id 1 2")
    parser.add_argument("--write-manifest", type=Path)
    parser.add_argument("--write-commands", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Execute inside an allocated compute job")
    mode.add_argument("--dry-run", action="store_true", help="Preview only (also the default)")
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        for name in ("project_dir", "arrays_dir", "output_root", "trainer_script"):
            value = getattr(args, name)
            if value is not None:
                config[name] = str(value.expanduser().resolve())
        plan = build_plan(config, args.python, config_dir=args.config.resolve().parent)
        if args.run_id and (
            len(set(args.run_id)) != len(args.run_id)
            or any(number < 1 or number > plan["run_count"] for number in args.run_id)
        ):
            raise ValueError(f"run-id values must be distinct numbers from 1 to {plan['run_count']}")
        selected = set(args.run_id) if args.run_id else None
        runs = [run for run in plan["runs"] if selected is None or run["number"] in selected]
        if args.write_manifest:
            write_json(args.write_manifest, plan)
        if args.write_commands:
            args.write_commands.parent.mkdir(parents=True, exist_ok=True)
            args.write_commands.write_text(
                "\n".join(run["shell_command"] for run in runs) + "\n", encoding="utf-8"
            )
        print(f"Grid: {plan['run_count']} runs; selected: {len(runs)}")
        for group, count in plan["group_counts"].items():
            print(f"  {group}: {count}")
        if args.execute:
            execute_plan(plan, runs)
        else:
            print("Preview only; no training or result directories created.")
            for run in runs:
                print(f"[{run['number']:02d}/{plan['run_count']}] {run['shell_command']}")
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
