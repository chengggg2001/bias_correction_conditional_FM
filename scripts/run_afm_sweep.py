#!/usr/bin/env python3
"""Run the 36-config AFM hyperparameter sweep sequentially and resumably."""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path


GRID = {
    "dropout": (0.1, 0.25, 0.4),
    "penalty": (0.0, 1.0, 2.0, 3.0),
    "beta": (0.2, 0.5, 0.8),
}


def tag(value: float) -> str:
    return f"{value:g}"


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_experiment_readme(
    run_dir: Path,
    *,
    number: int,
    total: int,
    encoder_dropout: float,
    velocity_dropout: float,
    penalty: float,
    beta: float,
    settings: dict[str, object],
) -> None:
    """Record the exact sweep configuration beside its checkpoints and plots."""
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# AFM Experiment",
        "",
        f"Experiment `{number}/{total}` from the parent sweep.",
        "",
        "## Varied Hyperparameters",
        "",
        f"- Encoder dropout: `{encoder_dropout:g}`",
        f"- Velocity-network dropout: `{velocity_dropout:g}`",
        f"- Encoder penalty lambda: `{penalty:g}`",
        f"- Sigma scheduler EMA beta: `{beta:g}`",
        "",
        "## Fixed Settings",
        "",
    ]
    lines.extend(f"- {key.replace('_', ' ')}: `{value}`" for key, value in settings.items())
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            "- `lowest_sigma.pt`: checkpoint selected by minimum sigma scheduler value; ties use lower validation total loss.",
            "- `best.pt`: checkpoint selected by lowest validation total loss.",
            "- `component_loss_curve.png` and `fair_evaluation_curve.png`: training diagnostics.",
            "- `heavy_rain_inference_lowest_sigma/`: lowest-sigma ensemble inference outputs when inference is enabled.",
            "- Sigma early stopping, when enabled, counts scheduler updates rather than epochs or optimizer steps.",
            "",
        ]
    )
    (run_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def highlight(message: str, enabled: bool) -> str:
    # ANSI background color works in standard terminals, tmux, and VS Code terminals.
    return f"\033[48;5;25m\033[97m {message} \033[0m" if enabled else message


def completed(run_dir: Path) -> bool:
    return (
        (run_dir / "lowest_sigma.pt").is_file()
        and (run_dir / "heavy_rain_inference_lowest_sigma" / "inference_data" / "metadata.json").is_file()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=Path("experiment_1"))
    parser.add_argument("--encoder-dropout", type=float, nargs="+", default=list(GRID["dropout"]), help="Encoder Dropout2d probabilities to sweep.")
    parser.add_argument("--velocity-dropout", type=float, nargs="+", default=list(GRID["dropout"]), help="Velocity-network Dropout2d probabilities to sweep.")
    parser.add_argument("--penalties", type=float, nargs="+", default=list(GRID["penalty"]), help="Encoder penalty coefficients to sweep.")
    parser.add_argument("--scheduler-betas", type=float, nargs="+", default=list(GRID["beta"]), help="Sigma scheduler EMA coefficients to sweep.")
    parser.add_argument("--epochs", type=int, default=2000, help="Epochs per configuration; default is the formal 2000-epoch run.")
    parser.add_argument("--encoder-model", choices=("wrf_regridded", "wrf_regridded_grouped"), default="wrf_regridded")
    parser.add_argument("--encoder-base-channels", type=int, default=32)
    parser.add_argument("--velocity-base-channels", type=int, default=64)
    parser.add_argument("--velocity-depth", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--fair-eval-interval", type=int, default=1, help="Run fair Monte Carlo train/validation evaluation every N epochs; default recomputes every epoch.")
    parser.add_argument("--patience", type=int, help="Early-stopping patience; defaults to epochs + 1 to force every requested epoch.")
    parser.add_argument("--stop-on-sigma-plateau", action=argparse.BooleanOptionalAction, default=False, help="Optionally stop each run after scheduler sigma fails to make a meaningful new minimum for the requested number of updates.")
    parser.add_argument("--sigma-plateau-relative-threshold", type=float, default=0.005, help="Minimum relative scheduler-sigma decrease that counts as an improvement; 0.005 means 0.5%%.")
    parser.add_argument("--sigma-plateau-patience", type=int, default=3, help="Scheduler updates without an improvement tolerated before stopping.")
    parser.add_argument("--inference-next", action=argparse.BooleanOptionalAction, default=True, help="Run lowest-sigma checkpoint inference after each experiment.")
    parser.add_argument("--resume", action="store_true", help="Skip runs with both checkpoints and both completed inference directories.")
    parser.add_argument("--dry-run", action="store_true", help="Print the full schedule without launching training.")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI background highlighting for schedule lines.")
    parser.add_argument("--train-time-samples", type=int, default=1)
    parser.add_argument("--sampler", type=str.lower, choices=("euler", "rk4"), default="euler")
    parser.add_argument("--steps", type=int, default=32)
    args = parser.parse_args()
    if args.train_time_samples < 1 or args.steps < 1:
        parser.error("time samples and steps must be positive")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.encoder_base_channels < 1 or args.velocity_base_channels < 1 or args.velocity_depth < 1:
        parser.error("model widths and velocity depth must be positive")
    if args.batch_size < 1 or args.num_workers < 0 or args.fair_eval_interval < 1:
        parser.error("--batch-size and --fair-eval-interval must be positive and --num-workers non-negative")
    patience = args.patience if args.patience is not None else args.epochs + 1
    if patience < 1:
        parser.error("--patience must be positive")
    if args.sigma_plateau_relative_threshold < 0.0:
        parser.error("--sigma-plateau-relative-threshold must be non-negative")
    if args.sigma_plateau_patience < 1:
        parser.error("--sigma-plateau-patience must be positive")
    encoder_dropouts = args.encoder_dropout
    velocity_dropouts = args.velocity_dropout
    if any(not 0.0 <= value < 1.0 for value in (*encoder_dropouts, *velocity_dropouts)):
        parser.error("dropout values must be in [0, 1)")
    if any(value < 0.0 for value in args.penalties):
        parser.error("--penalties values must be non-negative")
    if any(not 0.0 <= value <= 1.0 for value in args.scheduler_betas):
        parser.error("--scheduler-betas values must be in [0, 1]")

    project_dir = Path(__file__).resolve().parents[1]
    experiment_dir = args.experiment_dir.resolve()
    experiment_dir.mkdir(parents=True, exist_ok=True)
    sweep_grid = {"encoder_dropout": tuple(encoder_dropouts), "velocity_dropout": tuple(velocity_dropouts), "penalty": tuple(args.penalties), "beta": tuple(args.scheduler_betas)}
    combinations = list(itertools.product(sweep_grid["encoder_dropout"], sweep_grid["velocity_dropout"], sweep_grid["penalty"], sweep_grid["beta"]))
    plan = {
        "fixed_settings": {
            "encoder_weight": "trained",
            "encoder_model": args.encoder_model,
            "velocity_model": "cnn",
            "epochs": args.epochs,
            "patience": patience,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "train_time_samples": args.train_time_samples, "sampler": args.sampler, "steps": args.steps,
            "fair_eval_interval": args.fair_eval_interval,
            "learning_rate": 2e-4,
            "encoder_learning_rate": 1e-5,
            "encoder_base_channels": args.encoder_base_channels,
            "velocity_base_channels": args.velocity_base_channels,
            "velocity_depth": args.velocity_depth,
            "sigma_update_interval": 5000,
            "stop_on_sigma_plateau": args.stop_on_sigma_plateau,
            "sigma_plateau_relative_threshold": args.sigma_plateau_relative_threshold,
            "sigma_plateau_patience": args.sigma_plateau_patience,
            "inference_next": args.inference_next,
        },
        "grid": sweep_grid,
        "experiments": [
            {
                "number": number,
                "encoder_dropout": encoder_dropout,
                "velocity_dropout": velocity_dropout,
                "penalty_lambda": penalty,
                "sigma_ema_beta": beta,
                "output_dir": str(experiment_dir / f"encoder_dropout_{tag(encoder_dropout)}_velocity_dropout_{tag(velocity_dropout)}_lambda_{tag(penalty)}_beta_{tag(beta)}"),
            }
            for number, (encoder_dropout, velocity_dropout, penalty, beta) in enumerate(combinations, start=1)
        ],
    }
    write_json(experiment_dir / "sweep_plan.json", plan)
    status: dict[str, str] = {}
    color = not args.no_color and sys.stdout.isatty()

    for number, (encoder_dropout, velocity_dropout, penalty, beta) in enumerate(combinations, start=1):
        run_dir = experiment_dir / f"encoder_dropout_{tag(encoder_dropout)}_velocity_dropout_{tag(velocity_dropout)}_lambda_{tag(penalty)}_beta_{tag(beta)}"
        write_experiment_readme(
            run_dir,
            number=number,
            total=len(combinations),
            encoder_dropout=encoder_dropout,
            velocity_dropout=velocity_dropout,
            penalty=penalty,
            beta=beta,
            settings=plan["fixed_settings"],
        )
        label = f"[experiment schedule {number}/{len(combinations)}] encoder_dropout={tag(encoder_dropout)}, velocity_dropout={tag(velocity_dropout)}, penalty={tag(penalty)}, scheduler={tag(beta)}"
        print(highlight(label, color), flush=True)
        if args.resume and completed(run_dir):
            status[str(number)] = "skipped_completed"
            write_json(experiment_dir / "sweep_status.json", status)
            print(f"[skip] completed: {run_dir}", flush=True)
            continue

        command = [
            sys.executable,
            "scripts/train_cnn_afm_mlp.py",
            "--output-dir", str(run_dir),
            "--encoder-weight", "trained",
            "--encoder-model", args.encoder_model,
            "--velocity-model", "cnn",
            "--epochs", str(args.epochs),
            "--patience", str(patience),
            "--batch-size", str(args.batch_size),
            "--num-workers", str(args.num_workers),
            "--train-time-samples", str(args.train_time_samples),
            "--sampler", args.sampler, "--steps", str(args.steps),
            "--fair-eval-interval", str(args.fair_eval_interval),
            "--learning-rate", "2e-4",
            "--encoder-learning-rate", "1e-5",
            "--encoder-base-channels", str(args.encoder_base_channels),
            "--encoder-dropout", tag(encoder_dropout),
            "--velocity-base-channels", str(args.velocity_base_channels),
            "--depth", str(args.velocity_depth),
            "--velocity-dropout", tag(velocity_dropout),
            "--encoder-penalty-lambda", tag(penalty),
            "--sigma-update-interval", "5000",
            "--sigma-ema-beta", tag(beta),
            "--sigma-plateau-relative-threshold", tag(args.sigma_plateau_relative_threshold),
            "--sigma-plateau-patience", str(args.sigma_plateau_patience),
        ]
        if args.stop_on_sigma_plateau:
            command.append("--stop-on-sigma-plateau")
        if args.inference_next:
            command.append("--inference-next")
        if args.dry_run:
            print("[dry-run] " + " ".join(command), flush=True)
            status[str(number)] = "dry_run"
            write_json(experiment_dir / "sweep_status.json", status)
            continue
        result = subprocess.run(command, cwd=project_dir, check=False)
        status[str(number)] = "completed" if result.returncode == 0 else f"failed_exit_{result.returncode}"
        write_json(experiment_dir / "sweep_status.json", status)
        if result.returncode:
            print(f"[failure] experiment {number} exited with code {result.returncode}; continuing sweep", flush=True)

    print(highlight("[sweep complete]", color), flush=True)


if __name__ == "__main__":
    main()
