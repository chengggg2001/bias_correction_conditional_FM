"""Cosine learning-rate decay with an explicit, checkpointed epoch horizon."""
from __future__ import annotations

import math


def cosine_multiplier(completed_epochs: int, epochs: int, min_ratio: float) -> float:
    if epochs < 1:
        raise ValueError("LR decay epochs must be positive")
    if not math.isfinite(min_ratio) or not 0.0 <= min_ratio <= 1.0:
        raise ValueError("LR minimum ratio must be in [0, 1]")
    progress = min(max(completed_epochs / epochs, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress)) / 2.0


def make_lr_scheduler(optimizer, mode, epochs, min_ratio, resume_payload=None):
    """Construct before restoring optimizer; restore scheduler after optimizer."""
    saved_config = (resume_payload or {}).get("lr_scheduler_config")
    saved_state = (resume_payload or {}).get("lr_scheduler_state")
    if saved_config is not None and saved_config["mode"] != mode:
        raise ValueError("LR decay mode differs from resumed checkpoint")
    if mode == "none":
        return None, None
    if mode != "cosine":
        raise ValueError(f"Unknown LR decay: {mode}")
    cosine_multiplier(0, epochs, min_ratio)
    if saved_config is not None:
        if saved_state is None:
            raise ValueError("Resumed checkpoint has no learning-rate scheduler state")
        if min_ratio != saved_config["min_ratio"]:
            raise ValueError("LR minimum ratio differs from resumed checkpoint")
        epochs = int(saved_config["epochs"])
    elif resume_payload is not None:
        raise ValueError(
            "This checkpoint predates LR decay; use --lr-decay none or start a fresh run"
        )
    from torch.optim.lr_scheduler import LambdaLR

    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda completed: cosine_multiplier(completed, epochs, min_ratio),
    )
    return scheduler, {"mode": mode, "epochs": epochs, "min_ratio": min_ratio}


def learning_rates(optimizer):
    return {
        group.get("name", ("velocity", "encoder")[index] if index < 2 else str(index)): float(group["lr"])
        for index, group in enumerate(optimizer.param_groups)
    }


def save_learning_rate_curve(history, output_path):
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for key, label in (("learning_rate", "Velocity"), ("encoder_learning_rate", "Encoder")):
        rows = [row for row in history if row.get(key) is not None]
        if rows:
            axis.plot([row["epoch"] for row in rows], [row[key] for row in rows], label=label)
    axis.set(xlabel="Epoch", ylabel="Learning rate used", title="Learning-rate schedule")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
