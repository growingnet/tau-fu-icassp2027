"""Optional Weights & Biases logging for long experiment runs."""

from __future__ import annotations

from typing import Any

from tau_fu.results import JsonScalar


def start_wandb(
    *,
    enabled: bool,
    project: str,
    config: dict[str, JsonScalar],
    name: str | None = None,
    group: str | None = None,
) -> Any:
    """Start a W&B run when ``enabled``; otherwise return None."""

    if not enabled:
        return None
    try:
        import wandb
    except ImportError as error:
        msg = "wandb is required for --wandb; install it with `uv add wandb`."
        raise RuntimeError(msg) from error
    return wandb.init(project=project, config=config, name=name, group=group)


def log_record(
    run: Any,
    *,
    experiment: str,
    method: str,
    seed: int,
    metrics: dict[str, JsonScalar],
    step: int | None = None,
) -> None:
    if run is None:
        return
    payload: dict[str, JsonScalar] = {
        "experiment": experiment,
        "method": method,
        "seed": seed,
        **metrics,
    }
    if step is None:
        run.log(payload)
        return
    run.log(payload, step=step)


def finish_wandb(run: Any) -> None:
    if run is None:
        return
    run.finish()
