"""Hard guards for checkpoint selection and threshold calibration."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .metrics import compute_multilabel_metrics

ALLOWED_SELECTION_ROLES = {"validation", "inner_validation"}
FORBIDDEN_SELECTION_ROLES = {"test", "outer_test", "final_test"}
FROZEN_SECONDARY_POLICY = {
    "strategy": "global",
    "objective": "of1",
    "grid_start": 0.05,
    "grid_end": 0.95,
    "grid_step": 0.01,
    "reporting_name": "validation-calibrated secondary result",
}


def assert_selection_role(partition_role: str) -> None:
    if partition_role not in ALLOWED_SELECTION_ROLES:
        raise ValueError(
            f"{partition_role!r} cannot select epochs or thresholds; "
            f"allowed roles are {sorted(ALLOWED_SELECTION_ROLES)}"
        )


def select_best_validation_epoch(
    epoch_records: Sequence[dict[str, Any]],
    *,
    metric: str,
    mode: str,
    partition_role: str,
) -> dict[str, Any]:
    assert_selection_role(partition_role)
    if mode not in {"min", "max"}:
        raise ValueError("mode must be min or max")
    if not epoch_records:
        raise ValueError("epoch_records cannot be empty")
    for record in epoch_records:
        if metric not in record or "epoch" not in record:
            raise ValueError(f"every record requires epoch and {metric}")
        if record.get("partition_role", partition_role) != partition_role:
            raise ValueError("mixed partition roles are not allowed")
    if mode == "max":
        selected = max(
            epoch_records,
            key=lambda record: (float(record[metric]), -int(record["epoch"])),
        )
    else:
        selected = min(
            epoch_records,
            key=lambda record: (float(record[metric]), int(record["epoch"])),
        )
    return dict(selected)


def calibrate_thresholds(
    targets: np.ndarray,
    probabilities: np.ndarray,
    *,
    partition_role: str,
    strategy: str = "global",
    objective: str = "of1",
    grid: Sequence[float] | None = None,
) -> dict[str, Any]:
    assert_selection_role(partition_role)
    y = np.asarray(targets, dtype=np.uint8)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 2:
        raise ValueError("targets and probabilities must be equal-shape [N, C]")
    if strategy != FROZEN_SECONDARY_POLICY["strategy"]:
        raise ValueError("Secondary calibration is frozen to one global threshold")
    if objective != FROZEN_SECONDARY_POLICY["objective"]:
        raise ValueError("Secondary calibration objective is frozen to OF1")
    values = np.asarray(
        list(grid) if grid is not None else np.round(np.arange(0.05, 0.951, 0.01), 2),
        dtype=np.float64,
    )
    if not np.all((values >= 0) & (values <= 1)):
        raise ValueError("threshold grid values must be in [0, 1]")
    supported = {"subset_accuracy", "hamming_loss", "of1", "cf1", "jaccard_samples"}
    if objective not in supported:
        raise ValueError(f"unsupported calibration objective: {objective}")
    minimize = objective == "hamming_loss"

    def score(thresholds):
        return float(
            compute_multilabel_metrics(
                y,
                probabilities=p,
                thresholds=thresholds,
                class_names=[str(index) for index in range(y.shape[1])],
            )[objective]
        )

    if strategy == "global":
        candidates = [(score(float(value)), float(value)) for value in values]
        # Tie-break toward 0.5, then lower threshold.
        best = max(
            candidates,
            key=lambda item: (
                (-item[0] if minimize else item[0]),
                -abs(item[1] - 0.5),
                -item[1],
            ),
        )
        thresholds = [best[1]] * y.shape[1]
        objective_value = best[0]
    else:
        raise ValueError("strategy must be global")

    return {
        "schema_version": "1.0",
        "fit_partition_role": partition_role,
        "strategy": strategy,
        "objective": objective,
        "objective_value_on_validation": objective_value,
        "thresholds": thresholds,
        "grid": values.tolist(),
        "primary_result_threshold": 0.5,
        "reporting_status": FROZEN_SECONDARY_POLICY["reporting_name"],
    }


