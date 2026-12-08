"""Auditable multi-label classification metrics.

Definitions are deliberately explicit:
- classification mAP is the unweighted mean of per-class Average Precision.
- CF1 is the harmonic mean of macro precision (CP) and macro recall (CR).
- OF1 is the harmonic mean of micro precision (OP) and micro recall (OR).
- positive-label ECE pools all binary label probabilities; confidence ECE is
  the fixed-0.5 binary-confidence diagnostic and is never substituted for it.
- ranking metrics follow scikit-learn conventions for ties and empty/all-positive
  rows. Undefined per-class AP/AUC values are represented by ``None`` and are
  excluded from macro means.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def sigmoid(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    out = np.empty_like(logits)
    positive = logits >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
    exp_x = np.exp(logits[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def _validate(
    targets: np.ndarray, probabilities: np.ndarray, thresholds: float | Sequence[float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(targets)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.ndim != 2 or p.ndim != 2 or y.shape != p.shape:
        raise ValueError("targets and probabilities must be equal-shape [N, C] arrays")
    if y.shape[0] == 0 or y.shape[1] == 0:
        raise ValueError("empty metric inputs are not allowed")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("targets must contain only 0/1")
    if not np.all(np.isfinite(p)) or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("probabilities must be finite and within [0, 1]")
    t = np.asarray(thresholds, dtype=np.float64)
    if t.ndim == 0:
        t = np.repeat(t, y.shape[1])
    if t.shape != (y.shape[1],) or not np.all((t >= 0) & (t <= 1)):
        raise ValueError("thresholds must be a scalar or a length-C vector in [0, 1]")
    return y.astype(np.uint8, copy=False), p, t


def _safe_div(num: float, den: float, zero: float = 0.0) -> float:
    return float(num / den) if den else float(zero)


def _harmonic(a: float, b: float) -> float:
    return _safe_div(2.0 * a * b, a + b)


def _average_precision(y: np.ndarray, score: np.ndarray) -> float | None:
    positives = int(y.sum())
    if positives == 0:
        return None
    order = np.argsort(-score, kind="mergesort")
    y_sorted = y[order]
    score_sorted = score[order]
    # AP is the step-wise precision-recall integral. All equal-score examples
    # are consumed together, matching sklearn.metrics.average_precision_score.
    group_ends = np.r_[np.flatnonzero(np.diff(score_sorted)) + 1, len(score_sorted)]
    tp = np.cumsum(y_sorted)[group_ends - 1]
    precision = tp / group_ends
    recall = tp / positives
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def _roc_auc(y: np.ndarray, score: np.ndarray) -> float | None:
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    sorted_scores = score[order]
    ranks = np.empty(len(y), dtype=np.float64)
    start = 0
    while start < len(y):
        end = start + 1
        while end < len(y) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    rank_sum = ranks[y.astype(bool)].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _mcc(tp: int, tn: int, fp: int, fn: int) -> float:
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return _safe_div(tp * tn - fp * fn, den)


def _reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int) -> list[dict[str, float | int]]:
    if n_bins < 2:
        raise ValueError("ECE requires at least two bins")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.minimum(np.searchsorted(edges, p, side="right") - 1, n_bins - 1)
    total = p.size
    records = []
    for index in range(n_bins):
        mask = bins == index
        count = int(mask.sum())
        mean_probability = float(p[mask].mean()) if count else None
        fraction_positive = float(y[mask].mean()) if count else None
        gap = abs(fraction_positive - mean_probability) if count else None
        records.append(
            {
                "bin_index": index,
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "right_closed": bool(index == n_bins - 1),
                "count": count,
                "weight": float(count / total),
                "mean_probability": mean_probability,
                "fraction_positive": fraction_positive,
                "absolute_gap": gap,
            }
        )
    return records


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int) -> float:
    return float(
        sum(
            float(record["weight"]) * float(record["absolute_gap"])
            for record in _reliability_bins(y, p, n_bins)
            if record["count"]
        )
    )


def _lrap(y: np.ndarray, p: np.ndarray) -> float:
    sample_scores = []
    for row_y, row_p in zip(y, p):
        relevant = np.flatnonzero(row_y)
        if len(relevant) == 0 or len(relevant) == len(row_y):
            sample_scores.append(1.0)
            continue
        values = []
        for label in relevant:
            above = row_p >= row_p[label]
            values.append(float(row_y[above].sum()) / int(above.sum()))
        sample_scores.append(float(np.mean(values)))
    return float(np.mean(sample_scores))


def _coverage_error(y: np.ndarray, p: np.ndarray) -> float:
    coverages = []
    for row_y, row_p in zip(y, p):
        relevant = np.flatnonzero(row_y)
        if len(relevant) == 0:
            coverages.append(0.0)
            continue
        # Maximum rank with tied scores receiving their maximum rank.
        ranks = np.array([np.count_nonzero(row_p >= value) for value in row_p])
        coverages.append(float(ranks[relevant].max()))
    return float(np.mean(coverages))


def _ranking_loss(y: np.ndarray, p: np.ndarray) -> float:
    sample_losses = []
    for row_y, row_p in zip(y, p):
        pos = row_p[row_y.astype(bool)]
        neg = row_p[~row_y.astype(bool)]
        if len(pos) == 0 or len(neg) == 0:
            sample_losses.append(0.0)
            continue
        # sklearn convention: a tie is an incorrectly ordered pair.
        sample_losses.append(float(np.mean(neg[:, None] >= pos[None, :])))
    return float(np.mean(sample_losses))


def _mean_defined(values: Sequence[float | None]) -> float | None:
    defined = [value for value in values if value is not None]
    return float(np.mean(defined)) if defined else None


def compute_multilabel_metrics(
    targets: np.ndarray,
    *,
    probabilities: np.ndarray | None = None,
    logits: np.ndarray | None = None,
    thresholds: float | Sequence[float] = 0.5,
    class_names: Sequence[str] | None = None,
    ece_bins: int = 15,
) -> dict[str, Any]:
    """Compute the complete trusted metric set from stored predictions."""
    if (probabilities is None) == (logits is None):
        raise ValueError("provide exactly one of probabilities or logits")
    if probabilities is None:
        probabilities = sigmoid(np.asarray(logits))
    y, p, threshold_vector = _validate(targets, probabilities, thresholds)
    n_samples, n_classes = y.shape
    if class_names is None:
        class_names = [f"class_{index}" for index in range(n_classes)]
    if len(class_names) != n_classes:
        raise ValueError("class_names must have length C")
    pred = (p >= threshold_vector[None, :]).astype(np.uint8)

    per_class: dict[str, dict[str, float | int | None]] = {}
    aps: list[float | None] = []
    aucs: list[float | None] = []
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    for index, name in enumerate(class_names):
        truth = y[:, index]
        guess = pred[:, index]
        tp = int(np.sum((truth == 1) & (guess == 1)))
        tn = int(np.sum((truth == 0) & (guess == 0)))
        fp = int(np.sum((truth == 0) & (guess == 1)))
        fn = int(np.sum((truth == 1) & (guess == 0)))
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        specificity = _safe_div(tn, tn + fp)
        f1 = _harmonic(precision, recall)
        ap = _average_precision(truth, p[:, index])
        auc = _roc_auc(truth, p[:, index])
        aps.append(ap)
        aucs.append(auc)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        per_class[str(name)] = {
            "support_positive": int(truth.sum()),
            "support_negative": int(n_samples - truth.sum()),
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "ap": ap,
            "auc": auc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "specificity": specificity,
            "false_positive_rate": _safe_div(fp, fp + tn),
            "false_negative_rate": _safe_div(fn, fn + tp),
            "balanced_accuracy": (recall + specificity) / 2.0,
            "mcc": _mcc(tp, tn, fp, fn),
            "brier": float(np.mean((p[:, index] - truth) ** 2)),
            "positive_label_ece": _ece(truth, p[:, index], ece_bins),
            "positive_label_reliability_bins": _reliability_bins(
                truth, p[:, index], ece_bins
            ),
        }

    cp = float(np.mean(precisions))
    cr = float(np.mean(recalls))
    tp_all = int(np.sum((y == 1) & (pred == 1)))
    tn_all = int(np.sum((y == 0) & (pred == 0)))
    fp_all = int(np.sum((y == 0) & (pred == 1)))
    fn_all = int(np.sum((y == 1) & (pred == 0)))
    op = _safe_div(tp_all, tp_all + fp_all)
    or_ = _safe_div(tp_all, tp_all + fn_all)
    supports = y.sum(axis=0).astype(np.float64)
    support_weights = supports / supports.sum() if supports.sum() else np.zeros(n_classes)
    macro_f1 = float(np.mean(f1s))
    weighted_precision = float(np.sum(np.asarray(precisions) * support_weights))
    weighted_recall = float(np.sum(np.asarray(recalls) * support_weights))
    weighted_f1 = float(np.sum(np.asarray(f1s) * support_weights))

    sample_tp = np.sum((y == 1) & (pred == 1), axis=1)
    sample_fp = np.sum((y == 0) & (pred == 1), axis=1)
    sample_fn = np.sum((y == 1) & (pred == 0), axis=1)
    sample_precision = np.divide(
        sample_tp,
        sample_tp + sample_fp,
        out=np.zeros(n_samples, dtype=np.float64),
        where=(sample_tp + sample_fp) != 0,
    )
    sample_recall = np.divide(
        sample_tp,
        sample_tp + sample_fn,
        out=np.zeros(n_samples, dtype=np.float64),
        where=(sample_tp + sample_fn) != 0,
    )
    sample_f1 = np.divide(
        2 * sample_precision * sample_recall,
        sample_precision + sample_recall,
        out=np.zeros(n_samples, dtype=np.float64),
        where=(sample_precision + sample_recall) != 0,
    )

    intersections = np.sum((y == 1) & (pred == 1), axis=1)
    unions = np.sum((y == 1) | (pred == 1), axis=1)
    sample_jaccard = np.divide(
        intersections,
        unions,
        out=np.zeros(n_samples, dtype=np.float64),
        where=unions != 0,
    )
    sample_jaccard_empty_is_one = np.divide(
        intersections,
        unions,
        out=np.ones(n_samples, dtype=np.float64),
        where=unions != 0,
    )
    class_intersections = np.sum((y == 1) & (pred == 1), axis=0)
    class_unions = np.sum((y == 1) | (pred == 1), axis=0)
    class_jaccard = np.divide(
        class_intersections,
        class_unions,
        out=np.zeros(n_classes, dtype=np.float64),
        where=class_unions != 0,
    )
    eps = np.finfo(np.float64).eps
    clipped = np.clip(p, eps, 1.0 - eps)
    positive_bins = _reliability_bins(y.reshape(-1), p.reshape(-1), ece_bins)
    # Confidence ECE is deliberately tied to the probabilistic binary decision
    # at 0.5, not to an optional operating threshold.  Otherwise p=0.4 with a
    # calibrated threshold of 0.3 would be a positive prediction whose
    # "confidence" was incorrectly reported as 0.6 for the negative class.
    confidence_prediction = (p >= 0.5).astype(np.uint8)
    confidence = np.maximum(p, 1.0 - p)
    correctness = (confidence_prediction == y).astype(np.uint8)
    confidence_bins = _reliability_bins(
        correctness.reshape(-1), confidence.reshape(-1), ece_bins
    )
    micro_ap = _average_precision(y.reshape(-1), p.reshape(-1))
    micro_auc = _roc_auc(y.reshape(-1), p.reshape(-1))

    subset_accuracy = float(np.mean(np.all(y == pred, axis=1)))
    nll = float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped)))
    true_cardinality = float(np.mean(y.sum(axis=1)))
    predicted_cardinality = float(np.mean(pred.sum(axis=1)))
    return {
        "schema_version": "2.0",
        "n_samples": n_samples,
        "n_classes": n_classes,
        "thresholds": threshold_vector.tolist(),
        "multi_target_accuracy": subset_accuracy,
        "subset_accuracy": subset_accuracy,
        "exact_match_ratio": subset_accuracy,
        "hamming_loss": float(np.mean(y != pred)),
        "label_accuracy": float(np.mean(y == pred)),
        "classification_map": _mean_defined(aps),
        "classification_map_defined_classes": sum(value is not None for value in aps),
        "macro_auc": _mean_defined(aucs),
        "macro_auc_defined_classes": sum(value is not None for value in aucs),
        "micro_ap": micro_ap,
        "micro_auc": micro_auc,
        "op": op,
        "or": or_,
        "of1": _harmonic(op, or_),
        "cp": cp,
        "cr": cr,
        "cf1": _harmonic(cp, cr),
        "mean_per_class_f1": macro_f1,
        "precision_micro": op,
        "recall_micro": or_,
        "f1_micro": _harmonic(op, or_),
        "precision_macro": cp,
        "recall_macro": cr,
        "f1_macro": macro_f1,
        "precision_weighted": weighted_precision,
        "recall_weighted": weighted_recall,
        "f1_weighted": weighted_f1,
        "precision_samples": float(np.mean(sample_precision)),
        "recall_samples": float(np.mean(sample_recall)),
        "f1_samples": float(np.mean(sample_f1)),
        "lrap": _lrap(y, p),
        "coverage_error": _coverage_error(y, p),
        "ranking_loss": _ranking_loss(y, p),
        "jaccard_samples": float(np.mean(sample_jaccard)),
        "jaccard_samples_empty_is_one": float(
            np.mean(sample_jaccard_empty_is_one)
        ),
        "jaccard_micro": _safe_div(tp_all, tp_all + fp_all + fn_all),
        "jaccard_macro": float(np.mean(class_jaccard)),
        "jaccard_weighted": float(np.sum(class_jaccard * support_weights)),
        "mcc_micro": _mcc(tp_all, tn_all, fp_all, fn_all),
        "mcc_macro": float(
            np.mean([float(per_class[str(name)]["mcc"]) for name in class_names])
        ),
        "true_label_cardinality": true_cardinality,
        "predicted_label_cardinality": predicted_cardinality,
        "predicted_positive_cardinality": predicted_cardinality,
        "nll": nll,
        "binary_cross_entropy": nll,
        "brier": float(np.mean((p - y) ** 2)),
        "positive_label_ece": _ece(y.reshape(-1), p.reshape(-1), ece_bins),
        "positive_label_reliability_bins": positive_bins,
        "confidence_ece": _ece(
            correctness.reshape(-1), confidence.reshape(-1), ece_bins
        ),
        "confidence_reliability_bins": confidence_bins,
        "ece_bins": ece_bins,
        "ece_definition": {
            "positive_label_probability": "sigmoid probability for y=1 over all N*C binary decisions",
            "confidence_probability": "max(p, 1-p) for fixed-0.5 binary correctness; independent of optional operating thresholds",
            "bin_edges": "equal-width [0,1]; left-closed/right-open except final right-closed",
            "weighting": "number of decisions in bin divided by total decisions",
            "empty_bin_rule": "weight zero; means and gap are None",
        },
        "undefined_policy": {
            "per_class_ap": "None if class has no positive targets",
            "per_class_auc": "None if class has no positive or no negative targets",
            "macro": "mean over defined classes only",
            "zero_label_lrap": 1.0,
            "zero_label_coverage": 0.0,
            "zero_label_ranking_loss": 0.0,
            "empty_empty_jaccard": (
                "0.0 for jaccard_samples, matching sklearn zero_division=0; "
                "the explicitly named jaccard_samples_empty_is_one reports 1.0"
            ),
        },
        "per_class": per_class,
    }
