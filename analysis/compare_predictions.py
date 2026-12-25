"""Test-set label performance and paired Static-only or LSR comparisons with PriorBridge."""
import argparse
import json
from pathlib import Path

import numpy as np

from priorbridge.data import CLASS_ORDER, PatchDataset
from priorbridge.metrics import compute_multilabel_metrics
from priorbridge.protocol import ALL_MODEL_IDS
from priorbridge.runner import verified_predictions


STATIC = "unified_graph_prior_only_bce"
LSR = "v1_lsr_bce"
PB = "priorbridge_v2_static_anchor_bce"


def strata(targets):
    card = targets.sum(axis=1)
    bg = targets[:, -1].astype(bool)
    return {"zero": card == 0, "single_background": (card == 1) & bg,
            "single_defect": (card == 1) & ~bg, "card_2": card == 2, "card_3": card == 3,
            "card_4plus": card >= 4}


def paired_counts(targets, static_probs, pb_probs, comparator="static"):
    s = static_probs >= 0.5
    p = pb_probs >= 0.5
    static_ok = (s == targets).all(axis=1)
    pb_ok = (p == targets).all(axis=1)
    masks = strata(targets)
    def row(mask):
        st = int(static_ok[mask].sum())
        pb = int(pb_ok[mask].sum())
        n = int(mask.sum())
        return {"support": n, f"{comparator}_correct": st, "pb_correct": pb,
                f"only_{comparator}": int((static_ok[mask] & ~pb_ok[mask]).sum()),
                "only_pb": int((pb_ok[mask] & ~static_ok[mask]).sum()),
                "accuracy_difference_pp": 100*(pb-st)/n if n else None,
                f"{comparator}_accuracy_pct": 100*st/n if n else None, "pb_accuracy_pct": 100*pb/n if n else None,
                "net_samples": pb-st, "contribution_pp": (pb-st)*100/len(targets)}
    closure = {name: row(mask) for name, mask in masks.items()}
    count = targets.sum(axis=1)
    coarse = {"zero": row(count==0), "single": row(count==1), "multiple": row(count>=2)}
    card3 = {"zero": row(count==0), "single": row(count==1), "two": row(count==2), "three_plus": row(count>=3)}
    total = row(np.ones(len(targets), dtype=bool))
    if sum(v["net_samples"] for v in closure.values()) != total["net_samples"]:
        raise ValueError("Fine cardinality strata failed to close the total.")
    defect_combinations = {"only_spallation_exposed_bars": row((count==2) & (targets[:,1]==1) & (targets[:,3]==1)),
                           "only_spallation_exposed_bars_corrosion": row((count==3) & (targets[:,1]==1)
                                                                        & (targets[:,3]==1) & (targets[:,4]==1))}
    transitions = {"both_correct": int((static_ok & pb_ok).sum()),
                   f"only_{comparator}": int((static_ok & ~pb_ok).sum()),
                   "only_pb": int((~static_ok & pb_ok).sum()),
                   "both_wrong": int((~static_ok & ~pb_ok).sum())}
    changed = s != p
    label_flips = {}
    for i, name in enumerate(CLASS_ORDER):
        pos = int((changed[:,i] & (p[:,i] == targets[:,i])).sum())
        neg = int((changed[:,i] & (s[:,i] == targets[:,i])).sum())
        label_flips[name] = {"pb_correct": pos, f"{comparator}_correct": neg, "net": pos-neg}
    return {"transitions": transitions, "cardinality": closure, "coarse_cardinality": coarse,
            "cardinality_three_or_more": card3, "overall": total,
            "defect_combinations": defect_combinations, "changed_label_decisions": label_flips}


def summarize(rows):
    summary = {}
    for key, value in rows[0].items():
        data = [row[key] for row in rows]
        if isinstance(value, dict):
            summary[key] = summarize(data)
        else:
            values = [float(v) for v in data if v is not None]
            summary[key] = {"mean": float(np.mean(values)) if values else None,
                            "seed_sd": float(np.std(values, ddof=1)) if len(values) >= 2 else None}
    return summary


def load_probabilities(path, expected_ids, targets):
    with np.load(path, allow_pickle=False) as archive:
        if archive["sample_ids"].astype(str).tolist() != expected_ids:
            raise ValueError("Test sample IDs differ in identity or order.")
        if not np.array_equal(archive["targets"], targets):
            raise ValueError("Test labels differ from the prepared test partition.")
        probs = archive["probabilities"].astype(np.float64)
    if probs.shape != targets.shape or not np.isfinite(probs).all() or (probs<0).any() or (probs>1).any():
        raise ValueError("Invalid test probabilities.")
    return probs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", nargs=3, action="append", required=True, metavar=("MODEL","SEED","TEST_NPZ"))
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = PatchDataset(Path("."), args.prepared, "test").rows
    ids = [row["sample_id"] for row in rows]
    y = np.array([row["labels"] for row in rows], dtype=np.uint8)
    test_predictions = {}
    by_model = {}
    for name, seed_text, path in args.run:
        seed = int(seed_text)
        if name not in ALL_MODEL_IDS or (name, seed) in test_predictions:
            p.error("Expected a registered model ID and a unique model/seed pair.")
        meta = json.loads(Path(path).with_name("metrics.json").read_text(encoding="utf-8"))
        if (meta["model_id"], int(meta["seed"]), meta["split"]) != (name, seed, "test"):
            p.error("Evaluation sidecar does not match the requested model, seed and test role.")
        with verified_predictions(path, meta.get("predictions_sha256")) as predictions:
            pred = load_probabilities(predictions, ids, y)
        test_predictions[name,seed] = pred
        m = compute_multilabel_metrics(y, probabilities=pred, thresholds=0.5, class_names=CLASS_ORDER)
        entry = {k: m[k] for k in ("subset_accuracy","classification_map","f1_micro","f1_macro",
                                   "hamming_loss","nll","brier","positive_label_ece","confidence_ece")}
        entry["per_label"] = {c: {k: m["per_class"][c][k] for k in ("precision","recall","f1","ap","brier")}
                              for c in CLASS_ORDER}
        decisions = pred >= 0.5
        for i, c in enumerate(CLASS_ORDER):
            entry["per_label"][c].update({
                "false_positives": int(np.sum(decisions[:, i] & (y[:, i] == 0))),
                "false_negatives": int(np.sum(~decisions[:, i] & (y[:, i] == 1))),
            })
        entry["error_profile"] = {"mean_true_cardinality": float(y.sum(1).mean()),
                                  "mean_predicted_cardinality": float(decisions.sum(1).mean()),
                                  "false_positives": int(np.sum(decisions & (y==0))),
                                  "false_negatives": int(np.sum(~decisions & (y==1))),
                                  "background_and_defect_fraction": float(np.mean(decisions[:,-1] & decisions[:,:-1].any(1))),
                                  "empty_set_fraction": float(np.mean(~decisions.any(1)))}
        by_model.setdefault(name,{})[seed] = entry
    def paired_against(model, label):
        if model not in by_model or PB not in by_model:
            return {}
        if set(by_model[model]) != set(by_model[PB]):
            p.error(f"{model} and PriorBridge must have identical seeds for paired evaluation.")
        return {s: paired_counts(y, test_predictions[model, s], test_predictions[PB, s], label)
                for s in sorted(by_model[PB])}

    pairs = paired_against(STATIC, "static")
    lsr_pairs = paired_against(LSR, "lsr")
    output = {"threshold": 0.5, "partition": "test", "n_patches": len(ids), "by_model_seed": by_model,
              "model_summaries": {k: summarize(list(v.values())) for k, v in by_model.items()},
              "paired_counts_by_seed": pairs,
              "paired_summary": summarize(list(pairs.values())) if pairs else None,
              "pb_minus_lsr": {"by_seed": lsr_pairs,
                               "summary": summarize(list(lsr_pairs.values())) if lsr_pairs else None}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out = json.dumps(output, indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(out + "\n")


if __name__ == "__main__":
    main()
