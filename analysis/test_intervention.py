"""Frozen residual intervention, shared by the local and release-candidate launchers."""
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t

from analysis.interventions import forward_head_with_residual, make_fixed_derangement, leave_one_out, sigmoid_np
from priorbridge.metrics import compute_multilabel_metrics
from priorbridge.data import CLASS_ORDER

METRICS = ("subset_accuracy", "classification_map", "f1_micro", "f1_macro", "hamming_loss", "nll", "brier")
PERM_SEEDS = (101, 202, 303, 404, 505)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scores(y, logits):
    if logits.shape != y.shape or not np.isfinite(logits).all():
        raise ValueError("Invalid logits in diagnostic")
    metrics = compute_multilabel_metrics(y, probabilities=sigmoid_np(logits), thresholds=.5, class_names=CLASS_ORDER)
    return {k: float(metrics[k]) for k in METRICS}


def permutations(source_ids):
    indices = np.arange(len(source_ids))
    perms, counts = {}, []
    for seed in PERM_SEEDS:
        perm = make_fixed_derangement(len(indices), seed)
        if (indices == perm).any() or not np.array_equal(np.sort(perm), indices):
            raise ValueError("Invalid fixed-point-free permutation")
        same = int((source_ids == source_ids[perm]).sum())
        counts.append(dict(permutation_seed=seed, n=len(indices), same_source=same, fraction=same / len(indices)))
        perms[seed] = perm
    return perms, counts


def paired(left, right, scale, better):
    d = (np.asarray(left, dtype=float) - right) * scale
    if d.shape != (5,) or not np.isfinite(d).all():
        raise ValueError("Expected five finite paired scores")
    fav = d * better
    delta, sd = float(d.mean()), float(d.std(ddof=1))
    half = float(t.ppf(.975, 4) * sd / np.sqrt(5))
    return {**{f"s{s}": float(x) for s, x in zip(range(43,48), d)}, "mean": delta, "sd": sd,
            "ci_low": delta-half, "ci_high": delta+half, "wins": int((fav>1e-12).sum()),
            "ties": int((np.abs(fav)<=1e-12).sum()), "losses": int((fav< -1e-12).sum())}


@torch.inference_mode()
def gather(model, batches, device):
    vis, residuals, native = [], [], []
    for images in batches:
        z = model.encoder(images.to(device))
        logits, details = model.unified_graph(z, return_audit=True)
        vis.append(z)
        residuals.append((details["alpha"] * details["dynamic_delta"]).cpu())
        native.append(logits.cpu().numpy())
    return torch.cat(vis), torch.cat(residuals), np.concatenate(native)


def verify_A(y, ref, native, reinjected, old_metrics):
    diagnostics = {}
    for name, logits in (("native", native), ("matched", reinjected)):
        stats = scores(y, logits)
        prob = sigmoid_np(logits)
        diagnostics[name] = {
            "logit_max_abs": float(np.max(np.abs(logits.astype(float) - ref.astype(float)))),
            "prob_max_abs": float(np.max(np.abs(prob - sigmoid_np(ref)))),
            "decision_mismatches": int(np.count_nonzero((prob >= .5) != (ref >= 0))),
            "metric_max_abs": max(abs(stats[k] - old_metrics[k]) for k in METRICS)}
    passed = all(x["logit_max_abs"] <= 1e-4 and x["prob_max_abs"] <= 2.6e-5
                 and x["decision_mismatches"] == 0 and x["metric_max_abs"] <= 1e-6
                 for x in diagnostics.values())
    return passed, diagnostics


def save_condition(folder, name, y, logits, adjacency, rectified, residual):
    probabilities = sigmoid_np(logits)
    np.savez_compressed(folder / f"{name}.npz", logits=logits.astype(np.float32), probabilities=probabilities,
                        decisions=(probabilities >= .5).astype(np.uint8), adjacency=adjacency.astype(np.float32),
                        rectified=rectified.astype(np.float32), residual=residual.numpy())
    return scores(y, logits)


@torch.inference_mode()
def evaluate(output, records, loader, y, ids, sources, get_model, reference, device):
    # Caller exclusively creates output before the first forward; no rerun or partial result reuse.
    perms, shares = permutations(sources)
    table(output / "mismatch_source_overlap.csv", shares)
    np.savez_compressed(output / "sample_binding.npz", ids=ids, targets=y, source_ids=sources,
                        **{f"perm_{k}": v for k, v in perms.items()})
    rows, caches, all_metrics = [], {}, {}
    for seed in records:
        model = get_model(seed).requires_grad_(False).to(device).eval()
        folder = output / f"s{seed}"
        folder.mkdir()
        z, r, native = gather(model, loader, device)
        matched, adj, rect = forward_head_with_residual(model.unified_graph, z, r, batch_size=16)
        ref, old = reference(seed)
        passed, audit = verify_A(y, ref, native, matched, old)
        dump(folder / "A_parity.json", {"passed":passed,"comparisons":audit})
        if not passed:
            raise RuntimeError(f"Condition A mismatch in s{seed}; B/C/D were not evaluated")
        a = save_condition(folder, "A", y, matched, adj, rect, r)
        caches[seed] = (model.unified_graph, z, r)
        all_metrics[seed] = {"A":a}
        print(f"s{seed} A parity passed", flush=True)
        del model
    dump(output / "all_A_passed.json", {"seeds":list(records)})
    for seed, (head, z, r) in caches.items():
        folder = output / f"s{seed}"
        conditions = {"B":leave_one_out(r),"D":torch.zeros_like(r)}
        conditions.update({f"C_{s}":r[p] for s,p in perms.items()})
        metrics = all_metrics[seed]
        for name, residual in conditions.items():
            logits, adj, rect = forward_head_with_residual(head,z,residual,batch_size=16)
            metrics[name] = save_condition(folder, name, y, logits, adj, rect, residual)
        metrics["C"] = {k:float(np.mean([metrics[f"C_{s}"][k] for s in perms])) for k in METRICS}
        for name, values in metrics.items():
            rows.append({"seed":seed,"condition":name,**values})
        print(f"s{seed} all conditions archived", flush=True)
    table(output / "per_seed_metrics.csv", rows)
    stats, contrasts = [], []
    for k in METRICS:
        scale = 100 if k in METRICS[:5] else 1
        data = {c:np.array([v[c][k] for v in all_metrics.values()]) for c in "ABCD"}
        for c,x in data.items():
            stats.append({"condition":c,"metric":k,"unit":"percent" if scale==100 else "raw",
                          "mean":float(x.mean()*scale),"sd":float(x.std(ddof=1)*scale)})
        for a,b in combinations("ABCD",2):
            contrasts.append({"contrast":a+"-"+b,"metric":k,"unit":"pp" if scale==100 else "raw",
                              **paired(data[a], data[b], scale, 1 if k in METRICS[:4] else -1)})
    table(output / "condition_summary.csv",stats)
    table(output / "paired_contrasts.csv",contrasts)
