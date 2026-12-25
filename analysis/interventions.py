"""Frozen validation-head interventions and relation statistics used for the manuscript."""
import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import t
from torch.utils.data import DataLoader

from priorbridge.data import CLASS_ORDER, PatchDataset, read_prior
from priorbridge.metrics import compute_multilabel_metrics
from priorbridge.protocol import configuration, construct
from priorbridge.runner import read_bound_checkpoint, verified_predictions

CLASS_NAMES = list(CLASS_ORDER)
DERANGEMENT_SEEDS = (101, 202, 303, 404, 505)
ZERO_TOL = 1e-12


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    out = np.empty_like(logits)
    pos = logits >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-logits[pos]))
    ex = np.exp(logits[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def make_fixed_derangement(n: int, seed: int) -> np.ndarray:
    """Reject uniform permutations with any fixed point, keeping the first acceptance."""
    if n < 2:
        raise ValueError("A derangement needs at least two rows")
    rng = np.random.Generator(np.random.PCG64(seed))
    idx = np.arange(n, dtype=np.int64)
    for _ in range(10000):
        perm = rng.permutation(n)
        if not np.any(perm == idx):
            return perm
    raise RuntimeError(f"Failed to construct derangement for n={n}, seed={seed}")


def compute_positive_ece(targets: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    y = targets.reshape(-1).astype(np.float64)
    p = probs.reshape(-1).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(len(y))
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b < n_bins - 1:
            mask = (p >= lo) & (p < hi)
        else:
            mask = (p >= lo) & (p <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / total) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def forward_head_with_residual(
    graph_head: torch.nn.Module,
    vis_all: torch.Tensor,
    R_cond: torch.Tensor,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run exact UnifiedRelationGraphHead forward from precomputed vis and injected R(x)."""
    device = vis_all.device
    eps = float(graph_head.relation.epsilon)
    n = vis_all.shape[0]
    C = graph_head.num_labels
    eye = torch.eye(C, dtype=vis_all.dtype, device=device)[None, :, :]
    prior = graph_head.relation.prior_off_diagonal.to(dtype=vis_all.dtype, device=device)[None, :, :]
    nodes_base = graph_head.label_embeddings[None, :, :]

    logits_list = []
    adj_list = []
    reluU_list = []
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            vb = vis_all[start:end]
            rb = R_cond[start:end].to(dtype=vis_all.dtype, device=device)
            b = vb.shape[0]
            unnorm = eye.expand(b, -1, -1) + prior + rb
            relu_u = F.relu(unnorm)
            denom = relu_u.sum(dim=-1, keepdim=True).clamp_min(eps)
            adj = relu_u / denom
            nodes = nodes_base.expand(b, -1, -1)
            messages = torch.bmm(adj, graph_head.node_message(nodes))
            context = graph_head.visual_context(vb)[:, None, :]
            updated = graph_head.normalization(nodes + messages + context)
            logits = graph_head.classifier(
                graph_head.dropout(graph_head.activation(updated))
            ).squeeze(-1)
            logits_list.append(logits.detach().cpu().numpy().astype(np.float64))
            adj_list.append(adj.detach().cpu().numpy().astype(np.float64))
            reluU_list.append(relu_u.detach().cpu().numpy().astype(np.float64))

    return (
        np.concatenate(logits_list, axis=0),
        np.concatenate(adj_list, axis=0),
        np.concatenate(reluU_list, axis=0),
    )


def eval_predictions(targets: np.ndarray, logits: np.ndarray) -> dict[str, Any]:
    probs = sigmoid_np(logits)
    m = compute_multilabel_metrics(
        targets.astype(np.uint8),
        probabilities=probs,
        thresholds=0.5,
        class_names=CLASS_NAMES,
    )
    pos_ece = compute_positive_ece(targets, probs)
    preds = (probs >= 0.5).astype(np.uint8)
    exact = np.all(preds == targets, axis=1)
    per_class = {}
    for ci, cname in enumerate(CLASS_NAMES):
        pc = m["per_class"][cname]
        brier_c = float(np.mean((probs[:, ci] - targets[:, ci].astype(np.float64)) ** 2))
        per_class[cname] = {
            "f1": float(pc["f1"]),
            "ap": float(pc["ap"]),
            "precision": float(pc["precision"]),
            "recall": float(pc["recall"]),
            "brier": brier_c,
        }
    return {
        "subset_accuracy": float(m["subset_accuracy"]),
        "mAP": float(m["classification_map"]),
        "micro_f1": float(m["f1_micro"]),
        "macro_f1": float(m["f1_macro"]),
        "hamming_loss": float(m["hamming_loss"]),
        "nll": float(m["nll"]),
        "brier": float(m["brier"]),
        "pos_ece": pos_ece,
        "exact_vec": exact,
        "preds": preds,
        "probs": probs,
        "logits": logits,
        "per_class": per_class,
    }


def build_strata_masks(targets: np.ndarray) -> list[tuple[str, np.ndarray]]:
    card = targets.sum(axis=1)
    bg = targets[:, 5] == 1
    combos = [
        ("All validation", np.ones(len(targets), dtype=bool)),
        ("Zero-label (card=0)", card == 0),
        ("Single-label (card=1)", card == 1),
        ("Single Background (BG=1)", (card == 1) & bg),
        ("Single Defect (def_card=1)", (card == 1) & (~bg)),
        ("Multi-label (card>=2)", card >= 2),
        ("Multi card=2", card == 2),
        ("Multi card=3", card == 3),
        ("Multi card>=4", card >= 4),
        ("Pure Crack", (card == 1) & (targets[:, 0] == 1)),
        ("Pure Efflorescence", (card == 1) & (targets[:, 2] == 1)),
        ("Pure Corrosion", (card == 1) & (targets[:, 4] == 1)),
        ("Spallation + ExposedBars", (card == 2) & (targets[:, 1] == 1) & (targets[:, 3] == 1)),
        (
            "Spallation + ExposedBars + Corrosion",
            (card == 3) & (targets[:, 1] == 1) & (targets[:, 3] == 1) & (targets[:, 4] == 1),
        ),
    ]
    return combos


def leave_one_out(residual):
    if len(residual) < 2:
        raise ValueError("At least two validation rows are needed for a leave-one-out control.")
    r = residual.cpu().numpy().astype(np.float64)
    mean = (r.sum(axis=0, keepdims=True) - r) / (len(r) - 1)
    ix = np.arange(r.shape[-1])
    mean[:, ix, ix] = 0.0
    return torch.from_numpy(mean.astype(np.float32))


def condition_summary(ev, y):
    return {
        "metrics": {k: float(ev[k]) for k in ("subset_accuracy", "mAP", "micro_f1", "macro_f1",
                                              "hamming_loss", "nll", "brier", "pos_ece")},
        "per_label": ev["per_class"],
        "stratum_subset_accuracy": {name: float(ev["exact_vec"][mask].mean())
                                    for name, mask in build_strata_masks(y) if mask.any()},
    }


def transition(first, second):
    return {"both_correct": int(np.sum(first & second)),
            "only_first": int(np.sum(first & ~second)),
            "only_second": int(np.sum(~first & second)),
            "both_wrong": int(np.sum(~first & ~second))}


def average_dicts(records):
    result = {}
    for key, value in records[0].items():
        values = [row[key] for row in records]
        result[key] = average_dicts(values) if isinstance(value, dict) else float(np.mean(values))
    return result


def relation_stats(head, delta, adjacency):
    prior = head.relation.prior_off_diagonal.detach().cpu().numpy().astype(np.float64)
    alpha = float(head.relation.effective_alpha().detach().cpu())
    static = np.eye(len(prior)) + prior
    residual = alpha * delta.astype(np.float64)
    u = static[None] + residual
    static = static / static.sum(axis=1, keepdims=True)
    edges = []
    for i, label_i in enumerate(CLASS_NAMES):
        for j, label_j in enumerate(CLASS_NAMES):
            a = adjacency[:, i, j]
            r = residual[:, i, j]
            edges.append({"target": label_i, "source": label_j, "prior": float(prior[i, j]),
                          "static_adjacency": float(static[i, j]), "residual_mean": float(r.mean()),
                          "mean_absolute_residual": float(np.abs(r).mean()),
                          "adjacency_mean": float(a.mean()), "within_seed_adjacency_sd": float(a.std()),
                          "active_fraction": float(np.mean(u[:, i, j] > ZERO_TOL)),
                          "clipped_fraction": float(np.mean(u[:, i, j] <= ZERO_TOL))})
    return {"raw_gate": float(head.relation.alpha.detach().cpu()), "effective_gate": alpha,
            "edges": edges}


def evaluate_run(model, loader, reference, device):
    with np.load(reference, allow_pickle=False) as frozen:
        ids = frozen["sample_ids"].astype(str).tolist()
        y = frozen["targets"]
        reference_logits = frozen["logits"].astype(np.float64)
    if (len(ids) != 616 or len(set(ids)) != len(ids) or y.shape != (616, 6)
            or reference_logits.shape != y.shape or not np.isfinite(reference_logits).all()
            or not np.isin(y, [0,1]).all()):
        raise ValueError("The study validation partition has 616 unique rows and six labels.")
    vis, residual, delta, adj, logits, labels, observed = [], [], [], [], [], [], []
    with torch.inference_mode():
        for images, targets, batch_ids in loader:
            v = model.encoder(images.to(device))
            pred, audit = model.unified_graph(v, return_audit=True)
            vis.append(v.detach().cpu())
            residual.append((audit["alpha"] * audit["dynamic_delta"]).detach().cpu())
            delta.append(audit["dynamic_delta"].detach().cpu().numpy())
            adj.append(audit["adjacency"].detach().cpu().numpy().astype(np.float64))
            logits.append(pred.detach().cpu().numpy().astype(np.float64))
            labels.append(targets.numpy())
            observed.extend(batch_ids)
    if ids != observed or not np.array_equal(y, np.concatenate(labels)):
        raise ValueError("Reference sample IDs/targets must match validation inference in order.")
    vis = torch.cat(vis).to(device)
    orig = torch.cat(residual)
    direct = np.concatenate(logits)
    head = model.unified_graph
    rel = relation_stats(head, np.concatenate(delta), np.concatenate(adj))
    outcomes = {}
    diag = {}
    exact = {}
    mismatch = []
    mismatch_transitions = []
    def run(res):
        return forward_head_with_residual(head, vis, res)
    def add(name, logits_cond):
        ev = eval_predictions(y, logits_cond)
        outcomes[name] = condition_summary(ev, y)
        exact[name] = ev["exact_vec"]
    a, adjacency_a, relu_a = run(orig)
    diff_reference = float(np.max(np.abs(a - reference_logits)))
    diff_direct = float(np.max(np.abs(a - direct)))
    if not np.isfinite([diff_reference, diff_direct]).all() or max(diff_reference, diff_direct) > 1e-4:
        raise ValueError(f"Original-condition logits failed parity: reference={diff_reference}, direct={diff_direct}.")
    add("A_original", a)
    b, adjacency_b, relu_b = run(leave_one_out(orig))
    add("B_loo_mean", b)
    d, adjacency_d, _ = run(torch.zeros_like(orig))
    add("D_zero", d)
    # Cross-check D by setting just the scalar gate to zero in the in-memory model.
    alpha = head.relation.alpha
    with torch.inference_mode():
        saved_alpha = alpha.detach().clone()
        try:
            alpha.zero_()
            zero_gate_logits = torch.cat([head(v) for v in vis.split(16)]).cpu().numpy()
        finally:
            alpha.copy_(saved_alpha)
    zero_gate_diff = float(np.abs(zero_gate_logits - d).max())
    if zero_gate_diff > 1e-4:
        raise ValueError(f"Zero-gate and zero-residual logits disagree by {zero_gate_diff}")
    diag["D_zero_vs_direct_zero_gate_max_abs_logit_diff"] = zero_gate_diff
    p = head.relation.prior_off_diagonal.detach().cpu().numpy().astype(np.float64)
    static = p + np.eye(len(p))
    static /= static.sum(axis=1, keepdims=True)
    if np.max(np.abs(adjacency_d - static[None])) >= 1e-6:
        raise ValueError("Zero-residual adjacency mismatch.")
    off = ~np.eye(len(p), dtype=bool)
    positive = p > ZERO_TOL
    for name, relu in (("A", relu_a), ("B", relu_b)):
        diag[name + "_off_clip_fraction"] = float(np.mean(relu[:,off] <= ZERO_TOL))
        diag[name + "_positive_prior_clip_fraction"] = float(np.mean(relu[:,positive] <= ZERO_TOL))
    diag["A_to_B_adjacency_frobenius"] = float(np.linalg.norm(adjacency_a-adjacency_b,axis=(1,2)).mean())
    diag["A_to_B_logit_mae"] = float(np.abs(a-b).mean())
    diag["A_to_D_logit_mae"] = float(np.abs(a-d).mean())
    for seed in DERANGEMENT_SEEDS:
        c, adj_c, _ = run(orig[make_fixed_derangement(len(orig), seed)])
        ev = eval_predictions(y, c)
        mismatch.append(condition_summary(ev, y))
        mismatch_transitions.append(transition(exact["A_original"], ev["exact_vec"]))
        diag[f"A_to_C{seed}_adjacency_frobenius"] = float(np.linalg.norm(adjacency_a-adj_c,axis=(1,2)).mean())
    outcomes["C_mismatched_mean"] = average_dicts(mismatch)
    transitions = {f"{one}_vs_{two}": transition(exact[one], exact[two])
                   for one, two in (("A_original","B_loo_mean"),("A_original","D_zero"),("B_loo_mean","D_zero"))}
    transitions["A_vs_C_mean"] = average_dicts(mismatch_transitions)
    return {"conditions": outcomes, "relation": rel, "diagnostics": diag, "transitions": transitions,
            "permutation_metrics": {k: v["metrics"] for k, v in zip(DERANGEMENT_SEEDS, mismatch)},
            "max_abs_logit_difference_vs_reference": diff_reference,
            "max_abs_logit_difference_vs_direct": diff_direct}


def across_seeds(records):
    names = ["A_original", "B_loo_mean", "C_mismatched_mean", "D_zero"]
    summary, contrasts = {}, {}
    for cond in names:
        metrics = records[0]["conditions"][cond]["metrics"]
        summary[cond] = {}
        for metric in metrics:
            v = [r["conditions"][cond]["metrics"][metric] for r in records]
            summary[cond][metric] = {"mean": float(np.mean(v)),
                                     "sample_sd": float(np.std(v, ddof=1)) if len(v)>1 else None}
    critical = float(t.ppf(.975, 4)) if len(records) == 5 else None
    for i, first in enumerate(names):
        for second in names[i+1:]:
            row = {}
            for metric in summary[first]:
                diff = np.array([r["conditions"][first]["metrics"][metric] -
                                 r["conditions"][second]["metrics"][metric] for r in records])
                advantage = -diff if metric in ("hamming_loss","nll","brier","pos_ece") else diff
                sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else None
                delta = float(diff.mean())
                half = critical * sd / np.sqrt(5) if critical is not None else None
                row[metric] = {"mean_difference": delta, "paired_sample_sd": sd,
                               "seed_differences": diff.tolist(),
                               "favorable_seeds": int(np.sum(advantage > ZERO_TOL)),
                               "ties": int(np.sum(np.abs(advantage) <= ZERO_TOL)),
                               "unfavorable_seeds": int(np.sum(advantage < -ZERO_TOL)),
                               "ci95": [delta - half, delta + half] if half is not None else None}
            contrasts[first+"_minus_"+second] = row
    # Average within-model-seed summaries; the derangements have already been averaged within seed.
    edges = []
    for index, edge in enumerate(records[0]["relation"]["edges"]):
        aggregate = {"target": edge["target"], "source": edge["source"]}
        for key in ("prior", "static_adjacency", "residual_mean", "mean_absolute_residual",
                    "adjacency_mean", "within_seed_adjacency_sd", "active_fraction", "clipped_fraction"):
            aggregate[key] = float(np.mean([r["relation"]["edges"][index][key] for r in records]))
        edges.append(aggregate)
    return {"mean_and_sd": summary, "paired_contrasts": contrasts, "mean_edges": edges,
            "condition_averages": average_dicts([r["conditions"] for r in records]),
            "mean_transitions": average_dicts([r["transitions"] for r in records])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", nargs=2, action="append", metavar=("BEST_PT","VALIDATION_NPZ"))
    group.add_argument("--paper-run", nargs=3, action="append", metavar=("SEED","BOUND_PT","VALIDATION_NPZ"),
                       help="Author-held hash-bound legacy inputs on the reference GPU.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device)
    if args.paper_run and (device.type != "cuda" or not torch.cuda.is_available() or
                           "RTX PRO 5000 BLACKWELL" not in torch.cuda.get_device_name(device).upper()):
        parser.error("The historical validation audit requires the RTX PRO 5000 Blackwell workstation.")
    dataset = PatchDataset(args.data_root, args.prepared, "validation")
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)
    prior = read_prior(args.prepared)
    results = {}
    cfg = configuration()
    jobs = [(None, Path(c), ref) for c, ref in args.run or []]
    jobs.extend((int(seed), Path(c), ref) for seed, c, ref in args.paper_run or [])
    for bound_seed, ckpt, reference in jobs:
        legacy_id = "priorbridge_v2_static_anchor_bce" if bound_seed is not None else None
        saved, digest_ckpt, binding = read_bound_checkpoint(ckpt, legacy_id, bound_seed)
        if binding is None:
            meta = json.loads(Path(reference).with_name("metrics.json").read_text(encoding="utf-8"))
            identity = (meta["model_id"], int(meta["seed"]), meta["split"], meta["checkpoint_sha256"])
            if identity != (saved["model_id"], int(saved["seed"]), "validation", digest_ckpt):
                parser.error("Validation reference metadata differs from the selected model, seed, role or checkpoint.")
            reference_digest = meta.get("predictions_sha256")
        else:
            reference_digest = binding["validation_predictions_sha256"]
        seed = int(saved["seed"])
        if saved["model_id"] != "priorbridge_v2_static_anchor_bce" or seed in results:
            parser.error("Expected one selected PriorBridge checkpoint per distinct seed.")
        model = construct(saved["model_id"], prior, cfg)
        expected_prior = model.unified_graph.relation.prior_off_diagonal.detach().clone()
        model.load_state_dict(saved["model"], strict=True)
        if not torch.equal(expected_prior, model.unified_graph.relation.prior_off_diagonal):
            parser.error("The prepared prior differs from the selected checkpoint.")
        with verified_predictions(reference, reference_digest) as predictions:
            results[seed] = evaluate_run(model.to(device).eval(), loader, predictions, device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out = json.dumps({"partition": "validation", "seeds": sorted(results),
                      "derangements": DERANGEMENT_SEEDS, "by_seed": results,
                      "summary": across_seeds([results[k] for k in sorted(results)])},
                     indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(out + "\n")


if __name__ == "__main__":
    main()
