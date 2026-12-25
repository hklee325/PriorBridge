"""Train or evaluate one model under the fixed CODEBRIM protocol."""
import argparse
import csv
import hashlib
import io
import json
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .calibration import calibrate_thresholds
from .data import CLASS_ORDER, CONFIG_DIR, MultiplicitySampler, PatchDataset, read_prior
from .metrics import compute_multilabel_metrics, sigmoid
from .protocol import (
    ALL_MODEL_IDS, FOLLOWUP_CONFIGS, BatchCosineRestarts, check_model_protocol,
    configuration, construct, criterion, initialize,
)


METRIC_KEYS = ("subset_accuracy", "classification_map", "f1_micro", "f1_macro", "hamming_loss", "nll", "brier")


def json_write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def atomic_save(obj, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        torch.save(obj, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def predict(model, batches, device):
    model.eval()
    outputs, labels, ids = [], [], []
    with torch.no_grad():
        for images, targets, sample_ids in batches:
            outputs.append(model(images.to(device)).cpu())
            labels.append(targets)
            ids.extend(sample_ids)
    return torch.cat(outputs).numpy(), torch.cat(labels).numpy(), np.asarray(ids)


def loader(dataset, training, **extra):
    return DataLoader(dataset, batch_size=training["batch_size"], num_workers=training["num_workers"],
                      pin_memory=True, **extra)


def train(args, cfg):
    if not torch.cuda.is_available():
        raise RuntimeError("Training uses CUDA; see the documented reference hardware")
    device = torch.device("cuda")
    training = cfg["training"]
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(cfg["deterministic_algorithms"], warn_only=True)
    train_data = PatchDataset(args.data_root, args.prepared, "train")
    val_data = PatchDataset(args.data_root, args.prepared, "validation")
    sampler = MultiplicitySampler(train_data.rows, args.seed)
    batches = loader(train_data, training, sampler=sampler, generator=torch.Generator().manual_seed(args.seed))
    val_batches = loader(val_data, training, shuffle=False)
    model = construct(args.model, read_prior(args.prepared), cfg, seed=args.seed).to(device)
    initialize(model)
    objective = criterion(args.model)
    optimizer = torch.optim.SGD(model.parameters(), lr=training["learning_rate"],
                                momentum=training["momentum"], weight_decay=training["weight_decay"],
                                nesterov=training["nesterov"])
    schedule = BatchCosineRestarts(len(sampler), training["batch_size"], training["scheduler"])
    args.output.mkdir(parents=True, exist_ok=False)
    relation = model.dynamic_graph.relation if args.model == "v1_lsr_bce" else None
    initial_s = relation.S.detach().clone() if relation is not None else None
    best_score = -1
    best_logits = best_targets = None
    for epoch in range(training["epochs_max"]):
        model.train()
        sampler.set_epoch(epoch)
        gradients = []
        total_loss = 0.0
        for step, (images, targets, _) in enumerate(batches, start=1):
            schedule.step(optimizer, step)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.to(device))
            loss = objective(logits, targets.to(device))
            if model.dynamic_graph is not None:
                loss = loss + model.dynamic_graph.graph_regularization(cfg["unified_graph"]["alpha_regularization_coefficient"])
            loss.backward()
            if relation is not None:
                gradients.append(torch.stack((relation.alpha.grad.detach(), relation.S.grad.detach().norm())))
            optimizer.step()
            total_loss += loss.detach().item()
        schedule.finish_epoch()
        logits, targets, _ = predict(model, val_batches, device)
        metrics = compute_multilabel_metrics(targets, logits=logits, thresholds=0.5, class_names=CLASS_ORDER)
        score = metrics["subset_accuracy"]
        if score > best_score:
            best_epoch = epoch
            best_score, best_logits, best_targets = score, logits, targets
            atomic_save({"model": model.state_dict(), "model_id": args.model, "seed": args.seed,
                         "selected_epoch": epoch, "validation_subset_accuracy": score}, args.output / "best.pt")
        record = {"epoch": epoch, "training_loss": total_loss / len(batches),
                  "validation_subset_accuracy": score, "best_epoch": best_epoch,
                  "last_lr": optimizer.param_groups[0]["lr"],
                  "fixed_05": {key: metrics[key] for key in METRIC_KEYS}}
        if relation is not None:
            record["relation"] = relation.diagnostics(initial_s, torch.stack(gradients))
        with (args.output / "history.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps(record, allow_nan=False), file=stream)
    if args.model in FOLLOWUP_CONFIGS:
        return best_score
    calibration = calibrate_thresholds(best_targets, sigmoid(best_logits), partition_role="validation")
    with (args.output / "best.pt").open("rb") as stream:
        calibration["checkpoint_sha256"] = file_digest(stream)
    json_write(args.output / "thresholds.json", calibration)
    return best_score


def file_digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def verified_predictions(path, expected_sha256):
    """Return the same prediction bytes whose SHA-256 was bound at export."""
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("Prediction archive SHA-256 differs from the evaluation record")
    return io.BytesIO(content)


def read_bound_checkpoint(path, legacy_model=None, legacy_seed=None):
    """Restricted loading; private legacy files must also match a published digest."""
    row = None
    with path.open("rb") as stream:
        digest = file_digest(stream)
        stream.seek(0)
        if legacy_model is None:
            value = torch.load(stream, map_location="cpu", weights_only=True)
            if not {"model", "model_id", "seed", "selected_epoch"}.issubset(value):
                raise ValueError("For a bound historical checkpoint supply --paper-model and --paper-seed")
            return value, digest, row
        if legacy_model in FOLLOWUP_CONFIGS:
            records = json.loads((CONFIG_DIR / "followup_bindings.json").read_text(encoding="utf-8"))
            rows = [r for r in records if r["registry_id"] == legacy_model and r["seed"] == legacy_seed]
            if len(rows) != 1 or rows[0]["selected_checkpoint_sha256"] != digest:
                raise ValueError("Checkpoint digest differs from the bound paper model/seed")
            row = rows[0]
            payload = torch.load(stream, map_location="cpu", weights_only=True)
            identity = payload["identity"]
            if (identity["model_id"], identity["seed"], payload["selected_epoch"]) != (
                    legacy_model, legacy_seed, row["selected_epoch"]):
                raise ValueError("Embedded follow-up identity or epoch disagrees with the paper record")
            return {"model": payload["model"], "model_id": legacy_model, "seed": legacy_seed,
                    "selected_epoch": payload["selected_epoch"]}, digest, row
        with (CONFIG_DIR.parent / "results" / "run_bindings.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["registry_id"] == legacy_model and int(r["seed"]) == legacy_seed]
        if len(rows) != 1 or rows[0]["selected_checkpoint_sha256"] != digest:
            raise ValueError("Checkpoint digest differs from the bound paper model/seed")
        row = rows[0]
        # Old optimizer checkpoints contain the NumPy uint32 MT19937 state.
        # Narrowly admit its array reconstruction; keep PyTorch's restricted loader.
        from numpy._core.multiarray import _reconstruct
        allowed = [(_reconstruct, "numpy.core.multiarray._reconstruct"), _reconstruct,
                   np.ndarray, np.dtype, type(np.dtype(np.uint32))]
        with torch.serialization.safe_globals(allowed):
            payload = torch.load(stream, map_location="cpu", weights_only=True)
    actual = payload["bindings"]
    if actual["model_registry_id"] != legacy_model or int(actual["seed"]) != legacy_seed:
        raise ValueError("Embedded binding disagrees with the chosen paper identity")
    return {"model": payload["model_state"], "model_id": legacy_model, "seed": legacy_seed,
            "selected_epoch": payload["epoch"]}, digest, row


def evaluate(args, cfg):
    if (args.paper_model is None) != (args.paper_seed is None):
        raise ValueError("Supply both --paper-model and --paper-seed")
    if args.paper_model is not None and cfg != configuration(model_id=args.paper_model):
        raise ValueError("Historical checkpoints require the supplied paper protocol settings")
    if args.require_paper_gpu and (args.device != "cuda" or "RTX PRO 5000 BLACKWELL" not in torch.cuda.get_device_name().upper()):
        raise RuntimeError("GPU validation is restricted to the RTX PRO 5000 Blackwell workstation")
    if args.reference and args.split != "validation":
        raise ValueError("Reference comparisons are validation-only")
    if args.output.exists():
        raise FileExistsError("Use a new private evaluation output directory")
    state, checkpoint_sha, bound = read_bound_checkpoint(args.checkpoint, args.paper_model, args.paper_seed)
    if cfg is None:
        cfg = configuration(model_id=state["model_id"])
    check_model_protocol(cfg, state["model_id"])
    if args.thresholds and state["model_id"] in FOLLOWUP_CONFIGS:
        raise ValueError("Follow-up checkpoints require a fixed threshold of 0.5")
    reference = args.reference
    if bound and reference:
        reference = verified_predictions(reference, bound["validation_predictions_sha256"])
    model_args = {"seed": state["seed"]} if state["model_id"] == "v1_lsr_bce" else {}
    model = construct(state["model_id"], read_prior(args.prepared), cfg, **model_args)
    model.load_state_dict(state["model"], strict=True)
    batches = loader(PatchDataset(args.data_root, args.prepared, args.split), cfg["training"], shuffle=False)
    logits, targets, ids = predict(model.to(args.device), batches, args.device)
    probabilities = sigmoid(logits)
    summary = {"model_id": state["model_id"], "seed":state["seed"], "checkpoint_sha256": checkpoint_sha,
               "split": args.split, "selected_epoch": state["selected_epoch"],
               "fixed_05": compute_multilabel_metrics(targets, logits=logits, thresholds=0.5, class_names=CLASS_ORDER)}
    if args.thresholds:
        with args.thresholds.open("rb") as f:
            if bound and file_digest(f) != bound["threshold_artifact_sha256"]:
                raise ValueError("Historical threshold file differs from the bound digest")
        threshold = json.loads(args.thresholds.read_text(encoding="utf-8-sig"))
        if threshold["fit_partition_role"] != "validation" or threshold["checkpoint_sha256"] != checkpoint_sha:
            raise ValueError("Threshold calibration must be bound to this checkpoint and validation set")
        summary["calibrated"] = compute_multilabel_metrics(targets, logits=logits, thresholds=threshold["thresholds"],
                                                          class_names=CLASS_ORDER)
    if args.reference:
        with np.load(reference, allow_pickle=False) as ref:
            if not np.array_equal(ref["sample_ids"], ids) or not np.array_equal(ref["targets"], targets):
                raise ValueError("Reference samples or labels do not match the evaluation order")
            if ref["logits"].shape != logits.shape:
                raise ValueError("Reference logits have a different shape")
            delta = float(np.max(np.abs(ref["logits"] - logits)))
            if not np.isfinite(delta) or delta > 1e-5:
                raise ValueError(f"Validation logit reproduction exceeded absolute tolerance 1e-5: {delta}")
            summary["reference_max_abs_logit_error"] = delta
    args.output.mkdir(parents=True, exist_ok=False)
    if args.save_predictions:
        predictions_path = args.output / "predictions.npz"
        np.savez_compressed(predictions_path, logits=logits, targets=targets.astype(np.uint8),
                            probabilities=probabilities, sample_ids=ids, predictions_05=(probabilities >= 0.5).astype(np.uint8))
        with predictions_path.open("rb") as stream:
            summary["predictions_sha256"] = file_digest(stream)
    json_write(args.output / "metrics.json", summary)
    print(f"{args.split} subset accuracy: {summary['fixed_05']['subset_accuracy']:.6f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    train_p = subs.add_parser("train", help="Fit one selected configuration from scratch")
    eval_p = subs.add_parser("evaluate", help="Evaluate a selected checkpoint with bound preprocessing")
    for sub in (train_p, eval_p):
        sub.add_argument("--config", type=Path, help="Protocol JSON path (default: packaged protocol for the selected model)")
        sub.add_argument("--data-root", type=Path, required=True)
        sub.add_argument("--prepared", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True, help="New private output directory")
    train_p.add_argument("--model", choices=ALL_MODEL_IDS, required=True)
    train_p.add_argument("--seed", type=int, choices=range(43, 48), required=True)
    eval_p.add_argument("--checkpoint", type=Path, required=True)
    eval_p.add_argument("--split", choices=["validation", "test"], required=True)
    eval_p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    eval_p.add_argument("--thresholds", type=Path, help="Optional validation-calibrated secondary thresholds for the original nine models")
    eval_p.add_argument("--reference", type=Path, help="Private validation NPZ in the same bound sample order")
    eval_p.add_argument("--require-paper-gpu", action="store_true", help="Require the reference RTX PRO 5000 Blackwell device for a formal validation audit")
    eval_p.add_argument("--save-predictions", action="store_true", help="Store a private NPZ for subsequent analysis")
    eval_p.add_argument("--paper-model", choices=ALL_MODEL_IDS, help="Only for a hash-bound historical checkpoint")
    eval_p.add_argument("--paper-seed", type=int, choices=range(43, 48))
    args = p.parse_args()
    if args.command == "train":
        train(args, configuration(args.config, model_id=args.model))
    else:
        # With a local checkpoint, defer the choice until we know its model ID.
        cfg = configuration(args.config, model_id=args.paper_model) if args.config or args.paper_model else None
        evaluate(args, cfg)


if __name__ == "__main__":
    main()
