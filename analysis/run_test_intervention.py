"""Frozen five-seed CODEBRIM test diagnostic for own runs or bound historical inputs."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from analysis import test_intervention as dx
from priorbridge.data import CLASS_ORDER, PatchDataset, fingerprint, read_prior
from priorbridge.protocol import configuration, construct
from priorbridge.runner import file_digest, read_bound_checkpoint, verified_predictions


class ImagesOnly(PatchDataset):
    def __getitem__(self, index):
        return super().__getitem__(index)[0]


MODEL = "priorbridge_v2_static_anchor_bce"
SEEDS = tuple(range(43, 48))
# Fingerprints from the frozen intervention protocol. The archives remain private.
ORDERED_SOURCE_HASH = "24c13dc00d8d7f041207148ff8e50abfd277f2912849413e3825fd4c128c50ae"
PAPER_TEST_HASHES = {
    43: "85fd48f7e539484e3640cb4d3a7f1d93d254b7f39630745d1f4261b2d166a4e7",
    44: "84569225f45815cc756b5689aaf7a06ec76e96ba383fbdceccfc9b51ed5ffa1e",
    45: "04d18451d16f3d076dd8394f094b5485caa441f8fb2e5c527bb1490f2de5282d",
    46: "e5803911cff5f70857141f648b6c521e105ae32a07111098798d556cf9b3acde",
    47: "5069f29014697825f6c5719533f7a600afd595acd3b1e3b9b63c0ac367d84524",
}


def source_groups(dataset):
    sources = np.array([Path(row["relative_path"]).name.split("_crop_")[0] for row in dataset.rows])
    if (len(sources) != 632 or len(set(sources)) != 135 or
            fingerprint(sources.tolist()) != ORDERED_SOURCE_HASH):
        raise ValueError("Unexpected test source grouping or sample order")
    for row in dataset.rows:
        with (dataset.root / row["relative_path"]).open("rb") as stream:
            if file_digest(stream) != row["sha256"]:
                raise ValueError("Test image bytes differ from the prepared index")
    return sources


def bound_inputs(args, ids, sources):
    if args.bindings is None:
        paths = {int(seed): (Path(path), Path(folder)) for seed, path, folder in args.local_run}
        if len(args.local_run) != len(SEEDS) or set(paths) != set(SEEDS):
            raise ValueError("Supply one checkpoint and test evaluation per seed (43-47)")
        for seed in SEEDS:
            path, folder = paths[seed]
            value, digest, _ = read_bound_checkpoint(path)
            meta = json.loads((folder / "metrics.json").read_text(encoding="utf-8-sig"))
            key = (meta["model_id"], meta["seed"], meta["split"], meta["checkpoint_sha256"],
                   meta["selected_epoch"])
            if ((value["model_id"], value["seed"]) != (MODEL, seed)
                    or key != (MODEL, seed, "test", digest, value["selected_epoch"])):
                raise ValueError(f"Checkpoint or evaluation identity mismatch for seed {seed}")
            yield seed, value, digest, meta["fixed_05"], folder / "predictions.npz", meta["predictions_sha256"]
        return

    manifest = json.loads(args.bindings.read_text(encoding="utf-8-sig"))
    if set(manifest["seeds"]) != {str(s) for s in SEEDS} or manifest["class_order"] != CLASS_ORDER:
        raise ValueError("Expected the five original seeds and canonical label order")
    base = args.bindings.resolve().parent
    if manifest.get("ordered_source_sha256", ORDERED_SOURCE_HASH) != ORDERED_SOURCE_HASH:
        raise ValueError("Unexpected source binding")
    if "source_csv" in manifest:
        with (base / manifest["source_csv"]).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if ([x["sample_id"] for x in rows] != ids.tolist()
                or [x["source_image_id"] for x in rows] != sources.tolist()):
            raise ValueError("Source CSV differs from the prepared split")
    for seed in SEEDS:
        row = manifest["seeds"][str(seed)]
        expected = PAPER_TEST_HASHES[seed]
        if row.get("prediction_sha256", expected) != expected:
            raise ValueError(f"Unexpected prediction binding for seed {seed}")
        value, digest, run = read_bound_checkpoint(base / row["checkpoint"], MODEL, seed)
        metric_file = base / row["metrics"]
        with metric_file.open("rb") as stream:
            if file_digest(stream) != run["corrected_fixed_test_metrics_sha256"]:
                raise ValueError(f"Metric binding mismatch for seed {seed}")
            stream.seek(0)
            old = json.loads(stream.read().decode("utf-8-sig"))
        yield seed, value, digest, old, base / row["predictions"], expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "prepared", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--bindings", type=Path, help="Private JSON for the bound historical artifacts")
    group.add_argument("--local-run", nargs=3, action="append", metavar=("SEED", "BEST_PT", "TEST_DIR"),
                       help="Repeat for each seed 43-47 using your own saved test predictions")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new private diagnostic output directory")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but unavailable")
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    hardware = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    if args.bindings and "RTX PRO 5000 BLACKWELL" not in hardware.upper():
        parser.error("The historical protocol requires the RTX PRO 5000 Blackwell")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    dataset = ImagesOnly(args.data_root, args.prepared, "test")
    ids = np.array([r["sample_id"] for r in dataset.rows])
    y = np.asarray([r["labels"] for r in dataset.rows], dtype=np.uint8)
    sources = source_groups(dataset)
    prior = read_prior(args.prepared)
    cfg, state, ref, bindings = configuration(), {}, {}, {}
    for s, value, digest, old, path, expected in bound_inputs(args, ids, sources):
        with verified_predictions(path, expected) as stream, np.load(stream, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["sample_ids"], ids)
            np.testing.assert_array_equal(z["targets"], y)
            logits = z["logits"].copy()
        scores = dx.scores(y, logits)
        if any(not np.isfinite(old[k]) or abs(scores[k] - old[k]) > 1e-12 for k in scores):
            raise ValueError(f"Archived reference mismatch for seed {s}")
        ref[s] = logits, old
        state[s] = value["model"]
        bindings[s] = {"checkpoint_sha256": digest, "predictions_sha256": expected,
                       "selected_epoch": value["selected_epoch"]}

    def get_model(s):
        model = construct(MODEL, prior, cfg)
        expected_prior = model.unified_graph.relation.prior_off_diagonal.detach().clone()
        model.load_state_dict(state.pop(s), strict=True)
        if not torch.equal(expected_prior, model.unified_graph.relation.prior_off_diagonal):
            raise ValueError(f"Checkpoint prior mismatch for seed {s}")
        return model

    args.output.mkdir(parents=True, exist_ok=False)
    batches = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=0)
    dx.evaluate(args.output, SEEDS, batches, y, ids, sources, get_model, ref.__getitem__, device)
    dx.dump(args.output / "complete.json", {
        "mode": "historical" if args.bindings else "local", "seeds": list(SEEDS),
        "bindings": bindings, "derangements": list(dx.PERM_SEEDS), "threshold": 0.5,
        "torch": str(torch.__version__), "numpy": np.__version__, "device": hardware,
        "forward": "float32", "matmul_tf32": False, "cudnn_tf32": True,
    })


if __name__ == "__main__":
    main()
