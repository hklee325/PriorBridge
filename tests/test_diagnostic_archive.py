"""Exercise the diagnostic outputs on a small CPU-only artificial dataset."""
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from analysis import test_intervention as dx
from priorbridge.models.unified_relation_graph import UnifiedRelationGraphHead


def test_all_conditions_and_failure_order():
    features = torch.randn(16, 8, generator=torch.Generator().manual_seed(81))
    targets = np.random.default_rng(72).integers(0, 2, (16, 6)).astype(np.uint8)
    ids = np.arange(16)
    seeds = tuple(range(43, 48))
    models, references = {}, {}
    for seed in seeds:
        torch.manual_seed(seed)
        model = nn.Module()
        model.encoder = nn.Identity()
        model.unified_graph = UnifiedRelationGraphHead(8, 6, np.full((6, 6), 0.2),
                node_dim=8, relation_hidden_dim=4, relation_variant="static_anchor_dynamic_residual")
        model.eval()
        with torch.no_grad():
            model.unified_graph.relation.alpha.fill_(0.4)
            logits = model.unified_graph(features).numpy()
        models[seed] = model
        references[seed] = logits, dx.scores(targets, logits)
    args = (seeds, [features], targets, ids, ids // 2, models.__getitem__, references.__getitem__, "cpu")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dx.evaluate(root, *args)
        with (root / "paired_contrasts.csv").open() as stream:
            assert len(list(csv.DictReader(stream))) == 42
        assert sum(1 for _ in root.glob("s*/*.npz")) == 40
        assert json.loads((root / "all_A_passed.json").read_text())["seeds"] == list(seeds)
        assert all(json.loads(p.read_text())["passed"] for p in root.glob("s*/A_parity.json"))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        logits, old = references[47]
        references[47] = (logits + 1, old)
        try:
            dx.evaluate(root, *args)
        except RuntimeError as err:
            assert "s47" in str(err)
        else:
            raise AssertionError("A mismatched reference must stop evaluation")
        assert not list(root.glob("s*/B.npz")) and not list(root.glob("s*/C*.npz"))


def test_fixed_derangements_and_conditional_mean():
    from itertools import permutations
    from analysis.interventions import DERANGEMENT_SEEDS, leave_one_out, make_fixed_derangement

    assert DERANGEMENT_SEEDS == dx.PERM_SEEDS
    for n in (616, 632):
        for seed in DERANGEMENT_SEEDS:
            rng = np.random.default_rng(seed)
            while True:
                p = rng.permutation(n)
                if np.all(p != np.arange(n)):
                    break
            np.testing.assert_array_equal(make_fixed_derangement(n, seed), p)
    residuals = torch.arange(16, dtype=torch.float32).reshape(4, 2, 2)
    residuals.diagonal(dim1=1, dim2=2).zero_()
    all_pi = [list(p) for p in permutations(range(4)) if all(i != j for i, j in enumerate(p))]
    assert len(all_pi) == 9
    torch.testing.assert_close(leave_one_out(residuals), residuals[torch.tensor(all_pi)].double().mean(0).float())


def test_paired_seed_units_and_interval():
    from analysis.interventions import across_seeds

    values = np.array([.05, .04, .03, .02, -.01])
    records = [{"conditions": {c: {"metrics": {"subset_accuracy": d if c == "A_original" else 0.}}
                               for c in ("A_original", "B_loo_mean", "C_mismatched_mean", "D_zero")},
                "relation": {"edges": []}, "transitions": {}} for d in values]
    valid = across_seeds(records)["paired_contrasts"]["A_original_minus_C_mismatched_mean"]["subset_accuracy"]
    test = dx.paired(values, np.zeros_like(values), 100, 1)
    assert valid["favorable_seeds"] == test["wins"] == 4
    assert valid["unfavorable_seeds"] == test["losses"] == 1
    np.testing.assert_allclose(np.array(valid["ci95"]) * 100, [test["ci_low"], test["ci_high"]])
    np.testing.assert_allclose(valid["seed_differences"], values)
    np.testing.assert_allclose(test["sd"], values.std(ddof=1) * 100)


def test_local_test_cli_and_prediction_comparison(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    import pytest
    from analysis import run_test_intervention as cli, compare_predictions as compare
    from priorbridge import runner

    class Features:
        def __init__(self):
            self.x = torch.randn(16, 8, generator=torch.Generator().manual_seed(13))
            self.y = torch.randint(2, (16, 6), generator=torch.Generator().manual_seed(14)).float()
            self.rows = [{"sample_id": f"sample-{i}", "labels": y.tolist()} for i, y in enumerate(self.y)]

        def __len__(self):
            return len(self.x)

        def __getitem__(self, i):
            return self.x[i], self.y[i], self.rows[i]["sample_id"]

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Identity()
            self.unified_graph = UnifiedRelationGraphHead(8, 6, np.full((6, 6), 0.2), node_dim=8,
                relation_hidden_dim=4, relation_variant="static_anchor_dynamic_residual")
            with torch.no_grad():
                self.unified_graph.relation.alpha.fill_(0.4)

        def forward(self, features):
            return self.unified_graph(self.encoder(features))

    dataset = Features()
    monkeypatch.setattr(cli, "ImagesOnly", lambda *a: SimpleImages(dataset))
    monkeypatch.setattr(cli, "source_groups", lambda images: np.arange(len(images)) // 2)
    for module in (runner, cli):
        monkeypatch.setattr(module, "construct", lambda *a, **kw: Model())
        monkeypatch.setattr(module, "read_prior", lambda *a: np.full((6, 6), 0.2))
    for module in (runner, compare):
        monkeypatch.setattr(module, "PatchDataset", lambda *a: dataset)

    class SimpleImages:
        def __init__(self, dataset):
            self.rows = dataset.rows
            self.x = dataset.x

        def __len__(self):
            return len(self.x)

        def __getitem__(self, i):
            return self.x[i]

    output = tmp_path / "result"
    cmd = ["diagnostic", "--prepared", str(tmp_path), "--data-root", str(tmp_path), "--device", "cpu"]
    for seed in cli.SEEDS:
        torch.manual_seed(seed)
        ckpt, folder = tmp_path / f"{seed}.pt", tmp_path / f"test-{seed}"
        runner.atomic_save({"model": Model().state_dict(), "model_id": cli.MODEL,
                            "seed": seed, "selected_epoch": 2}, ckpt)
        runner.evaluate(SimpleNamespace(paper_model=None, paper_seed=None, checkpoint=ckpt,
                        require_paper_gpu=False, prepared=tmp_path, data_root=tmp_path, split="test",
                        device="cpu", thresholds=None, reference=None, output=folder, save_predictions=True),
                        {"training": {"batch_size": 16, "num_workers": 0}})
        cmd.extend(["--local-run", str(seed), str(ckpt), str(folder)])
    monkeypatch.setattr(sys, "argv", cmd + ["--output", str(output)])
    cli.main()
    assert json.loads((output / "complete.json").read_text())["mode"] == "local"
    with (output / "per_seed_metrics.csv").open() as stream:
        rows = {(int(row["seed"]), row["condition"]): row for row in csv.DictReader(stream)}
    assert len(rows) == 45  # A, B, D, five permutations and their within-seed metric mean
    for seed in cli.SEEDS:
        for metric in dx.METRICS:
            scores = [float(rows[seed, f"C_{s}"][metric]) for s in dx.PERM_SEEDS]
            assert np.mean(scores) == pytest.approx(float(rows[seed, "C"][metric]))
    with pytest.raises(FileExistsError):
        cli.main()

    # Exercise the prediction reader with artificial metadata for every registered identity.
    out = tmp_path / "comparison.json"
    comparison = ["comparison", "--prepared", str(tmp_path), "--out", str(out)]
    original = tmp_path / "test-43"
    for name in compare.ALL_MODEL_IDS:
        folder = tmp_path / name
        folder.mkdir()
        meta = json.loads((original / "metrics.json").read_text())
        meta["model_id"] = name
        (folder / "metrics.json").write_text(json.dumps(meta))
        path = folder / "predictions.npz"
        path.write_bytes((original / "predictions.npz").read_bytes())
        comparison.extend(["--run", name, "43", str(path)])
    monkeypatch.setattr(sys, "argv", comparison)
    compare.main()
    review = json.loads(out.read_text())
    assert len(review["model_summaries"]) == 11
    assert review["pb_minus_lsr"]["by_seed"]["43"]["overall"]["net_samples"] == 0
    assert review["paired_counts_by_seed"]["43"]["overall"]["net_samples"] == 0
    assert "positive_label_ece" in review["model_summaries"]["resnet50_asl_mean"]

    (tmp_path / "test-47" / "predictions.npz").write_bytes((original / "predictions.npz").read_bytes())
    monkeypatch.setattr(sys, "argv", cmd + ["--output", str(tmp_path / "bad")])
    with pytest.raises(ValueError, match="SHA-256"):
        cli.main()
    assert not (tmp_path / "bad").exists()


def test_archived_predictions_must_use_the_locked_digest(tmp_path):
    from types import SimpleNamespace
    import pytest
    from analysis import run_test_intervention as cli

    path = tmp_path / "bindings.json"
    manifest = {"class_order": cli.CLASS_ORDER,
                "seeds": {str(s): {"prediction_sha256": "0" * 64} for s in cli.SEEDS}}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unexpected prediction binding for seed 43"):
        next(cli.bound_inputs(SimpleNamespace(bindings=path), np.array([]), np.array([])))
    manifest["ordered_source_sha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unexpected source binding"):
        next(cli.bound_inputs(SimpleNamespace(bindings=path), np.array([]), np.array([])))
