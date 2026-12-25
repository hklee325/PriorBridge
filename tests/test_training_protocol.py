"""CPU checks with synthetic tensors, in-memory protocol arguments and tiny state dictionaries."""
import hashlib
import json
import sys

import numpy as np
import pytest
import torch

from priorbridge import runner
from priorbridge.data import CONFIG_DIR
from priorbridge.protocol import ALL_MODEL_IDS, FOLLOWUP_CONFIGS, configuration, construct, criterion, initialize


@pytest.mark.parametrize("model_id,reference,parameters", [
    ("v1_lsr_bce", "unified_graph_prior_only_bce", 30_000_998),
    ("resnet50_asl_mean", "resnet50_asl", 23_520_326),
])
def test_followup_initialization_and_cpu_forward(model_id, reference, parameters):
    torch.set_num_threads(2)
    prior = np.full((6, 6), .2, dtype=np.float32)
    inputs = torch.linspace(-1, 1, 3 * 64 * 64).reshape(1, 3, 64, 64)

    def build(name):
        torch.manual_seed(43)
        model = construct(name, prior, configuration(model_id=name), seed=43)
        initialize(model)
        return model.eval()

    baseline = build(reference)
    state = torch.get_rng_state()
    extended = build(model_id)
    assert torch.equal(state, torch.get_rng_state())
    assert sum(p.numel() for p in extended.parameters()) == parameters
    with torch.no_grad():
        logits = extended(inputs)
        assert logits.shape == (1, 6) and torch.isfinite(logits).all()
        torch.testing.assert_close(logits, baseline(inputs), rtol=0, atol=0)
        assert torch.isfinite(criterion(model_id)(logits, torch.zeros_like(logits)))
    if model_id == "resnet50_asl_mean":
        extended.load_state_dict(baseline.state_dict(), strict=True)
        return

    rel = extended.dynamic_graph.relation
    features = torch.arange(8).reshape(2, 4).float()
    embeddings = torch.ones(6, 2)
    initial_s = rel.S.detach().clone()
    gradients = []
    for value in (0., .4):
        with torch.no_grad():
            rel.alpha.fill_(value)
        adj, info = rel(features, embeddings)
        assert info["static_residual"].diag().count_nonzero() == 0
        assert info["static_residual"].abs().max() <= 1
        torch.testing.assert_close(adj[0], adj[1])
        torch.testing.assert_close(adj.sum(-1), torch.ones(2, 6))
        reg = extended.dynamic_graph.graph_regularization()
        torch.testing.assert_close(reg, 1e-4 * rel.alpha.tanh().square())
        gate, matrix = torch.autograd.grad(adj[0, 1, 3] + reg, (rel.alpha, rel.S))
        assert gate != 0 and matrix.diag().count_nonzero() == 0
        assert (matrix.norm().item() > 0) == (value != 0)
        gradients.append(torch.stack((gate, matrix.norm())))
    stats = rel.diagnostics(initial_s, torch.stack(gradients))
    assert stats["s_grad_nonzero_batches"] == 1
    assert stats["gate_grad_nonzero_batches"] == 2
    assert stats["correction_frobenius"] > 0 and stats["adjacency_delta_frobenius"] > 0


def test_protocol_dispatch_and_paper_records(monkeypatch, tmp_path):
    records = json.loads((CONFIG_DIR / "followup_bindings.json").read_text(encoding="utf-8"))
    expected = {(model_id, seed) for model_id in FOLLOWUP_CONFIGS for seed in range(43, 48)}
    assert len(records) == 10 and {(r["registry_id"], r["seed"]) for r in records} == expected
    assert len({r["selected_checkpoint_sha256"] for r in records}) == 10
    seen = set()

    def capture(args, cfg):
        name = args.model if args.command == "train" else args.paper_model
        assert cfg.get("followup", {}).get("model_id") == (name if name in FOLLOWUP_CONFIGS else None)
        seen.add((args.command, name))

    monkeypatch.setattr(runner, "train", capture)
    monkeypatch.setattr(runner, "evaluate", capture)
    common = ["--data-root", "images", "--prepared", "prepared", "--output", "new"]
    for name in ALL_MODEL_IDS:
        for command in (["train", "--model", name, "--seed", "43"],
                        ["evaluate", "--paper-model", name, "--paper-seed", "47",
                         "--checkpoint", "best.pt", "--split", "validation"]):
            monkeypatch.setattr(sys, "argv", ["runner", *command, *common])
            runner.main()
    assert len(seen) == 22
    with pytest.raises(ValueError, match="does not match"):
        configuration(CONFIG_DIR / "protocol_a.json", model_id="v1_lsr_bce")
    changed = configuration(model_id="resnet50_asl_mean")
    changed["followup"]["gamma_neg"] = 2
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="without changes"):
        configuration(path)


@pytest.mark.parametrize("name", FOLLOWUP_CONFIGS)
def test_restricted_checkpoint_routes(name, tmp_path, monkeypatch):
    path = tmp_path / "tiny.pt"
    synthetic = {"model": {"tensor": torch.ones(2)}, "selected_epoch": 3}
    identity = {"model_id": name, "seed": 43}
    runner.atomic_save(dict(synthetic, **identity), path)
    state, _, row = runner.read_bound_checkpoint(path)
    assert state["model_id"] == name and row is None
    monkeypatch.setattr(sys, "argv", [
        "runner", "evaluate", "--data-root", "images", "--prepared", "prepared",
        "--output", str(tmp_path / "unused"), "--checkpoint", str(path), "--split", "validation",
        "--device", "cpu", "--thresholds", "forbidden.json",
    ])
    with pytest.raises(ValueError, match="fixed threshold"):
        runner.main()
    runner.atomic_save(dict(synthetic, identity=identity), path)
    with pytest.raises(ValueError, match="paper-model"):
        runner.read_bound_checkpoint(path)
    monkeypatch.setattr(runner, "CONFIG_DIR", tmp_path)
    binding = tmp_path / "followup_bindings.json"
    row = {"registry_id": name, "seed": 43, "selected_epoch": 3,
           "selected_checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    binding.write_text(json.dumps([row]), encoding="utf-8")
    state, digest, record = runner.read_bound_checkpoint(path, name, 43)
    assert state["seed"] == 43 and state["model_id"] == name
    assert record == row and digest == row["selected_checkpoint_sha256"]
    with pytest.raises(ValueError, match="digest"):
        runner.read_bound_checkpoint(path, name, 44)
    row["selected_epoch"] = 4
    binding.write_text(json.dumps([row]), encoding="utf-8")
    with pytest.raises(ValueError, match="epoch"):
        runner.read_bound_checkpoint(path, name, 43)
    path.write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="digest"):
        runner.read_bound_checkpoint(path, name, 43)
