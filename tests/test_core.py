"""CPU-only tests on generated tensors and labels."""
import gc
import numpy as np
import torch
from PIL import Image

from priorbridge.calibration import calibrate_thresholds
from priorbridge.data import build_transform, conditional_prior, MultiplicitySampler
from priorbridge.metrics import compute_multilabel_metrics
from priorbridge.models import MODEL_IDS
from priorbridge.protocol import BatchCosineRestarts, configuration, construct, criterion


def test_nine_models_and_losses():
    torch.set_num_threads(2)
    cfg = configuration()
    inputs = torch.linspace(-1, 1, 3 * 64 * 64).reshape(1, 3, 64, 64)
    labels = torch.tensor([[0., 1., 0., 1., 0., 0.]])
    for model_id in MODEL_IDS:
        torch.manual_seed(43)
        model = construct(model_id, np.eye(6, dtype=np.float32), cfg).eval()
        with torch.inference_mode():
            logits, audit = model(inputs, return_audit=True)
            assert logits.shape == (1, 6) and torch.isfinite(logits).all()
            assert torch.isfinite(criterion(model_id)(logits, labels))
            if model_id in cfg["unified_graph"]["relation_variant_by_model"]:
                adj = audit["adjacency"]
                torch.testing.assert_close(adj.sum(-1), torch.ones(1, 6))
            if model_id == "priorbridge_v2_static_anchor_bce":
                torch.testing.assert_close(audit["alpha"], torch.zeros_like(audit["alpha"]))
        del model
        gc.collect()


def test_prior_and_sampling():
    labels = [[1, 1, 0], [1, 0, 0], [0, 0, 1]]
    expected = [[1, 0.5, 0], [1, 1, 0], [0, 0, 1]]
    np.testing.assert_array_equal(conditional_prior(labels), expected)
    rows = [{"sample_id": str(i), "occurrences": n} for i, n in enumerate([2, 1, 3])]
    sampler = MultiplicitySampler(rows, 47)
    for epoch in (0, 1, 149):
        sampler.set_epoch(epoch)
        expected_indices = np.array([0, 0, 1, 2, 2, 2])
        order = np.random.default_rng(np.random.SeedSequence([47, epoch, 6])).permutation(6)
        assert list(sampler) == expected_indices[order].tolist()


def test_metric_and_validation_threshold():
    y = np.asarray([[1, 0], [0, 1], [1, 1], [0, 0]])
    p = np.asarray([[.8, .1], [.1, .8], [.9, .9], [.1, .1]])
    scores = compute_multilabel_metrics(y, probabilities=p, thresholds=.5, class_names=["x", "y"])
    assert scores["subset_accuracy"] == scores["classification_map"] == 1
    assert scores["hamming_loss"] == 0
    threshold = calibrate_thresholds(y, p, partition_role="validation")
    assert threshold["thresholds"] == [.5, .5]


def test_transforms_and_schedule():
    image = Image.new("RGB", (300, 240), (255, 0, 0))
    val = build_transform("validation")(image)
    assert val.shape == (3, 224, 224)
    assert torch.equal(val, build_transform("test")(image))
    assert val[0].min() == 1 and val[1:].max() == 0
    assert build_transform("train")(image).shape == val.shape
    cfg = configuration()["training"]
    sch = BatchCosineRestarts(9209, 16, cfg["scheduler"])
    optimizer = type("Optimizer", (), {"param_groups": [{}]})()
    sch.step(optimizer, 1)
    assert 0.00999 < optimizer.param_groups[0]["lr"] < .01
    for _ in range(10):
        sch.finish_epoch()
    sch.step(optimizer, 1)
    assert sch.epoch == 0 and sch.period == 20
    assert optimizer.param_groups[0]["lr"] < .000011

def test_config_path_and_historical_protocol_guard(tmp_path):
    import json
    from types import SimpleNamespace
    import pytest
    from priorbridge.runner import evaluate

    path = tmp_path / "custom protocol.json"
    cfg = configuration()
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert configuration(path) == cfg
    cfg["training"]["num_workers"] = 0
    path.write_text(json.dumps(cfg), encoding="utf-8")
    assert configuration(path)["training"]["num_workers"] == 0
    with pytest.raises(ValueError, match="Historical checkpoints require"):
        evaluate(SimpleNamespace(paper_model="resnet50_bce", paper_seed=43), configuration(path))
    cfg["class_order"].reverse()
    path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="six labels"):
        configuration(path)
