import numpy as np
import torch

from analysis.check_static_family import verify
from analysis.test_intervention import paired, permutations
from priorbridge.protocol import configuration, construct, criterion


def test_static_family_and_gradients():
    verify()


def test_asl_element_mean():
    x = torch.linspace(-2, 2, 24).reshape(4, 6).requires_grad_()
    y = (torch.arange(24).reshape(4, 6) % 3 == 0).float()
    legacy, followup = [criterion(m)(x, y) for m in ("resnet50_asl", "resnet50_asl_mean")]
    for u, v in [(legacy, followup), (torch.autograd.grad(legacy, x)[0], torch.autograd.grad(followup, x)[0])]:
        torch.testing.assert_close(u, v * 6)


def test_lsr_starts_at_static_graph():
    p = np.full((6, 6), 0.2, dtype=np.float32)
    model = construct("v1_lsr_bce", p, configuration(model_id="v1_lsr_bce"), seed=43)
    rel = model.unified_graph.relation
    adj, info = rel(torch.randn(2, 768), torch.randn(6, 256))
    torch.testing.assert_close(adj, info["static_adjacency"])
    torch.testing.assert_close(adj[0], adj[1])
    assert info["static_residual"].diag().count_nonzero() == 0


def test_diagnostic_units():
    perm, overlap = permutations(np.repeat(np.arange(4), 4))
    assert len(perm) == len(overlap) == 5
    d = paired(np.array([0.1, 0.2, 0.3, 0.4, 0.5]), np.array([0.1]*5), 100, 1)
    assert (d["wins"], d["ties"], d["losses"]) == (4, 1, 0)
    assert d["ci_low"] < d["mean"] < d["ci_high"]
