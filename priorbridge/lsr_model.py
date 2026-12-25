"""Learnable static residual for the shared PriorBridge classifier."""

import torch
from torch import nn

from priorbridge.models import PaperModel
from priorbridge.models.unified_relation_graph import (
    RelationOperator,
    _row_normalize_nonnegative,
)


MODEL_ID = "v1_lsr_bce"
RELATION_VARIANT = "learnable_static_residual"
STATIC_MODEL_ID = "unified_graph_prior_only_bce"
S_INIT_STD = 0.02


class LearnableStaticResidual(RelationOperator):
    """A shared directed residual with a bounded scalar gate, independent of the image."""

    def __init__(self, *, prior_matrix, num_labels, seed, epsilon=1e-6):
        # prior_only registers and validates the prior without constructing a score network.
        super().__init__(variant="prior_only", visual_dim=0, node_dim=0,
                         num_labels=num_labels, prior_matrix=prior_matrix, epsilon=epsilon)
        self.variant = RELATION_VARIANT
        rng = torch.Generator(device="cpu").manual_seed(seed)
        scores = torch.empty(num_labels, num_labels, device="cpu", dtype=torch.float32)
        scores.normal_(mean=0.0, std=S_INIT_STD, generator=rng)
        scores.fill_diagonal_(0.0)
        self.S = nn.Parameter(scores)
        self.alpha = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def effective_alpha(self):
        return self.alpha.tanh()

    def alpha_regularization(self, coefficient):
        return float(coefficient) * self.effective_alpha().square()

    @torch.no_grad()
    def diagnostics(self, initial_s, gradients):
        """Report epoch-end relation changes and per-batch gradients before SGD."""
        base = torch.eye(self.num_labels, device=self.S.device, dtype=self.S.dtype) + self.prior_off_diagonal
        bounded = self.S.tanh()
        alpha = self.effective_alpha()
        correction = alpha * (bounded - torch.diag_embed(bounded.diagonal()))
        delta = (_row_normalize_nonnegative(base + correction, self.epsilon)
                 - _row_normalize_nonnegative(base, self.epsilon))
        return {
            "raw_gate": self.alpha.item(),
            "effective_alpha": alpha.item(),
            "s_change_frobenius": (self.S - initial_s).norm().item(),
            "correction_frobenius": correction.norm().item(),
            "max_abs_adjacency_delta_vs_static": delta.abs().max().item(),
            "adjacency_delta_frobenius": delta.norm().item(),
            "first_gate_grad": gradients[0, 0].item(),
            "first_s_grad_norm": gradients[0, 1].item(),
            "gate_grad_nonzero_batches": gradients[:, 0].count_nonzero().item(),
            "s_grad_nonzero_batches": gradients[:, 1].count_nonzero().item(),
        }

    def forward(self, visual_features, label_embeddings):
        if visual_features.ndim != 2:
            raise ValueError("visual_features must have shape [B,D]")
        if label_embeddings.ndim != 2 or label_embeddings.shape[0] != self.num_labels:
            raise ValueError("label_embeddings must have shape [C,E]")
        batch = visual_features.shape[0]
        reference = self.prior_off_diagonal.to(visual_features)
        base = torch.eye(self.num_labels, device=reference.device, dtype=reference.dtype) + reference
        bounded = self.S.tanh()
        residual = bounded - torch.diag_embed(bounded.diagonal())
        alpha = self.effective_alpha()
        raw = base + alpha * residual.to(visual_features)
        adjacency = _row_normalize_nonnegative(raw, self.epsilon).expand(batch, -1, -1)
        return adjacency, {
            "adjacency": adjacency,
            "static_adjacency": self.static_adjacency(batch=batch, reference=visual_features),
            "prior_off_diagonal": self.prior_off_diagonal,
            "static_residual": residual,
            "unnormalized_relation": raw,
            "dynamic_scores": None,
            "dynamic_delta": None,
            "gate": None,
            "alpha": alpha,
            "alpha_raw": self.alpha,
        }


def build_lsr_model(*, prior_matrix, seed, num_labels=6, weights=None,
                    graph_dropout=0.1, alpha_regularization_coefficient=0.0001,
                    dynamic_score_clip=10.0, alpha_limit=1.0):
    """Construct the bound Static-only encoder/head and change only its relation operator.

    The caller seeds the process before construction and runs priorbridge.protocol.initialize
    afterwards, just as in the public training entry point. seed controls only the local S RNG.
    """
    if alpha_limit != 1.0:
        raise ValueError("V1-LSR uses alpha = tanh(a) and requires alpha_limit=1.0")
    model = PaperModel(
        STATIC_MODEL_ID, num_labels=num_labels, prior_matrix=prior_matrix, weights=weights,
        graph_dropout=graph_dropout, alpha_regularization_coefficient=alpha_regularization_coefficient,
        dynamic_score_clip=dynamic_score_clip, alpha_limit=alpha_limit,
    )
    head = model.unified_graph
    head.relation = LearnableStaticResidual(
        prior_matrix=head.relation.prior_off_diagonal, num_labels=num_labels,
        seed=seed, epsilon=head.relation.epsilon,
    )
    head.relation_variant = RELATION_VARIANT
    model.model_id = MODEL_ID
    return model
