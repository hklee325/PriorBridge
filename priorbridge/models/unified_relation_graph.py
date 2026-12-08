"""The common graph classifier and the four reported relation operators."""

from __future__ import annotations

import math
from dataclasses import dataclass

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as functional
except ImportError as error:  # pragma: no cover
    torch = None
    nn = object
    functional = None
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None


def _validate_prior(prior_matrix, num_labels: int):
    prior = torch.as_tensor(prior_matrix, dtype=torch.float32)
    if prior.shape != (num_labels, num_labels):
        raise ValueError("prior_matrix must have shape [C,C]")
    if not torch.isfinite(prior).all() or (prior < 0).any():
        raise ValueError("prior_matrix must be finite and nonnegative")
    off_diagonal = prior.clone()
    off_diagonal.fill_diagonal_(0.0)
    return off_diagonal


def _row_normalize_nonnegative(adjacency, epsilon: float):
    finite = torch.isfinite(adjacency)
    if not bool(finite.all()):
        raise FloatingPointError("adjacency contains NaN or Inf")
    adjacency = functional.relu(adjacency)
    denominator = adjacency.sum(dim=-1, keepdim=True).clamp_min(epsilon)
    return adjacency / denominator


def _identity(batch: int, num_labels: int, reference):
    return torch.eye(
        num_labels, dtype=reference.dtype, device=reference.device
    )[None, :, :].expand(batch, -1, -1)


class RelationOperator(nn.Module if torch is not None else object):
    """Relation-only component shared by the unified graph-head skeleton."""

    VARIANTS = {
        "identity",
        "prior_only",
        "dynamic_only",
        "static_anchor_dynamic_residual",
    }

    def __init__(
        self,
        *,
        variant: str,
        visual_dim: int,
        node_dim: int,
        num_labels: int,
        prior_matrix,
        hidden_dim: int = 128,
        epsilon: float = 1e-6,
        dynamic_score_clip: float = 10.0,
        alpha_limit: float = 1.0,
    ):
        if torch is None:
            raise ImportError("PyTorch is required") from _IMPORT_ERROR
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"unknown relation variant: {variant}")
        if dynamic_score_clip <= 0 or not math.isfinite(dynamic_score_clip):
            raise ValueError("dynamic_score_clip must be positive and finite")
        if alpha_limit <= 0 or not math.isfinite(alpha_limit):
            raise ValueError("alpha_limit must be positive and finite")
        self.variant = variant
        self.num_labels = int(num_labels)
        self.epsilon = float(epsilon)
        self.dynamic_score_clip = float(dynamic_score_clip)
        self.alpha_limit = float(alpha_limit)
        self.register_buffer(
            "prior_off_diagonal",
            _validate_prior(prior_matrix, num_labels),
        )

        self.uses_dynamic_scores = variant in {
            "dynamic_only",
                "static_anchor_dynamic_residual",
        }
        if self.uses_dynamic_scores:
            self.visual_projection = nn.Linear(visual_dim, hidden_dim)
            self.label_projection = nn.Linear(
                node_dim, hidden_dim, bias=False
            )
            self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)

        if variant == "static_anchor_dynamic_residual":
            # The learnable scalar itself is exactly zero. The bounded
            # effective value keeps later optimization numerically controlled.
            self.alpha = nn.Parameter(torch.zeros(()))

    def static_adjacency(self, *, batch: int, reference):
        identity = _identity(batch, self.num_labels, reference)
        prior = self.prior_off_diagonal.to(
            dtype=reference.dtype, device=reference.device
        )[None, :, :]
        return _row_normalize_nonnegative(
            identity + prior, self.epsilon
        )

    def _scores(self, visual_features, label_embeddings):
        label_context = self.label_projection(label_embeddings)[None, :, :]
        visual_context = self.visual_projection(visual_features)[:, None, :]
        hidden = torch.tanh(label_context + visual_context)
        query = self.query(hidden)
        key = self.key(hidden)
        raw = torch.bmm(query, key.transpose(1, 2)) / math.sqrt(
            query.shape[-1]
        )
        return torch.clamp(
            raw, -self.dynamic_score_clip, self.dynamic_score_clip
        )

    def effective_alpha(self):
        if self.variant != "static_anchor_dynamic_residual":
            return None
        return self.alpha_limit * torch.tanh(self.alpha)

    def alpha_regularization(self, coefficient: float):
        if self.variant != "static_anchor_dynamic_residual":
            reference = self.prior_off_diagonal
            return reference.new_zeros(())
        return float(coefficient) * self.effective_alpha().square()

    def forward(self, visual_features, label_embeddings):
        if visual_features.ndim != 2:
            raise ValueError("visual_features must have shape [B,D]")
        if (
            label_embeddings.ndim != 2
            or label_embeddings.shape[0] != self.num_labels
        ):
            raise ValueError("label_embeddings must have shape [C,E]")
        batch = int(visual_features.shape[0])
        identity = _identity(
            batch, self.num_labels, visual_features
        )
        prior = self.prior_off_diagonal.to(
            dtype=visual_features.dtype, device=visual_features.device
        )[None, :, :]
        scores = None
        dynamic_delta = None
        gate = None
        effective_alpha = None

        if self.variant == "identity":
            unnormalized = identity
        elif self.variant == "prior_only":
            unnormalized = identity + prior
        elif self.variant == "dynamic_only":
            scores = self._scores(visual_features, label_embeddings)
            dynamic_delta = torch.tanh(scores)
            dynamic_delta = dynamic_delta - torch.diag_embed(
                torch.diagonal(dynamic_delta, dim1=-2, dim2=-1)
            )
            unnormalized = identity + dynamic_delta
        else:
            scores = self._scores(visual_features, label_embeddings)
            dynamic_delta = torch.tanh(scores)
            dynamic_delta = dynamic_delta - torch.diag_embed(
                torch.diagonal(dynamic_delta, dim1=-2, dim2=-1)
            )
            effective_alpha = self.effective_alpha()
            unnormalized = (
                identity + prior + effective_alpha * dynamic_delta
            )

        adjacency = _row_normalize_nonnegative(
            unnormalized, self.epsilon
        )
        static = self.static_adjacency(
            batch=batch, reference=visual_features
        )
        return adjacency, {
            "adjacency": adjacency,
            "static_adjacency": static,
            "prior_off_diagonal": self.prior_off_diagonal,
            "dynamic_scores": scores,
            "dynamic_delta": dynamic_delta,
            "gate": gate,
            "alpha": effective_alpha,
            "alpha_raw": getattr(self, "alpha", None),
        }


@dataclass(frozen=True)
class ParameterReport:
    total: int
    trainable: int
    relation_specific: int
    non_relation_state_keys: tuple[str, ...]
    relation_state_keys: tuple[str, ...]
    unused_forward_parameters: tuple[str, ...]
    flops_per_sample_computable: int
    flops_scope: str


class UnifiedRelationGraphHead(nn.Module if torch is not None else object):
    """One classifier skeleton whose only varying component is relation."""

    def __init__(
        self,
        visual_dim: int,
        num_labels: int,
        prior_matrix,
        *,
        relation_variant: str,
        node_dim: int = 256,
        relation_hidden_dim: int = 128,
        dropout: float = 0.1,
        epsilon: float = 1e-6,
        dynamic_score_clip: float = 10.0,
        alpha_limit: float = 1.0,
        alpha_regularization_coefficient: float = 0.0,
    ):
        if torch is None:
            raise ImportError("PyTorch is required") from _IMPORT_ERROR
        super().__init__()
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        self.visual_dim = int(visual_dim)
        self.num_labels = int(num_labels)
        self.node_dim = int(node_dim)
        self.relation_variant = relation_variant
        self.alpha_regularization_coefficient = float(
            alpha_regularization_coefficient
        )

        # These are the invariant, non-relation components.
        self.label_embeddings = nn.Parameter(
            torch.empty(num_labels, node_dim)
        )
        nn.init.xavier_uniform_(self.label_embeddings)
        self.node_message = nn.Linear(node_dim, node_dim, bias=False)
        self.visual_context = nn.Linear(visual_dim, node_dim)
        self.normalization = nn.LayerNorm(node_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(node_dim, 1)

        self.relation = RelationOperator(
            variant=relation_variant,
            visual_dim=visual_dim,
            node_dim=node_dim,
            num_labels=num_labels,
            prior_matrix=prior_matrix,
            hidden_dim=relation_hidden_dim,
            epsilon=epsilon,
            dynamic_score_clip=dynamic_score_clip,
            alpha_limit=alpha_limit,
        )

    def forward(self, visual_features, *, return_audit: bool = False):
        adjacency, audit = self.relation(
            visual_features, self.label_embeddings
        )
        batch = visual_features.shape[0]
        nodes = self.label_embeddings[None, :, :].expand(batch, -1, -1)
        messages = torch.bmm(
            adjacency, self.node_message(nodes)
        )
        context = self.visual_context(visual_features)[:, None, :]
        updated = self.normalization(nodes + messages + context)
        logits = self.classifier(
            self.dropout(self.activation(updated))
        ).squeeze(-1)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("unified graph logits contain NaN or Inf")
        return (logits, audit) if return_audit else logits

    def graph_regularization(self, coefficient: float | None = None):
        active = (
            self.alpha_regularization_coefficient
            if coefficient is None
            else float(coefficient)
        )
        return self.relation.alpha_regularization(active)

    def gradient_audit(self, *, learning_rate: float) -> dict:
        """Summarize already-computed gradients without another forward pass."""
        if learning_rate < 0 or not math.isfinite(learning_rate):
            raise ValueError("learning_rate must be finite and nonnegative")
        rows = []
        for name, parameter in self.relation.named_parameters():
            gradient = parameter.grad
            if gradient is None:
                rows.append(
                    {
                        "name": name,
                        "parameter_norm": float(
                            parameter.detach().norm().item()
                        ),
                        "gradient_norm": None,
                        "nonzero_gradient_fraction": 0.0,
                        "below_float32_update_fraction": 1.0,
                    }
                )
                continue
            detached_parameter = parameter.detach()
            detached_gradient = gradient.detach()
            update = detached_gradient.abs() * float(learning_rate)
            effective_scale = (
                torch.finfo(detached_parameter.dtype).eps
                * detached_parameter.abs().clamp_min(1.0)
            )
            rows.append(
                {
                    "name": name,
                    "parameter_norm": float(
                        detached_parameter.norm().item()
                    ),
                    "gradient_norm": float(
                        detached_gradient.norm().item()
                    ),
                    "nonzero_gradient_fraction": float(
                        (detached_gradient != 0)
                        .to(torch.float32)
                        .mean()
                        .item()
                    ),
                    "below_float32_update_fraction": float(
                        (update < effective_scale)
                        .to(torch.float32)
                        .mean()
                        .item()
                    ),
                }
            )
        by_name = {row["name"]: row for row in rows}
        return {
            "learning_rate": float(learning_rate),
            "relation_parameters": rows,
            "alpha_gradient_norm": (
                by_name.get("alpha", {}).get("gradient_norm")
            ),
            "query_gradient_norm": (
                by_name.get("query.weight", {}).get("gradient_norm")
            ),
            "key_gradient_norm": (
                by_name.get("key.weight", {}).get("gradient_norm")
            ),
        }

    def non_relation_state_keys(self):
        return tuple(
            key for key in self.state_dict() if not key.startswith("relation.")
        )

    def relation_state_keys(self):
        return tuple(
            key for key in self.state_dict() if key.startswith("relation.")
        )

    def parameter_report(self) -> ParameterReport:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
        relation_specific = sum(
            parameter.numel()
            for parameter in self.relation.parameters()
            if parameter.requires_grad
        )
        c, d = self.num_labels, self.node_dim
        common_flops = c * c * d + c * d
        relation_flops = 0
        if self.relation.uses_dynamic_scores:
            h = self.relation.query.out_features
            relation_flops = (
                self.visual_dim * h
                + c * d * h
                + 2 * c * h * h
                + c * c * h
            )
        return ParameterReport(
            total=total,
            trainable=trainable,
            relation_specific=relation_specific,
            non_relation_state_keys=self.non_relation_state_keys(),
            relation_state_keys=self.relation_state_keys(),
            unused_forward_parameters=(),
            flops_per_sample_computable=common_flops + relation_flops,
            flops_scope=(
                "relation projections, QK product, graph message product, "
                "and scalar classification only; encoder and elementwise "
                "operations excluded"
            ),
        )


__all__ = [
    "ParameterReport",
    "RelationOperator",
    "UnifiedRelationGraphHead",
]
