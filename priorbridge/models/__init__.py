"""Registered architectures of the nine paper comparisons."""

import torch
from torch import nn
from torch.nn import functional
from torchvision.models import resnet50

from .strong_baselines import MLDecoderHead, MLGCNControlledHead
from .unified_relation_graph import UnifiedRelationGraphHead

MODEL_IDS = ('ml_decoder_resnet50_bce', 'mlgcn_resnet50_bce', 'msf_bce', 'priorbridge_v2_static_anchor_bce', 'resnet50_asl', 'resnet50_bce', 'unified_graph_dynamic_only_bce', 'unified_graph_identity_bce', 'unified_graph_prior_only_bce')


class ResNet50Features(nn.Module):
    def __init__(self, *, weights: str | None):
        super().__init__()
        network = resnet50(weights=weights)
        self.stem = nn.Sequential(
            network.conv1, network.bn1, network.relu, network.maxpool, network.layer1
        )
        self.c3 = network.layer2
        self.c4 = network.layer3
        self.c5 = network.layer4

    def forward(self, x):
        c2 = self.stem(x)
        c3 = self.c3(c2)
        c4 = self.c4(c3)
        c5 = self.c5(c4)
        return c3, c4, c5


class MSFEncoder(nn.Module):
    """C3/C4/C5 projection and fusion at C5 spatial resolution."""

    output_dim = 768

    def __init__(self, *, weights: str | None):
        super().__init__()
        self.features = ResNet50Features(weights=weights)
        self.p3 = nn.Conv2d(512, 256, 1)
        self.p4 = nn.Conv2d(1024, 256, 1)
        self.p5 = nn.Conv2d(2048, 256, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(768, self.output_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.output_dim),
            nn.GELU(),
        )

    def forward(self, x):
        c3, c4, c5 = self.features(x)
        size = c5.shape[-2:]
        parts = [
            functional.adaptive_avg_pool2d(self.p3(c3), size),
            functional.adaptive_avg_pool2d(self.p4(c4), size),
            self.p5(c5),
        ]
        return functional.adaptive_avg_pool2d(self.fuse(torch.cat(parts, 1)), 1).flatten(1)


class PaperModel(nn.Module):
    def __init__(
        self,
        model_id: str,
        *,
        num_labels: int,
        prior_matrix=None,
        weights=None,
        relation_variant: str | None = None,
        graph_dropout: float = 0.1,
        dynamic_score_clip: float = 10.0,
        alpha_limit: float = 1.0,
        alpha_regularization_coefficient: float = 0.0001,
        mlgcn_threshold: float = 0.4,
        mlgcn_hidden_dim: int = 1024,
        mlgcn_adjacency_scale: float = 0.25,
        decoder_num_groups: int = -1,
        decoder_embedding: int = 768,
        decoder_num_heads: int = 8,
        decoder_feedforward_dim: int = 2048,
        decoder_dropout: float = 0.1,
    ):
        super().__init__()
        if weights is not None:
            raise ValueError("The bound protocol uses random initialization")
        if model_id not in MODEL_IDS:
            raise KeyError(f"unknown model registry id: {model_id}")
        self.model_id = model_id
        self.dynamic_graph = None
        if model_id in {
            "resnet50_bce",
            "resnet50_asl",
            "mlgcn_resnet50_bce",
            "ml_decoder_resnet50_bce",
        }:
            self.encoder = ResNet50Features(weights=weights)
            if model_id in {"resnet50_bce", "resnet50_asl"}:
                self.classifier = nn.Linear(2048, num_labels)
            elif model_id == "mlgcn_resnet50_bce":
                self.classifier = MLGCNControlledHead(
                    num_labels=num_labels,
                    visual_dim=2048,
                    prior_matrix=prior_matrix,
                    threshold=mlgcn_threshold,
                    hidden_dim=mlgcn_hidden_dim,
                    adjacency_scale=mlgcn_adjacency_scale,
                )
            else:
                self.classifier = MLDecoderHead(
                    num_labels=num_labels,
                    input_dim=2048,
                    num_groups=decoder_num_groups,
                    decoder_embedding=decoder_embedding,
                    num_heads=decoder_num_heads,
                    feedforward_dim=decoder_feedforward_dim,
                    dropout=decoder_dropout,
                )
        else:
            self.encoder = MSFEncoder(weights=weights)
            if model_id == "msf_bce":
                self.classifier = nn.Linear(self.encoder.output_dim, num_labels)
            elif model_id in {
                "unified_graph_identity_bce",
                "unified_graph_prior_only_bce",
                "unified_graph_dynamic_only_bce",
                "priorbridge_v2_static_anchor_bce",
            }:
                default_variants = {
                    "unified_graph_identity_bce": "identity",
                    "unified_graph_prior_only_bce": "prior_only",
                    "unified_graph_dynamic_only_bce": "dynamic_only",
                    "priorbridge_v2_static_anchor_bce":
                        "static_anchor_dynamic_residual",
                }
                expected_variant = default_variants[model_id]
                selected_variant = relation_variant or expected_variant
                if selected_variant != expected_variant:
                    raise ValueError(
                        f"{model_id} requires relation_variant="
                        f"{expected_variant!r}"
                    )
                self.unified_graph = UnifiedRelationGraphHead(
                    self.encoder.output_dim,
                    num_labels,
                    prior_matrix,
                    relation_variant=selected_variant,
                    dropout=graph_dropout,
                    dynamic_score_clip=dynamic_score_clip,
                    alpha_limit=alpha_limit,
                    alpha_regularization_coefficient=(
                        alpha_regularization_coefficient
                    ),
                )
                self.dynamic_graph = self.unified_graph
                self.classifier = None
            else:  # guarded by registry, explicit for future additions
                raise KeyError(model_id)

    def forward(self, x, *, return_audit: bool = False):
        if self.model_id in {"resnet50_bce", "resnet50_asl"}:
            *_, c5 = self.encoder(x)
            logits = self.classifier(functional.adaptive_avg_pool2d(c5, 1).flatten(1))
            return (logits, {}) if return_audit else logits
        if self.model_id in {
            "mlgcn_resnet50_bce",
            "ml_decoder_resnet50_bce",
        }:
            *_, c5 = self.encoder(x)
            logits = self.classifier(c5)
            return (logits, {}) if return_audit else logits
        visual = self.encoder(x)
        if hasattr(self, "unified_graph"):
            logits, audit = self.unified_graph(
                visual, return_audit=True
            )
            return (logits, audit) if return_audit else logits
        logits = self.classifier(visual)
        return (logits, {}) if return_audit else logits


def build_model(model_id: str, *, num_labels=6, prior_matrix=None, weights=None, **kwargs):
    return PaperModel(model_id, num_labels=num_labels, prior_matrix=prior_matrix, weights=weights, **kwargs)
