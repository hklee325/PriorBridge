"""Controlled multi-label comparison heads.

``MLGCNControlledHead`` follows the two-layer graph-classifier construction
from the public ML-GCN implementation, but uses fixed one-hot label features
because no CODEBRIM word embeddings exist in the upstream release.  It is a
controlled reimplementation, not an exact reproduction.

``MLDecoderHead`` is adapted from Alibaba-MIIL's MIT-licensed ML-Decoder head
at commit 8a9e984f671c9c30c98d2c45dfcaf4383381c254.  The adaptation removes the
zero-shot path and TorchScript helper while preserving the standard
multi-label forward computation.
"""

from __future__ import annotations

import math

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


class MLGCNControlledHead(nn.Module if torch is not None else object):
    """Generate label classifiers with the published two-layer GCN formula."""

    def __init__(
        self,
        *,
        num_labels: int,
        visual_dim: int,
        prior_matrix,
        threshold: float = 0.4,
        hidden_dim: int = 1024,
        adjacency_scale: float = 0.25,
    ) -> None:
        if torch is None:
            raise ImportError("PyTorch is required") from _IMPORT_ERROR
        super().__init__()
        if num_labels < 2 or visual_dim < 1 or hidden_dim < 1:
            raise ValueError("invalid ML-GCN dimensions")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0,1]")
        if adjacency_scale <= 0 or not math.isfinite(adjacency_scale):
            raise ValueError("adjacency_scale must be finite and positive")
        prior = torch.as_tensor(prior_matrix, dtype=torch.float32)
        if prior.shape != (num_labels, num_labels):
            raise ValueError("prior_matrix must have shape [C,C]")
        if not torch.isfinite(prior).all() or (prior < 0).any():
            raise ValueError("prior_matrix must be finite and nonnegative")

        # Effective behavior of ML-GCN util.gen_A followed by util.gen_adj.
        binary = (prior >= threshold).to(torch.float32)
        binary = binary * adjacency_scale / binary.sum(0, keepdim=True).clamp_min(1e-6)
        graph = binary + torch.eye(num_labels, dtype=torch.float32)
        degree = graph.sum(1).pow(-0.5)
        adjacency = (graph * degree[:, None]).transpose(0, 1) * degree[:, None]
        self.register_buffer("adjacency", adjacency)
        self.register_buffer(
            "label_features", torch.eye(num_labels, dtype=torch.float32)
        )
        self.gc1 = nn.Linear(num_labels, hidden_dim, bias=False)
        self.gc2 = nn.Linear(hidden_dim, visual_dim, bias=False)
        self.activation = nn.LeakyReLU(0.2)

    def forward(self, spatial_features):
        if spatial_features.ndim != 4:
            raise ValueError("spatial_features must have shape [B,D,H,W]")
        visual = functional.adaptive_max_pool2d(spatial_features, 1).flatten(1)
        nodes = torch.matmul(self.adjacency, self.gc1(self.label_features))
        nodes = self.activation(nodes)
        classifiers = torch.matmul(self.adjacency, self.gc2(nodes))
        return torch.matmul(visual, classifiers.transpose(0, 1))


class TransformerDecoderLayerOptimal(nn.Module if torch is not None else object):
    """ML-Decoder's one-cross-attention decoder layer."""

    def __init__(
        self,
        d_model: int,
        *,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        if torch is None:
            raise ImportError("PyTorch is required") from _IMPORT_ERROR
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, eps=1e-5)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-5)
        self.norm3 = nn.LayerNorm(d_model, eps=1e-5)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.multihead_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

    def forward(
        self,
        tgt,
        memory,
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
        tgt_is_causal: bool = False,
        memory_is_causal: bool = False,
    ):
        del tgt_mask, memory_mask, tgt_key_padding_mask
        del memory_key_padding_mask, tgt_is_causal, memory_is_causal
        tgt = self.norm1(tgt + self.dropout1(tgt))
        attended = self.multihead_attn(tgt, memory, memory)[0]
        tgt = self.norm2(tgt + self.dropout2(attended))
        feedforward = self.linear2(
            self.dropout(functional.relu(self.linear1(tgt), inplace=False))
        )
        return self.norm3(tgt + self.dropout3(feedforward))


class MLDecoderHead(nn.Module if torch is not None else object):
    """Standard non-ZSL ML-Decoder classification head."""

    def __init__(
        self,
        *,
        num_labels: int,
        input_dim: int,
        num_groups: int = -1,
        decoder_embedding: int = 768,
        num_heads: int = 8,
        feedforward_dim: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        if torch is None:
            raise ImportError("PyTorch is required") from _IMPORT_ERROR
        super().__init__()
        if num_labels < 2 or input_dim < 1 or decoder_embedding < 1:
            raise ValueError("invalid ML-Decoder dimensions")
        query_count = 100 if num_groups < 0 else num_groups
        query_count = min(query_count, num_labels)
        if query_count < 1:
            raise ValueError("num_groups must yield at least one query")
        if decoder_embedding % num_heads:
            raise ValueError("decoder_embedding must be divisible by num_heads")

        self.num_labels = num_labels
        self.query_count = query_count
        self.duplicate_factor = math.ceil(num_labels / query_count)
        self.input_projection = nn.Linear(input_dim, decoder_embedding)
        self.query_embed = nn.Embedding(query_count, decoder_embedding)
        self.query_embed.requires_grad_(False)
        layer = TransformerDecoderLayerOptimal(
            decoder_embedding,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
        )
        # The official architecture uses exactly one decoder layer. Calling it
        # directly also avoids coupling the frozen head to private attributes
        # that newer PyTorch TransformerDecoder wrappers inspect.
        self.decoder = layer
        self.group_weights = nn.Parameter(
            torch.empty(
                query_count, decoder_embedding, self.duplicate_factor
            )
        )
        self.bias = nn.Parameter(torch.zeros(num_labels))
        nn.init.xavier_normal_(self.group_weights)

    def forward(self, spatial_features):
        if spatial_features.ndim != 4:
            raise ValueError("spatial_features must have shape [B,D,H,W]")
        memory = spatial_features.flatten(2).transpose(1, 2)
        memory = functional.relu(self.input_projection(memory), inplace=True)
        batch = memory.shape[0]
        target = self.query_embed.weight.unsqueeze(1).expand(-1, batch, -1)
        decoded = self.decoder(target, memory.transpose(0, 1)).transpose(0, 1)
        grouped = torch.einsum("bqd,qdk->bqk", decoded, self.group_weights)
        logits = grouped.flatten(1)[:, : self.num_labels]
        return logits + self.bias


__all__ = ["MLDecoderHead", "MLGCNControlledHead"]
