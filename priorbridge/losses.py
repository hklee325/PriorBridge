"""ASL matching Alibaba-MIIL/ASL's multi-label reference formula.

Reference:
https://github.com/Alibaba-MIIL/ASL/blob/main/src/loss_functions/losses.py

`reduction="sum"` is numerically equivalent to the official `AsymmetricLoss`.
`mean_batch` divides that exact sum by batch size and must be recorded explicitly
if selected for an experiment.
"""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
except ImportError as error:  # pragma: no cover - exercised in no-torch audit env
    torch = None
    nn = object
    _IMPORT_ERROR = error
else:
    _IMPORT_ERROR = None


class AsymmetricLossOfficial(nn.Module if torch is not None else object):
    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 1.0,
        clip: float = 0.05,
        eps: float = 1e-8,
        disable_torch_grad_focal_loss: bool = True,
        reduction: str = "sum",
    ):
        if torch is None:
            raise ImportError("PyTorch is required for AsymmetricLossOfficial") from _IMPORT_ERROR
        super().__init__()
        if reduction not in {"sum", "mean_batch", "none"}:
            raise ValueError("reduction must be sum, mean_batch, or none")
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
        self.disable_torch_grad_focal_loss = disable_torch_grad_focal_loss
        self.reduction = reduction

    def forward(self, logits, targets):
        probabilities = torch.sigmoid(logits)
        xs_pos = probabilities
        xs_neg = 1.0 - probabilities
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        loss = targets * torch.log(xs_pos.clamp(min=self.eps))
        loss = loss + (1.0 - targets) * torch.log(xs_neg.clamp(min=self.eps))

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            context = torch.no_grad() if self.disable_torch_grad_focal_loss else _NullContext()
            with context:
                pt = xs_pos * targets + xs_neg * (1.0 - targets)
                gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
                weight = torch.pow(1.0 - pt, gamma)
            loss = loss * weight

        loss = -loss
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "mean_batch":
            return loss.sum() / logits.shape[0]
        return loss


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc_value, traceback):
        return False
