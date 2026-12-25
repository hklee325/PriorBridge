"""Element mean of the protocol's unchanged per-label asymmetric loss."""
from .losses import AsymmetricLossOfficial


class ASLMeanLoss(AsymmetricLossOfficial):
    def __init__(
        self, gamma_neg=4.0, gamma_pos=1.0, clip=0.05, eps=1e-8,
        disable_torch_grad_focal_loss=True,
    ):
        super().__init__(
            gamma_neg=gamma_neg, gamma_pos=gamma_pos, clip=clip, eps=eps,
            disable_torch_grad_focal_loss=disable_torch_grad_focal_loss,
            reduction="none",
        )

    def forward(self, logits, targets):
        if logits.ndim != 2 or logits.shape != targets.shape or logits.numel() == 0:
            raise ValueError("ASL-Mean needs matching nonempty [batch, labels] tensors")
        return super().forward(logits, targets).mean()
