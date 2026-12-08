"""Numerical training choices shared by all 45 bound model/seed combinations."""
import json
import math
from pathlib import Path

from torch import nn

from .data import CLASS_ORDER, CONFIG_DIR
from .models import MODEL_IDS, build_model
from .losses import AsymmetricLossOfficial


def configuration(path=None):
    source = Path(path) if path is not None else CONFIG_DIR / "protocol_a.json"
    cfg = json.loads(source.read_text(encoding="utf-8-sig"))
    if cfg["class_order"] != CLASS_ORDER:
        raise ValueError("Protocol A requires the documented six labels in their original order")
    if set(cfg["model_ids"]) != set(MODEL_IDS) or cfg["seeds"] != [43, 44, 45, 46, 47]:
        raise ValueError("The paper protocol must bind nine models and the five reported seeds")
    return cfg


def construct(model_id, prior, cfg):
    graph = cfg["unified_graph"]
    args = {}
    if model_id in graph["relation_variant_by_model"]:
        args = dict(relation_variant=graph["relation_variant_by_model"][model_id],
                    graph_dropout=graph["dropout"], dynamic_score_clip=graph["dynamic_score_clip"],
                    alpha_limit=graph["alpha_limit"],
                    alpha_regularization_coefficient=graph["alpha_regularization_coefficient"])
    if model_id == "mlgcn_resnet50_bce":
        args = {"mlgcn_" + k: v for k, v in cfg["mlgcn"].items()}
    if model_id == "ml_decoder_resnet50_bce":
        args = {"decoder_" + k: v for k, v in cfg["ml_decoder"].items() if k != "decoder_embedding"}
        args["decoder_embedding"] = cfg["ml_decoder"]["decoder_embedding"]
    return build_model(model_id, num_labels=6, prior_matrix=prior, weights=None, **args)


def initialize(model):
    for layer in model.modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            nn.init.kaiming_normal_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)) and layer.affine:
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)


def criterion(model_id):
    if model_id == "resnet50_asl":
        return AsymmetricLossOfficial(gamma_neg=4, gamma_pos=1, clip=0.05,
                                      disable_torch_grad_focal_loss=True, reduction="mean_batch")
    return nn.BCEWithLogitsLoss()


class BatchCosineRestarts:
    """One-based batch phase, floor denominator and post-calculation boundary restart."""
    def __init__(self, effective_size, batch_size, parameters):
        self.denominator = effective_size // batch_size
        if self.denominator < 1:
            raise ValueError("At least one full training batch is required")
        self.period = parameters["first_cycle_epochs"]
        self.multiplier = parameters["cycle_multiplier"]
        self.high = parameters["max_learning_rate"]
        self.low = parameters["min_learning_rate"]
        self.epoch = 0

    def step(self, optimizer, batch_number):
        phase = self.epoch + (1.0 / self.denominator) * batch_number
        rate = self.low + 0.5 * (self.high - self.low) * (1.0 + math.cos((phase / float(self.period)) * math.pi))
        for group in optimizer.param_groups:
            group["lr"] = rate
        if self.epoch > 0 and self.epoch % self.period == 0:
            self.period *= self.multiplier
            self.epoch = 0

    def finish_epoch(self):
        self.epoch += 1
