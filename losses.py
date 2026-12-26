# losses.py
import os

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Trainer

from utils import accumulate_confusion_torch


def _upsample_logits(logits, labels):
    if logits.shape[-2:] != labels.shape[-2:]:
        logits = F.interpolate(
            logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
        )
    return logits


def _prep_weight(weight, logits):
    if weight is None:
        return None
    if not torch.is_tensor(weight):
        weight = torch.tensor(weight, dtype=torch.float32)
    return weight.to(device=logits.device, dtype=logits.dtype)


def weighted_ce(logits, labels, weight=None, ignore_index=255, label_smoothing=0.0):
    logits = _upsample_logits(logits, labels)
    return F.cross_entropy(
        logits,
        labels,
        weight=_prep_weight(weight, logits),
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
    )


def focal_loss(logits, labels, weight=None, gamma=2.0, ignore_index=255):
    logits = _upsample_logits(logits, labels)
    valid = labels != ignore_index
    if not valid.any():
        return logits.sum() * 0.0
    log_probs = F.log_softmax(logits, dim=1)
    target = labels.clone()
    target[~valid] = 0
    log_pt = log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
    pt = log_pt.exp()
    loss = -((1.0 - pt) ** gamma) * log_pt
    loss = loss[valid]
    weight_t = _prep_weight(weight, logits)
    if weight_t is not None:
        w = weight_t[target][valid]
        return (loss * w).sum() / w.sum().clamp_min(1e-8)
    return loss.mean()


def dice_loss(logits, labels, num_classes=11, ignore_index=255, smooth=1.0):
    logits = _upsample_logits(logits, labels)
    valid = labels != ignore_index
    if not valid.any():
        return logits.sum() * 0.0
    probs = F.softmax(logits, dim=1)
    target = labels.clone()
    target[~valid] = 0
    one_hot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
    mask = valid.unsqueeze(1).float()
    probs = probs * mask
    one_hot = one_hot * mask
    dims = (0, 2, 3)
    intersection = (probs * one_hot).sum(dim=dims)
    cardinality = probs.sum(dim=dims) + one_hot.sum(dim=dims)
    dice = (2.0 * intersection + smooth) / (cardinality + smooth)
    present = one_hot.sum(dim=dims) > 0
    if present.any():
        return 1.0 - dice[present].mean()
    return 1.0 - dice.mean()


def build_loss(
    name="ce",
    num_classes=11,
    ignore_index=255,
    weight=None,
    gamma=2.0,
    dice_weight=0.5,
    label_smoothing=0.0,
):
    """Retorna callable(logits, labels) -> loss escalar."""
    name = (name or "ce").lower()

    def loss_fn(logits, labels):
        if name == "ce":
            return weighted_ce(logits, labels, None, ignore_index, label_smoothing)
        if name == "weighted_ce":
            return weighted_ce(logits, labels, weight, ignore_index, label_smoothing)
        if name == "focal":
            return focal_loss(logits, labels, None, gamma, ignore_index)
        if name == "weighted_focal":
            return focal_loss(logits, labels, weight, gamma, ignore_index)
        if name == "ce_dice":
            ce = weighted_ce(logits, labels, None, ignore_index, label_smoothing)
            dice = dice_loss(logits, labels, num_classes, ignore_index)
            return ce + dice_weight * dice
        if name == "weighted_ce_dice":
            ce = weighted_ce(logits, labels, weight, ignore_index, label_smoothing)
            dice = dice_loss(logits, labels, num_classes, ignore_index)
            return ce + dice_weight * dice
        if name == "weighted_focal_dice":
            fl = focal_loss(logits, labels, weight, gamma, ignore_index)
            dice = dice_loss(logits, labels, num_classes, ignore_index)
            return fl + dice_weight * dice
        raise ValueError(f"loss desconhecida: {name}")

    return loss_fn


class SegTrainer(Trainer):
    """Trainer com compute_loss customizado para segmentação."""

    def __init__(
        self, *args, loss_fn=None, collect_train_metrics=False,
        num_classes=11, ignore_index=255, **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.loss_fn = loss_fn
        # Garante que o Trainer divida a loss por gradient_accumulation_steps
        # (o Segformer aceita **kwargs e o Trainer assumiria loss já normalizada).
        self.model_accepts_loss_kwargs = False
        if hasattr(self, "loss_is_scaled_for_ga"):
            self.loss_is_scaled_for_ga = False
        self.collect_train_metrics = collect_train_metrics
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self._train_cm = None
        self._train_loss_sum = 0.0
        self._train_valid_pixels = 0

    def reset_train_metrics(self):
        self._train_cm = torch.zeros(
            (self.num_classes, self.num_classes), dtype=torch.int64
        )
        self._train_loss_sum = 0.0
        self._train_valid_pixels = 0

    def get_train_metrics(self):
        cm = self._train_cm if self._train_cm is not None else torch.zeros(
            (self.num_classes, self.num_classes), dtype=torch.int64
        )
        loss = (
            self._train_loss_sum / self._train_valid_pixels
            if self._train_valid_pixels > 0 else None
        )
        return {"loss": loss, "cm": cm.cpu().numpy()}

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if self.loss_fn is None:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = self.loss_fn(outputs.logits, labels)
        if self.collect_train_metrics and model.training:
            if self._train_cm is None:
                self.reset_train_metrics()
            self._train_cm = accumulate_confusion_torch(
                self._train_cm, outputs.logits.detach(), labels.detach(),
                num_classes=self.num_classes, ignore_index=self.ignore_index,
            )
            valid = int((labels != self.ignore_index).sum().item())
            if valid > 0:
                self._train_loss_sum += float(loss.detach()) * valid
                self._train_valid_pixels += valid
        return (loss, outputs) if return_outputs else loss

    def _load_best_model(self):
        best_ckpt = self.state.best_model_checkpoint
        if not best_ckpt or not os.path.isdir(best_ckpt):
            return super()._load_best_model()
        try:
            # from_pretrained converte a nomenclatura legada do checkpoint
            # para a nomenclatura atual do modelo (Trainer.load_state_dict não).
            from transformers import SegformerForSemanticSegmentation

            loaded = SegformerForSemanticSegmentation.from_pretrained(best_ckpt)
            self.model.load_state_dict(loaded.state_dict())
        except Exception:
            return super()._load_best_model()
