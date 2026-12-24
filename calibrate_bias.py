# calibrate_bias.py
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import (
    CLASS_NAMES, FOREGROUND_CLASSES, IGNORE_INDEX, NUM_CLASSES,
    get_datasets, parse_image_size, processor_image_size,
)
from eval_model import find_latest_model_dir
from evaluation import load_trained_model, predict_logits
from utils import (
    iou_from_confusion, macro_prf_from_cm, make_run_dir, mean_iou,
)


def collect_logits(model, dataset, tta="none", batch_size=4, device=None, num_workers=0):
    """Coleta logits (float16 em CPU) e rótulos (uint8) de um split."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    logits_list, labels_list = [], []
    with torch.no_grad():
        for batch in loader:
            pv = batch["pixel_values"].to(device)
            logits = predict_logits(model, pv, tta=tta)
            labels = batch["labels"]
            if logits.shape[-2:] != labels.shape[-2:]:
                logits = F.interpolate(
                    logits, size=labels.shape[-2:], mode="bilinear", align_corners=False,
                )
            logits_list.append(logits.detach().cpu().to(torch.float16))
            labels_list.append(labels.detach().cpu().to(torch.uint8))
    return torch.cat(logits_list, dim=0), torch.cat(labels_list, dim=0)


def metrics_from_cm(cm):
    iou, present = iou_from_confusion(cm)
    precision, recall, f1 = macro_prf_from_cm(cm)
    return {
        "mean_iou": mean_iou(cm),
        "mean_iou_foreground": mean_iou(cm, classes=FOREGROUND_CLASSES),
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
    }


class BiasCalibrator:
    """Avalia mIoU foreground para diferentes vetores de bias por classe."""

    def __init__(
        self, logits, labels, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX,
        device=None, chunk_size=16, pixel_stride=1,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.logits = logits.to(self.device)
        self.labels = labels.to(self.device)
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.chunk_size = max(1, int(chunk_size))
        self.pixel_stride = max(1, int(pixel_stride))

    def zeros(self):
        return torch.zeros(self.num_classes, dtype=torch.float32)

    def _as_bias(self, bias):
        if bias is None:
            return torch.zeros(self.num_classes, dtype=torch.float32, device=self.device)
        return torch.as_tensor(bias, dtype=torch.float32, device=self.device)

    def confusion(self, bias=None, indices=None):
        bias = self._as_bias(bias).view(1, -1, 1, 1)
        if indices is None:
            indices = torch.arange(len(self.labels), dtype=torch.long)
        elif not torch.is_tensor(indices):
            indices = torch.as_tensor(indices, dtype=torch.long)
        indices = indices.to(self.device)
        cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        for start in range(0, len(indices), self.chunk_size):
            ids = indices[start:start + self.chunk_size]
            logits = self.logits[ids].float() + bias
            labels = self.labels[ids].long()
            if self.pixel_stride > 1:
                logits = logits[:, :, ::self.pixel_stride, ::self.pixel_stride]
                labels = labels[:, ::self.pixel_stride, ::self.pixel_stride]
            preds = logits.argmax(dim=1)
            valid = labels != self.ignore_index
            if valid.any():
                idx = (labels[valid] * self.num_classes + preds[valid]).cpu().numpy()
                counts = np.bincount(idx, minlength=self.num_classes * self.num_classes)
                cm += counts.reshape(self.num_classes, self.num_classes)
        return cm

    def score(self, cm):
        return mean_iou(cm, classes=FOREGROUND_CLASSES)


def fit_bias(
    calibrator, indices, max_abs_bias=1.5, step_sizes=(0.5, 0.25, 0.1),
    foreground_classes=FOREGROUND_CLASSES, verbose=True,
):
    """Coordinate ascent greedy no vetor de bias por classe (background fixo em 0)."""
    bias = calibrator.zeros()
    best_score = calibrator.score(calibrator.confusion(bias, indices))
    for step in step_sizes:
        improved = False
        for cls in foreground_classes:
            base = float(bias[cls])
            local_best = best_score
            local_val = base
            for cand in (base - step, base + step):
                if abs(cand) > max_abs_bias + 1e-9:
                    continue
                bias[cls] = float(cand)
                score = calibrator.score(calibrator.confusion(bias, indices))
                if score > local_best + 1e-6:
                    local_best = score
                    local_val = float(cand)
            bias[cls] = local_val
            if local_best > best_score + 1e-6:
                best_score = local_best
                improved = True
        if verbose:
            print(f"[fit_bias] step={step}: mIoU_fg={best_score:.5f} improved={improved}")
    return bias, best_score


def per_class_iou_dict(cm):
    iou, _ = iou_from_confusion(cm)
    return {CLASS_NAMES[i]: float(iou[i]) for i in range(len(CLASS_NAMES))}


def parse_args():
    p = argparse.ArgumentParser(
        description="Calibra bias aditivo por classe nos logits usando validação (maximiza mIoU foreground)"
    )
    p.add_argument("--model-dir", type=str, default=None)
    p.add_argument("--split", choices=["val", "validation"], default="val")
    p.add_argument("--tta", choices=["none", "hflip", "hvflip"], default="hflip")
    p.add_argument("--image-size", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--holdout", type=float, default=0.25)
    p.add_argument("--min-holdout-gain", type=float, default=0.0)
    p.add_argument("--refit-on-all", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--force", action="store_true")
    p.add_argument("--max-abs-bias", type=float, default=1.5)
    p.add_argument("--step-sizes", type=str, default="0.5,0.25,0.1")
    p.add_argument("--pixel-stride", type=int, default=1)
    p.add_argument("--chunk-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit-images", type=int, default=0)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--run-base", type=str, default="runs")
    return p.parse_args()


def main():
    args = parse_args()
    model_dir = args.model_dir or find_latest_model_dir()
    image_size = parse_image_size(args.image_size) if args.image_size else None
    model, processor, meta = load_trained_model(model_dir, image_size=image_size)
    _, val_ds, _, _ = get_datasets(processor=processor, aug="none")
    if args.limit_images and args.limit_images < len(val_ds):
        val_ds = val_ds.select(range(args.limit_images))

    print(f"[calib] modelo={model_dir} split=validation tta={args.tta} n={len(val_ds)}")
    logits, labels = collect_logits(
        model, val_ds, tta=args.tta, batch_size=args.batch_size, num_workers=0,
    )
    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[calib] logits coletados: shape={tuple(logits.shape)} dtype={logits.dtype}")

    calibrator = BiasCalibrator(
        logits, labels, chunk_size=args.chunk_size, pixel_stride=args.pixel_stride,
    )
    all_indices = np.arange(len(labels), dtype=np.int64)
    zeros = calibrator.zeros()
    cm_before = calibrator.confusion(zeros, all_indices)
    metrics_before = metrics_from_cm(cm_before)
    print(f"[calib] val mIoU_fg antes: {metrics_before['mean_iou_foreground']:.5f}")

    step_sizes = tuple(float(x) for x in args.step_sizes.split(",") if x.strip())
    n = len(labels)
    holdout_info = None
    bias_final = zeros

    if args.holdout and args.holdout > 0 and n > 2:
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(n)
        n_hold = max(1, min(n - 1, int(round(n * args.holdout))))
        check_indices = np.sort(perm[:n_hold])
        fit_indices = np.sort(perm[n_hold:])
        bias_fit, _ = fit_bias(
            calibrator, fit_indices, max_abs_bias=args.max_abs_bias,
            step_sizes=step_sizes,
        )
        cm_check_before = calibrator.confusion(zeros, check_indices)
        cm_check_after = calibrator.confusion(bias_fit, check_indices)
        m_check_before = metrics_from_cm(cm_check_before)
        m_check_after = metrics_from_cm(cm_check_after)
        gain_check = (
            m_check_after["mean_iou_foreground"] - m_check_before["mean_iou_foreground"]
        )
        holdout_info = {
            "fraction": float(args.holdout),
            "num_fit": int(len(fit_indices)),
            "num_holdout": int(len(check_indices)),
            "metrics_before": m_check_before,
            "metrics_after": m_check_after,
            "gain_mean_iou_foreground": float(gain_check),
        }
        print(
            f"[calib] holdout ({len(check_indices)} imgs) mIoU_fg: "
            f"{m_check_before['mean_iou_foreground']:.5f} -> "
            f"{m_check_after['mean_iou_foreground']:.5f} (ganho={gain_check:+.5f})"
        )
        if gain_check < args.min_holdout_gain and not args.force:
            print(
                "[calib] holdout nao melhorou o suficiente; bias NAO sera salvo "
                "(use --force ou --holdout 0 para refazer em toda a validacao)."
            )
            return
        if args.refit_on_all:
            bias_final, _ = fit_bias(
                calibrator, all_indices, max_abs_bias=args.max_abs_bias,
                step_sizes=step_sizes,
            )
        else:
            bias_final = bias_fit
    else:
        bias_final, _ = fit_bias(
            calibrator, all_indices, max_abs_bias=args.max_abs_bias,
            step_sizes=step_sizes,
        )

    cm_after = calibrator.confusion(bias_final, all_indices)
    metrics_after = metrics_from_cm(cm_after)
    print(
        f"[calib] val mIoU_fg depois: {metrics_after['mean_iou_foreground']:.5f} "
        f"(ganho={metrics_after['mean_iou_foreground'] - metrics_before['mean_iou_foreground']:+.5f})"
    )

    bias_list = [round(float(x), 5) for x in bias_final.tolist()]
    print("[calib] bias:", {CLASS_NAMES[i]: bias_list[i] for i in range(NUM_CLASSES)})

    if args.out:
        out_path = args.out if args.out.lower().endswith(".json") else os.path.join(args.out, "class_bias.json")
    else:
        out_path = os.path.join(make_run_dir(base=args.run_base, prefix="calib"), "class_bias.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    payload = {
        "model_dir": model_dir,
        "split": "validation",
        "tta": args.tta,
        "image_size": processor_image_size(processor),
        "num_samples": int(n),
        "class_names": CLASS_NAMES,
        "bias": bias_list,
        "holdout": holdout_info,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "per_class_iou_before": per_class_iou_dict(cm_before),
        "per_class_iou_after": per_class_iou_dict(cm_after),
        "config": {
            "holdout": args.holdout,
            "max_abs_bias": args.max_abs_bias,
            "step_sizes": list(step_sizes),
            "pixel_stride": args.pixel_stride,
            "seed": args.seed,
            "refit_on_all": bool(args.refit_on_all),
            "limit_images": args.limit_images,
        },
        "model_exp": meta.get("exp"),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[calib] salvo em {out_path}")
    print(
        "Use na avaliacao: python eval_model.py --class-bias "
        f"{out_path} --tta {args.tta}"
    )


if __name__ == "__main__":
    main()
