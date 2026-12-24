# evaluation.py
import glob
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import (
    CLASS_NAMES, FOREGROUND_CLASSES, IGNORE_INDEX, NUM_CLASSES,
    load_saved_processor, processor_image_size,
)
from utils import (
    compute_confusion_and_metrics, confusion_counts, format_duration, macro_prf_from_cm,
    mean_iou, save_confusion_matrix, save_per_class_metrics, save_config,
)


def load_trained_model(model_dir, image_size=None, fallback_model=None):
    """Carrega modelo SegFormer (diretório HF) ou CNN smp (config.json + model.pt)."""
    meta = {}
    cfg_path = os.path.join(model_dir, "config.json")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}
    train_meta = {}
    train_cfg_path = os.path.join(model_dir, "train_config.json")
    if os.path.exists(train_cfg_path):
        try:
            with open(train_cfg_path, encoding="utf-8") as f:
                train_meta = json.load(f)
        except Exception:
            train_meta = {}

    is_cnn = meta.get("arch") in ("unet", "deeplabv3plus") or (
        os.path.exists(os.path.join(model_dir, "model.pt"))
        and not os.path.exists(os.path.join(model_dir, "model.safetensors"))
    )
    if is_cnn:
        import segmentation_models_pytorch as smp

        arch = meta.get("arch", "unet")
        encoder = meta.get("encoder", "mobilenet_v2")
        if arch == "deeplabv3plus":
            model = smp.DeepLabV3Plus(
                encoder_name=encoder, encoder_weights=None,
                in_channels=3, classes=NUM_CLASSES,
            )
        else:
            model = smp.Unet(
                encoder_name=encoder, encoder_weights=None,
                in_channels=3, classes=NUM_CLASSES,
            )
        state = torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu")
        model.load_state_dict(state)
    else:
        from transformers import SegformerForSemanticSegmentation

        model = SegformerForSemanticSegmentation.from_pretrained(model_dir)

    # image_size só deve ser override explícito ou dict (no config do SegFormer
    # o campo "image_size" é um int legado e não representa a resolução de entrada).
    size_override = image_size or (
        train_meta.get("image_size") if isinstance(train_meta.get("image_size"), dict)
        else meta.get("image_size") if isinstance(meta.get("image_size"), dict) else None
    )
    processor = load_saved_processor(model_dir, image_size=size_override)
    if train_meta:
        meta["train_config"] = train_meta
        if train_meta.get("exp"):
            meta["exp"] = train_meta["exp"]
    meta["image_size"] = processor_image_size(processor)
    return model, processor, meta


def forward_logits(model, pixel_values):
    """Suporta SegFormer (output.logits) e modelos smp (logits diretos)."""
    try:
        out = model(pixel_values=pixel_values)
    except TypeError:
        out = model(pixel_values)
    return out.logits if hasattr(out, "logits") else out


def _to_class_bias(class_bias, logits):
    if class_bias is None:
        return None
    bias = class_bias if torch.is_tensor(class_bias) else torch.tensor(class_bias)
    bias = bias.to(device=logits.device, dtype=logits.dtype).flatten()
    if bias.numel() != logits.shape[1]:
        raise ValueError(
            f"class_bias com {bias.numel()} classes, esperado {logits.shape[1]}"
        )
    return bias.view(1, -1, 1, 1)


def predict_logits(model, pixel_values, tta="none", class_bias=None):
    outputs = [forward_logits(model, pixel_values)]
    if tta in ("hflip", "hvflip"):
        outputs.append(forward_logits(model, torch.flip(pixel_values, dims=[3])).flip(dims=[3]))
    if tta == "hvflip":
        outputs.append(forward_logits(model, torch.flip(pixel_values, dims=[2])).flip(dims=[2]))
        outputs.append(forward_logits(model, torch.flip(pixel_values, dims=[2, 3])).flip(dims=[2, 3]))
    logits = outputs[0] if len(outputs) == 1 else sum(outputs) / len(outputs)
    bias = _to_class_bias(class_bias, logits)
    if bias is not None:
        logits = logits + bias
    return logits


def evaluate_dataset(
    model, dataset, tta="none", batch_size=4, device=None, num_workers=0, class_bias=None,
):
    """Inferência em um split (val/test); retorna métricas, matriz e predições."""
    eval_start = time.perf_counter()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            pv = batch["pixel_values"].to(device)
            logits = predict_logits(model, pv, tta=tta, class_bias=class_bias)
            all_logits.append(logits.float().cpu())
            all_labels.append(batch["labels"].cpu().numpy())
    logits = torch.cat(all_logits, dim=0)
    labels = np.concatenate(all_labels, axis=0)

    preds = []
    for i in range(len(labels)):
        up = F.interpolate(
            logits[i:i + 1], size=labels[i].shape[-2:], mode="bilinear", align_corners=False
        )
        preds.append(up.argmax(dim=1)[0].numpy())

    cm, precision, recall, f1, ious, support = compute_confusion_and_metrics(
        preds, labels, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX
    )
    row = cm.sum(axis=1).astype(np.float64)
    acc = np.divide(np.diag(cm), row, out=np.zeros_like(row), where=row > 0)
    macro_precision, macro_recall, macro_f1 = macro_prf_from_cm(cm)
    metrics = {
        "mean_iou": mean_iou(cm),
        "mean_iou_foreground": mean_iou(cm, classes=FOREGROUND_CLASSES),
        "mean_accuracy": float(acc[row > 0].mean()) if (row > 0).any() else 0.0,
        "pixel_accuracy": float(np.trace(cm) / cm.sum()) if cm.sum() > 0 else 0.0,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "num_samples": int(len(labels)),
    }
    per_image_iou = [
        mean_iou(
            confusion_counts([p], [g], num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX),
            classes=FOREGROUND_CLASSES,
        )
        for p, g in zip(preds, labels)
    ]
    metrics["eval_time_s"] = float(time.perf_counter() - eval_start)
    return {
        "metrics": metrics, "cm": cm, "precision": precision, "recall": recall,
        "f1": f1, "ious": ious, "support": support, "preds": preds,
        "labels": labels, "per_image_iou": per_image_iou,
    }


def print_metrics_table(results):
    precision = results["precision"]
    recall = results["recall"]
    f1 = results["f1"]
    ious = results["ious"]
    support = results["support"]
    print(f"\n{'classe':<20}{'IoU':>8}{'F1':>8}{'precisão':>10}{'recall':>8}{'suporte':>10}")
    for i, name in enumerate(CLASS_NAMES):
        print(
            f"{name:<20}{ious[i]:>8.3f}{f1[i]:>8.3f}{precision[i]:>10.3f}"
            f"{recall[i]:>8.3f}{support[i]:>10d}"
        )
    m = results["metrics"]
    print(f"\nmIoU (todas as classes presentes): {m['mean_iou']:.4f}")
    print(f"mIoU (foreground, sem background):  {m['mean_iou_foreground']:.4f}")
    print(f"pixel accuracy: {m['pixel_accuracy']:.4f} | mean accuracy: {m['mean_accuracy']:.4f}")
    if m.get("eval_time_s") is not None:
        print(f"tempo de avaliação: {format_duration(m['eval_time_s'])}")


def resolve_sample_seed(mode, seed=None):
    if mode in ("random", "mixed") and seed is None:
        return int(np.random.SeedSequence().entropy % (2**32))
    return seed


def _select_sample_indices(per_image_iou, k, mode="mixed", seed=None):
    n_total = len(per_image_iou)
    k = max(0, min(int(k), n_total))
    if k == 0:
        return [], seed
    order = np.argsort(np.asarray(per_image_iou), kind="stable")
    selected = []
    used = set()
    rng_seed = resolve_sample_seed(mode, seed)
    rng = np.random.default_rng(int(rng_seed)) if mode in ("random", "mixed") else None

    if mode == "best_worst":
        n_worst = max(1, (k + 1) // 2)
        n_best = k - n_worst
        for i in order[:n_worst]:
            idx = int(i)
            if idx not in used:
                selected.append((idx, "worst"))
                used.add(idx)
        if n_best:
            for i in order[n_total - n_best:]:
                idx = int(i)
                if idx not in used:
                    selected.append((idx, "best"))
                    used.add(idx)
    elif mode == "random":
        for i in rng.choice(n_total, size=k, replace=False):
            selected.append((int(i), "random"))
    elif mode == "mixed":
        worst_idx = int(order[0])
        selected.append((worst_idx, "worst"))
        used.add(worst_idx)
        if k >= 2:
            best_idx = int(order[-1])
            if best_idx not in used:
                selected.append((best_idx, "best"))
                used.add(best_idx)
        remaining = [i for i in range(n_total) if i not in used]
        n_rand = max(0, k - len(selected))
        if n_rand and remaining:
            chosen = rng.choice(np.asarray(remaining), size=min(n_rand, len(remaining)), replace=False)
            for i in chosen:
                selected.append((int(i), "random"))
    else:
        raise ValueError(f"samples mode inválido: {mode!r}")
    return selected[:k], rng_seed


def save_sample_figures(results, dataset, processor, out_dir, k=5, mode="mixed", seed=None):
    samples_dir = os.path.join(out_dir, "samples")
    os.makedirs(samples_dir, exist_ok=True)
    # Remove figuras de avaliações anteriores no mesmo diretório (ex.: pasta
    # "test" de um treino reutilizada por vários eval_model).
    for path in glob.glob(os.path.join(samples_dir, "sample_*.png")):
        try:
            os.remove(path)
        except OSError:
            pass

    per_image_iou = np.asarray(results["per_image_iou"])
    selected, used_seed = _select_sample_indices(per_image_iou, k, mode=mode, seed=seed)
    mean = np.array(processor.image_mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(processor.image_std, dtype=np.float32).reshape(1, 1, 3)
    vmax = NUM_CLASSES - 1
    sample_info = []
    for i, reason in selected:
        sample = dataset[i]
        pixel_values = sample["pixel_values"]
        img = np.clip(pixel_values.permute(1, 2, 0).numpy() * std + mean, 0.0, 1.0)
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(img)
        axes[0].set_title("Imagem")
        axes[0].axis("off")
        axes[1].imshow(results["labels"][i], cmap="tab20", vmin=0, vmax=vmax)
        axes[1].set_title("Ground Truth")
        axes[1].axis("off")
        axes[2].imshow(results["preds"][i], cmap="tab20", vmin=0, vmax=vmax)
        axes[2].set_title(f"Predição (IoU fg = {per_image_iou[i]:.2f})")
        axes[2].axis("off")
        filename = f"sample_{i}_iou_{per_image_iou[i]:.2f}.png"
        plt.tight_layout()
        plt.savefig(os.path.join(samples_dir, filename), dpi=150)
        plt.close()
        sample_info.append({
            "index": int(i),
            "reason": reason,
            "per_image_iou_foreground": float(per_image_iou[i]),
            "file": filename,
        })
    metadata = {
        "mode": mode,
        "requested_k": int(k),
        "selected_k": len(sample_info),
        "n_total": int(len(per_image_iou)),
        "seed": used_seed,
        "selected": sample_info,
    }
    with open(os.path.join(samples_dir, "samples.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    return metadata


def save_evaluation(
    out_dir, results, config=None, dataset=None, processor=None, save_samples=0,
    sample_mode="mixed", sample_seed=None,
):
    os.makedirs(out_dir, exist_ok=True)
    if config is not None:
        save_config(out_dir, config)
    save_confusion_matrix(out_dir, results["cm"], class_names=CLASS_NAMES)
    save_per_class_metrics(
        out_dir, results["precision"], results["recall"], results["f1"],
        results["ious"], results["support"], class_names=CLASS_NAMES,
    )
    samples_meta = None
    if save_samples and dataset is not None and processor is not None:
        samples_meta = save_sample_figures(
            results, dataset, processor, out_dir, k=save_samples,
            mode=sample_mode, seed=sample_seed,
        )
    summary = {
        **(config or {}),
        "metrics": results["metrics"],
        "per_class": {
            CLASS_NAMES[i]: {
                "iou": float(results["ious"][i]),
                "f1": float(results["f1"][i]),
                "precision": float(results["precision"][i]),
                "recall": float(results["recall"][i]),
                "support": int(results["support"][i]),
            }
            for i in range(NUM_CLASSES)
        },
    }
    if samples_meta is not None:
        summary["samples"] = samples_meta
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def evaluate_and_save(
    model, dataset, processor, out_dir, config=None, tta="none",
    batch_size=4, save_samples=0, device=None, verbose=True, class_bias=None,
    sample_mode="mixed", sample_seed=None,
):
    results = evaluate_dataset(
        model, dataset, tta=tta, batch_size=batch_size, device=device,
        class_bias=class_bias,
    )
    summary = save_evaluation(
        out_dir, results, config=config, dataset=dataset,
        processor=processor, save_samples=save_samples,
        sample_mode=sample_mode, sample_seed=sample_seed,
    )
    if verbose:
        print_metrics_table(results)
    return results, summary
