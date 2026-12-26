import os
import json
import csv
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F


def make_run_dir(base="runs", prefix=None):
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if prefix:
        run_id = f"{prefix}_{run_id}"
    run_dir = os.path.join(base, run_id)
    os.makedirs(os.path.join(run_dir, "samples"), exist_ok=True)
    return run_dir


def save_config(run_dir, config):
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)


def format_ptbr_number(value, decimals=4):
    if value is None:
        return ""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(v):
        return ""
    return f"{v:.{decimals}f}".replace(".", ",")


def format_ptbr_percent(value, decimals=2):
    if value is None:
        return ""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(v):
        return ""
    return f"{v * 100:.{decimals}f}".replace(".", ",") + "%"


EPOCH_METRICS_FIELDS = [
    "epoch", "train_loss",
    "train_pixel_accuracy", "train_precision", "train_recall", "train_f1",
    "val_pixel_accuracy", "val_precision", "val_recall", "val_f1",
    "test_pixel_accuracy", "test_precision", "test_recall", "test_f1",
    "train_time_s", "val_time_s", "test_time_s", "epoch_time_s",
]


def format_duration(seconds):
    if seconds is None:
        return ""
    try:
        total = float(seconds)
    except (TypeError, ValueError):
        return str(seconds)
    if total < 60:
        return f"{total:.1f}s"
    minutes, sec = divmod(total, 60)
    if minutes < 60:
        return f"{int(minutes)}m {sec:.1f}s"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours}h {minutes}m {sec:.0f}s"


def save_epoch_metrics(run_dir, rows):
    path = os.path.join(run_dir, "epoch_metrics.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(EPOCH_METRICS_FIELDS)
        for row in rows:
            out = []
            for field in EPOCH_METRICS_FIELDS:
                value = row.get(field)
                if field == "epoch":
                    out.append(value if isinstance(value, str) else int(value))
                elif field.endswith("_time_s"):
                    out.append(format_ptbr_number(value, 2))
                elif field == "train_loss":
                    out.append(format_ptbr_number(value, 4))
                elif field.endswith("_accuracy"):
                    out.append(format_ptbr_percent(value, 2))
                else:
                    out.append(format_ptbr_number(value, 4))
            writer.writerow(out)
    return path


def save_train_log(run_dir, log_history):
    fields = ["step", "epoch", "loss", "grad_norm", "learning_rate"]
    rows = []
    for entry in log_history:
        if "loss" in entry:
            rows.append({field: entry.get(field) for field in fields})
    path = os.path.join(run_dir, "train_log.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def save_eval_log(run_dir, log_history):
    fields = [
        "epoch", "eval_loss", "eval_mean_iou", "eval_mean_iou_foreground",
        "eval_mean_accuracy", "eval_pixel_accuracy", "eval_macro_precision",
        "eval_macro_recall", "eval_macro_f1", "eval_runtime",
    ]
    rows = []
    for entry in log_history:
        if "eval_mean_iou" in entry:
            rows.append({field: entry.get(field) for field in fields})
    path = os.path.join(run_dir, "eval_log.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def plot_miou_curve(run_dir, eval_rows):
    rows = [r for r in eval_rows if r.get("epoch") is not None]
    epochs = [r["epoch"] for r in rows]
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [r["eval_mean_iou"] for r in rows], marker="o", label="mIoU (todas as classes)")
    if rows and rows[0].get("eval_mean_iou_foreground") is not None:
        plt.plot(epochs, [r["eval_mean_iou_foreground"] for r in rows], marker="s", label="mIoU (foreground, sem background)")
    plt.xlabel("Época")
    plt.ylabel("mIoU")
    plt.title("Evolução do mIoU na validação")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "miou_curve.png"))
    plt.close()


def confusion_counts(preds, gts, num_classes=11, ignore_index=255):
    """Matriz de confusão (linhas=real, colunas=predito) calculada por bincount."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for pred, gt in zip(preds, gts):
        pred = np.asarray(pred).ravel()
        gt = np.asarray(gt).ravel()
        if ignore_index is not None:
            valid = (gt != ignore_index) & (pred != ignore_index)
            pred, gt = pred[valid], gt[valid]
        if gt.size == 0:
            continue
        idx = gt.astype(np.int64) * num_classes + pred.astype(np.int64)
        cm += np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    return cm


def iou_from_confusion(cm):
    """IoU por classe e máscara de classes presentes (união > 0)."""
    tp = np.diag(cm).astype(np.float64)
    row = cm.sum(axis=1).astype(np.float64)
    col = cm.sum(axis=0).astype(np.float64)
    union = row + col - tp
    present = union > 0
    iou = np.where(present, tp / np.maximum(union, 1.0), 0.0)
    return iou, present


def mean_iou(cm, classes=None):
    """mIoU médio apenas sobre as classes presentes (ignora classes ausentes do GT/predição)."""
    iou, present = iou_from_confusion(cm)
    if classes is not None:
        selected = np.zeros_like(present)
        selected[list(classes)] = True
        present = present & selected
    return float(iou[present].mean()) if present.any() else 0.0


def macro_prf_from_cm(cm):
    """Média macro de precision, recall e F1 sobre as classes presentes (linha ou coluna > 0)."""
    tp = np.diag(cm).astype(np.float64)
    row = cm.sum(axis=1).astype(np.float64)
    col = cm.sum(axis=0).astype(np.float64)
    precision = np.divide(tp, col, out=np.zeros_like(tp), where=col > 0)
    recall = np.divide(tp, row, out=np.zeros_like(tp), where=row > 0)
    denom = precision + recall
    f1 = np.divide(2.0 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    present = (row + col) > 0
    if not present.any():
        return 0.0, 0.0, 0.0
    return (
        float(precision[present].mean()),
        float(recall[present].mean()),
        float(f1[present].mean()),
    )


def accumulate_confusion_torch(cm, logits, labels, num_classes=11, ignore_index=255):
    """Acumula no tensor cm (int64) a matriz de confusão das predições de um batch."""
    with torch.no_grad():
        if logits.shape[-2:] != labels.shape[-2:]:
            logits = F.interpolate(
                logits, size=labels.shape[-2:], mode="bilinear", align_corners=False
            )
        preds = logits.argmax(dim=1)
        valid = labels != ignore_index
        if valid.any():
            idx = labels[valid].long() * num_classes + preds[valid].long()
            counts = torch.bincount(idx, minlength=num_classes * num_classes)
            cm = cm + counts.reshape(num_classes, num_classes).to(
                device=cm.device, dtype=cm.dtype
            )
    return cm


def compute_confusion_and_metrics(preds, gts, num_classes=11, ignore_index=255):
    cm = confusion_counts(preds, gts, num_classes=num_classes, ignore_index=ignore_index)
    tp = np.diag(cm).astype(np.float64)
    row = cm.sum(axis=1).astype(np.float64)
    col = cm.sum(axis=0).astype(np.float64)
    precision = np.divide(tp, col, out=np.zeros_like(tp), where=col > 0)
    recall = np.divide(tp, row, out=np.zeros_like(tp), where=row > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    ious, _ = iou_from_confusion(cm)
    return cm, precision, recall, f1, ious, row.astype(np.int64)


def make_compute_metrics(num_classes=11, ignore_index=255, foreground_classes=None):
    """Fábrica do compute_metrics do Trainer (mIoU geral e mIoU sem background)."""
    if foreground_classes is None:
        foreground_classes = list(range(1, num_classes))

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        logits_tensor = torch.from_numpy(np.asarray(logits))
        logits_tensor = F.interpolate(
            logits_tensor, size=labels.shape[-2:], mode="bilinear", align_corners=False
        )
        preds = logits_tensor.argmax(dim=1).numpy()
        cm = confusion_counts(preds, labels, num_classes=num_classes, ignore_index=ignore_index)
        iou, present = iou_from_confusion(cm)
        row = cm.sum(axis=1).astype(np.float64)
        acc = np.divide(np.diag(cm), row, out=np.zeros_like(row), where=row > 0)
        macro_precision, macro_recall, macro_f1 = macro_prf_from_cm(cm)
        return {
            "mean_iou": float(iou[present].mean()) if present.any() else 0.0,
            "mean_iou_foreground": mean_iou(cm, classes=foreground_classes),
            "mean_accuracy": float(acc[row > 0].mean()) if (row > 0).any() else 0.0,
            "pixel_accuracy": float(np.diag(cm).sum() / cm.sum()) if cm.sum() > 0 else 0.0,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
        }

    return compute_metrics


def _write_confusion_csv(path, cm, class_names):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred"] + list(class_names))
        for i, name in enumerate(class_names):
            writer.writerow([name] + [round(float(v), 4) if isinstance(v, float) else int(v) for v in cm[i]])


def _plot_confusion(cm, class_names, path, title, vmax=None, fmt="{:.0f}"):
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues", vmin=0, vmax=vmax)
    ax.figure.colorbar(im, ax=ax)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, fmt.format(cm[i, j]), ha="center", va="center", fontsize=6)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_confusion_matrix(run_dir, cm, class_names=None):
    if class_names is None:
        class_names = [f"class_{i}" for i in range(cm.shape[0])]
    _write_confusion_csv(os.path.join(run_dir, "confusion_matrix.csv"), cm, class_names)
    _plot_confusion(
        cm, class_names, os.path.join(run_dir, "confusion_matrix.png"),
        title="Matriz de Confusão (pixels)", fmt="{:.0f}",
    )
    row = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row, out=np.zeros(cm.shape, dtype=np.float64), where=row > 0)
    _write_confusion_csv(os.path.join(run_dir, "confusion_matrix_normalized.csv"), cm_norm, class_names)
    _plot_confusion(
        cm_norm, class_names, os.path.join(run_dir, "confusion_matrix_normalized.png"),
        title="Matriz de Confusão normalizada (recall por classe real)",
        vmax=1.0, fmt="{:.2f}",
    )


def save_per_class_metrics(run_dir, precision, recall, f1, ious, support, class_names=None):
    if class_names is None:
        class_names = [f"class_{i}" for i in range(len(precision))]
    path = os.path.join(run_dir, "per_class_metrics.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["class", "precision", "recall", "f1", "iou", "support"])
        for i, name in enumerate(class_names):
            writer.writerow([
                name,
                format_ptbr_number(precision[i], 4),
                format_ptbr_number(recall[i], 4),
                format_ptbr_number(f1[i], 4),
                format_ptbr_number(ious[i], 4),
                int(support[i]),
            ])