# train_cnn.py
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import set_seed

from data import (
    CLASS_NAMES, DATASET_CONFIG, DATASET_NAME, FOREGROUND_CLASSES, IGNORE_INDEX,
    NUM_CLASSES, IndexedDataset, build_oversampled_indices, get_class_weights,
    get_dataset_stats, get_datasets, parse_image_size,
)
from evaluation import evaluate_dataset, print_metrics_table, save_evaluation
from losses import build_loss
from utils import (
    accumulate_confusion_torch, format_duration, macro_prf_from_cm, make_run_dir,
    plot_miou_curve, save_config, save_epoch_metrics,
)


LOSS_CHOICES = [
    "ce", "weighted_ce", "focal", "weighted_focal", "ce_dice", "weighted_ce_dice",
]


def parse_args():
    p = argparse.ArgumentParser(description="Treino CNN (UNet/DeepLabV3+) para segmentação LIACi")
    p.add_argument("--exp", type=str, default="cnn")
    p.add_argument("--arch", choices=["unet", "deeplabv3plus"], default="unet")
    p.add_argument("--encoder", type=str, default="mobilenet_v2")
    p.add_argument("--image-size", type=str, default="384x672")
    p.add_argument("--aug", choices=["none", "basic", "strong", "strong_v2"], default="strong_v2")
    p.add_argument(
        "--defect-crop-prob", type=float, default=0.5,
        help="probabilidade de aplicar crop focado na classe defect (aug=strong/strong_v2)",
    )
    p.add_argument("--loss", default="weighted_ce", choices=LOSS_CHOICES)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--dice-weight", type=float, default=0.5)
    p.add_argument("--weight-power", type=float, default=0.5)
    p.add_argument("--weight-clip-min", type=float, default=0.2)
    p.add_argument("--weight-clip-max", type=float, default=3.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--oversample", choices=["none", "rare", "defect"], default="defect")
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--scheduler", choices=["linear", "cosine"], default="cosine")
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--run-base", type=str, default="runs")
    return p.parse_args()


def build_cnn(arch, encoder, num_classes=NUM_CLASSES, pretrained=True):
    import segmentation_models_pytorch as smp

    weights = "imagenet" if pretrained else None
    if arch == "deeplabv3plus":
        return smp.DeepLabV3Plus(
            encoder_name=encoder, encoder_weights=weights,
            in_channels=3, classes=num_classes,
        )
    return smp.Unet(
        encoder_name=encoder, encoder_weights=weights,
        in_channels=3, classes=num_classes,
    )


def make_scheduler(optimizer, total_steps, warmup_steps, kind="cosine"):
    def lr_lambda(step):
        s = step + 1
        if warmup_steps > 0 and s <= warmup_steps:
            return s / warmup_steps
        if total_steps <= warmup_steps:
            return 1.0
        progress = (s - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        if kind == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        return 1.0 - progress

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_eval(model, val_ds, batch_size):
    return evaluate_dataset(model, val_ds, tta="none", batch_size=batch_size)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_size = parse_image_size(args.image_size)
    out_dir = args.out_dir or os.path.join("experiments", args.exp)
    os.makedirs(out_dir, exist_ok=True)

    train_ds, val_ds, test_ds, processor = get_datasets(
        image_size=image_size, aug=args.aug, defect_crop_prob=args.defect_crop_prob,
    )
    n_train_base = len(train_ds)

    needs_stats = (
        args.loss in ("weighted_ce", "weighted_focal", "weighted_ce_dice")
        or args.oversample != "none"
    )
    stats = get_dataset_stats("train", cache_dir="cache") if needs_stats else None
    weight = None
    if args.loss in ("weighted_ce", "weighted_focal", "weighted_ce_dice"):
        weight = get_class_weights(
            stats, power=args.weight_power, clip=(args.weight_clip_min, args.weight_clip_max)
        )

    indices = list(range(n_train_base))
    if args.oversample != "none":
        indices = build_oversampled_indices(stats, mode=args.oversample)
    if args.limit_train > 0:
        indices = indices[:args.limit_train]
    if args.oversample != "none" or args.limit_train > 0:
        train_ds = IndexedDataset(train_ds, indices)
    n_train = len(train_ds)

    model = build_cnn(args.arch, args.encoder).to(device)
    loss_fn = build_loss(
        args.loss, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX,
        weight=weight, gamma=args.focal_gamma, dice_weight=args.dice_weight,
        label_smoothing=args.label_smoothing,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device == "cuda"),
    )
    steps_per_epoch = max(1, math.ceil(len(loader) / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(round(args.warmup_ratio * total_steps)) if args.warmup_ratio > 0 else 0
    scheduler = make_scheduler(optimizer, total_steps, warmup_steps, args.scheduler)
    use_amp = bool(args.fp16 and device == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    run_dir = make_run_dir(base=args.run_base, prefix=args.exp)
    config = {
        "exp": args.exp,
        "arch": args.arch,
        "encoder": args.encoder,
        "dataset": f"{DATASET_NAME}/{DATASET_CONFIG}",
        "image_size": image_size,
        "aug": args.aug,
        "defect_crop_prob": args.defect_crop_prob,
        "loss": args.loss,
        "focal_gamma": args.focal_gamma,
        "dice_weight": args.dice_weight,
        "weight_power": args.weight_power,
        "weight_clip": [args.weight_clip_min, args.weight_clip_max],
        "class_weights": None if weight is None else [round(float(x), 4) for x in weight],
        "oversample": args.oversample,
        "learning_rate": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch": args.batch_size * args.grad_accum,
        "scheduler": args.scheduler,
        "warmup_steps": warmup_steps,
        "weight_decay": args.weight_decay,
        "num_workers": args.num_workers,
        "fp16": use_amp,
        "seed": args.seed,
        "train_size_base": n_train_base,
        "train_size": n_train,
        "val_size": len(val_ds),
        "test_size": len(test_ds),
    }
    save_config(run_dir, config)
    print(
        f"[exp={args.exp}] arch={args.arch}/{args.encoder} run_dir={run_dir} "
        f"train={n_train} steps/epoch={steps_per_epoch} warmup={warmup_steps} amp={use_amp}"
    )

    train_rows = []
    eval_rows = []
    epoch_rows = []
    best_metric = -1.0
    best_epoch = 0
    model_dir = os.path.join(out_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    best_path = os.path.join(model_dir, "model.pt")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        train_cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64, device=device)
        train_loss_sum = 0.0
        train_valid_pixels = 0
        last_grad_norm = 0.0
        optimizer.zero_grad(set_to_none=True)
        accum = 0
        for batch in loader:
            pv = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(pv)
                loss = loss_fn(logits, labels)
            train_cm = accumulate_confusion_torch(
                train_cm, logits.detach(), labels,
                num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX,
            )
            valid_pixels = int((labels != IGNORE_INDEX).sum().item())
            if valid_pixels > 0:
                train_loss_sum += float(loss.item()) * valid_pixels
                train_valid_pixels += valid_pixels
            loss_scaled = loss / args.grad_accum
            if scaler is not None:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            epoch_loss += float(loss.item())
            n_batches += 1
            accum += 1
            if accum == args.grad_accum:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                last_grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                )
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
                accum = 0
        if accum > 0:  # último grupo parcial
            if scaler is not None:
                scaler.unscale_(optimizer)
            last_grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            )
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1

        train_rows.append({
            "step": global_step,
            "epoch": epoch,
            "loss": epoch_loss / max(1, n_batches),
            "grad_norm": last_grad_norm,
            "learning_rate": scheduler.get_last_lr()[0],
        })

        train_time = time.perf_counter() - epoch_start
        val_start = time.perf_counter()
        results = run_eval(model, val_ds, args.eval_batch_size)
        val_time = time.perf_counter() - val_start
        m = results["metrics"]
        test_start = time.perf_counter()
        test_results = run_eval(model, test_ds, args.eval_batch_size)
        test_time = time.perf_counter() - test_start
        tm = test_results["metrics"]
        epoch_time = time.perf_counter() - epoch_start
        eval_rows.append({
            "epoch": epoch,
            "eval_loss": "",
            "eval_mean_iou": m["mean_iou"],
            "eval_mean_iou_foreground": m["mean_iou_foreground"],
            "eval_mean_accuracy": m["mean_accuracy"],
            "eval_pixel_accuracy": m["pixel_accuracy"],
            "eval_runtime": "",
        })
        train_cm_np = train_cm.cpu().numpy()
        cm_total = train_cm_np.sum()
        train_acc = float(np.trace(train_cm_np) / cm_total) if cm_total > 0 else 0.0
        train_p, train_r, train_f1 = macro_prf_from_cm(train_cm_np)
        train_loss_epoch = (
            train_loss_sum / train_valid_pixels
            if train_valid_pixels > 0 else epoch_loss / max(1, n_batches)
        )
        epoch_rows.append({
            "epoch": epoch,
            "train_loss": train_loss_epoch,
            "train_accuracy": train_acc,
            "train_precision": train_p,
            "train_recall": train_r,
            "train_f1": train_f1,
            "val_accuracy": m["pixel_accuracy"],
            "val_precision": m["macro_precision"],
            "val_recall": m["macro_recall"],
            "val_f1": m["macro_f1"],
            "test_accuracy": tm["pixel_accuracy"],
            "test_precision": tm["macro_precision"],
            "test_recall": tm["macro_recall"],
            "test_f1": tm["macro_f1"],
            "train_time_s": train_time,
            "val_time_s": val_time,
            "test_time_s": test_time,
            "epoch_time_s": epoch_time,
        })
        save_epoch_metrics(run_dir, epoch_rows)
        print(
            f"epoch {epoch}/{args.epochs} loss={train_loss_epoch:.4f} "
            f"val mIoU={m['mean_iou']:.4f} fg={m['mean_iou_foreground']:.4f} "
            f"pacc={m['pixel_accuracy']:.4f} | test pacc={tm['pixel_accuracy']:.4f} | "
            f"tempo={format_duration(epoch_time)} "
            f"(treino {format_duration(train_time)}, "
            f"val {format_duration(val_time)}, teste {format_duration(test_time)})"
        )
        if m["mean_iou_foreground"] > best_metric:
            best_metric = m["mean_iou_foreground"]
            best_epoch = epoch
            torch.save(model.state_dict(), best_path)
            print(f"  novo melhor modelo (epoch {epoch}, fg={best_metric:.4f})")

    time_fields = ["train_time_s", "val_time_s", "test_time_s", "epoch_time_s"]
    timings = {
        field: float(sum(row.get(field) or 0.0 for row in epoch_rows))
        for field in time_fields
    }
    save_epoch_metrics(run_dir, epoch_rows + [{"epoch": "TOTAL", **timings}])
    print(
        f"[tempo total] treino={format_duration(timings['train_time_s'])} | "
        f"val={format_duration(timings['val_time_s'])} | "
        f"teste={format_duration(timings['test_time_s'])} | "
        f"total={format_duration(timings['epoch_time_s'])}"
    )

    def _write_csv(path, rows, fields):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow(r)

    _write_csv(
        os.path.join(run_dir, "train_log.csv"), train_rows,
        ["step", "epoch", "loss", "grad_norm", "learning_rate"],
    )
    _write_csv(
        os.path.join(run_dir, "eval_log.csv"), eval_rows,
        ["epoch", "eval_loss", "eval_mean_iou", "eval_mean_iou_foreground",
         "eval_mean_accuracy", "eval_pixel_accuracy", "eval_runtime"],
    )
    plot_miou_curve(run_dir, eval_rows)

    # Salva configuração/processor e carrega o melhor modelo para a avaliação final
    model.load_state_dict(torch.load(best_path, map_location=device))
    processor.save_pretrained(model_dir)
    save_config(model_dir, {
        **config, "run_dir": run_dir, "timings": timings,
        "best_metric": best_metric, "best_epoch": best_epoch,
    })
    print(f"Melhor modelo (epoch {best_epoch}, fg={best_metric:.4f}) salvo em {model_dir}")

    results = evaluate_dataset(model, val_ds, tta="none", batch_size=args.eval_batch_size)
    save_evaluation(
        os.path.join(run_dir, "val"), results,
        config={**config, "split": "validation", "tta": "none", "model_dir": model_dir},
    )
    print_metrics_table(results)
    with open(os.path.join(run_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"run_dir": run_dir, "model_dir": model_dir, "exp": args.exp,
             "config": config, "val_metrics": results["metrics"], "timings": timings},
            f, indent=2,
        )


if __name__ == "__main__":
    main()
