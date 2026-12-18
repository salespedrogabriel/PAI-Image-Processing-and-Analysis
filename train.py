# train.py
import argparse
import json
import math
import os

import torch
from transformers import TrainingArguments, set_seed

from data import (
    CLASS_NAMES, DATASET_CONFIG, DATASET_NAME, FOREGROUND_CLASSES,
    IGNORE_INDEX, NUM_CLASSES, PRETRAINED_CHOICES, PRETRAINED_MODEL,
    IndexedDataset, build_oversampled_indices, get_class_weights,
    get_dataset_stats, get_datasets, get_model_and_processor,
    parse_image_size,
)
from evaluation import evaluate_dataset, print_metrics_table, save_evaluation
from callbacks import EpochMetricsCallback
from losses import SegTrainer, build_loss
from utils import (
    make_compute_metrics, make_run_dir, plot_miou_curve, save_config,
    save_eval_log, save_train_log,
)


def parse_args():
    p = argparse.ArgumentParser(description="Treino de segmentação LIACi (SegFormer)")
    p.add_argument("--exp", type=str, default="segformer")
    p.add_argument(
        "--model-name", type=str,
        default="nvidia/segformer-b0-finetuned-ade-512-512",
        help=f"ex.: {PRETRAINED_CHOICES}",
    )
    p.add_argument("--image-size", type=str, default="384x672")
    p.add_argument("--aug", choices=["none", "basic", "strong", "strong_v2"], default="strong_v2")
    p.add_argument(
        "--defect-crop-prob", type=float, default=0.5,
        help="probabilidade de aplicar crop focado na classe defect (aug=strong/strong_v2)",
    )
    p.add_argument(
        "--loss", default="weighted_ce",
        choices=["ce", "weighted_ce", "focal", "weighted_focal", "ce_dice", "weighted_ce_dice"],
    )
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--dice-weight", type=float, default=0.5)
    p.add_argument("--weight-power", type=float, default=0.5)
    p.add_argument("--weight-clip-min", type=float, default=0.2)
    p.add_argument("--weight-clip-max", type=float, default=3.0)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--oversample", choices=["none", "rare", "defect"], default="defect")
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--scheduler", choices=["linear", "cosine"], default="cosine")
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--run-base", type=str, default="runs")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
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
        print("class weights:", {CLASS_NAMES[i]: round(float(weight[i]), 3) for i in range(NUM_CLASSES)})

    indices = list(range(n_train_base))
    if args.oversample != "none":
        indices = build_oversampled_indices(stats, mode=args.oversample)
    if args.limit_train > 0:
        indices = indices[:args.limit_train]
    if args.oversample != "none" or args.limit_train > 0:
        train_ds = IndexedDataset(train_ds, indices)
    n_train = len(train_ds)

    model, _ = get_model_and_processor(model_name=args.model_name, image_size=image_size)
    loss_fn = build_loss(
        args.loss, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX,
        weight=weight, gamma=args.focal_gamma, dice_weight=args.dice_weight,
        label_smoothing=args.label_smoothing,
    )

    use_fp16 = bool(args.fp16 and torch.cuda.is_available())
    steps_per_epoch = max(1, math.ceil(n_train / (args.batch_size * args.grad_accum)))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = int(round(args.warmup_ratio * total_steps)) if args.warmup_ratio > 0 else 0

    training_args = TrainingArguments(
        output_dir=out_dir,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_steps=warmup_steps,
        lr_scheduler_type=args.scheduler,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="mean_iou_foreground",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=20,
        remove_unused_columns=False,
        push_to_hub=False,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        fp16=use_fp16,
        gradient_checkpointing=args.grad_checkpointing,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=torch.cuda.is_available(),
    )

    run_dir = make_run_dir(base=args.run_base, prefix=args.exp)
    config = {
        "exp": args.exp,
        "model": args.model_name,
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
        "label_smoothing": args.label_smoothing,
        "oversample": args.oversample,
        "learning_rate": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch": args.batch_size * args.grad_accum,
        "scheduler": args.scheduler,
        "warmup_steps": warmup_steps,
        "weight_decay": args.weight_decay,
        "grad_checkpointing": args.grad_checkpointing,
        "fp16": use_fp16,
        "seed": args.seed,
        "train_size_base": n_train_base,
        "train_size": n_train,
        "val_size": len(val_ds),
        "test_size": len(test_ds),
    }
    save_config(run_dir, config)
    print(
        f"[exp={args.exp}] run_dir={run_dir} train={n_train} val={len(val_ds)} "
        f"steps/epoch={steps_per_epoch} warmup={warmup_steps} fp16={use_fp16}"
    )

    trainer = SegTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=make_compute_metrics(
            num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX,
            foreground_classes=FOREGROUND_CLASSES,
        ),
        loss_fn=loss_fn,
        collect_train_metrics=True,
        num_classes=NUM_CLASSES,
        ignore_index=IGNORE_INDEX,
    )
    epoch_callback = EpochMetricsCallback(
        run_dir=run_dir, test_dataset=test_ds,
        eval_batch_size=args.eval_batch_size, trainer=trainer,
    )
    trainer.add_callback(epoch_callback)

    trainer.train()
    log_history = trainer.state.log_history
    save_train_log(run_dir, log_history)
    eval_rows = save_eval_log(run_dir, log_history)
    plot_miou_curve(run_dir, eval_rows)
    print(f"Logs salvos em {run_dir}")
    print(
        f"Melhor checkpoint: {trainer.state.best_model_checkpoint} "
        f"(best_metric={trainer.state.best_metric})"
    )

    # O transformers 5 salva os checkpoints com a nomenclatura legada do
    # SegFormer ("segformer.encoder.block"), mas o modelo em memória usa
    # "segformer.stages"; o load_best_model_at_end do Trainer carrega o state
    # dict sem essa conversão e deixa chaves faltando. Recarregamos o melhor
    # checkpoint via from_pretrained, que aplica a conversão corretamente.
    best_ckpt = trainer.state.best_model_checkpoint
    if best_ckpt:
        from transformers import SegformerForSemanticSegmentation

        best_model = SegformerForSemanticSegmentation.from_pretrained(best_ckpt)
    else:
        best_model = trainer.model
    model_dir = os.path.join(out_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    best_model.save_pretrained(model_dir)
    processor.save_pretrained(model_dir)
    # Não sobrescrever model_dir/config.json: é o config HF (id2label/arquitetura)
    # usado pelo from_pretrained. O config do experimento vai em train_config.json.
    with open(os.path.join(model_dir, "train_config.json"), "w", encoding="utf-8") as f:
        json.dump({
            **config,
            "run_dir": run_dir,
            "timings": epoch_callback.totals,
            "best_metric": trainer.state.best_metric,
            "best_checkpoint": best_ckpt,
        }, f, indent=2)
    print(f"Modelo salvo em {model_dir}")

    # Avaliação final na validação (métricas por classe) para comparação das receitas
    results = evaluate_dataset(best_model, val_ds, tta="none", batch_size=args.eval_batch_size)
    save_evaluation(
        os.path.join(run_dir, "val"), results,
        config={**config, "split": "validation", "tta": "none", "model_dir": model_dir},
    )
    print_metrics_table(results)
    with open(os.path.join(run_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"run_dir": run_dir, "model_dir": model_dir, "exp": args.exp,
             "config": config, "val_metrics": results["metrics"],
             "timings": epoch_callback.totals},
            f, indent=2,
        )
    print(
        f"\nAvaliação final no teste:\n  python eval_model.py --model-dir {model_dir} --split test --tta hflip"
    )


if __name__ == "__main__":
    main()