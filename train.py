# train.py
import argparse
import json
import math
import os

import torch
from transformers import TrainingArguments, set_seed

from data import (
    CLASS_NAMES, DATASET_CONFIG, DATASET_NAME, FOREGROUND_CLASSES,
    IGNORE_INDEX, LABEL2ID, NUM_CLASSES, PRETRAINED_CHOICES, PRETRAINED_MODEL,
    IndexedDataset, build_oversampled_indices, get_class_weights,
    get_clean_dataset, get_dataset_stats, get_datasets, get_model_and_processor,
    parse_focused_classes, parse_image_size,
)
from evaluation import (
    evaluate_dataset, print_metrics_table, resolve_sample_seed, save_evaluation,
)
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
    p.add_argument(
        "--aug", choices=["none", "basic", "strong", "strong_v2", "strong_v3"],
        default="strong_v2",
    )
    p.add_argument(
        "--defect-crop-prob", type=float, default=None,
        help="(compatibilidade) probabilidade de crop focado; default 0.5",
    )
    p.add_argument(
        "--focused-crop-prob", type=float, default=None,
        help="probabilidade de aplicar crop focado em classes raras (default 0.5)",
    )
    p.add_argument(
        "--focused-crop-classes", type=str, default="defect",
        help="classes alvo do crop focado, separadas por vírgula (ex.: defect,corrosion,paint_peel)",
    )
    p.add_argument(
        "--loss", default="weighted_ce",
        choices=[
            "ce", "weighted_ce", "focal", "weighted_focal",
            "ce_dice", "weighted_ce_dice", "weighted_focal_dice",
        ],
    )
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--dice-weight", type=float, default=0.5)
    p.add_argument("--weight-power", type=float, default=0.5)
    p.add_argument("--weight-clip-min", type=float, default=0.2)
    p.add_argument("--weight-clip-max", type=float, default=3.0)
    p.add_argument(
        "--class-weights", type=str, default="",
        help="override parcial dos pesos, ex.: defect=3.5,corrosion=2.2,anode=1.0",
    )
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--oversample", choices=["none", "rare", "defect"], default="defect")
    p.add_argument(
        "--oversample-repeats", type=str, default="",
        help="repetições customizadas, ex.: defect=6,corrosion=3,paint_peel=2",
    )
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument(
        "--scheduler", choices=[
            "linear", "cosine", "constant", "constant_with_warmup",
            "cosine_with_min_lr",
        ],
        default="cosine",
    )
    p.add_argument("--min-lr-ratio", type=float, default=None)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--hidden-dropout", type=float, default=None)
    p.add_argument("--attention-dropout", type=float, default=None)
    p.add_argument("--classifier-dropout", type=float, default=None)
    p.add_argument("--drop-path-rate", type=float, default=None)
    p.add_argument("--val-tta", choices=["none", "hflip", "hvflip"], default="none")
    p.add_argument(
        "--clean-train-eval", type=int, default=0,
        help="nº de imagens do treino (sem augmentação) para avaliação limpa ao final; 0 desativa",
    )
    p.add_argument("--samples", type=int, default=5)
    p.add_argument(
        "--samples-mode", choices=["best_worst", "random", "mixed"], default="mixed",
        help="como escolher as figuras de amostra na avaliação final",
    )
    p.add_argument(
        "--samples-seed", type=int, default=None,
        help="seed para amostras random/mixed (default: seed novo por avaliação)",
    )
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--run-base", type=str, default="runs")
    return p.parse_args()


def parse_class_weight_overrides(spec):
    """Ex.: 'defect=3.5,corrosion=2.2' -> {4: 3.5, 5: 2.2}."""
    if not spec:
        return {}
    out = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"formato inválido em --class-weights: {item!r}")
        name, value = item.split("=", 1)
        name = name.strip()
        if name not in LABEL2ID:
            raise ValueError(f"classe desconhecida em --class-weights: {name!r}")
        out[LABEL2ID[name]] = float(value)
    return out


def parse_oversample_repeats(spec):
    """Ex.: 'defect=6,corrosion=3' -> {4: 6, 5: 3}."""
    if not spec:
        return None
    out = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"formato inválido em --oversample-repeats: {item!r}")
        name, value = item.split("=", 1)
        name = name.strip()
        if name in LABEL2ID:
            cls_id = LABEL2ID[name]
        else:
            try:
                cls_id = int(name)
            except (TypeError, ValueError):
                raise ValueError(f"classe desconhecida em --oversample-repeats: {name!r}")
        if cls_id < 0 or cls_id >= NUM_CLASSES:
            raise ValueError(f"id fora do intervalo em --oversample-repeats: {cls_id}")
        reps = int(value)
        if reps < 1:
            raise ValueError(f"repetição deve ser >= 1 em --oversample-repeats: {item!r}")
        out[cls_id] = reps
    return out


def main():
    args = parse_args()
    set_seed(args.seed)
    image_size = parse_image_size(args.image_size)
    out_dir = args.out_dir or os.path.join("experiments", args.exp)
    os.makedirs(out_dir, exist_ok=True)

    focused_crop_prob = args.focused_crop_prob
    if focused_crop_prob is None:
        focused_crop_prob = args.defect_crop_prob if args.defect_crop_prob is not None else 0.5
    focused_crop_classes = parse_focused_classes(args.focused_crop_classes)
    class_overrides = parse_class_weight_overrides(args.class_weights)
    repeats = parse_oversample_repeats(args.oversample_repeats)
    weighted_losses = (
        "weighted_ce", "weighted_focal", "weighted_ce_dice", "weighted_focal_dice",
    )
    if class_overrides and args.loss not in weighted_losses:
        raise ValueError(
            "--class-weights requer uma loss ponderada "
            f"({', '.join(weighted_losses)})"
        )
    if args.scheduler == "cosine_with_min_lr" and args.min_lr_ratio is None:
        raise ValueError("--scheduler cosine_with_min_lr requer --min-lr-ratio")
    if args.min_lr_ratio is not None and args.scheduler != "cosine_with_min_lr":
        raise ValueError("--min-lr-ratio só se aplica a --scheduler cosine_with_min_lr")

    train_ds, val_ds, test_ds, processor = get_datasets(
        image_size=image_size, aug=args.aug,
        defect_crop_prob=focused_crop_prob,
        focused_crop_classes=focused_crop_classes,
    )
    n_train_base = len(train_ds)

    needs_stats = (
        args.loss in weighted_losses
        or args.oversample != "none"
        or repeats is not None
    )
    stats = get_dataset_stats("train", cache_dir="cache") if needs_stats else None
    weight = None
    if args.loss in weighted_losses:
        weight = get_class_weights(
            stats, power=args.weight_power, clip=(args.weight_clip_min, args.weight_clip_max)
        )
    if class_overrides:
        if weight is None:
            weight = torch.ones(NUM_CLASSES, dtype=torch.float32)
        else:
            weight = weight.clone()
        for cls_id, value in class_overrides.items():
            weight[cls_id] = float(value)
    if weight is not None:
        print("class weights:", {CLASS_NAMES[i]: round(float(weight[i]), 3) for i in range(NUM_CLASSES)})

    indices = list(range(n_train_base))
    if repeats is not None:
        indices = build_oversampled_indices(stats, repeats=repeats, mode=args.oversample)
    elif args.oversample != "none":
        indices = build_oversampled_indices(stats, mode=args.oversample)
    if args.limit_train > 0:
        indices = indices[:args.limit_train]
    if args.oversample != "none" or repeats is not None or args.limit_train > 0:
        train_ds = IndexedDataset(train_ds, indices)
    n_train = len(train_ds)

    model_kwargs = {}
    for arg_name, cfg_key in (
        ("hidden_dropout", "hidden_dropout_prob"),
        ("attention_dropout", "attention_probs_dropout_prob"),
        ("classifier_dropout", "classifier_dropout_prob"),
        ("drop_path_rate", "drop_path_rate"),
    ):
        value = getattr(args, arg_name)
        if value is not None:
            model_kwargs[cfg_key] = value
    model, _ = get_model_and_processor(
        model_name=args.model_name, image_size=image_size, **model_kwargs,
    )
    loss_fn = build_loss(
        args.loss, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX,
        weight=weight, gamma=args.focal_gamma, dice_weight=args.dice_weight,
        label_smoothing=args.label_smoothing,
    )

    use_fp16 = bool(args.fp16 and torch.cuda.is_available())
    steps_per_epoch = max(1, math.ceil(n_train / (args.batch_size * args.grad_accum)))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = int(round(args.warmup_ratio * total_steps)) if args.warmup_ratio > 0 else 0
    lr_scheduler_kwargs = (
        {"min_lr_rate": args.min_lr_ratio} if args.min_lr_ratio is not None else None
    )
    samples_seed = (
        resolve_sample_seed(args.samples_mode, args.samples_seed)
        if args.samples > 0 else args.samples_seed
    )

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
        lr_scheduler_kwargs=lr_scheduler_kwargs,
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
        "defect_crop_prob": focused_crop_prob,
        "focused_crop_prob": focused_crop_prob,
        "focused_crop_classes": [CLASS_NAMES[i] for i in focused_crop_classes],
        "loss": args.loss,
        "focal_gamma": args.focal_gamma,
        "dice_weight": args.dice_weight,
        "weight_power": args.weight_power,
        "weight_clip": [args.weight_clip_min, args.weight_clip_max],
        "class_weights": None if weight is None else [round(float(x), 4) for x in weight],
        "class_weight_overrides": {
            CLASS_NAMES[k]: v for k, v in class_overrides.items()
        } or None,
        "label_smoothing": args.label_smoothing,
        "oversample": args.oversample,
        "oversample_repeats": (
            {CLASS_NAMES[k]: v for k, v in repeats.items()} if repeats is not None else None
        ),
        "learning_rate": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch": args.batch_size * args.grad_accum,
        "scheduler": args.scheduler,
        "min_lr_ratio": args.min_lr_ratio,
        "lr_scheduler_kwargs": lr_scheduler_kwargs,
        "warmup_steps": warmup_steps,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "hidden_dropout_prob": getattr(model.config, "hidden_dropout_prob", None),
        "attention_probs_dropout_prob": getattr(model.config, "attention_probs_dropout_prob", None),
        "classifier_dropout_prob": getattr(model.config, "classifier_dropout_prob", None),
        "drop_path_rate": getattr(model.config, "drop_path_rate", None),
        "val_tta": args.val_tta,
        "clean_train_eval": args.clean_train_eval,
        "samples": args.samples,
        "samples_mode": args.samples_mode,
        "samples_seed": samples_seed,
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
    results = evaluate_dataset(
        best_model, val_ds, tta=args.val_tta, batch_size=args.eval_batch_size,
    )
    save_evaluation(
        os.path.join(run_dir, "val"), results,
        config={
            **config, "split": "validation", "tta": args.val_tta, "model_dir": model_dir,
        },
        dataset=val_ds, processor=processor, save_samples=args.samples,
        sample_mode=args.samples_mode, sample_seed=samples_seed,
    )
    print_metrics_table(results)

    clean_train_results = None
    if args.clean_train_eval > 0:
        clean_train_ds, _ = get_clean_dataset(
            split="train", processor=processor,
            max_samples=args.clean_train_eval, seed=args.seed,
        )
        clean_train_results = evaluate_dataset(
            best_model, clean_train_ds, tta="none", batch_size=args.eval_batch_size,
        )
        save_evaluation(
            os.path.join(run_dir, "train_eval"), clean_train_results,
            config={
                **config, "split": "train_clean", "tta": "none",
                "model_dir": model_dir, "num_samples": len(clean_train_ds),
            },
            dataset=clean_train_ds, processor=processor, save_samples=args.samples,
            sample_mode=args.samples_mode, sample_seed=samples_seed,
        )
        print("\nAvaliação limpa (sem augmentação) no subconjunto de treino:")
        print_metrics_table(clean_train_results)

    run_info = {
        "run_dir": run_dir, "model_dir": model_dir, "exp": args.exp,
        "config": config, "val_metrics": results["metrics"],
        "timings": epoch_callback.totals,
    }
    if clean_train_results is not None:
        run_info["clean_train_metrics"] = clean_train_results["metrics"]
    with open(os.path.join(run_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2)
    print(
        f"\nAvaliação final no teste:\n  python eval_model.py --model-dir {model_dir} --split test --tta hflip"
    )


if __name__ == "__main__":
    main()