# eval_model.py
import argparse
import glob
import json
import os

from data import IGNORE_INDEX, NUM_CLASSES, get_datasets, parse_image_size, processor_image_size
from evaluation import evaluate_and_save, load_trained_model, resolve_sample_seed, save_evaluation
from utils import make_run_dir

FALLBACK_MODEL_DIR = "./segformer-liaci-final"


def find_latest_model_dir(experiments_dir="experiments"):
    """Modelo mais recente em experiments/**/model (fallback: ./segformer-liaci-final)."""
    candidates = []
    for cfg in glob.glob(
        os.path.join(experiments_dir, "**", "model", "config.json"), recursive=True
    ):
        d = os.path.dirname(cfg)
        mtime = os.path.getmtime(cfg)
        for weights in ("model.safetensors", "model.pt"):
            wpath = os.path.join(d, weights)
            if os.path.exists(wpath):
                mtime = max(mtime, os.path.getmtime(wpath))
        candidates.append((mtime, d))
    if candidates:
        return max(candidates)[1]
    return FALLBACK_MODEL_DIR


def find_train_run_dir(meta, model_dir, run_base="runs"):
    """Descobre a pasta do treinamento que gerou o modelo."""
    train_cfg = meta.get("train_config") or {}
    for candidate in (train_cfg.get("run_dir"), meta.get("run_dir")):
        if not candidate:
            continue
        path = candidate if os.path.isabs(candidate) else os.path.abspath(candidate)
        if os.path.isdir(path):
            return path
    model_abs = os.path.abspath(model_dir)
    matches = []
    for info_path in glob.glob(os.path.join(run_base, "*", "run_info.json")):
        try:
            with open(info_path, encoding="utf-8") as f:
                info = json.load(f)
        except Exception:
            continue
        info_model = info.get("model_dir")
        if not info_model or os.path.abspath(info_model) != model_abs:
            continue
        run_dir = info.get("run_dir") or os.path.dirname(info_path)
        matches.append((os.path.getmtime(info_path), run_dir))
    if matches:
        return max(matches)[1]
    return None


def parse_args():
    p = argparse.ArgumentParser(description="Avaliação de modelo de segmentação LIACi")
    p.add_argument(
        "--model-dir", type=str, default=None,
        help="diretório do modelo (default: experiments/<exp>/model mais recente; fallback: ./segformer-liaci-final)",
    )
    p.add_argument("--split", choices=["val", "validation", "test"], default="test")
    p.add_argument("--tta", choices=["none", "hflip", "hvflip"], default="hflip")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument(
        "--samples-mode", choices=["best_worst", "random", "mixed"], default="mixed",
        help="como escolher as figuras de amostra: melhores/piores, aleatórias ou mistura",
    )
    p.add_argument(
        "--samples-seed", type=int, default=None,
        help="seed para amostras random/mixed (default: seed novo por avaliação)",
    )
    p.add_argument("--run-base", type=str, default="runs")
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--image-size", type=str, default=None)
    p.add_argument(
        "--class-bias", type=str, default=None,
        help="JSON com bias aditivo por classe nos logits (gerado por calibrate_bias.py)",
    )
    return p.parse_args()


def load_class_bias(path):
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    bias = data.get("bias") if isinstance(data, dict) else data
    if not isinstance(bias, (list, tuple)) or len(bias) != NUM_CLASSES:
        raise ValueError(
            f"class-bias invalido em {path}: esperada lista com {NUM_CLASSES} valores"
        )
    return [float(x) for x in bias]


def main():
    args = parse_args()
    if args.model_dir is None:
        args.model_dir = find_latest_model_dir()
        print(f"Modelo selecionado automaticamente: {args.model_dir}")
    image_size = parse_image_size(args.image_size) if args.image_size else None
    model, processor, meta = load_trained_model(args.model_dir, image_size=image_size)

    _, val_ds, test_ds, _ = get_datasets(processor=processor, aug="none")
    split = "validation" if args.split in ("val", "validation") else "test"
    ds = val_ds if split == "validation" else test_ds

    if args.out_dir:
        run_dir = args.out_dir
        os.makedirs(run_dir, exist_ok=True)
    else:
        run_dir = make_run_dir(base=args.run_base, prefix=args.name)

    samples_seed = (
        resolve_sample_seed(args.samples_mode, args.samples_seed)
        if args.samples > 0 else args.samples_seed
    )
    config = {
        "exp": args.name or (os.path.basename(args.out_dir) if args.out_dir else "eval"),
        "model_dir": args.model_dir,
        "split": split,
        "tta": args.tta,
        "image_size": processor_image_size(processor),
        "num_samples": len(ds),
        "num_classes": NUM_CLASSES,
        "ignore_index": IGNORE_INDEX,
        "samples_mode": args.samples_mode,
        "samples_seed": samples_seed,
    }
    class_bias = load_class_bias(args.class_bias)
    if class_bias is not None:
        config["class_bias"] = class_bias
        config["class_bias_source"] = args.class_bias
    results, _summary = evaluate_and_save(
        model, ds, processor, run_dir, config=config, tta=args.tta,
        batch_size=args.batch_size, save_samples=args.samples,
        class_bias=class_bias, sample_mode=args.samples_mode,
        sample_seed=samples_seed,
    )
    print(f"Resultados salvos em {run_dir}")

    train_run_dir = find_train_run_dir(meta, args.model_dir, run_base=args.run_base)
    if train_run_dir:
        linked_name = "test" if split == "test" else "val_eval"
        linked_dir = os.path.join(train_run_dir, linked_name)
        if os.path.abspath(linked_dir) != os.path.abspath(run_dir):
            save_evaluation(
                linked_dir, results,
                config={**config, "run_dir": run_dir, "train_run_dir": train_run_dir},
                dataset=ds, processor=processor, save_samples=args.samples,
                sample_mode=args.samples_mode, sample_seed=samples_seed,
            )
            print(f"Resultados também salvos na pasta do treino: {linked_dir}")


if __name__ == "__main__":
    main()