# eval_model.py
import argparse
import os

from data import IGNORE_INDEX, NUM_CLASSES, get_datasets, parse_image_size, processor_image_size
from evaluation import evaluate_and_save, load_trained_model
from utils import make_run_dir


def parse_args():
    p = argparse.ArgumentParser(description="Avaliação de modelo de segmentação LIACi")
    p.add_argument("--model-dir", type=str, default="./segformer-liaci-final")
    p.add_argument("--split", choices=["val", "validation", "test"], default="test")
    p.add_argument("--tta", choices=["none", "hflip", "hvflip"], default="none")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--run-base", type=str, default="runs")
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--image-size", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    image_size = parse_image_size(args.image_size) if args.image_size else None
    model, processor, _meta = load_trained_model(args.model_dir, image_size=image_size)

    _, val_ds, test_ds, _ = get_datasets(processor=processor, aug="none")
    split = "validation" if args.split in ("val", "validation") else "test"
    ds = val_ds if split == "validation" else test_ds

    if args.out_dir:
        run_dir = args.out_dir
        os.makedirs(run_dir, exist_ok=True)
    else:
        run_dir = make_run_dir(base=args.run_base, prefix=args.name)

    config = {
        "exp": args.name or (os.path.basename(args.out_dir) if args.out_dir else "eval"),
        "model_dir": args.model_dir,
        "split": split,
        "tta": args.tta,
        "image_size": processor_image_size(processor),
        "num_samples": len(ds),
        "num_classes": NUM_CLASSES,
        "ignore_index": IGNORE_INDEX,
    }
    results, _summary = evaluate_and_save(
        model, ds, processor, run_dir, config=config, tta=args.tta,
        batch_size=args.batch_size, save_samples=args.samples,
    )
    print(f"Resultados salvos em {run_dir}")


if __name__ == "__main__":
    main()