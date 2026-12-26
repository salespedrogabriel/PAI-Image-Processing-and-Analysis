# data.py
import json
import math
import os
import random

# Evita kernelização remota do transformers via HF Hub (pode falhar com HTTP 429/offline).
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from datasets import load_dataset
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

# LIACi/AQUABENCH: 11 classes, 0 = background (nomes do metadata oficial)
ID2LABEL = {
    0: "background",
    1: "sea_chest_grating",
    2: "paint_peel",
    3: "over_board_valve",
    4: "defect",
    5: "corrosion",
    6: "propeller",
    7: "anode",
    8: "bilge_keel",
    9: "marine_growth",
    10: "ship_hull",
}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}
id2label = ID2LABEL
label2id = LABEL2ID

NUM_CLASSES = len(ID2LABEL)
BACKGROUND_INDEX = 0
IGNORE_INDEX = 255
FOREGROUND_CLASSES = [i for i in ID2LABEL if i != BACKGROUND_INDEX]
CLASS_NAMES = [ID2LABEL[i] for i in range(NUM_CLASSES)]

# Imagens nativas são 576x1024 (9:16). 384x672 preserva o aspecto (múltiplo de 32).
NATIVE_IMAGE_SIZE = {"height": 576, "width": 1024}
IMAGE_SIZE = {"height": 384, "width": 672}

PRETRAINED_MODEL = "nvidia/mit-b0"
PRETRAINED_CHOICES = [
    "nvidia/mit-b0",
    "nvidia/mit-b1",
    "nvidia/mit-b2",
    "nvidia/segformer-b0-finetuned-ade-512-512",
    "nvidia/segformer-b1-finetuned-ade-512-512",
    "nvidia/segformer-b2-finetuned-ade-512-512",
]
DATASET_NAME = "TorbenGl/AQUABENCH"
DATASET_CONFIG = "liaci"

# Multiplicidade de amostragem para imagens que contêm classes raras
# (defect, corrosion, over_board_valve, anode, bilge_keel)
RARE_REPEATS = {4: 3, 5: 2, 3: 2, 7: 2, 8: 2}
DEFECT_REPEATS = {4: 6}

FOCUSED_CROP_SCALES = {
    4: (0.55, 0.85),  # defect
    5: (0.65, 0.90),  # corrosion
    2: (0.75, 0.95),  # paint_peel
    8: (0.70, 0.90),  # bilge_keel
}


def parse_image_size(spec):
    if isinstance(spec, dict):
        return spec
    h, w = spec.lower().split("x")
    return {"height": int(h), "width": int(w)}


def parse_focused_classes(spec):
    """Converte nomes/ids separados por vírgula em tupla de ids de classe."""
    if spec is None or spec == "":
        return (4,)
    if isinstance(spec, (list, tuple)):
        items = spec
    else:
        items = [part.strip() for part in str(spec).split(",") if part.strip()]
    ids = []
    for item in items:
        if isinstance(item, int):
            cls_id = item
        elif str(item) in LABEL2ID:
            cls_id = LABEL2ID[str(item)]
        else:
            try:
                cls_id = int(item)
            except (TypeError, ValueError):
                raise ValueError(f"classe desconhecida para crop focado: {item!r}")
        if cls_id < 0 or cls_id >= NUM_CLASSES:
            raise ValueError(f"id de classe fora do intervalo: {cls_id}")
        if cls_id not in ids:
            ids.append(cls_id)
    return tuple(ids) if ids else (4,)


def _as_pil(x, mode=None):
    if isinstance(x, Image.Image):
        img = x
    else:
        img = Image.fromarray(np.asarray(x, dtype=np.uint8))
    if mode is not None and img.mode != mode:
        img = img.convert(mode)
    return img


def _dihedral(image, mask):
    """Flips + rotações de 90° (grupo diedral completo, sem interpolação)."""
    k = random.randint(0, 7)
    if k >= 4:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        k -= 4
    for _ in range(k):
        image = image.transpose(Image.Transpose.ROTATE_90)
        mask = mask.transpose(Image.Transpose.ROTATE_90)
    return image, mask


def _has_class(mask, cls):
    return bool((np.asarray(mask) == cls).any())


def _random_crop(image, mask, scale_range=(0.75, 1.0)):
    W, H = image.size
    s = random.uniform(*scale_range)
    cw = max(32, int(round(W * s)))
    ch = max(32, int(round(H * s)))
    left = random.randint(0, W - cw)
    top = random.randint(0, H - ch)
    box = (left, top, left + cw, top + ch)
    image = image.crop(box)
    mask = mask.crop(box)
    if (cw, ch) != (W, H):
        image = image.resize((W, H), Image.BILINEAR)
        mask = mask.resize((W, H), Image.NEAREST)
    return image, mask


def _class_focused_crop(image, mask, class_ids=(4,), jitter=0.10):
    """Crop/zoom em torno de um pixel de uma classe presente, mantendo o alinhamento da máscara."""
    mask_arr = np.asarray(mask)
    present = [c for c in class_ids if bool((mask_arr == c).any())]
    if not present:
        return image, mask
    cls = random.choice(present)
    ys, xs = np.nonzero(mask_arr == cls)
    if xs.size == 0:
        return image, mask
    scale_range = FOCUSED_CROP_SCALES.get(int(cls), (0.55, 0.85))
    W, H = image.size
    s = random.uniform(*scale_range)
    cw = min(W, max(32, int(round(W * s))))
    ch = min(H, max(32, int(round(H * s))))
    k = random.randrange(xs.size)
    cx = float(xs[k]) + random.uniform(-jitter, jitter) * cw
    cy = float(ys[k]) + random.uniform(-jitter, jitter) * ch
    left = int(round(cx - cw / 2.0))
    top = int(round(cy - ch / 2.0))
    left = min(max(left, 0), W - cw)
    top = min(max(top, 0), H - ch)
    box = (left, top, left + cw, top + ch)
    image = image.crop(box)
    mask = mask.crop(box)
    if (cw, ch) != (W, H):
        image = image.resize((W, H), Image.BILINEAR)
        mask = mask.resize((W, H), Image.NEAREST)
    return image, mask


def _defect_focused_crop(image, mask, scale_range=(0.55, 0.85), jitter=0.10):
    """Compatibilidade: crop focado apenas na classe defect."""
    return _class_focused_crop(image, mask, class_ids=(4,), jitter=jitter)


def _random_affine(
    image, mask, max_rotate=25.0, scale_range=(0.8, 1.2),
    max_translate=0.08, max_shear=8.0,
):
    """Rotação/escala/translação/shear aleatórios com image bilinear e mask nearest."""
    W, H = image.size
    angle = math.radians(random.uniform(-max_rotate, max_rotate))
    scale = random.uniform(*scale_range)
    shx = math.tan(math.radians(random.uniform(-max_shear, max_shear)))
    shy = math.tan(math.radians(random.uniform(-max_shear, max_shear)))
    tx = random.uniform(-max_translate, max_translate) * W
    ty = random.uniform(-max_translate, max_translate) * H

    shear = np.array([[1.0, shx], [shy, 1.0]], dtype=np.float64)
    rot = np.array([
        [math.cos(angle), -math.sin(angle)],
        [math.sin(angle), math.cos(angle)],
    ], dtype=np.float64)
    fwd = rot @ shear * scale
    inv = np.linalg.inv(fwd)
    center = np.array([W / 2.0, H / 2.0], dtype=np.float64)
    offset = center - inv @ (center + np.array([tx, ty], dtype=np.float64))
    a, b = inv[0, 0], inv[0, 1]
    d, e = inv[1, 0], inv[1, 1]
    c, f = offset[0], offset[1]
    coeffs = (a, b, c, d, e, f)
    image = image.transform(
        (W, H), Image.Transform.AFFINE, coeffs,
        resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0),
    )
    mask = mask.transform(
        (W, H), Image.Transform.AFFINE, coeffs,
        resample=Image.Resampling.NEAREST, fillcolor=IGNORE_INDEX,
    )
    return image, mask


def _color_jitter(image):
    image = image.convert("RGB")
    if random.random() < 0.8:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.65, 1.35))
    if random.random() < 0.8:
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.65, 1.35))
    if random.random() < 0.8:
        image = ImageEnhance.Color(image).enhance(random.uniform(0.5, 1.5))
    if random.random() < 0.4:
        hue_factor = random.uniform(-0.05, 0.05)
        hsv = np.asarray(image.convert("HSV"), dtype=np.int16).copy()
        hsv[..., 0] = (hsv[..., 0] + int(round(hue_factor * 255))) % 256
        image = Image.fromarray(hsv.astype(np.uint8), mode="HSV").convert("RGB")
    if random.random() < 0.4:
        gamma = random.uniform(0.65, 1.5)
        lut = [int(255 * ((i / 255.0) ** gamma)) for i in range(256)] * 3
        image = image.point(lut)
    if random.random() < 0.2:
        image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.8)))
    if random.random() < 0.25:
        arr = np.asarray(image, dtype=np.float32)
        noise = np.random.normal(0.0, random.uniform(2.0, 10.0), arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        image = Image.fromarray(arr)
    return image


def _color_jitter_mild(image):
    """Jitter fotométrico mais fraco e sem hue, preservando cor/textura (corrosion vs marine_growth)."""
    image = image.convert("RGB")
    if random.random() < 0.7:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.25))
    if random.random() < 0.7:
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.25))
    if random.random() < 0.6:
        image = ImageEnhance.Color(image).enhance(random.uniform(0.8, 1.2))
    if random.random() < 0.3:
        gamma = random.uniform(0.8, 1.3)
        lut = [int(255 * ((i / 255.0) ** gamma)) for i in range(256)] * 3
        image = image.point(lut)
    if random.random() < 0.15:
        image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.2)))
    if random.random() < 0.2:
        arr = np.asarray(image, dtype=np.float32)
        noise = np.random.normal(0.0, random.uniform(2.0, 6.0), arr.shape).astype(np.float32)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        image = Image.fromarray(arr)
    return image


def _photometric(image, strong=True):
    image = image.convert("RGB")
    if strong:
        if random.random() < 0.8:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.7, 1.3))
        if random.random() < 0.8:
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.7, 1.3))
        if random.random() < 0.6:
            image = ImageEnhance.Color(image).enhance(random.uniform(0.6, 1.4))
        if random.random() < 0.3:
            gamma = random.uniform(0.7, 1.4)
            lut = [int(255 * ((i / 255.0) ** gamma)) for i in range(256)] * 3
            image = image.point(lut)
        if random.random() < 0.15:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))
        if random.random() < 0.2:
            arr = np.asarray(image, dtype=np.float32)
            noise = np.random.normal(0.0, random.uniform(2.0, 8.0), arr.shape).astype(np.float32)
            arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
            image = Image.fromarray(arr)
    else:
        if random.random() < 0.5:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.2))
        if random.random() < 0.5:
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.2))
        if random.random() < 0.5:
            image = ImageEnhance.Color(image).enhance(random.uniform(0.8, 1.2))
    return image


def _augment(image, mask, mode="strong", defect_crop_prob=0.0, focused_crop_classes=(4,)):
    if mode == "basic":
        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        return _photometric(image, strong=False), mask
    if mode == "strong":
        image, mask = _dihedral(image, mask)
        if random.random() < 0.5:
            image, mask = _random_crop(image, mask)
        if defect_crop_prob > 0 and random.random() < defect_crop_prob:
            image, mask = _class_focused_crop(image, mask, class_ids=focused_crop_classes)
        image = _photometric(image, strong=True)
        return image, mask
    if mode == "strong_v2":
        image, mask = _dihedral(image, mask)
        if random.random() < 0.5:
            image, mask = _random_crop(image, mask)
        if defect_crop_prob > 0 and random.random() < defect_crop_prob:
            image, mask = _class_focused_crop(image, mask, class_ids=focused_crop_classes)
        if random.random() < 0.6:
            image, mask = _random_affine(image, mask)
        image = _color_jitter(image)
        return image, mask
    if mode == "strong_v3":
        image, mask = _dihedral(image, mask)
        if random.random() < 0.5:
            image, mask = _random_crop(image, mask)
        if defect_crop_prob > 0 and random.random() < defect_crop_prob:
            image, mask = _class_focused_crop(image, mask, class_ids=focused_crop_classes)
        if random.random() < 0.6:
            image, mask = _random_affine(
                image, mask, max_rotate=18.0, scale_range=(0.85, 1.15),
                max_translate=0.06, max_shear=6.0,
            )
        image = _color_jitter_mild(image)
        return image, mask
    return image, mask


class SegmentTransform:
    """Transform batch de imagens/máscaras; classe de topo para ser picklable (DataLoader workers)."""

    def __init__(self, processor, augment="none", defect_crop_prob=0.0, focused_crop_classes=(4,)):
        self.processor = processor
        self.augment = augment
        self.defect_crop_prob = defect_crop_prob
        self.focused_crop_classes = tuple(focused_crop_classes)

    def __call__(self, example_batch):
        images = [_as_pil(x, "RGB") for x in example_batch["image"]]
        masks = [_as_pil(x, "L") for x in example_batch["mask"]]
        if self.augment != "none":
            for i in range(len(images)):
                images[i], masks[i] = _augment(
                    images[i], masks[i], mode=self.augment,
                    defect_crop_prob=self.defect_crop_prob,
                    focused_crop_classes=self.focused_crop_classes,
                )
        # segmentation_maps garante que a máscara é redimensionada junto com a
        # imagem (nearest), mantendo o alinhamento espacial.
        inputs = self.processor(images=images, segmentation_maps=masks, return_tensors="pt")
        inputs["labels"] = inputs["labels"].long()
        return inputs


def _make_transform(processor, augment="none", defect_crop_prob=0.0, focused_crop_classes=(4,)):
    return SegmentTransform(
        processor, augment=augment, defect_crop_prob=defect_crop_prob,
        focused_crop_classes=focused_crop_classes,
    )


def get_processor(model_name=PRETRAINED_MODEL, image_size=IMAGE_SIZE):
    return SegformerImageProcessor.from_pretrained(
        model_name,
        do_reduce_labels=False,  # LIACi já usa 0 como background, não reduzir
        size=image_size,
    )


def processor_image_size(processor):
    size = processor.size
    if hasattr(size, "height") and hasattr(size, "width"):
        return {"height": int(size.height), "width": int(size.width)}
    return {"height": int(size["height"]), "width": int(size["width"])}


def get_datasets(
    image_size=IMAGE_SIZE, aug="strong", processor=None,
    defect_crop_prob=0.0, focused_crop_classes=(4,),
):
    """Carrega o dataset LIACi e aplica transformações"""
    ds = load_dataset(DATASET_NAME, DATASET_CONFIG)
    train_ds = ds["train"]
    val_ds = ds["validation"]
    test_ds = ds["test"]

    if processor is None:
        processor = get_processor(image_size=image_size)

    train_ds.set_transform(
        _make_transform(
            processor, augment=aug, defect_crop_prob=defect_crop_prob,
            focused_crop_classes=focused_crop_classes,
        )
    )
    val_ds.set_transform(_make_transform(processor, augment="none"))
    test_ds.set_transform(_make_transform(processor, augment="none"))

    return train_ds, val_ds, test_ds, processor


def get_clean_dataset(
    split="train", image_size=IMAGE_SIZE, processor=None, max_samples=0, seed=42,
):
    """Split sem augmentação (para avaliação limpa de overfitting)."""
    ds = load_dataset(DATASET_NAME, DATASET_CONFIG)[split]
    if processor is None:
        processor = get_processor(image_size=image_size)
    ds.set_transform(_make_transform(processor, augment="none"))
    if max_samples and max_samples < len(ds):
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(ds)), int(max_samples)))
        ds = IndexedDataset(ds, indices)
    return ds, processor


def get_model_and_processor(model_name=PRETRAINED_MODEL, image_size=IMAGE_SIZE, **model_kwargs):
    """Retorna o modelo SegFormer e o processor"""
    model = SegformerForSemanticSegmentation.from_pretrained(
        model_name,
        num_labels=NUM_CLASSES,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
        **model_kwargs,
    )
    return model, get_processor(model_name=model_name, image_size=image_size)


class IndexedDataset(torch.utils.data.Dataset):
    """Wrapper leve para amostrar/oversamplear subconjuntos de um Dataset HF."""

    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]


def get_dataset_stats(split="train", cache_dir="cache"):
    """Conta pixels e presença por classe em um split (com cache JSON)."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"liaci_{split}_stats.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            stats = json.load(f)
    else:
        ds = load_dataset(DATASET_NAME, DATASET_CONFIG)[split]
        pixel_counts = [0] * NUM_CLASSES
        indices_by_class = {str(c): [] for c in range(NUM_CLASSES)}
        for i in range(len(ds)):
            m = np.asarray(ds[i]["mask"])
            counts = np.bincount(m.ravel(), minlength=NUM_CLASSES)[:NUM_CLASSES]
            for c in range(NUM_CLASSES):
                pixel_counts[c] += int(counts[c])
                if counts[c] > 0:
                    indices_by_class[str(c)].append(i)
        total = max(1, sum(pixel_counts))
        stats = {
            "split": split,
            "num_images": len(ds),
            "pixel_counts": pixel_counts,
            "frequencies": [c / total for c in pixel_counts],
            "image_counts": {c: len(v) for c, v in indices_by_class.items()},
            "indices_by_class": indices_by_class,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(stats, f)
    stats["indices_by_class"] = {
        int(k): v for k, v in stats["indices_by_class"].items()
    }
    return stats


def get_class_weights(stats=None, power=0.5, clip=(0.2, 3.0)):
    """Pesos de classe ∝ (1/frequência)^power, normalizados e limitados (clip)."""
    if stats is None:
        stats = get_dataset_stats("train")
    freq = np.maximum(np.asarray(stats["frequencies"], dtype=np.float64), 1e-12)
    w = np.power(1.0 / freq, power)
    w = w / w.mean()
    w = np.clip(w, clip[0], clip[1])
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def build_oversampled_indices(stats=None, repeats=None, mode="rare"):
    """Lista de índices do treino com repetição das imagens que contêm classes raras."""
    if stats is None:
        stats = get_dataset_stats("train")
    if repeats is None:
        repeats = (
            {**RARE_REPEATS, **DEFECT_REPEATS}
            if mode == "defect" else RARE_REPEATS
        )
    n = int(stats["num_images"])
    mult = np.ones(n, dtype=np.int64)
    for cls, rep in repeats.items():
        for idx in stats["indices_by_class"].get(int(cls), []):
            mult[idx] = max(mult[idx], int(rep))
    indices = []
    for i in range(n):
        indices.extend([i] * int(mult[i]))
    return indices


def load_saved_processor(model_dir, fallback_model=PRETRAINED_MODEL, image_size=None):
    kwargs = {"do_reduce_labels": False}
    if image_size is not None:
        kwargs["size"] = image_size
    try:
        return SegformerImageProcessor.from_pretrained(model_dir, **kwargs)
    except Exception:
        return get_processor(fallback_model, image_size or IMAGE_SIZE)