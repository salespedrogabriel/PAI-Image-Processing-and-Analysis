# [PAI] Image Processing and Analysis — Segmentação Semântica de Inspeções Submarinas de Casco de Navio

* **Course:** PAI
* **Semester:** 2026.2
* **Supervisor:** Manoela Kohler
* **Start Date:** August 30th
* **End Date:**
* **Group Members:**
  * Pedro Gabriel Serodio Sales

## Descrição do problema

A inspeção de cascos de navios por ROVs (veículos operados remotamente) gera grandes
volumes de imagens subaquáticas que precisam ser analisadas para identificar o estado
de conservação do casco: crescimento marinho, corrosão, descascamento de pintura,
defeitos estruturais, ânodos, válvulas, hélices etc. O objetivo deste trabalho é
**segmentação semântica** dessas imagens — classificar cada pixel em uma das 11 classes
do dataset LIACi — usando modelos de segmentação profunda (SegFormer e baselines
convolucionais), com foco no tratamento do forte desbalanceamento entre classes
(classes raras como `defect` e `corrosion`) e na avaliação detalhada por classe.

## Base de dados

Utilizamos o subset **LIACi** do benchmark **AQUABENCH** (`TorbenGl/AQUABENCH`, config `liaci`),
uma reformulação do dataset LIACi (Waszak et al., *IEEE JOE*, 2023) com splits,
resolução e convenção de fundo padronizados:

* 11 classes: `background`, `sea_chest_grating`, `paint_peel`, `over_board_valve`,
  `defect`, `corrosion`, `propeller`, `anode`, `bilge_keel`, `marine_growth`, `ship_hull`.
* Splits: 1.233 imagens de treino, 137 de validação e 191 de teste, em 576×1024.
* Forte desbalanceamento (frequência de pixels no treino): `ship_hull` 46,1%,
  `background` 22,0%, `marine_growth` 9,3%, `propeller` 8,0%, `sea_chest_grating` 7,7%,
  `paint_peel` 3,25%, `bilge_keel` 1,87%, `corrosion` 0,62% (139 imagens),
  `anode` 0,56%, `over_board_valve` 0,33% (100 imagens), `defect` 0,21% (52 imagens).
* Métrica oficial do benchmark: **mIoU sobre as classes de primeiro plano (excluindo
  `background`)**. Reportamos também mIoU com todas as classes, pixel accuracy,
  precisão/recall/F1 e IoU por classe.
* Licença do LIACi: CC BY-NC-SA 4.0 (uso não comercial). Citar Waszak et al. (2023) e
  Globisch & Oehmcke (2026, AQUABENCH).

## Metodologia

### Pré-processamento e augmentação

* Imagens redimensionadas com `SegformerImageProcessor` (normalização ImageNet),
  mantendo máscaras alinhadas via `segmentation_maps` (nearest). Resolução de trabalho
  384×672 (múltiplo de 32, aspecto ≈ 9:16) e, nos experimentos de resolução, a nativa
  576×1024.
* Augmentação apenas no treino: grupo diedral completo (flips + rotações de 90°),
  recorte/escala aleatória (0,75–1,0), jitter fotométrico (brilho/contraste/cor,
  gamma, blur gaussiano e ruído), simulando variações de iluminação/turbidez do ROV.

### Modelos e treino

* **SegFormer B0** (`nvidia/mit-b0` ou inicialização `nvidia/segformer-b0-finetuned-ade-512-512`),
  com cabeça de decodificação para 11 classes.
* Loss: entropia cruzada ponderada por 1/√frequência (com clip) e variantes focal /
  Dice; pesos calculados no split de treino.
* Otimizador AdamW, scheduler cosine, warmup de 5%, fp16 (AMP), `seed=42`.
* Seleção do melhor modelo pela **mIoU foreground na validação**; o conjunto de teste
  é reservado para a avaliação final.
* Oversampling das imagens com classes raras (opcional).
* TTA (test-time augmentation) por flip horizontal na avaliação.
* Baselines CNN: U-Net (MobileNetV2) e DeepLabV3+ (ResNet-50) via
  `segmentation_models_pytorch`, mesma pipeline de dados/loss/augmentação.

### Métricas e artefatos

Cada execução salva em `runs/<exp>_<timestamp>/`: `config.json`, logs de treino/validação
(CSV), curva de mIoU, matriz de confusão absoluta e normalizada (CSV/PNG), métricas por
classe (CSV), `summary.json` e figuras de amostras (melhores/piores). `compare_runs.py`
consolida os experimentos.

## Como executar

```powershell
# Treino SegFormer (exemplo da receita principal)
python train.py --exp e2_b0ade_wce --model-name nvidia/segformer-b0-finetuned-ade-512-512 `
  --image-size 384x672 --aug strong --loss weighted_ce --oversample none `
  --lr 1e-4 --epochs 60 --batch-size 2 --grad-accum 8 --scheduler cosine `
  --warmup-ratio 0.05 --fp16

# Avaliação em validação/teste (com TTA opcional)
python eval_model.py --model-dir experiments/e2_b0ade_wce/model --split test --tta hflip

# Baseline CNN (UNet MobileNetV2)
python train_cnn.py --exp e7_unet_mnv2 --arch unet --encoder mobilenet_v2 `
  --image-size 384x672 --aug strong --loss weighted_ce --lr 3e-4 --epochs 60

# Comparação dos experimentos
python compare_runs.py
```

## Experimentos e resultados

### Baseline (E0)

SegFormer B0 inicializado de `nvidia/mit-b0`, resolução 384×672, CE simples, AdamW
lr 6e-5 (linear), 40 épocas, batch efetivo 8. Melhor época pela validação: 36.
Teste (191 imagens): **mIoU todas as classes 0,478 | mIoU foreground 0,451 | pixel
accuracy 0,821**.

| classe | IoU | F1 | precisão | recall | suporte (px) |
|---|---|---|---|---|---|
| ship_hull | 0.773 | 0.872 | 0.852 | 0.893 | 22.406.756 |
| propeller | 0.737 | 0.849 | 0.809 | 0.892 | 4.173.991 |
| sea_chest_grating | 0.717 | 0.835 | 0.790 | 0.885 | 3.793.526 |
| over_board_valve | 0.644 | 0.784 | 0.734 | 0.841 | 157.687 |
| marine_growth | 0.464 | 0.634 | 0.713 | 0.570 | 3.920.447 |
| bilge_keel | 0.448 | 0.618 | 0.625 | 0.612 | 1.246.316 |
| anode | 0.390 | 0.561 | 0.604 | 0.524 | 195.606 |
| paint_peel | 0.291 | 0.451 | 0.438 | 0.464 | 1.454.438 |
| corrosion | 0.042 | 0.081 | 0.320 | 0.046 | 476.696 |
| defect | 0.000 | 0.000 | 0.000 | 0.000 | 20.477 |
| *(background)* | 0.747 | 0.855 | 0.887 | 0.825 | 11.441.228 |

Principais confusões: `corrosion` → marine_growth (42%), paint_peel (25%) e ship_hull
(21%); `defect` → propeller (68%); `paint_peel` → ship_hull (26%). O gargalo está nas
classes raras/de superfície, motivando loss ponderada, resolução nativa, augmentação
mais forte, inicialização com decoder pré-treinado e oversampling.

### TTA (E1)

No baseline, em validação: sem TTA mIoU fg 0,4405; com flip horizontal 0,4434; com
flip H+V 0,4401. Adotamos TTA de flip horizontal na avaliação final.

### Experimentos em andamento (E2–E7)

Receita v1: B0 ADE20K (`nvidia/segformer-b0-finetuned-ade-512-512`) + loss weighted CE
(1/√frequência) + augmentação forte + cosine + lr 1e-4 + batch efetivo 16 + fp16;
seguida por comparações de loss (focal/CE+Dice), oversampling de classes raras,
resolução nativa 576×1024, B1/B2 e baselines CNN (U-Net MobileNetV2 / DeepLabV3+).
Os resultados serão consolidados em `compare_runs.py` e atualizados aqui.

## Referências

* Waszak, M., Cardaillac, A., Elvesæter, B., Rødølen, F., Ludvigsen, M. (2023).
  *Semantic Segmentation in Underwater Ship Inspections: Benchmark and Data Set*.
  IEEE Journal of Oceanic Engineering, 48(2), 462–473.
* Globisch, T., Oehmcke, S. (2026). *AQUABENCH: Evaluating Vision Foundation Models
  for Underwater Segmentation*. ECCV Workshops.
