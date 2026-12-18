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
  O perfil padrão `--aug strong_v2` adiciona rotação arbitrária (±25°), random
  affine (escala 0,8–1,2, translação ±8%, shear ±8°; máscara em nearest e bordas
  ignoradas com `255`) e um ColorJitter mais forte (incluindo matiz); `--aug strong`
  reproduz a augmentação anterior. O flag `--defect-crop-prob` (default `0.5`) aplica,
  com essa probabilidade, um crop/zoom em torno de um pixel da classe `defect` em
  imagens que a contêm (escala 55–85%), mantendo o alinhamento da máscara.

### Modelos e treino

* **SegFormer B0** (`nvidia/mit-b0` ou inicialização `nvidia/segformer-b0-finetuned-ade-512-512`),
  com cabeça de decodificação para 11 classes.
* Loss: entropia cruzada ponderada por 1/√frequência (com clip) e variantes focal /
  Dice; pesos calculados no split de treino.
* Otimizador AdamW, scheduler cosine, warmup de 5%, fp16 (AMP), `seed=42`.
* Seleção do melhor modelo pela **mIoU foreground na validação**; o conjunto de teste
  é reservado para a avaliação final.
* Oversampling das imagens com classes raras: o padrão `--oversample defect` repete
  `defect` 6× mantendo os repeats das demais classes raras; `--oversample rare` repete
  as classes raras (defect 3×) e `--oversample none` desativa.
* TTA (test-time augmentation) por flip horizontal na avaliação.
* Baselines CNN: U-Net (MobileNetV2) e DeepLabV3+ (ResNet-50) via
  `segmentation_models_pytorch`, mesma pipeline de dados/loss/augmentação.

### Métricas e artefatos

Cada execução salva em `runs/<exp>_<timestamp>/`: `config.json`, logs de treino/validação
(CSV), curva de mIoU, matriz de confusão absoluta e normalizada (CSV/PNG), métricas por
classe (CSV), `summary.json` e figuras de amostras (melhores/piores). `compare_runs.py`
consolida os experimentos.

* `per_class_metrics.csv` é gravado em formato pt-BR para leitura direta no Excel:
  delimitador `;`, decimal `,`, métricas em 0–1 com 4 casas (`0,8455`) e `support`
  inteiro. O `summary.json` continua numérico para scripts/comparações.
* `epoch_metrics.csv` registra por época: `epoch`, `train_loss`, `train_accuracy`,
  `train_precision`, `train_recall`, `train_f1`, `val_accuracy`, `val_precision`,
  `val_recall`, `val_f1`, `test_accuracy`, `test_precision`, `test_recall`, `test_f1`,
  `train_time_s`, `val_time_s`, `test_time_s`, `epoch_time_s`, com uma linha final
  `TOTAL` somando os tempos. As métricas de treino são coletadas online durante o loop
  (sem passada extra), as de validação vêm do `compute_metrics` do Trainer e as de teste
  de uma avaliação do split de teste ao fim de cada época, sem TTA (acrescenta ~20 s por
  época). Acurácias de pixel em porcentagem (`77,25%`), precision/recall/F1 como média
  macro sobre todas as classes presentes (`0,8455`) e tempos em segundos (`123,45`).
  Os totais também ficam em `run_info.json` e no config do modelo (`timings`).
* O `eval_model.py` mantém a pasta própria da execução e também copia os resultados para
  a pasta do treino que gerou o modelo (`runs/<treino>/test/`, ou
  `runs/<treino>/val_eval/` para `--split val`). O `summary.json` registra o tempo total
  da avaliação em `metrics.eval_time_s`.

## Como executar

Os defaults do `train.py` correspondem à receita principal: SegFormer B0 inicializado
em `nvidia/segformer-b0-finetuned-ade-512-512`, 384×672, `aug=strong_v2`,
`oversample=defect`, `defect-crop-prob=0.5`, weighted CE, cosine, lr 1e-4, 60 épocas,
batch 2 × grad-accum 8 (efetivo 16), fp16. O modelo final é salvo em
`experiments/<exp>/model` e os logs em `runs/<exp>_<timestamp>/` (incluindo a avaliação
de validação com métricas por classe em `runs/.../val/`).

```powershell
# Treino (receita principal; sobrescreva flags para variar experimentos)
python train.py

# Avaliação no teste: usa automaticamente o modelo mais recente de experiments/*/model
# (fallback: ./segformer-liaci-final), com TTA de flip horizontal por padrão
python eval_model.py

# Opcional: especificar modelo/sem TTA/validação
python eval_model.py --model-dir experiments/segformer/model --split val --tta none

# Baseline CNN (UNet MobileNetV2)
python train_cnn.py --exp e7_unet_mnv2 --arch unet --encoder mobilenet_v2

# Baselines/ablações: receita anterior ou sem os ajustes de defect
python train.py --exp baseline_old --aug strong --oversample none --defect-crop-prob 0
python train.py --exp e_def_aug --aug strong_v2 --oversample none --defect-crop-prob 0
python train.py --exp e_def_os --aug strong_v2 --oversample defect --defect-crop-prob 0

# Opcional: ajuste de loss/peso complementar (sem mudança de código)
python train.py --exp e_def_loss --loss weighted_ce_dice --weight-clip-max 4.0

# Comparação dos experimentos
python compare_runs.py
```

> Observação: o `data.py` define `USE_HUB_KERNELS=NO`, desativando a kernelização
> remota opcional do `transformers` (que pode tentar baixar kernels do HF Hub e falhar
> com HTTP 429 durante `model.eval()`). O modelo usa o fallback PyTorch padrão.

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

### Receita v1 (E2)

SegFormer B0 inicializado em `nvidia/segformer-b0-finetuned-ade-512-512`, resolução
384×672, augmentação forte, weighted CE (1/√frequência), cosine, lr 1e-4, 60 épocas,
batch efetivo 16, fp16. Melhor época pela validação: 44 (**val mIoU fg 0,505**).
Teste com TTA de flip horizontal: **mIoU todas 0,488 | mIoU foreground 0,464 | pixel
accuracy 0,810**. Destaques: `corrosion` 0,042 → **0,238** (recall 0,47),
`anode` 0,390 → 0,434, `marine_growth` 0,464 → 0,505, `over_board_valve` 0,644 → 0,531;
`defect` permaneceu 0.000 (classe mais rara).

Próximos experimentos: comparação de losses (focal/CE+Dice), oversampling de classes
raras, resolução nativa 576×1024, B1/B2 e baselines CNN (U-Net MobileNetV2 /
DeepLabV3+).

## Referências

* Waszak, M., Cardaillac, A., Elvesæter, B., Rødølen, F., Ludvigsen, M. (2023).
  *Semantic Segmentation in Underwater Ship Inspections: Benchmark and Data Set*.
  IEEE Journal of Oceanic Engineering, 48(2), 462–473.
* Globisch, T., Oehmcke, S. (2026). *AQUABENCH: Evaluating Vision Foundation Models
  for Underwater Segmentation*. ECCV Workshops.
