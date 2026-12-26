# [PAI] Image Processing and Analysis — Segmentação Semântica de Inspeções Submarinas de Casco de Navio

* **Course:** PAI
* **Semester:** 2026.2
* **Supervisor:** Manoela Kohler
* **Start Date:** July 22th
* **End Date:** August 30th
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
classe (CSV), `summary.json` e figuras de amostras. `compare_runs.py`
consolida os experimentos.

* **Uso das amostras**: no treino, o `Trainer` usa `RandomSampler` (embaralha todas as
  amostras do índice, inclusive as repetidas pelo oversampling, a cada época; `seed`
  controla a ordem) e `dataloader_drop_last=False`, então todas são vistas por época.
  Validação e teste são avaliados inteiros com `shuffle=False` (a ordem é fixa, mas
  nenhuma imagem é descartada; `num_samples` no `config.json` confere com o split).
  As figuras em `samples/` são apenas uma seleção ilustrativa: `--samples-mode
  best_worst` escolhe as piores/melhores por IoU foreground, `random` escolhe
  aleatoriamente sem reposição e `mixed` (default) pega 1 pior + 1 melhor + o restante
  aleatório sem repetição; `--samples-seed` fixa a semente (se omitida, um seed novo é
  gerado por avaliação e registrado). O arquivo `samples/samples.json` grava os índices,
  o motivo e o seed, e figuras `sample_*.png` antigas são removidas antes de salvar
  (evitando acúmulo nas pastas `test/` e `val_eval/` de um treino reutilizadas por
  vários `eval_model.py`).

* `per_class_metrics.csv` é gravado em formato pt-BR para leitura direta no Excel:
  delimitador `;`, decimal `,`, métricas em 0–1 com 4 casas (`0,8455`) e `support`
  inteiro. O `summary.json` continua numérico para scripts/comparações.
* `epoch_metrics.csv` registra por época: `epoch`, `train_loss`,
  `train_pixel_accuracy`, `train_precision`, `train_recall`, `train_f1`,
  `val_pixel_accuracy`, `val_precision`, `val_recall`, `val_f1`,
  `test_pixel_accuracy`, `test_precision`, `test_recall`, `test_f1`,
  `train_time_s`, `val_time_s`, `test_time_s`, `epoch_time_s`, com uma linha final
  `TOTAL` somando os tempos. As métricas de treino são coletadas online durante o loop
  (sem passada extra), as de validação vêm do `compute_metrics` do Trainer e as de teste
  de uma avaliação do split de teste ao fim de cada época, sem TTA. As colunas
  `*_pixel_accuracy` são a fração de pixels corretos (porcentagem, ex.: `77,25%`);
  `*_precision`, `*_recall` e `*_f1` são médias macro sobre as classes presentes
  (`0,8455`); tempos em segundos (`123,45`). No `summary.json`, `pixel_accuracy` é a
  acurácia de pixel e `mean_accuracy` (= `macro_recall`) é a média de recall por classe.
  Atenção: as métricas de treino são calculadas sobre batches **aumentados e
  oversampleados** (crops de defect, rotações/affine, bordas ignoradas), então a macro
  recall de treino fica inflada e não deve ser comparada diretamente com validação/teste.
  Os totais também ficam em `run_info.json` e no config do modelo (`timings`).
  `--clean-train-eval N` avalia ao final o melhor checkpoint em `N` imagens do treino
  sem augmentação, salvando em `runs/.../train_eval/` para medir overfitting de forma
  honesta.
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

### Receita v2 (run `segformer_2026-12-21_09-36-34`) e diagnóstico

Configuração: SegFormer B0 ADE-512, 384×672, `aug=strong_v2`, `defect_crop_prob=0.5`,
`oversample=defect`, weighted CE, cosine lr 1e-4, 60 épocas, batch 2 × grad_accum 8
(efetivo 16), `weight_decay=0.01`, fp16. Melhor validação: época 49, **mIoU fg 0,5270**
(mIoU total 0,5495, pixel acc 84,5%, macro F1 0,6851). Teste com TTA hflip (run
`2026-12-21_17-12-27`): **mIoU fg 0,4905 | mIoU total 0,5133 | pixel acc 81,5% |
macro P 0,642 / R 0,704 / F1 0,657**.

Principais confusões no teste (linhas = real):
- `defect`: IoU 0,188, recall 26,2%, precision 39,7%; 47,0% vira `propeller`, 17,6%
  `sea_chest_grating` (classe com 0,04% dos pixels de teste e 52 imagens no treino).
- `corrosion`: IoU 0,312, recall 40,0%, precision 58,6%; 31,7% vira `marine_growth`,
  10,8% `paint_peel`, 10,4% `ship_hull`.
- `paint_peel`: IoU 0,340, recall 57,9%, precision 45,1%; 19,5% vira `ship_hull`,
  6,5% `marine_growth`.
- `over_board_valve` (R 93,9% / P 54,6%) e `anode` (R 79,9% / P 41,8%) estão
  super-preditos; `ship_hull` é o principal destino de falsos positivos e erros.
- `marine_growth`: recall 55,1%, precision 71,0%; 16,6% vira `propeller`.

Interpretação das métricas: `pixel_accuracy` (81,5%) é dominada pelas 5 classes que
somam 92,8% dos pixels (`ship_hull` 45,5%, `background` 23,2%, `propeller` 8,5%,
`marine_growth` 8,0%, `sea_chest_grating` 7,7%), enquanto precision/recall/F1 são médias
macro sobre 11 classes (com peso igual para `defect` e `ship_hull`). A proximidade entre
pixel accuracy e macro recall no treino vem do oversampling/crops de `defect` e das
augmentações, que inflam a macro recall online; validação e teste são a referência.

Regularização e otimização:
- Já há regularização: `weight_decay=0.01` no AdamW é weight decay desacoplado (efeito
  L2), além de `drop_path_rate=0.1` e `classifier_dropout_prob=0.1`. Dropout de
  hidden/attention pode ser testado leve (ex.: 0.05) via `--hidden-dropout` /
  `--attention-dropout`. L1 não é recomendado para SegFormer (exigiria penalidade
  customizada e tende a prejudicar representações); prefira ajustar weight decay ou
  augmentação. O gargalo atual é subajuste em classes raras, não overfitting clássico.
- LR: a cosine+warmup funcionou e o melhor checkpoint ocorreu no fim da curva (LR já
  baixo). LR constante `1e-4` tende a oscilar; se testar constante, use `3e-5–5e-5` com
  warmup (`--scheduler constant_with_warmup --warmup-ratio 0.05`) e seleção por melhor
  validação. Alternativa: `--scheduler cosine_with_min_lr --min-lr-ratio 0.05` para não
  levar o LR a zero.
- Batch: SegFormer usa LayerNorm (não BatchNorm), então batch pequeno não degrada
  estatísticas. `--batch-size 4 --grad-accum 4` mantém o efetivo 16 e tende a melhorar
  throughput; efetivo 32 (`4 × 8`) é possível com ajuste de LR/épocas.
- AdamW (`adamw_torch`) já é adequado; manter.

Novas opções implementadas:
- `calibrate_bias.py`: ajusta bias aditivo por classe nos logits em validação
  (coordinate ascent maximizando mIoU foreground), com holdout opcional para checar
  generalização; gera `class_bias.json` para `eval_model.py --class-bias`.
- `--focused-crop-classes defect,corrosion,paint_peel` e `--focused-crop-prob`: crop
  focado em múltiplas classes raras (`--defect-crop-prob` continua aceito).
- `--aug strong_v3`: jitter fotométrico mais fraco e sem hue (preserva cor/textura para
  distinguir `corrosion` de `marine_growth`).
- `--loss weighted_focal_dice` e `--class-weights defect=3.5,corrosion=2.2,...` para
  ajustar pesos sem mudar código; `--oversample-repeats` para repetições customizadas.
- `--val-tta`, `--clean-train-eval`, `--scheduler constant/constant_with_warmup/
  cosine_with_min_lr`, `--min-lr-ratio` e flags de dropout.
- Colunas do `epoch_metrics.csv` renomeadas para `*_pixel_accuracy`.

Roteiro sugerido (selecionar sempre por validação; testar só ao final):
1. Sem retreinar: comparar `eval_model.py --split val --tta none|hflip|hvflip` e
   `--image-size 576x1024`; rodar `calibrate_bias.py --holdout 0.25` e aplicar
   `--class-bias` no teste apenas se o holdout melhorar.
2. Retreino A (loss/pesos): `--loss weighted_ce_dice --dice-weight 0.5
   --class-weights defect=3.5,corrosion=2.2,marine_growth=0.55,over_board_valve=1.1,anode=1.0,bilge_keel=0.7
   --max-grad-norm 2.0`. Reduzir pesos de valve/anode/bilge_keel (super-preditos) e
   aumentar defect/corrosion/marine_growth (sub-recall).
3. Retreino B (dados): melhor de A + `--aug strong_v3 --focused-crop-classes
   defect,corrosion,paint_peel --focused-crop-prob 0.5` e repetições extras de imagens
   com corrosion via `--oversample-repeats defect=6,corrosion=3,paint_peel=2`.
4. Retreino C (capacidade/resolução): B1 ADE-512 em 384×672 ou B0 em 512×896/576×1024
   (batch 1 × grad_accum 16 e/ou `--grad-checkpointing` se faltar VRAM na GPU de 8 GB),
   avaliando na resolução correspondente.
5. Calibrar bias no melhor checkpoint validado e reportar val/teste.

Exemplos de comandos:
```powershell
# Calibração de viés em validação (com holdout interno)
python calibrate_bias.py --model-dir experiments/segformer/model --split val --tta hflip --holdout 0.25

# Avaliação com bias calibrado
python eval_model.py --split test --tta hflip --class-bias runs/calib_<timestamp>/class_bias.json

# Avaliação em resolução maior sem retreinar
python eval_model.py --split val --tta hflip --image-size 576x1024

# Retreino com loss combinada e pesos ajustados
python train.py --exp e_v3_ce_dice --loss weighted_ce_dice --dice-weight 0.5 --class-weights "defect=3.5,corrosion=2.2,marine_growth=0.55,over_board_valve=1.1,anode=1.0,bilge_keel=0.7" --max-grad-norm 2.0 --val-tta hflip --clean-train-eval 200
```

### Resultados consolidados das rodadas de 5 seeds (v3, v5 e v6)

Todas as rodadas de 5 seeds usam a mesma base: SegFormer B0 ADE-512, `aug=strong_v3`,
`weighted_ce_dice` com `dice_weight=0.5`, AdamW (cosine + warmup, lr 1e-4), batch 4 ×
grad_accum 4, `--max-grad-norm 2.0`, seleção de checkpoint pela validação **sem TTA** e
avaliação final com TTA `hvflip` (melhor TTA em validação e teste nas 5 seeds da v3;
`none` foi pior e `hflip` intermediária).

| Receita | Resolução | Épocas | Val mIoU_fg | Teste mIoU_fg | Teste macro F1 | Pixel acc (teste) | Modelos |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v3 baseline (5 seeds) | 384×672 | 52 | 0,532 ± 0,010 | 0,504 ± 0,015 | 0,667 ± 0,013 | 0,820 ± 0,007 | `experiments/v3_baseline/sXX/model` |
| v4 regularização (1 seed, descartada) | 384×672 | 52 | 0,541 | 0,499 (hflip) | 0,661 | 0,821 | `experiments/e_v4_reg_bilge/model` |
| v5 resolução (5 seeds) | 512×896 | 52 | 0,528 ± 0,008 | **0,511 ± 0,010** | 0,674 ± 0,010 | 0,821 ± 0,002 | `experiments/v5_res512/sXX/model` |
| v6 balanceada (5 seeds) | 512×896 | 47 | 0,531 ± 0,014 | 0,510 ± 0,007 | 0,673 ± 0,005 | 0,821 ± 0,007 | `experiments/v6_balance/sXX/model` |

- As três rodadas são estatisticamente indistinguíveis no teste (teste t pareado,
  p ≥ 0,23): v5 − v3 = +0,0066 ± 0,0127 (p ≈ 0,31; Wilcoxon p ≈ 0,44); v6 − v5 =
  −0,0010 ± 0,0095 (p ≈ 0,82); v6 − v3 = +0,0056 ± 0,0095 (p ≈ 0,26). A v3 é a mais
  barata (~3,5 h/seed); a v5 tem a maior média; a v6 tem a menor variabilidade
  (dp 0,007 no mIoU_fg e 0,005 no macro F1).
- v3 → v5: ganhos em `anode` (IoU 0,430 → 0,494), `defect` (0,192 → 0,212),
  `paint_peel` (0,364 → 0,380) e `marine_growth` (0,503 → 0,517); regressão em
  `bilge_keel` (0,465 → 0,419).
- v5 → v6 (rebalanceamento): recupera parcialmente `bilge_keel` (0,419 → 0,441) e
  melhora `paint_peel` (0,380 → 0,393) e `corrosion` (0,298 → 0,304), mas reduz `anode`
  (0,494 → 0,470), `defect` (0,212 → 0,205) e `over_board_valve` (0,554 → 0,543).
  Da v3 para a v6: `paint_peel` +0,029, `anode` +0,040, `defect` +0,013, `bilge_keel`
  −0,024.
- Confusões persistentes nas três rodadas: `defect` → `propeller` (45% do recall
  perdido) e `paint_peel`; `corrosion` → `marine_growth` (36%) e `ship_hull`;
  `paint_peel`/`bilge_keel` → `ship_hull`; `over_board_valve`/`anode` super-preditos.
- Tempo de treino por seed: ~3,5 h na v3 (384×672), 4,5 h na v5 e 4,8 h na v6
  (512×896, RTX 2070 SUPER 8 GB). Logs: `runs/e_v6_sXX_<timestamp>/` (com `val/` e
  `train_eval/`) e `runs/e_v6_sXX_test_<timestamp>/`.

### Comandos das rodadas de 5 seeds (v3, v5 e v6)

Comandos executados em PowerShell, repetindo para `s = 42..46`. A Rodada 2 (v5) usa o
mesmo comando da Rodada 1, trocando `--exp`/`--out-dir`, adicionando `--image-size 512x896`
e usando `--val-tta hvflip`. A Rodada 3 (v6) mantém a base da v5 e altera apenas o
balanceamento: `bilge_keel` de 0,7 → 1,0, `corrosion` e `defect` de 3,0 → 3,3,
`bilge_keel` nos crops focados (`defect,corrosion,bilge_keel`, prob 0,6) e repetições
`defect=6,corrosion=5,over_board_valve=2,anode=2,bilge_keel=3` (2.624 amostras; 47 épocas
para manter o orçamento de passos da v5).

```powershell
# Rodada 1 (v3, 384x672)
python train.py --exp "e_v3_s$s" --out-dir "experiments/v3_baseline/s$s" --seed $s `
  --aug strong_v3 --loss weighted_ce_dice --dice-weight 0.5 `
  --class-weights "corrosion=3.0,defect=3.0,over_board_valve=1.6,anode=1.1,bilge_keel=0.7" `
  --focused-crop-classes defect,corrosion --focused-crop-prob 0.5 `
  --oversample-repeats "defect=6,corrosion=4,over_board_valve=2,anode=2,bilge_keel=2" `
  --batch-size 4 --grad-accum 4 --max-grad-norm 2.0 --epochs 52 `
  --val-tta none --clean-train-eval 200

# Rodada 2 (v5, 512x896): mesmo comando com
#   --exp "e_v5_s$s" --out-dir "experiments/v5_res512/s$s" --image-size 512x896 --val-tta hvflip

# Rodada 3 (v6, 512x896, balanceada)
python train.py --exp "e_v6_s$s" --out-dir "experiments/v6_balance/s$s" --seed $s `
  --image-size 512x896 --aug strong_v3 --loss weighted_ce_dice --dice-weight 0.5 `
  --class-weights "corrosion=3.3,defect=3.3,over_board_valve=1.6,anode=1.1,bilge_keel=1.0" `
  --focused-crop-classes defect,corrosion,bilge_keel --focused-crop-prob 0.6 `
  --oversample-repeats "defect=6,corrosion=5,over_board_valve=2,anode=2,bilge_keel=3" `
  --batch-size 4 --grad-accum 4 --max-grad-norm 2.0 --epochs 47 `
  --val-tta hvflip --clean-train-eval 200
```

**Avaliação.** Quando `--val-tta` é informado, o `train.py` já salva a validação com TTA em
`runs/EXP_<timestamp>/val/`. O teste foi avaliado com:

```powershell
python eval_model.py --model-dir "experiments/<rodada>/s$s/model" --split test `
  --tta hvflip --name "e_<versao>_s${s}_test"
```

Os valores da v3 com TTA `hvflip` (Tabelas 4–6 do relatório) foram obtidos reavaliando os
mesmos modelos com `--tta hvflip`. Em caso de OOM em 512×896, usar
`--batch-size 2 --grad-accum 8`. Estatísticas consolidadas das três rodadas (por seed, por
classe e testes pareados) em `relatorio/dados/comparacao_v3_v5_v6.json`.

### Estrutura de arquivos e artefatos

- `runs/EXP_TIMESTAMP/`: configuração, logs (`epoch_metrics.csv`, `eval_log.csv`),
  matrizes de confusão (CSV e PNG), métricas por classe, `summary.json`, `run_info.json` e
  subpastas `val/`, `test/`, `train_eval/` e `samples/`.
- `experiments/`: modelos e `train_config.json` por rodada e seed (`v3_baseline/sXX`,
  `v5_res512/sXX`, `v6_balance/sXX`) e modelos únicos das receitas v3/v4.
- `relatorio/dados/`: `v3_hvflip_5seeds.json` (avaliação da v3 com TTA `hvflip`, por
  seed) e `comparacao_v3_v5_v6.json` (estatísticas das três rodadas, por classe e por
  seed).
- `relatorio/relatorio.tex`, `relatorio/figuras/` e `relatorio/gerar_figuras.py`: fonte,
  figuras e script que regenera as figuras a partir de `runs/` e `relatorio/dados/`.

Outros experimentos possíveis, caso haja tempo: focal ponderado (`weighted_focal_dice`),
SegFormer B1 ADE-512 (batch 2 × 8 ou `--grad-checkpointing`), EMA/SWA e ensemble dos
checkpoints das 5 seeds, copy-paste de patches de classes raras, Lovász-Softmax,
baselines CNN (U-Net MobileNetV2 / DeepLabV3+). A matriz de confusão, as figuras e os
testes estatísticos das rodadas estão detalhados em
[`relatorio/relatorio.tex`](relatorio/relatorio.tex).

## Relatório LaTeX

O documento consolidado do projeto (metodologia, implementação, resultados por receita,
três rodadas de 5 seeds — v3, v5 e v6 —, análise de confusões e trabalhos futuros) está
em [`relatorio/relatorio.tex`](relatorio/relatorio.tex), com o PDF compilado em
[`relatorio/relatorio.pdf`](relatorio/relatorio.pdf) e as figuras em
`relatorio/figuras/` (regeneráveis com `python relatorio/gerar_figuras.py`). Para compilar
no Overleaf, envie a pasta `relatorio/` completa (`relatorio.tex` + `figuras/`) ou copie o
conteúdo do `.tex` e faça upload das figuras.

## Referências

* Waszak, M., Cardaillac, A., Elvesæter, B., Rødølen, F., Ludvigsen, M. (2023).
  *Semantic Segmentation in Underwater Ship Inspections: Benchmark and Data Set*.
  IEEE Journal of Oceanic Engineering, 48(2), 462–473.
* Globisch, T., Oehmcke, S. (2026). *AQUABENCH: Evaluating Vision Foundation Models
  for Underwater Segmentation*. ECCV Workshops.
