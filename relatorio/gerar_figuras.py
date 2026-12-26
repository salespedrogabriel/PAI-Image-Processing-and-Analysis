"""Gera as figuras do relatório a partir dos artefatos em runs/ e relatorio/dados/.

Uso (a partir da raiz do repositório):
    python relatorio/gerar_figuras.py
"""
import csv
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "relatorio/figuras"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.grid": False})

CLASSES = [
    "background", "sea_chest_grating", "paint_peel", "over_board_valve",
    "defect", "corrosion", "propeller", "anode", "bilge_keel",
    "marine_growth", "ship_hull",
]
SEEDS = [42, 43, 44, 45, 46]
FREQ = [21.985, 7.711, 3.253, 0.332, 0.210, 0.619, 7.974, 0.562, 1.873, 9.332, 46.149]
IMG_TRAIN = [1206, 233, 569, 100, 52, 139, 344, 359, 129, 532, 1070]
IMG_TEST = [186, 38, 95, 20, 7, 23, 48, 52, 23, 80, 163]

COMP = json.load(open("relatorio/dados/comparacao_v3_v5_v6.json", encoding="utf-8"))
RECIPES = ["v3", "v5", "v6"]
COLORS = {"v3": "#55A868", "v5": "#8172B3", "v6": "#4C9F9F"}
LABELS = {"v3": "v3 (384×672)", "v5": "v5 (512×896)", "v6": "v6 (512×896, balanceada)"}

# 1) Distribuição de classes
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
order = np.argsort(FREQ)
y = np.arange(len(CLASSES))
axes[0].barh(y, [FREQ[i] for i in order], color="#4C72B0")
axes[0].set_yticks(y)
axes[0].set_yticklabels([CLASSES[i] for i in order], fontsize=8)
axes[0].set_xscale("log")
axes[0].set_xlabel("Frequência de pixels no treino (%) — escala log")
for yi, i in enumerate(order):
    axes[0].text(FREQ[i] * 1.08, yi, f"{FREQ[i]:.2f}%", va="center", fontsize=7)
axes[0].set_xlim(0.1, 100)
axes[1].barh(y, [IMG_TRAIN[i] for i in order], color="#DD8452", label="Treino")
axes[1].barh(
    y, [IMG_TEST[i] for i in order],
    left=[IMG_TRAIN[i] for i in order], color="#55A868", label="Teste",
)
axes[1].set_yticks(y)
axes[1].set_yticklabels([CLASSES[i] for i in order], fontsize=8)
axes[1].set_xlabel("Nº de imagens contendo a classe")
axes[1].legend(fontsize=8)
axes[1].set_xlim(0, 1300)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_distribuicao_classes.pdf"))
plt.close(fig)

# 2) Evolução do mIoU fg no teste (E0 -> v6)
recipes = ["E0 baseline", "v1", "v2", "v3", "v4", "v3 5 seeds", "v5 5 seeds", "v6 5 seeds"]
test_fg = [0.4507, 0.4635, 0.4905, 0.5170, 0.4988]
test_sd = [0.0, 0.0, 0.0, 0.0, 0.0]
ttas = ["none", "hflip", "hflip", "hflip", "hflip"]
for tag in ["v3", "v5", "v6"]:
    test_fg.append(COMP["recipes"][tag]["test_fg"]["mean"])
    test_sd.append(COMP["recipes"][tag]["test_fg"]["sd"])
    ttas.append("hvflip")
fig, ax = plt.subplots(figsize=(10.0, 4.2))
colors = ["#8C8C8C", "#4C72B0", "#4C72B0", "#55A868", "#C44E52", "#55A868", "#8172B3", "#4C9F9F"]
bars = ax.bar(recipes, test_fg, color=colors, width=0.62, yerr=test_sd, capsize=4)
ax.set_ylabel("mIoU foreground no teste")
ax.set_ylim(0.40, 0.56)
ax.set_title("Evolução do mIoU foreground no conjunto de teste (TTA indicada sob cada barra)")
for b, v, sd, t in zip(bars, test_fg, test_sd, ttas):
    ax.text(
        b.get_x() + b.get_width() / 2, v + sd + 0.004, f"{v:.3f}\n({t})",
        ha="center", va="bottom", fontsize=8,
    )
ax.tick_params(axis="x", labelrotation=15)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_evolucao_miou_teste.pdf"))
plt.close(fig)

# 3) IoU por classe no teste: v3 vs v5 vs v6 (5 seeds, TTA hvflip)
x = np.arange(len(CLASSES))
w = 0.27
fig, ax = plt.subplots(figsize=(10.5, 4.6))
for k, tag in enumerate(RECIPES):
    means = [COMP["per_class_test"][c][tag]["mean"] for c in CLASSES]
    sds = [COMP["per_class_test"][c][tag]["sd"] for c in CLASSES]
    ax.bar(x + (k - 1) * w, means, w, yerr=sds, capsize=2.2, label=LABELS[tag],
           color=COLORS[tag], error_kw={"elinewidth": 0.8})
ax.set_xticks(x)
ax.set_xticklabels(CLASSES, rotation=35, ha="right", fontsize=8)
ax.set_ylabel("IoU no teste")
ax.set_title("IoU por classe no teste: v3 vs v5 vs v6 (média ± dp de 5 seeds, TTA hvflip)")
ax.legend(fontsize=8, ncol=3)
ax.set_ylim(0, 1.0)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_iou_por_classe_v3_v5_v6.pdf"))
plt.close(fig)


# 4) Matriz de confusão normalizada média da v6 (5 seeds, teste, TTA hvflip)
cms = []
for s in SEEDS:
    d = sorted(glob.glob(f"runs/e_v6_s{s}_test_*"))[0]
    with open(os.path.join(d, "confusion_matrix.csv"), encoding="utf-8") as f:
        rows = list(csv.reader(f))
    cms.append(np.array([[int(float(v)) for v in r[1:]] for r in rows[1:]], dtype=float))
cm = np.mean(cms, axis=0)
cmn = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(8.6, 7.2))
im = ax.imshow(cmn, cmap="BuGn", vmin=0, vmax=1.0)
ax.set_xticks(range(len(CLASSES)))
ax.set_yticks(range(len(CLASSES)))
ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=7.5)
ax.set_yticklabels(CLASSES, fontsize=7.5)
ax.set_xlabel("Predito")
ax.set_ylabel("Real")
ax.set_title("Matriz de confusão normalizada (teste, média dos 5 seeds da v6)", fontsize=10)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        if cmn[i, j] >= 0.005:
            ax.text(
                j, i, f"{cmn[i, j] * 100:.1f}", ha="center", va="center",
                fontsize=6.2, color="white" if cmn[i, j] > 0.55 else "black",
            )
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_matriz_confusao_v6_media.pdf"))
plt.close(fig)

print("Figuras geradas em", OUT)
