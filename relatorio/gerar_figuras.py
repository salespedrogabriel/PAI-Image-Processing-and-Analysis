"""Gera as figuras do relatório a partir dos artefatos em runs/.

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

classes = [
    "background", "sea_chest_grating", "paint_peel", "over_board_valve",
    "defect", "corrosion", "propeller", "anode", "bilge_keel",
    "marine_growth", "ship_hull",
]
freq = [21.985, 7.711, 3.253, 0.332, 0.210, 0.619, 7.974, 0.562, 1.873, 9.332, 46.149]
img_train = [1206, 233, 569, 100, 52, 139, 344, 359, 129, 532, 1070]
img_test = [186, 38, 95, 20, 7, 23, 48, 52, 23, 80, 163]

# 1) Distribuição de classes
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
order = np.argsort(freq)
y = np.arange(len(classes))
axes[0].barh(y, [freq[i] for i in order], color="#4C72B0")
axes[0].set_yticks(y)
axes[0].set_yticklabels([classes[i] for i in order], fontsize=8)
axes[0].set_xscale("log")
axes[0].set_xlabel("Frequência de pixels no treino (%) — escala log")
for yi, i in enumerate(order):
    axes[0].text(freq[i] * 1.08, yi, f"{freq[i]:.2f}%", va="center", fontsize=7)
axes[0].set_xlim(0.1, 100)
axes[1].barh(y, [img_train[i] for i in order], color="#DD8452", label="Treino")
axes[1].barh(
    y, [img_test[i] for i in order],
    left=[img_train[i] for i in order], color="#55A868", label="Teste",
)
axes[1].set_yticks(y)
axes[1].set_yticklabels([classes[i] for i in order], fontsize=8)
axes[1].set_xlabel("Nº de imagens contendo a classe")
axes[1].legend(fontsize=8)
axes[1].set_xlim(0, 1300)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_distribuicao_classes.pdf"))
plt.close(fig)

# 2) Evolução do mIoU fg no teste
recipes = ["E0 baseline", "v1", "v2", "v3", "v4", "v3 5 seeds"]
test_fg = [0.4507, 0.4635, 0.4905, 0.5170, 0.4988, 0.5040]
test_sd = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0150]
ttas = ["none", "hflip", "hflip", "hflip", "hflip", "hvflip"]
fig, ax = plt.subplots(figsize=(9.2, 4.4))
colors = ["#8C8C8C", "#4C72B0", "#4C72B0", "#55A868", "#C44E52", "#55A868"]
bars = ax.bar(recipes, test_fg, color=colors, width=0.62, yerr=test_sd, capsize=4)
ax.set_ylabel("mIoU foreground no teste")
ax.set_ylim(0.40, 0.56)
ax.set_title("Evolução do mIoU foreground no conjunto de teste (TTA indicada sob cada barra)")
for b, v, t in zip(bars, test_fg, ttas):
    ax.text(
        b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}\n({t})",
        ha="center", va="bottom", fontsize=8,
    )
ax.tick_params(axis="x", labelrotation=15)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_evolucao_miou_teste.pdf"))
plt.close(fig)

# 3) IoU por classe (teste) nas receitas v1-v4
def load_pc(run_dir):
    with open(os.path.join(run_dir, "summary.json"), encoding="utf-8") as f:
        return json.load(f)["per_class"]


v1 = load_pc("runs/2026-12-18_00-37-26")
v2 = load_pc("runs/2026-12-21_17-12-27")
v3 = load_pc("runs/2026-12-21_23-22-36")
v4 = load_pc("runs/2026-12-22_10-13-31")
x = np.arange(len(classes))
w = 0.2
fig, ax = plt.subplots(figsize=(11, 4.8))
ax.bar(x - 1.5 * w, [v1[c]["iou"] for c in classes], w, label="v1", color="#B8B8B8")
ax.bar(x - 0.5 * w, [v2[c]["iou"] for c in classes], w, label="v2", color="#4C72B0")
ax.bar(x + 0.5 * w, [v3[c]["iou"] for c in classes], w, label="v3", color="#55A868")
ax.bar(x + 1.5 * w, [v4[c]["iou"] for c in classes], w, label="v4", color="#C44E52")
ax.set_xticks(x)
ax.set_xticklabels(classes, rotation=35, ha="right", fontsize=8)
ax.set_ylabel("IoU no teste")
ax.set_title("IoU por classe no teste nas receitas v1–v4")
ax.legend(ncol=4, fontsize=8)
ax.set_ylim(0, 1.0)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_iou_por_classe_v1_v4.pdf"))
plt.close(fig)

# 4) Matriz de confusão normalizada média (5 seeds, teste)
cms = []
for d in sorted(glob.glob("runs/Modelo 1 - v3/Run */e_v3_s4*_test_*")):
    with open(os.path.join(d, "confusion_matrix.csv")) as f:
        rows = list(csv.reader(f))
    cms.append(np.array([[int(float(v)) for v in r[1:]] for r in rows[1:]], dtype=float))
cm = np.mean(cms, axis=0)
cmn = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(8.6, 7.2))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1.0)
ax.set_xticks(range(len(classes)))
ax.set_yticks(range(len(classes)))
ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=7.5)
ax.set_yticklabels(classes, fontsize=7.5)
ax.set_xlabel("Predito")
ax.set_ylabel("Real")
ax.set_title("Matriz de confusão normalizada (teste, média dos 5 seeds da v3)", fontsize=10)
for i in range(len(classes)):
    for j in range(len(classes)):
        if cmn[i, j] >= 0.005:
            ax.text(
                j, i, f"{cmn[i, j] * 100:.1f}", ha="center", va="center",
                fontsize=6.2, color="white" if cmn[i, j] > 0.55 else "black",
            )
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_matriz_confusao_v3_media.pdf"))
plt.close(fig)

# 5) Curva de validação nos 5 seeds
curves = []
for s in [42, 43, 44, 45, 46]:
    candidates = [
        p for p in glob.glob(f"runs/Modelo 1 - v3/Run */e_v3_s{s}_2026-*")
        if "_val_" not in p and "_test_" not in p
    ]
    with open(os.path.join(candidates[0], "eval_log.csv")) as f:
        rows = list(csv.reader(f))[1:]
    curves.append([(float(r[0]), float(r[3])) for r in rows if r])
epochs = [e for e, _ in curves[0]]
arr = np.array([[v for _, v in c] for c in curves])
mean = arr.mean(axis=0)
sd = arr.std(axis=0, ddof=1)
fig, ax = plt.subplots(figsize=(9, 4.4))
for c in curves:
    ax.plot([e for e, _ in c], [v for _, v in c], color="#4C72B0", alpha=0.25, linewidth=0.9)
ax.plot(epochs, mean, color="#1F4E79", linewidth=2.0, label="média dos 5 seeds")
ax.fill_between(epochs, mean - sd, mean + sd, color="#4C72B0", alpha=0.18, label="±1 desvio-padrão")
ax.axvline(36, color="#C44E52", linestyle="--", linewidth=1,
           label="época média do melhor checkpoint (~36)")
ax.set_xlabel("Época")
ax.set_ylabel("mIoU foreground (validação, sem TTA)")
ax.set_title("Curva de validação da v3 nos 5 seeds")
ax.legend(fontsize=8)
ax.set_xlim(1, 52)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_curva_validacao_v3.pdf"))
plt.close(fig)

print("Figuras geradas em", OUT)
