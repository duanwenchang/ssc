import os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

FIGURES_DIR = "figures"
RESULTS_DIR = "results"

C_RED = "#D1495B"
C_BLUE = "#4C72B0"
C_TEAL = "#00798C"
C_ORANGE = "#E07A5F"

plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight"})

df = pd.read_csv(os.path.join(RESULTS_DIR, "ablation_results.csv"))

# Fig 9: Ablation grouped bar (AUC + Pathway coverage)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
variants = df["Variant"].tolist()
colors = [C_BLUE, C_TEAL, C_ORANGE, C_RED]
x = np.arange(len(variants))

# Panel A: SVM AUC
ax = axes[0]
bars = ax.bar(x, df["SVM AUC"], color=colors, edgecolor="white", linewidth=0.8)
bars[-1].set_edgecolor("black"); bars[-1].set_linewidth(2)
for i, v in enumerate(df["SVM AUC"]):
    ax.text(i, v + 0.002, "{:.3f}".format(v), ha="center", fontsize=9, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(variants, rotation=20, ha="right", fontsize=9)
ax.set_ylabel("SVM AUC", fontsize=12); ax.set_ylim(0.93, 0.98)
ax.set_title("(a) Classification Performance", fontsize=12, fontweight="bold")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# Panel B: Number of genes
ax = axes[1]
bars = ax.bar(x, df["Genes"], color=colors, edgecolor="white", linewidth=0.8)
bars[-1].set_edgecolor("black"); bars[-1].set_linewidth(2)
for i, v in enumerate(df["Genes"]):
    ax.text(i, v + 20, str(v), ha="center", fontsize=9, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(variants, rotation=20, ha="right", fontsize=9)
ax.set_ylabel("Number of Selected Genes", fontsize=12)
ax.set_title("(b) Feature Parsimony", fontsize=12, fontweight="bold")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

# Panel C: Pathway coverage
pw_vals = [int(s.split("/")[0]) for s in df["Pathways"]]
ax = axes[2]
bars = ax.bar(x, pw_vals, color=colors, edgecolor="white", linewidth=0.8)
bars[-1].set_edgecolor("black"); bars[-1].set_linewidth(2)
for i, v in enumerate(pw_vals):
    ax.text(i, v + 0.2, "{}/10".format(v), ha="center", fontsize=9, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(variants, rotation=20, ha="right", fontsize=9)
ax.set_ylabel("Pathway Coverage", fontsize=12); ax.set_ylim(0, 12)
ax.set_title("(c) Domain-Knowledge Coverage", fontsize=12, fontweight="bold")
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.axhline(10, ls="--", color="#999999", lw=0.7)

fig.suptitle("Ablation Study: Contribution of Each AG-MOEFS Component", fontsize=14, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(os.path.join(FIGURES_DIR, "fig9_ablation.png"))
plt.savefig(os.path.join(FIGURES_DIR, "fig9_ablation.pdf"))
plt.close()
print("Saved fig9_ablation.png/pdf")

# Fig 10: Radar chart for ablation
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

categories = ["SVM AUC", "RF AUC", "Parsimony\n(1-ratio)", "Pathway\nCoverage"]
N = len(categories)
angles = [n / float(N) * 2 * np.pi for n in range(N)] + [0]

for i, (_, row) in enumerate(df.iterrows()):
    vals = [
        row["SVM AUC"],
        row["RF AUC"],
        1 - row["Genes"] / 2954,  # parsimony
        int(row["Pathways"].split("/")[0]) / 10,
    ]
    vals += [vals[0]]
    lw = 2.5 if i == len(df)-1 else 1.2
    ls = "-" if i == len(df)-1 else "--"
    ax.plot(angles, vals, color=colors[i], lw=lw, ls=ls, label=row["Variant"])
    ax.fill(angles, vals, color=colors[i], alpha=0.05 if i < len(df)-1 else 0.15)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=10)
ax.set_ylim(0, 1.05)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8, color="#666666")
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9, frameon=True, fancybox=False, edgecolor="#CCCCCC")
ax.set_title("Multi-Dimensional Comparison of AG-MOEFS Variants", fontsize=13, fontweight="bold", pad=20)

plt.savefig(os.path.join(FIGURES_DIR, "fig10_radar.png"))
plt.savefig(os.path.join(FIGURES_DIR, "fig10_radar.pdf"))
plt.close()
print("Saved fig10_radar.png/pdf")
