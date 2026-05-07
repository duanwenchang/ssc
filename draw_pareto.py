"""
Draw the Pareto front figure (fig2_pareto.png) from pareto_front.csv.
Frontiers style: clean, professional, no text overflow.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

RESULTS = "/Users/duanwenchang/Desktop/SSc_paper/results"
OUT_DIR = "/Users/duanwenchang/Downloads/Frontiers_LaTeX_Templates-2/figures"

df = pd.read_csv(os.path.join(RESULTS, "pareto_front.csv"))

# Knee point: 67 genes, error=0.011, ratio=0.0227
knee_error = 0.011
knee_ratio = 0.0227

# Parse the 3 objectives
errors = df["error"].values
ratios = df["n_genes_ratio"].values
coverage = df["neg_coverage"].values  # negative coverage (more negative = more covered)

C_BLUE   = "#2471A3"
C_RED    = "#C0392B"
C_GOLD   = "#D4AC0D"
C_TEAL   = "#148F77"
C_LIGHT  = "#F2F3F4"

fig = plt.figure(figsize=(12, 4.5))
fig.patch.set_facecolor("white")
gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])
ax3 = fig.add_subplot(gs[0, 2], projection="3d")

# ── Panel A: 2D trade-off accuracy vs feature ratio, colored by pathway coverage ──
sc1 = ax1.scatter(ratios * 100, (1 - errors) * 100,
                   c=-coverage, cmap="RdYlGn", s=40, alpha=0.8, edgecolors="none")
ax1.scatter(knee_ratio * 100, (1 - knee_error) * 100,
            s=200, marker="*", color=C_GOLD, edgecolors="black", linewidths=1.2, zorder=5,
            label="Knee (67 genes)")
ax1.set_xlabel("Feature Ratio (%)", fontsize=9)
ax1.set_ylabel("Classification Accuracy (%)", fontsize=9)
ax1.set_xlim(0, max(ratios * 100) * 1.08)
ax1.set_ylim(min((1 - errors) * 100) - 1, 101)
ax1.set_title("(A) Accuracy vs. Feature Ratio", fontsize=10, fontweight="bold", pad=6)
ax1.legend(fontsize=8, loc="lower right")
cbar1 = plt.colorbar(sc1, ax=ax1, shrink=0.75)
cbar1.set_label("Pathway\nCoverage", fontsize=7)
cbar1.ax.tick_params(labelsize=7)
ax1.tick_params(labelsize=8)
ax1.grid(True, alpha=0.3)

# ── Panel B: 2D trade-off all three dims ──
sc2 = ax2.scatter(ratios * 100, (1 - errors) * 100,
                   c=-coverage, cmap="RdYlGn", s=40, alpha=0.8, edgecolors="none")
ax2.scatter(knee_ratio * 100, (1 - knee_error) * 100,
            s=200, marker="*", color=C_GOLD, edgecolors="black", linewidths=1.2, zorder=5)

# Iso-frontier lines
for cov_level in [0.6, 0.7, 0.8, 0.9]:
    mask = np.abs(-coverage - cov_level) < 0.05
    if mask.sum() > 3:
        ax2.plot(ratios[mask] * 100, (1 - errors[mask]) * 100,
                 "--", color="gray", alpha=0.4, lw=0.8)

ax2.set_xlabel("Feature Ratio (%)", fontsize=9)
ax2.set_ylabel("Classification Accuracy (%)", fontsize=9)
ax2.set_xlim(0, max(ratios * 100) * 1.08)
ax2.set_ylim(min((1 - errors) * 100) - 1, 101)
ax2.set_title("(B) Colored by Pathway Coverage", fontsize=10, fontweight="bold", pad=6)
ax2.tick_params(labelsize=8)
ax2.grid(True, alpha=0.3)

# ── Panel C: 3D Pareto front ──
ax3.scatter(ratios * 100, (1 - errors) * 100, -coverage,
            c=-coverage, cmap="RdYlGn", s=35, alpha=0.8, edgecolors="none")
ax3.scatter(knee_ratio * 100, (1 - knee_error) * 100, 0.9,
            s=180, marker="*", color=C_GOLD, edgecolors="black", linewidths=1, zorder=5)
ax3.set_xlabel("Feature Ratio (%)", fontsize=8)
ax3.set_ylabel("Accuracy (%)", fontsize=8)
ax3.set_zlabel("Pathway Cov.", fontsize=8)
ax3.set_title("(C) 3D Pareto Front", fontsize=10, fontweight="bold", pad=10)
ax3.tick_params(labelsize=7)
ax3.view_init(elev=25, azim=45)

fig.suptitle("Pareto Front of AG-MOEFS Multi-Objective Optimization",
             fontsize=11, fontweight="bold", y=1.01)

plt.savefig(os.path.join(OUT_DIR, "fig2_pareto.png"), dpi=300,
            bbox_inches="tight", facecolor="white")
plt.savefig(os.path.join(OUT_DIR, "fig2_pareto.pdf"),
            bbox_inches="tight", facecolor="white")
plt.close()
print(f"✓ Saved fig2_pareto.png and .pdf")
