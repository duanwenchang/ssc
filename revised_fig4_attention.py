"""
Fig 4: Attention weight bar chart — simplified single-color version.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

RESULTS_DIR = '/Users/duanwenchang/Desktop/SSc_paper/results'
FIGURES_DIR = '/Users/duanwenchang/Desktop/SSc_paper/figures'

PLOT_COLOR = "#3B7EA1"   # muted steel blue

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def fig4_attention():
    print("  Fig 4: Attention weights (simplified)...")

    attn      = pd.read_csv(os.path.join(RESULTS_DIR, "attention_weights.csv"))
    sel_genes = set(pd.read_csv(os.path.join(RESULTS_DIR, "selected_genes.csv"))["gene"])

    attn_sel = attn[attn["gene"].isin(sel_genes)].sort_values("attention_weight", ascending=False)
    topk_raw = attn_sel.head(15).iloc[::-1]
    N = len(topk_raw)

    display_w = np.sqrt(topk_raw["attention_weight"].values)
    y_pos = np.arange(N)

    fig, ax = plt.subplots(figsize=(9, 4.5))

    # Alternating row background
    for i in range(N):
        if i % 2 == 0:
            ax.axhspan(i - 0.45, i + 0.45, facecolor="#F5F5F5", zorder=0)

    # Single-color bars with increasing darkness
    bars = ax.barh(y_pos, display_w, color=PLOT_COLOR,
                   edgecolor="white", linewidth=0.3,
                   alpha=0.65, height=0.65, zorder=2)

    # Slightly darker dot on top
    ax.scatter(display_w, y_pos, c=PLOT_COLOR, s=40,
               zorder=3, edgecolors="white", linewidths=0.5)

    # Gene labels
    ax.set_yticks(y_pos)
    ax.set_yticklabels(topk_raw["gene"].values, fontsize=9)

    ax.set_xlabel("sqrt(Attention Weight)", fontsize=12, labelpad=6)
    ax.set_xlim(0, display_w.max() * 1.18)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=10)

    ax.set_title("Attention-Derived Gene Importance\n(Top 15 AG-MOEFS Biomarkers)",
                 fontsize=12, fontweight="bold", pad=10)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig4_attention.png"), dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.savefig(os.path.join(FIGURES_DIR, "fig4_attention.pdf"),
                bbox_inches="tight", facecolor="white")
    plt.close()

    top = attn_sel.iloc[0]
    print(f"    Top: {top['gene']}  raw={top['attention_weight']:.4f}  "
          f"sqrt={np.sqrt(top['attention_weight']):.4f}  |  N={N}")
    print("    Saved fig4_attention")


if __name__ == "__main__":
    fig4_attention()
