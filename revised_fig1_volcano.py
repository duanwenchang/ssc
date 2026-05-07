"""
Fig 1: Volcano plot — biology-journal style (GSE76886).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import warnings
warnings.filterwarnings("ignore")

RESULTS_DIR = '/Users/duanwenchang/Desktop/SSc_paper/results'
FIGURES_DIR = '/Users/duanwenchang/Desktop/SSc_paper/figures'

LABEL_GENES = [
    "JAG1", "TGFB1", "COL1A2", "IL6", "VEGFC", "LEF1",
    "NOTCH4", "TGFBR1", "FN1", "ACTA2", "COL1A1", "COL3A1",
    "BMX", "CHN1", "SYNDIG1", "CCDC165", "SERPINA3K", "C9", "MUG1",
]

VOLCANO_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "volcano_style",
    ["#3B6FB6", "#8DB9C8", "#CFE5B7", "#F3E39A", "#F3B26A", "#C0392B"],
    N=256,
)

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


def _size_from_sig(neglog10p):
    return 12 + 7.0 * np.sqrt(np.clip(neglog10p, 0, None))


def fig1_volcano():
    print("  Fig 1: Volcano plot...")

    deg = pd.read_csv(os.path.join(RESULTS_DIR, "GSE76886_deg_results.csv"))

    # Keep plotting robust without changing the visual style
    deg = deg.dropna(subset=["gene", "logFC", "padj"]).copy()
    deg["padj_plot"] = deg["padj"].clip(lower=1e-300)
    deg["neglog10p"] = -np.log10(deg["padj_plot"])
    deg["plot_size"] = _size_from_sig(deg["neglog10p"].values)

    sig_mask = deg["padj"] < 0.05
    sig_up   = deg[sig_mask & (deg["logFC"] > 1)]
    sig_down = deg[sig_mask & (deg["logFC"] < -1)]
    ns       = deg[~((deg["padj"] < 0.05) & (deg["logFC"].abs() > 1))]

    print(f"    Total={len(deg)}, Up={len(sig_up)}, Down={len(sig_down)}, NS={len(ns)}")

    fig, ax = plt.subplots(figsize=(9, 7.5))

    vmin = float(deg["logFC"].min())
    vmax = float(deg["logFC"].max())
    norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)

    sc = ax.scatter(
        deg["logFC"], deg["neglog10p"],
        c=deg["logFC"], cmap=VOLCANO_CMAP, norm=norm,
        s=deg["plot_size"], alpha=0.90,
        edgecolors="none", rasterized=True, zorder=2,
    )

    # Threshold lines
    p05 = -np.log10(0.05)
    ax.axvline(-1, ls=(0, (4, 4)), color="#444444", lw=0.9, alpha=0.85, zorder=1)
    ax.axvline(1,  ls=(0, (4, 4)), color="#444444", lw=0.9, alpha=0.85, zorder=1)
    ax.axhline(p05, ls=(0, (4, 4)), color="#444444", lw=0.9, alpha=0.85, zorder=1)

    # Up/Down arrows
    arrow_y = 17.0
    ax.annotate("Down", xy=(-3.1, arrow_y), xytext=(-1.5, arrow_y),
                ha="center", va="center", fontsize=12, fontweight="bold",
                color="#5A84B8",
                arrowprops=dict(arrowstyle="->", color="#5A84B8", lw=1.6))
    ax.annotate("Up", xy=(3.1, arrow_y), xytext=(1.5, arrow_y),
                ha="center", va="center", fontsize=12, fontweight="bold",
                color="#D84A3A",
                arrowprops=dict(arrowstyle="->", color="#D84A3A", lw=1.6))

    # Since y-axis is adjusted p-value, label this as FDR / adjusted p-value
    ax.text(2.05, p05 - 0.95, "FDR = 0.05", fontsize=11, color="#444444")

    # Label genes
    label_df = deg[deg["gene"].isin(LABEL_GENES) & sig_mask].copy()
    if label_df.empty:
        label_df = deg[sig_mask].sort_values("neglog10p", ascending=False).head(10).copy()
    else:
        left_top  = deg[(deg["logFC"] < -1) & sig_mask].sort_values("neglog10p", ascending=False).head(4)
        right_top = deg[(deg["logFC"] > 1) & sig_mask].sort_values("neglog10p", ascending=False).head(4)
        label_df = pd.concat([label_df, left_top, right_top], ignore_index=True)
        label_df = label_df.drop_duplicates(subset="gene").sort_values("neglog10p", ascending=False)

    label_df = label_df.head(10).copy()

    # Also add NRBP2 and ACOX2 if not already included
    for g in ["NRBP2", "ACOX2", "FGGY", "MUC20"]:
        hit = deg[(deg["gene"] == g) & sig_mask]
        if not hit.empty and g not in label_df["gene"].values:
            label_df = pd.concat([label_df, hit], ignore_index=True)
            label_df = label_df.drop_duplicates(subset="gene")

    # Manual positions for overlapping right-side genes
    manual_labels = {
        "ACOX2": {"y_off": 1.6,  "x_off": 0.45},
        "NRBP2": {"y_off": -1.4, "x_off": 0.45},
        "MUC20": {"y_off": 2.5,  "x_off": 0.55},
        "FGGY":  {"y_off": -0.7, "x_off": -0.35},
    }

    max_y = float(deg["neglog10p"].max())

    for i, row in enumerate(label_df.itertuples(index=False)):
        gene = row.gene
        sign = 1 if row.logFC > 0 else -1

        if gene in manual_labels:
            x_off = manual_labels[gene]["x_off"] * sign
            y_off = manual_labels[gene]["y_off"]
        else:
            x_off, y_off = 0.42 * sign, 1.6 if i % 2 == 0 else 0.7

        x_text = row.logFC + x_off
        y_text = min(row.neglog10p + y_off, max_y * 0.96)
        ha, rad = ("left", -0.18) if sign > 0 else ("right", 0.18)

        ax.annotate(
            row.gene,
            xy=(row.logFC, row.neglog10p),
            xytext=(x_text, y_text),
            ha=ha, va="center",
            fontsize=8.5, color="#2F2F2F",
            arrowprops=dict(
                arrowstyle="-", color="#555555", lw=0.7,
                shrinkA=0, shrinkB=0,
                connectionstyle=f"arc3,rad={rad}"
            ),
            zorder=4
        )

    # Axes
    ax.set_xlabel("log2(Fold Change)", fontsize=13, labelpad=6)
    ax.set_ylabel("-log10(adjusted p-value)", fontsize=13, labelpad=6)

    # Corrected title: no incorrect 24 vs 20 sample statement
    ax.set_title(
        "Differential Gene Expression in SSc Skin Biopsies\n"
        "(GSE76886: SSc vs. healthy controls)",
        fontsize=13, fontweight="bold", pad=12
    )

    ax.tick_params(axis="both", labelsize=10)
    ax.set_xlim(-5, 5)
    ax.set_xticks(np.arange(-5, 6, 1))
    ax.set_ylim(0, max_y * 1.06)

    # Size legend + colorbar
    size_levels = [10, 20, 30, 40, 50]
    size_handles = [
        plt.scatter([], [],
                    s=_size_from_sig(np.array([lvl]))[0],
                    color="#333333", alpha=0.95)
        for lvl in size_levels
    ]

    size_legend = ax.legend(
        size_handles, [str(v) for v in size_levels],
        title="-log10(padj)", loc="upper left",
        bbox_to_anchor=(0.88, 0.96),
        frameon=True, fancybox=True, edgecolor="#CFCFCF",
        borderpad=0.8, labelspacing=0.7, handletextpad=0.8
    )
    ax.add_artist(size_legend)

    # Inset colorbar: keep same right-side style
    cax = fig.add_axes([0.88, 0.12, 0.020, 0.21])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("log2(Fold Change)", fontsize=10)
    cb.ax.tick_params(labelsize=9)
    cb.outline.set_linewidth(0.6)

    out_png = os.path.join(FIGURES_DIR, "fig1_volcano.png")
    out_pdf = os.path.join(FIGURES_DIR, "fig1_volcano.pdf")

    plt.savefig(out_png, facecolor="white", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.savefig(out_pdf, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    print("    Saved fig1_volcano")


if __name__ == "__main__":
    fig1_volcano()
