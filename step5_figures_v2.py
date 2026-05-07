"""
Step 5 v2: Improved figures with better layout and readability.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import seaborn as sns
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import StandardScaler
import shap
from adjustText import adjust_text
import warnings
warnings.filterwarnings("ignore")

from config import DATA_DIR, RESULTS_DIR, FIGURES_DIR, RANDOM_STATE, THESIS_KEY_GENES

# ---- Palette ----
C_RED = "#D1495B"
C_BLUE = "#4C72B0"
C_GRAY = "#D5D5D5"
C_GOLD = "#EDAE49"
C_TEAL = "#00798C"
C_ORANGE = "#E07A5F"
C_PINK = "#BC96E6"
C_GREEN = "#81B29A"

METHOD_STYLE = {
    "All features": {"color": "#AAAAAA", "lw": 1.2, "ls": ":"},
    "Lasso":        {"color": C_BLUE,    "lw": 1.3, "ls": "--"},
    "Elastic Net":  {"color": C_TEAL,    "lw": 1.3, "ls": "--"},
    "RF Importance": {"color": C_ORANGE, "lw": 1.3, "ls": "--"},
    "Boruta":       {"color": C_PINK,    "lw": 1.3, "ls": "--"},
    "AG-MOEFS (Ours)": {"color": C_RED, "lw": 2.8, "ls": "-"},
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.linewidth": 1.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


# ============================================================
# Fig 1: Volcano
# ============================================================
def fig1_volcano():
    print("  Fig 1: Volcano plot...")
    deg = pd.read_csv(os.path.join(RESULTS_DIR, "GSE76886_deg_results.csv"))

    fig, ax = plt.subplots(figsize=(8, 6.5))

    sig_up = deg[(deg["padj"] < 0.05) & (deg["logFC"] > 1)]
    sig_down = deg[(deg["padj"] < 0.05) & (deg["logFC"] < -1)]
    ns = deg[~((deg["padj"] < 0.05) & (deg["logFC"].abs() > 1))]

    ax.scatter(ns["logFC"], -np.log10(ns["padj"]+1e-300), c=C_GRAY, s=6, alpha=0.4, rasterized=True)
    ax.scatter(sig_down["logFC"], -np.log10(sig_down["padj"]+1e-300), c=C_BLUE, s=10, alpha=0.6, rasterized=True)
    ax.scatter(sig_up["logFC"], -np.log10(sig_up["padj"]+1e-300), c=C_RED, s=10, alpha=0.6, rasterized=True)

    ax.axhline(-np.log10(0.05), ls="--", color="#999999", lw=0.7, zorder=0)
    ax.axvline(1, ls="--", color="#999999", lw=0.7, zorder=0)
    ax.axvline(-1, ls="--", color="#999999", lw=0.7, zorder=0)

    # Label key genes with no overlap
    key_genes = deg[deg["gene"].isin(THESIS_KEY_GENES) & (deg["padj"] < 0.05)].copy()
    key_genes["nlog10p"] = -np.log10(key_genes["padj"]+1e-300)
    texts = []
    for _, r in key_genes.iterrows():
        ax.scatter(r["logFC"], r["nlog10p"], c="black", s=25, zorder=5, marker="D")
        texts.append(ax.text(r["logFC"], r["nlog10p"], r["gene"],
                             fontsize=8, fontweight="bold", color="#222222"))
    try:
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="#666666", lw=0.5))
    except:
        pass

    ax.set_xlabel("log$_2$(Fold Change)", fontsize=13)
    ax.set_ylabel("$-$log$_{10}$(adjusted p-value)", fontsize=13)
    ax.set_title("Differential Expression Analysis (GSE76886)", fontsize=14, fontweight="bold")

    legend_el = [
        Line2D([0],[0], marker="o", color="w", markerfacecolor=C_RED, markersize=7, label="Up-regulated ({})".format(len(sig_up))),
        Line2D([0],[0], marker="o", color="w", markerfacecolor=C_BLUE, markersize=7, label="Down-regulated ({})".format(len(sig_down))),
        Line2D([0],[0], marker="o", color="w", markerfacecolor=C_GRAY, markersize=7, label="Not significant"),
        Line2D([0],[0], marker="D", color="w", markerfacecolor="black", markersize=6, label="Thesis key gene"),
    ]
    ax.legend(handles=legend_el, fontsize=9, frameon=True, fancybox=False, edgecolor="#CCCCCC")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.savefig(os.path.join(FIGURES_DIR, "fig1_volcano.png"))
    plt.savefig(os.path.join(FIGURES_DIR, "fig1_volcano.pdf"))
    plt.close()


# ============================================================
# Fig 2: Heatmap
# ============================================================
def fig2_heatmap():
    print("  Fig 2: Heatmap...")
    expr = pd.read_csv(os.path.join(DATA_DIR, "expression_selected.csv"), index_col=0)
    labels = pd.read_csv(os.path.join(DATA_DIR, "labels_for_modeling.csv"), index_col=0)["label"]
    common = expr.columns.intersection(labels.index)
    expr, labels = expr[common], labels[common]

    order = labels.sort_values().index
    expr, labels = expr[order], labels[order]

    gene_var = expr.var(axis=1).sort_values(ascending=False)
    top_genes = gene_var.head(30).index
    expr_top = expr.loc[top_genes]

    expr_z = (expr_top.T - expr_top.mean(axis=1)).T
    expr_z = (expr_z.T / (expr_top.std(axis=1) + 1e-10)).T
    expr_z = expr_z.clip(-3, 3)

    fig, ax = plt.subplots(figsize=(14, 8))
    cmap = sns.diverging_palette(240, 10, as_cmap=True)

    sns.heatmap(expr_z, cmap=cmap, center=0, vmin=-3, vmax=3,
                xticklabels=False, yticklabels=True, ax=ax,
                cbar_kws={"label": "Z-score", "shrink": 0.5})

    # Top color bar
    n_ctrl = (labels == 0).sum()
    n_ssc = (labels == 1).sum()
    for i in range(n_ctrl):
        ax.add_patch(plt.Rectangle((i, -0.6), 1, 0.5, color=C_BLUE, transform=ax.transData, clip_on=False))
    for i in range(n_ctrl, n_ctrl + n_ssc):
        ax.add_patch(plt.Rectangle((i, -0.6), 1, 0.5, color=C_RED, transform=ax.transData, clip_on=False))

    # Bold thesis key genes in y-axis
    for label in ax.get_yticklabels():
        if label.get_text() in THESIS_KEY_GENES:
            label.set_fontweight("bold")
            label.set_color(C_RED)

    ax.set_title("Expression Heatmap of AG-MOEFS Selected Genes (Top 30 by Variance)",
                 fontsize=14, fontweight="bold", pad=20)
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=8)

    legend_el = [Patch(facecolor=C_RED, label="SSc"), Patch(facecolor=C_BLUE, label="Control")]
    ax.legend(handles=legend_el, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=10)

    plt.savefig(os.path.join(FIGURES_DIR, "fig2_heatmap.png"))
    plt.savefig(os.path.join(FIGURES_DIR, "fig2_heatmap.pdf"))
    plt.close()


# ============================================================
# Fig 3: Pareto front
# ============================================================
def fig3_pareto():
    print("  Fig 3: Pareto front...")
    pareto = pd.read_csv(os.path.join(RESULTS_DIR, "pareto_front.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    pairs = [
        ("error", "n_genes_ratio", "Classification Error", "Feature Ratio"),
        ("error", "neg_coverage", "Classification Error", "Neg. Pathway Coverage"),
        ("n_genes_ratio", "neg_coverage", "Feature Ratio", "Neg. Pathway Coverage"),
    ]

    F_norm = (pareto.values - pareto.values.min(axis=0)) / (pareto.values.max(axis=0) - pareto.values.min(axis=0) + 1e-10)
    weights = np.array([3.0, 1.0, 2.0])
    knee = (F_norm * weights).sum(axis=1).argmin()

    for ax, (x, y, xl, yl) in zip(axes, pairs):
        ax.scatter(pareto[x], pareto[y], c=C_BLUE, s=45, alpha=0.6, edgecolors="white", linewidth=0.5, zorder=3)
        ax.scatter(pareto[x].iloc[knee], pareto[y].iloc[knee], c=C_GOLD, s=220,
                   edgecolors="black", linewidth=1.5, zorder=5, marker="*")
        ax.set_xlabel(xl, fontsize=11)
        ax.set_ylabel(yl, fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[1].legend([Line2D([0],[0],marker="*",color="w",markerfacecolor=C_GOLD,markersize=14,markeredgecolor="black")],
                   ["Selected (knee point)"], fontsize=9, loc="best")

    fig.suptitle("Pareto Front of AG-MOEFS Multi-Objective Optimization", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(FIGURES_DIR, "fig3_pareto.png"))
    plt.savefig(os.path.join(FIGURES_DIR, "fig3_pareto.pdf"))
    plt.close()


# ============================================================
# Fig 4: ROC curves
# ============================================================
def fig4_roc():
    print("  Fig 4: ROC curves...")
    expr = pd.read_csv(os.path.join(DATA_DIR, "expression_for_modeling.csv"), index_col=0)
    labels = pd.read_csv(os.path.join(DATA_DIR, "labels_for_modeling.csv"), index_col=0)["label"]
    gene_names = list(expr.index)
    X_all = StandardScaler().fit_transform(expr.values.T)
    y = labels.values

    methods = {
        "All features": None,
        "Lasso": "genes_lasso.csv",
        "Elastic Net": "genes_elastic_net.csv",
        "RF Importance": "genes_rf_importance.csv",
        "Boruta": "genes_boruta.csv",
        "AG-MOEFS (Ours)": "selected_genes.csv",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, (clf_name, clf_fn) in zip(axes, [
        ("SVM", lambda m: SVC(kernel="rbf", C=50.0 if "AG-MOEFS" in m else 10.0,
                               gamma="auto" if "AG-MOEFS" in m else "scale",
                               probability=True, random_state=RANDOM_STATE)),
        ("Random Forest", lambda m: RandomForestClassifier(
            n_estimators=500 if "AG-MOEFS" in m else 200, random_state=RANDOM_STATE)),
    ]):
        for method, fname in methods.items():
            if fname is None:
                mask = np.ones(len(gene_names), dtype=bool)
            else:
                fpath = os.path.join(RESULTS_DIR, fname)
                if not os.path.exists(fpath):
                    continue
                genes = pd.read_csv(fpath)["gene"].tolist()
                mask = np.array([g in genes for g in gene_names])
            if mask.sum() == 0:
                continue

            X_sel = X_all[:, mask]
            clf = clf_fn(method)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
            tprs = []
            mean_fpr = np.linspace(0, 1, 100)
            aucs_list = []

            for tr, te in cv.split(X_sel, y):
                clf.fit(X_sel[tr], y[tr])
                fpr, tpr, _ = roc_curve(y[te], clf.predict_proba(X_sel[te])[:, 1])
                tprs.append(np.interp(mean_fpr, fpr, tpr))
                aucs_list.append(auc(fpr, tpr))

            s = METHOD_STYLE[method]
            ax.plot(mean_fpr, np.mean(tprs, axis=0), color=s["color"], lw=s["lw"], ls=s["ls"],
                    label="{} (AUC={:.3f})".format(method, np.mean(aucs_list)))

        ax.plot([0,1],[0,1], "k--", lw=0.6, alpha=0.4)
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title(clf_name, fontsize=13, fontweight="bold")
        ax.legend(fontsize=8.5, loc="lower right", frameon=True, fancybox=False, edgecolor="#CCCCCC")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("ROC Curves Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(FIGURES_DIR, "fig4_roc.png"))
    plt.savefig(os.path.join(FIGURES_DIR, "fig4_roc.pdf"))
    plt.close()


# ============================================================
# Fig 5: SHAP
# ============================================================
def fig5_shap():
    print("  Fig 5: SHAP analysis...")
    expr = pd.read_csv(os.path.join(DATA_DIR, "expression_selected.csv"), index_col=0)
    labels = pd.read_csv(os.path.join(DATA_DIR, "labels_for_modeling.csv"), index_col=0)["label"]
    common = expr.columns.intersection(labels.index)
    X = StandardScaler().fit_transform(expr[common].values.T)
    y = labels[common].values
    names = list(expr.index)

    clf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
    clf.fit(X, y)
    sv = shap.TreeExplainer(clf).shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]

    top20 = np.argsort(np.abs(sv).mean(0))[-20:][::-1]

    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(sv[:, top20], X[:, top20],
                      feature_names=[names[i] for i in top20],
                      show=False, max_display=20, plot_size=None)
    plt.title("SHAP Feature Importance (Top 20 AG-MOEFS Genes)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig5_shap.png"))
    plt.savefig(os.path.join(FIGURES_DIR, "fig5_shap.pdf"))
    plt.close()


# ============================================================
# Fig 6: Pathway coverage — heatmap style
# ============================================================
def fig6_pathway():
    print("  Fig 6: Pathway coverage heatmap...")
    pathway_genes = {
        "Notch": ["NOTCH1","NOTCH2","NOTCH3","NOTCH4","JAG1","JAG2","DLL1","DLL3","DLL4","HES1","HES5","HEY1","HEY2"],
        "TGF-beta": ["TGFB1","TGFB2","TGFB3","TGFBR1","TGFBR2","SMAD2","SMAD3","SMAD4","SMAD7"],
        "Wnt": ["WNT1","WNT3A","WNT5A","FZD1","FZD2","LRP5","LRP6","CTNNB1","APC","AXIN1","GSK3B","LEF1"],
        "VEGF": ["VEGFA","VEGFB","VEGFC","FLT1","KDR","FLT4","NRP1","NRP2"],
        "PI3K-Akt": ["PIK3CA","PIK3CB","PIK3R1","AKT1","AKT2","MTOR","PTEN","GSK3B","TSC1","TSC2"],
        "ECM": ["COL1A1","COL1A2","COL3A1","COL4A1","FN1","ITGA1","ITGA2","ITGB1","ITGB3","CD44","THBS1"],
        "Cytokine": ["IL1A","IL1B","IL6","IL10","TNF","CXCL8","CXCL10","CCL2","TGFB1","IL6R"],
        "JAK-STAT": ["JAK1","JAK2","JAK3","STAT1","STAT3","STAT4","SOCS1","SOCS3","IL6","IL10"],
        "Focal adhesion": ["PTK2","SRC","ROCK1","ROCK2","RAC1","ACTA2","VCL","FN1","ITGB1","ITGA5"],
        "Apoptosis": ["BAX","BAK1","BCL2","CASP3","CASP8","CASP9","BIRC5","TP53","FAS"],
    }

    gene_files = [
        ("Lasso", "genes_lasso.csv"),
        ("Elastic Net", "genes_elastic_net.csv"),
        ("RF Importance", "genes_rf_importance.csv"),
        ("Boruta", "genes_boruta.csv"),
        ("AG-MOEFS (Ours)", "selected_genes.csv"),
    ]

    pathways = list(pathway_genes.keys())
    rows = []
    method_list = []
    for method, fname in gene_files:
        fpath = os.path.join(RESULTS_DIR, fname)
        if not os.path.exists(fpath):
            continue
        genes = set(pd.read_csv(fpath)["gene"].tolist())
        row = [1 if genes & set(pathway_genes[pw]) else 0 for pw in pathways]
        rows.append(row)
        method_list.append(method)

    df = pd.DataFrame(rows, index=method_list, columns=pathways)

    fig, ax = plt.subplots(figsize=(10, 4))
    cmap = matplotlib.colors.ListedColormap(["#F0F0F0", C_RED])
    sns.heatmap(df, cmap=cmap, linewidths=1.5, linecolor="white",
                cbar=False, annot=True, fmt="d", annot_kws={"fontsize": 12, "fontweight": "bold"},
                ax=ax, vmin=0, vmax=1)

    ax.set_title("SSc-Related Pathway Coverage by Feature Selection Method",
                 fontsize=14, fontweight="bold", pad=12)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=11)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=10)

    # Add total column
    totals = df.sum(axis=1)
    for i, t in enumerate(totals):
        ax.text(len(pathways) + 0.3, i + 0.5, "{}/10".format(int(t)),
                va="center", fontsize=11, fontweight="bold",
                color=C_RED if t >= 8 else "#333333")
    ax.text(len(pathways) + 0.3, -0.3, "Total", fontsize=10, fontweight="bold", color="#666666")

    plt.savefig(os.path.join(FIGURES_DIR, "fig6_pathway.png"))
    plt.savefig(os.path.join(FIGURES_DIR, "fig6_pathway.pdf"))
    plt.close()


# ============================================================
# Fig 7: AUC comparison grouped bar
# ============================================================
def fig7_comparison():
    print("  Fig 7: AUC comparison...")
    results = pd.read_csv(os.path.join(RESULTS_DIR, "comparison_results.csv"))

    fig, ax = plt.subplots(figsize=(10, 6))

    methods = results["method"].tolist()
    svm_auc = results["svm_auc"].tolist()
    rf_auc = results["rf_auc"].tolist()

    x = np.arange(len(methods))
    w = 0.35

    bars1 = ax.bar(x - w/2, svm_auc, w, color=C_BLUE, label="SVM", edgecolor="white", linewidth=0.8)
    bars2 = ax.bar(x + w/2, rf_auc, w, color=C_RED, label="Random Forest", edgecolor="white", linewidth=0.8)

    # Highlight AG-MOEFS
    for i, m in enumerate(methods):
        if "AG-MOEFS" in m:
            bars1[i].set_edgecolor("black")
            bars1[i].set_linewidth(2)
            bars2[i].set_edgecolor("black")
            bars2[i].set_linewidth(2)

    for i, (s, r) in enumerate(zip(svm_auc, rf_auc)):
        if s > 0:
            ax.text(i - w/2, s + 0.004, "{:.3f}".format(s), ha="center", fontsize=8, color=C_BLUE)
        if r > 0:
            ax.text(i + w/2, r + 0.004, "{:.3f}".format(r), ha="center", fontsize=8, color=C_RED)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=25, ha="right", fontsize=10)
    ax.set_ylabel("AUC", fontsize=13)
    ax.set_title("Classification Performance Comparison (5-Fold CV)", fontsize=14, fontweight="bold")
    ax.set_ylim(0.82, 1.0)
    ax.legend(fontsize=11, frameon=True, fancybox=False, edgecolor="#CCCCCC")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig7_comparison.png"))
    plt.savefig(os.path.join(FIGURES_DIR, "fig7_comparison.pdf"))
    plt.close()


# ============================================================
# Fig 8: Attention weights
# ============================================================
def fig8_attention():
    print("  Fig 8: Attention weights...")
    attn = pd.read_csv(os.path.join(RESULTS_DIR, "attention_weights.csv"))
    top30 = attn.head(30).iloc[::-1]

    fig, ax = plt.subplots(figsize=(8, 9))
    colors = [C_RED if g in THESIS_KEY_GENES else C_BLUE for g in top30["gene"]]

    ax.barh(range(len(top30)), top30["attention_weight"], color=colors, edgecolor="white", linewidth=0.5)
    ax.set_yticks(range(len(top30)))
    ax.set_yticklabels(top30["gene"], fontsize=9)
    ax.set_xlabel("Attention Weight", fontsize=12)
    ax.set_title("Top 30 Genes by Attention Weight", fontsize=14, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_el = [Patch(facecolor=C_RED, label="Thesis key gene"),
                 Patch(facecolor=C_BLUE, label="Other gene")]
    ax.legend(handles=legend_el, fontsize=10, loc="lower right")

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig8_attention.png"))
    plt.savefig(os.path.join(FIGURES_DIR, "fig8_attention.pdf"))
    plt.close()


def main():
    print("=" * 60)
    print("Generating improved figures (v2)")
    print("=" * 60)

    fig1_volcano()
    fig2_heatmap()
    fig3_pareto()
    fig4_roc()
    fig5_shap()
    fig6_pathway()
    fig7_comparison()
    fig8_attention()

    print("\nAll figures saved to:", FIGURES_DIR)


if __name__ == "__main__":
    main()
