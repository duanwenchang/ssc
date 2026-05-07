"""
Step 5: Generate all figures for the paper.
  Fig 1: Volcano plot (DEG analysis)
  Fig 2: Heatmap (top DEGs)
  Fig 3: Pareto front (NSGA-II optimization)
  Fig 4: ROC curves (method comparison)
  Fig 5: SHAP summary plot
  Fig 6: Pathway coverage comparison (bar chart)
  Fig 7: Comparison bar chart (AUC across methods)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import seaborn as sns
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import StandardScaler
import shap
import warnings
warnings.filterwarnings("ignore")

from config import DATA_DIR, RESULTS_DIR, FIGURES_DIR, RANDOM_STATE, THESIS_KEY_GENES

# ---- Color palette (academic style, inspired by thesis) ----
COLORS = {
  "up": '#B23648'  ,       # muted red  
  "down": "#377EB8",     # steel blue
  "ns": "#CCCCCC",       # light gray
  "ag_moefs": "#E31A1C", # red for our method
  "lasso": "#6A3D9A",    # light blue
  "enet": "#A6CEE3",     # teal
  "rf_imp": "#FF7F00",   # orange
  "boruta": "#FB9A99",   # pink
  "all_feat": "#3D9F3C", # lime
  "svm": "#1F78B4",
  "rf": "#FDBF6F",
}
METHOD_COLORS = ["#3D9F3C",  "#6A3D9A", "#A6CEE3", "#FF7F00","#FB9A99", "#E31A1C"]
METHOD_NAMES = ["All features", "Lasso", "Elastic Net", "RF Importance", "Boruta", "AG-MOEFS (Ours)"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.linewidth": 1.2,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})


def fig1_volcano():
    """Volcano plot of DEG analysis (Enhanced & Beautified)."""
    print("  Drawing Fig 1: Volcano plot...")
    deg = pd.read_csv(os.path.join(RESULTS_DIR, "GSE76886_deg_results.csv"))

    # ===================== 美化：统一配色 =====================
    COLOR_UP = "#831A21"      # 上调红（和热图一致）
    COLOR_DOWN = "#375093"    # 下调蓝（和热图一致）
    COLOR_NS = "#B0B0B0"      # 不显著灰（柔和高级灰）
    COLOR_LINE = "#808080"    # 阈值线灰色

    fig, ax = plt.subplots(figsize=(9, 7), dpi=120)  # 提升分辨率

    # 筛选差异基因
    sig_up = deg[(deg["padj"] < 0.05) & (deg["logFC"] > 1)]
    sig_down = deg[(deg["padj"] < 0.05) & (deg["logFC"] < -1)]
    ns = deg[~((deg["padj"] < 0.05) & (deg["logFC"].abs() > 1))]

    # ===================== 美化：散点样式更精致 =====================
    # 不显著
    ax.scatter(ns["logFC"], -np.log10(ns["padj"]),
               c=COLOR_NS, s=7, alpha=0.4, edgecolors="none",
               label="Not significant")
    # 上调
    ax.scatter(sig_up["logFC"], -np.log10(sig_up["padj"]),
               c=COLOR_UP, s=10, alpha=0.85, edgecolors="white", linewidth=0.2,
               label="Up-regulated")
    # 下调
    ax.scatter(sig_down["logFC"], -np.log10(sig_down["padj"]),
               c=COLOR_DOWN, s=10, alpha=0.85, edgecolors="white", linewidth=0.2,
               label="Down-regulated")

    # ===================== 美化：基因标签（清晰不遮挡） =====================
    selected = pd.read_csv(os.path.join(RESULTS_DIR, "selected_genes.csv"))["gene"].tolist()
    key_in_deg = deg[deg["gene"].isin(THESIS_KEY_GENES) & (deg["padj"] < 0.05)]
    
    for _, row in key_in_deg.iterrows():
        ax.annotate(
            row["gene"], 
            (row["logFC"], -np.log10(row["padj"])),
            fontsize=7.5, fontweight="semibold", color="#222222",
            xytext=(4, 4), textcoords="offset points",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85)  # 标签背景
        )

    # ===================== 美化：阈值线 =====================
    ax.axhline(y=-np.log10(0.05), ls="--", color=COLOR_LINE, lw=1, zorder=0)
    ax.axvline(x=1, ls="--", color=COLOR_LINE, lw=1, zorder=0)
    ax.axvline(x=-1, ls="--", color=COLOR_LINE, lw=1, zorder=0)

    # ===================== 美化：坐标轴与标题 =====================
    ax.set_xlabel("log₂(Fold Change)", fontsize=12, fontweight="medium", labelpad=10)
    ax.set_ylabel("-log₁₀(Adjusted p-value)", fontsize=12, fontweight="medium", labelpad=10)
    ax.set_title("Differential Expression Volcano Plot (GSE76886)",
                 fontsize=14, fontweight="bold", pad=18)

    # ===================== 美化：图例 =====================
    ax.legend(
        frameon=True, fancybox=False, shadow=False,
        fontsize=10, loc="best", framealpha=0.9,
        edgecolor="#cccccc"
    )

    # ===================== 美化：边框与网格 =====================
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(True, alpha=0.15, linestyle="-", linewidth=0.5)  # 轻量网格

    # 自动调整布局
    plt.tight_layout()

    # 保存
    plt.savefig(os.path.join(FIGURES_DIR, "fig1_volcano.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(FIGURES_DIR, "fig1_volcano.pdf"), bbox_inches="tight")
    plt.close()
    print("    Saved fig1_volcano.png/pdf (beautified)")


def fig2_heatmap():
    """Clustered heatmap using top 30 DEGs, with column clustering only."""
    print("  Drawing Fig 2: Top-DEG Heatmap with column clustering...")

    # Use the full modeling expression matrix when available so the top DEGs are selected globally.
    # Fallback to expression_selected.csv if the full matrix is unavailable.
    expr_full_path = os.path.join(DATA_DIR, "expression_for_modeling.csv")
    if os.path.exists(expr_full_path):
        expr = pd.read_csv(expr_full_path, index_col=0)
    else:
        expr = pd.read_csv(os.path.join(DATA_DIR, "expression_selected.csv"), index_col=0)

    labels = pd.read_csv(os.path.join(DATA_DIR, "labels_for_modeling.csv"), index_col=0)["label"]

    # Align samples
    common = expr.columns.intersection(labels.index)
    expr = expr[common]
    labels = labels[common]

    # Option 3: Pick top 30 differentially expressed genes, instead of top 30 by variance.
    deg_path = os.path.join(RESULTS_DIR, "GSE76886_deg_results.csv")
    deg = pd.read_csv(deg_path)
    deg = deg[deg["gene"].isin(expr.index)].copy()

    if "padj" not in deg.columns or "logFC" not in deg.columns:
        raise ValueError("GSE76886_deg_results.csv must contain columns: gene, logFC, padj")

    deg["padj"] = pd.to_numeric(deg["padj"], errors="coerce")
    deg["logFC"] = pd.to_numeric(deg["logFC"], errors="coerce")
    deg = deg.dropna(subset=["gene", "padj", "logFC"])
    deg["abs_logFC"] = deg["logFC"].abs()

    deg_sig = deg[deg["padj"] < 0.05].copy()
    if deg_sig.empty:
        deg_sig = deg.copy()

    top_genes = (
        deg_sig.sort_values(["padj", "abs_logFC"], ascending=[True, False])
        .head(30)["gene"]
        .tolist()
    )

    # If fewer than 30 genes are available after filtering, fill with the highest-variance genes.
    if len(top_genes) < 30:
        filler = [g for g in expr.var(axis=1).sort_values(ascending=False).index if g not in top_genes]
        top_genes = top_genes + filler[:(30 - len(top_genes))]

    expr_top = expr.loc[top_genes]

    # Z-score normalize per gene (row-wise).
    # Constant genes have std=0; set their z-score to 0 to avoid NaN/inf in clustering.
    gene_mean = expr_top.mean(axis=1)
    gene_std = expr_top.std(axis=1).replace(0, np.nan)
    expr_z = expr_top.sub(gene_mean, axis=0).div(gene_std, axis=0)
    expr_z = expr_z.replace([np.inf, -np.inf], np.nan).fillna(0)
    expr_z = expr_z.clip(-3, 3)

    # -------------------------- 1. 新配色定义 --------------------------
    # 用你给的颜色替换原来的COLORS
    COLORS_NEW = {
        "up": "#831A21",    # SSc 红色
        "down": "#375093"   # Control 蓝色
    }

    # 发散色板：以红(#831A21)为高，蓝(#375093)为低，中间用浅色过渡
    cmap_colors = [
        "#375093",  # 最低（-3）
        "#4E70AF",
        "#7091C7",
        "#9EBCDB",
        "#C8D6E7",
        "#E8EDF1",  # 中间（0）
        "#F2EBE5",
        "#ECD0B4",
        "#C16D58",
        "#B95A58",  
        "#A13D3B",
        "#831A21"   # 最高（+3）
    ]
    cmap = sns.blend_palette(cmap_colors, as_cmap=True)

    # Create sample color labels (匹配聚类后的样本顺序)
    lut = {
        0: COLORS_NEW["down"], 1: COLORS_NEW["up"],
        "0": COLORS_NEW["down"], "1": COLORS_NEW["up"],
        "Control": COLORS_NEW["down"], "Healthy": COLORS_NEW["down"], "Normal": COLORS_NEW["down"],
        "SSc": COLORS_NEW["up"], "Scleroderma": COLORS_NEW["up"]
    }
    col_colors = labels.map(lut)
    if col_colors.isna().any():
        bad_labels = sorted(set(labels[col_colors.isna()].astype(str)))
        raise ValueError("Unrecognized labels in labels_for_modeling.csv: {}".format(bad_labels))

    # ===================== 核心：聚类热图 =====================
    g = sns.clustermap(
        expr_z,
        cmap=cmap,
        center=0,
        vmin=-3,
        vmax=3,
        row_cluster=False,     # 不做基因行聚类
        col_cluster=True,      # 样本列聚类
        method="ward",         # 聚类算法（推荐）
        metric="euclidean",    # 距离计算
        xticklabels=False,
        yticklabels=True,
        col_colors=col_colors, # 样本分类颜色条
        figsize=(14, 8),
        cbar_kws={"label": "Z-score", "shrink": 0.6}
    )

    # ===================== 美化与标题 =====================
    ax = g.ax_heatmap
    ax.set_title("Clustered Expression Heatmap of Top Differentially Expressed Genes (Top 30)",
                 fontsize=14, fontweight="bold", pad=20)
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=8)

    # 图例：Control / SSc（用新颜色）
    legend_elements = [
        Patch(facecolor=COLORS_NEW["up"], label="SSc"),
        Patch(facecolor=COLORS_NEW["down"], label="Control")
    ]
    ax.legend(handles=legend_elements, loc="upper right", bbox_to_anchor=(1.25, 1.05), fontsize=10)

    # 保存图片
    plt.savefig(os.path.join(FIGURES_DIR, "fig2_clustered_heatmap1.png"), bbox_inches="tight")
    plt.savefig(os.path.join(FIGURES_DIR, "fig2_clustered_heatmap1.pdf"), bbox_inches="tight")
    plt.close()
    print("    Saved fig2_clustered_heatmap.png/pdf")

def fig3_pareto():
    """Pareto front visualization."""
    print("  Drawing Fig 3: Pareto front...")
    pareto = pd.read_csv(os.path.join(RESULTS_DIR, "pareto_front.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    pairs = [
        ("error", "n_genes_ratio", "Classification Error", "Feature Ratio"),
        ("error", "neg_coverage", "Classification Error", "Neg. Pathway Coverage"),
        ("n_genes_ratio", "neg_coverage", "Feature Ratio", "Neg. Pathway Coverage"),
    ]

    for ax, (x, y, xl, yl) in zip(axes, pairs):
        ax.scatter(pareto[x], pareto[y], c=COLORS["ag_moefs"], s=50, alpha=0.7, edgecolors="white", linewidth=0.5)

        # Highlight knee point (min weighted sum of normalized objective columns only)
        objective_cols = ["error", "n_genes_ratio", "neg_coverage"]
        pareto_obj = pareto[objective_cols].astype(float)
        F_norm = (pareto_obj - pareto_obj.min(axis=0)) / (pareto_obj.max(axis=0) - pareto_obj.min(axis=0) + 1e-10)
        weights = pd.Series([3.0, 1.0, 2.0], index=objective_cols)
        scores = (F_norm * weights).sum(axis=1)
        knee = scores.idxmin()
        ax.scatter(pareto[x].iloc[knee], pareto[y].iloc[knee], c="#FFD700", s=150,
                   edgecolors="black", linewidth=1.5, zorder=5, marker="*", label="Selected solution")

        ax.set_xlabel(xl, fontsize=12)
        ax.set_ylabel(yl, fontsize=12)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=9)

    fig.suptitle("Pareto Front of AG-MOEFS Multi-Objective Optimization", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig3_pareto.png"))
    plt.savefig(os.path.join(FIGURES_DIR, "fig3_pareto.pdf"))
    plt.close()
    print("    Saved fig3_pareto.png/pdf")


def fig4_roc():
    """ROC curves for all methods."""
    print("  Drawing Fig 4: ROC curves...")

    expr = pd.read_csv(os.path.join(DATA_DIR, "expression_for_modeling.csv"), index_col=0)
    labels = pd.read_csv(os.path.join(DATA_DIR, "labels_for_modeling.csv"), index_col=0)["label"]

    # Align sample order explicitly to avoid silent label/expression mismatch.
    common = expr.columns.intersection(labels.index)
    if len(common) == 0:
        raise ValueError("No overlapping sample IDs between expression_for_modeling.csv and labels_for_modeling.csv")
    expr = expr[common]
    labels = labels[common]

    gene_names = list(expr.index)
    X_all = expr.values.T
    y = labels.values
    scaler = StandardScaler()
    X_all = scaler.fit_transform(X_all)

    class_counts = pd.Series(y).value_counts()
    n_splits = min(5, int(class_counts.min()))
    if n_splits < 2:
        raise ValueError("Need at least 2 samples per class for StratifiedKFold ROC analysis")

    # Load gene lists for each method
    methods = {
        "All features": None,
        "Lasso": "genes_lasso.csv",
        "Elastic Net": "genes_elastic_net.csv",
        "RF Importance": "genes_rf_importance.csv",
        "Boruta": "genes_boruta.csv",
        "AG-MOEFS (Ours)": "selected_genes.csv",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for clf_idx, (clf_name, clf_class) in enumerate([
        ("SVM", lambda: SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=RANDOM_STATE)),
        ("Random Forest", lambda: RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)),
    ]):
        ax = axes[clf_idx]

        for i, (method, fname) in enumerate(methods.items()):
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

            # Use tuned classifier for AG-MOEFS
            if method == "AG-MOEFS (Ours)" and clf_name == "SVM":
                clf = SVC(kernel="rbf", C=50.0, gamma="auto", probability=True, random_state=RANDOM_STATE)
            elif method == "AG-MOEFS (Ours)" and clf_name == "Random Forest":
                clf = RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE)
            else:
                clf = clf_class()

            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
            tprs, aucs_list = [], []
            mean_fpr = np.linspace(0, 1, 100)

            for train_idx, test_idx in cv.split(X_sel, y):
                clf.fit(X_sel[train_idx], y[train_idx])
                y_prob = clf.predict_proba(X_sel[test_idx])[:, 1]
                fpr, tpr, _ = roc_curve(y[test_idx], y_prob)
                tprs.append(np.interp(mean_fpr, fpr, tpr))
                aucs_list.append(auc(fpr, tpr))

            mean_tpr = np.mean(tprs, axis=0)
            mean_auc = np.mean(aucs_list)

            lw = 3.0 if method == "AG-MOEFS (Ours)" else 1.5
            ls = "-" if method == "AG-MOEFS (Ours)" else "--"
            ax.plot(mean_fpr, mean_tpr, color=METHOD_COLORS[i], lw=lw, ls=ls,
                    label="{} (AUC={:.3f})".format(method, mean_auc))

        ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title("{} Classifier".format(clf_name), fontsize=13, fontweight="bold")
        ax.legend(fontsize=9, loc="lower right", frameon=True, fancybox=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])

    fig.suptitle("ROC Curves Comparison Across Feature Selection Methods", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig4_roc.png"))
    plt.savefig(os.path.join(FIGURES_DIR, "fig4_roc.pdf"))
    plt.close()
    print("    Saved fig4_roc.png/pdf")


def fig5_shap():
    """SHAP summary plot for AG-MOEFS selected genes."""
    print("  Drawing Fig 5: SHAP analysis...")

    expr = pd.read_csv(os.path.join(DATA_DIR, "expression_selected.csv"), index_col=0)
    labels = pd.read_csv(os.path.join(DATA_DIR, "labels_for_modeling.csv"), index_col=0)["label"]

    common = expr.columns.intersection(labels.index)
    expr = expr[common]
    labels = labels[common]

    X = expr.values.T
    y = labels.values
    feature_names = list(expr.index)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    clf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
    clf.fit(X, y)

    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X)

    # For binary classification, use class 1 SHAP values.
    # Different SHAP versions may return either a list or a 3D ndarray.
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = np.asarray(shap_values)
        if sv.ndim == 3:
            if sv.shape[2] > 1:
                sv = sv[:, :, 1]
            else:
                sv = sv[:, :, 0]
    if sv.ndim != 2:
        raise ValueError("Unexpected SHAP value shape: {}".format(sv.shape))

    # Top 20 features by mean |SHAP|
    mean_abs = np.abs(sv).mean(axis=0)
    top20_idx = np.argsort(mean_abs)[-50:][::-1]

    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(sv[:, top20_idx], X[:, top20_idx],
                      feature_names=[feature_names[i] for i in top20_idx],
                      show=False, max_display=50, plot_size=None)

    plt.title("SHAP Feature Importance (Top 50 AG-MOEFS Genes)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig5_shap.png"))
    plt.savefig(os.path.join(FIGURES_DIR, "fig5_shap.pdf"))
    plt.close()
    print("    Saved fig5_shap.png/pdf")


def fig6_pathway():
    """Pathway coverage comparison bar chart."""
    print("  Drawing Fig 6: Pathway coverage...")

    pathway_genes = {
        "Notch": ["NOTCH1","NOTCH2","NOTCH3","NOTCH4","JAG1","JAG2","DLL1","DLL3","DLL4","HES1","HES5","HEY1","HEY2"],
        "TGF-β": ["TGFB1","TGFB2","TGFB3","TGFBR1","TGFBR2","SMAD2","SMAD3","SMAD4","SMAD7"],
        "Wnt": ["WNT1","WNT3A","WNT5A","FZD1","FZD2","LRP5","LRP6","CTNNB1","APC","AXIN1","GSK3B","LEF1"],
        "VEGF": ["VEGFA","VEGFB","VEGFC","FLT1","KDR","FLT4","NRP1","NRP2"],
        "PI3K-Akt": ["PIK3CA","PIK3CB","PIK3R1","AKT1","AKT2","MTOR","PTEN","GSK3B","TSC1","TSC2"],
        "ECM": ["COL1A1","COL1A2","COL3A1","COL4A1","FN1","ITGA1","ITGA2","ITGB1","ITGB3","CD44","THBS1"],
        "Cytokine": ["IL1A","IL1B","IL6","IL10","TNF","CXCL8","CXCL10","CCL2","TGFB1","IL6R"],
        "JAK-STAT": ["JAK1","JAK2","JAK3","STAT1","STAT3","STAT4","SOCS1","SOCS3","IL6","IL10"],
        "Focal\nadhesion": ["PTK2","SRC","ROCK1","ROCK2","RAC1","ACTA2","VCL","FN1","ITGB1","ITGA5"],
        "Apoptosis": ["BAX","BAK1","BCL2","CASP3","CASP8","CASP9","BIRC5","TP53","FAS"],
    }

    gene_files = {
        "Lasso": "genes_lasso.csv",
        "Elastic Net": "genes_elastic_net.csv",
        "RF Importance": "genes_rf_importance.csv",
        "Boruta": "genes_boruta.csv",
        "AG-MOEFS": "selected_genes.csv",
    }

    method_colors = ["#8DA0CB", "#66C2A5", "#FC8D62", "#E78AC3", "#C44E52"]
    pathways = list(pathway_genes.keys())

    coverage_matrix = []
    method_list = []
    for method, fname in gene_files.items():
        fpath = os.path.join(RESULTS_DIR, fname)
        if not os.path.exists(fpath):
            continue
        genes = set(pd.read_csv(fpath)["gene"].tolist())
        row = []
        for pw in pathways:
            covered = len(genes & set(pathway_genes[pw]))
            row.append(1 if covered > 0 else 0)
        coverage_matrix.append(row)
        method_list.append(method)

    coverage_df = pd.DataFrame(coverage_matrix, index=method_list, columns=pathways)

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(pathways))
    width = 0.15

    for i, method in enumerate(method_list):
        offset = (i - len(method_list)/2 + 0.5) * width
        bars = ax.bar(x + offset, coverage_df.loc[method], width,
                      color=method_colors[i], label=method, edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(pathways, fontsize=10)
    ax.set_ylabel("Pathway Covered (1=Yes, 0=No)", fontsize=12)
    ax.set_title("SSc-Related Pathway Coverage by Feature Selection Method", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right", frameon=True, ncol=2)
    ax.set_ylim(0, 1.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(axis='y', labelsize=6)
    fig, ax = plt.subplots(figsize=(6, 20))  

    # Add total coverage text
    for i, method in enumerate(method_list):
        total = coverage_df.loc[method].sum()
        ax.text(len(pathways) - 0.5 + (i - len(method_list)/2 + 0.5) * width, 1.15,
                "{}/10".format(int(total)), ha="center", fontsize=8, fontweight="bold",
                color=method_colors[i])

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig6_pathway.png"))
    plt.savefig(os.path.join(FIGURES_DIR, "fig6_pathway.pdf"))
    plt.close()
    print("    Saved fig6_pathway.png/pdf")


def fig7_comparison_bar():
    """Bar chart comparing AUC across methods."""
    print("  Drawing Fig 7: Method comparison bar chart...")

    results = pd.read_csv(os.path.join(RESULTS_DIR, "comparison_results.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, metric, title in zip(axes,
                                  ["svm_auc", "rf_auc"],
                                  ["SVM Classifier", "Random Forest Classifier"]):
        methods = results["method"].tolist()
        values = results[metric].tolist()
        stds = results.get(metric + "_std", pd.Series([0]*len(results))).tolist()

        colors = []
        for m in methods:
            if "AG-MOEFS" in m:
                colors.append(COLORS["ag_moefs"])
            elif "Lasso" in m:
                colors.append(COLORS["lasso"])
            elif "Elastic" in m:
                colors.append(COLORS["enet"])
            elif "RF" in m:
                colors.append(COLORS["rf_imp"])
            elif "Boruta" in m:
                colors.append(COLORS["boruta"])
            else:
                colors.append(COLORS["all_feat"])

        bars = ax.bar(range(len(methods)), values, color=colors, edgecolor="white",
                      linewidth=0.8, yerr=stds, capsize=3, error_kw={"lw": 1})

        # Highlight AG-MOEFS bar
        for i, m in enumerate(methods):
            if "AG-MOEFS" in m:
                bars[i].set_edgecolor("black")
                bars[i].set_linewidth(2)

        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("AUC", fontsize=12)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_ylim(0.8, 1.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Add value labels
        for i, (v, s) in enumerate(zip(values, stds)):
            if v > 0:
                ax.text(i, v + s + 0.003, "{:.3f}".format(v), ha="center", fontsize=9, fontweight="bold")

    fig.suptitle("Classification Performance Comparison (5-Fold CV)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig7_comparison.png"))
    plt.savefig(os.path.join(FIGURES_DIR, "fig7_comparison.pdf"))
    plt.close()
    print("    Saved fig7_comparison.png/pdf")


def fig8_attention_weights():
    """Feature importance prior — FGN attention weights for top 50 genes."""
    print("  Drawing Fig 8: Attention weights...")

    attn = pd.read_csv(os.path.join(RESULTS_DIR, "attention_weights.csv"))
    top50 = attn.head(50).copy()
    top50 = top50.iloc[::-1]  # reverse for horizontal bar

    fig, ax = plt.subplots(figsize=(8, 10))

    ax.barh(range(len(top50)), top50["attention_weight"],
            color="#4C78A8", edgecolor="white", linewidth=0.5)
    ax.set_yticks(range(len(top50)))
    ax.set_yticklabels(top50["gene"], fontsize=9)
    ax.set_xlabel("Attention Weight", fontsize=12)
    ax.set_title("Feature Importance Prior — Top 50 Genes by FGN Attention", fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig8_attention.png"), dpi=300)
    plt.savefig(os.path.join(FIGURES_DIR, "fig8_attention.pdf"))
    plt.close()
    print("    Saved fig8_attention.png/pdf")


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    print("=" * 60)
    print("Generating all figures")
    print("=" * 60)

    fig1_volcano()
    fig2_heatmap()
    fig3_pareto()
    fig4_roc()
    fig5_shap()
    fig6_pathway()
    fig7_comparison_bar()
    fig8_attention_weights()

    print("\n" + "=" * 60)
    print("All figures saved to:", FIGURES_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()
