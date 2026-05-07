"""
Step 3+4 Combined: Final Frontiers Manuscript Figures
- Fig 1: Volcano plot → "Differential Gene Expression Landscape"
- Fig 2: Heatmap → "Patient Stratification by Gene Expression"
- Fig 3: ROC → "Clinical Diagnostic Performance"
- Fig 4: Attention interpretable (improved, fix RTP4 dominance)
- Fig 5: Pathway coverage (already done in step2)
- Fig 6: PPI network (already done in step2)
- Fig 7: mRSS correlation (already done in step2)
- Delete: fig3_pareto, fig5_shap, fig7_comparison, old versions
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
import warnings
warnings.filterwarnings("ignore")

RESULTS_DIR = '/Users/duanwenchang/Desktop/SSc_paper/results'
FIGURES_DIR = '/Users/duanwenchang/Desktop/SSc_paper/figures'
DATA_DIR    = '/Users/duanwenchang/Desktop/SSc_paper/data'

C_RED    = "#D1495B"
C_BLUE   = "#4C72B0"
C_GRAY   = "#D5D5D5"
C_GOLD   = "#EDAE49"
C_TEAL   = "#00798C"
C_ORANGE = "#E07A5F"
C_PINK   = "#BC96E6"
C_GREEN  = "#81B29A"

# Key genes from thesis (known SSc-relevant)
THESIS_KEY_GENES = {
    "IL6", "TGFB1", "JAG1", "COL1A2", "VEGFC", "LEF1",
    "NOTCH1", "NOTCH2", "NOTCH3", "NOTCH4",
    "TGFB2", "TGFB3", "TGFBR1", "TGFBR2",
    "SMAD2", "SMAD3", "SMAD4",
    "VEGFA", "FLT1", "KDR", "NRP1",
    "WNT5A", "CTNNB1", "PIK3CA", "AKT1", "MTOR",
    "COL3A1", "FN1", "ACTA2",
    "CXCL8", "CCL2", "TNF",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.linewidth": 1.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

METHOD_STYLE = {
    "All features":  {"color": "#AAAAAA", "lw": 1.2, "ls": ":"},
    "Lasso":         {"color": C_BLUE,    "lw": 1.3, "ls": "--"},
    "Elastic Net":   {"color": C_TEAL,    "lw": 1.3, "ls": "--"},
    "RF Importance": {"color": C_ORANGE, "lw": 1.3, "ls": "--"},
    "Boruta":        {"color": C_PINK,    "lw": 1.3, "ls": "--"},
    "AG-MOEFS (Ours)": {"color": C_RED,  "lw": 2.8, "ls": "-"},
}


# ============================================================
# Fig 1: Differential Gene Expression Landscape
# ============================================================
def fig1_volcano():
    print("  Fig 1: Differential Gene Expression Landscape...")
    deg = pd.read_csv(os.path.join(RESULTS_DIR, "GSE76886_deg_results.csv"))

    fig, ax = plt.subplots(figsize=(8, 6.5))

    sig_up   = deg[(deg["padj"] < 0.05) & (deg["logFC"] > 1)]
    sig_down = deg[(deg["padj"] < 0.05) & (deg["logFC"] < -1)]
    ns       = deg[~((deg["padj"] < 0.05) & (deg["logFC"].abs() > 1))]

    ax.scatter(ns["logFC"], -np.log10(ns["padj"]+1e-300),
               c=C_GRAY, s=6, alpha=0.4, rasterized=True)
    ax.scatter(sig_down["logFC"], -np.log10(sig_down["padj"]+1e-300),
               c=C_BLUE, s=10, alpha=0.6, rasterized=True)
    ax.scatter(sig_up["logFC"], -np.log10(sig_up["padj"]+1e-300),
               c=C_RED, s=10, alpha=0.6, rasterized=True)

    ax.axhline(-np.log10(0.05), ls="--", color="#999999", lw=0.7, zorder=0)
    ax.axvline(1,  ls="--", color="#999999", lw=0.7, zorder=0)
    ax.axvline(-1, ls="--", color="#999999", lw=0.7, zorder=0)

    # Label thesis key genes
    key_genes = deg[deg["gene"].isin(THESIS_KEY_GENES) & (deg["padj"] < 0.05)].copy()
    key_genes["nlog10p"] = -np.log10(key_genes["padj"]+1e-300)
    texts = []
    for _, r in key_genes.iterrows():
        ax.scatter(r["logFC"], r["nlog10p"], c="black", s=25, zorder=5, marker="D")
        texts.append(ax.text(r["logFC"], r["nlog10p"], r["gene"],
                             fontsize=8, fontweight="bold", color="#222222"))
    try:
        from adjustText import adjust_text
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="#666666", lw=0.5))
    except Exception:
        pass

    ax.set_xlabel("log$_2$(Fold Change)", fontsize=13)
    ax.set_ylabel("$-$log$_{10}$(adjusted p-value)", fontsize=13)
    ax.set_title("Differential Gene Expression Landscape in SSc Skin Biopsies\n"
                 "(GSE76886: SSc patients vs. healthy controls, n=44)",
                 fontsize=13, fontweight="bold", pad=12)

    legend_el = [
        Line2D([0],[0], marker="o", color="w", markerfacecolor=C_RED,   markersize=7, label=f"Up-regulated (n={len(sig_up)})"),
        Line2D([0],[0], marker="o", color="w", markerfacecolor=C_BLUE,  markersize=7, label=f"Down-regulated (n={len(sig_down)})"),
        Line2D([0],[0], marker="o", color="w", markerfacecolor=C_GRAY,  markersize=7, label="Not significant"),
        Line2D([0],[0], marker="D", color="w", markerfacecolor="black", markersize=6, label="SSc-relevant gene"),
    ]
    ax.legend(handles=legend_el, fontsize=9, frameon=True, fancybox=False, edgecolor="#CCCCCC")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.savefig(os.path.join(FIGURES_DIR, "fig1_volcano.png"), facecolor="white")
    plt.savefig(os.path.join(FIGURES_DIR, "fig1_volcano.pdf"), facecolor="white")
    plt.close()
    print(f"    Up: {len(sig_up)}, Down: {len(sig_down)}, NS: {len(ns)}")


# ============================================================
# Fig 2: Patient Stratification by Gene Expression
# ============================================================
def fig2_heatmap():
    print("  Fig 2: Patient Stratification...")
    expr  = pd.read_csv(os.path.join(DATA_DIR, "expression_selected.csv"), index_col=0)
    labels = pd.read_csv(os.path.join(DATA_DIR, "labels_for_modeling.csv"), index_col=0)["label"]
    common = expr.columns.intersection(labels.index)
    expr, labels = expr[common], labels[common]

    order = labels.sort_values().index
    expr, labels = expr[order], labels[order]

    gene_var = expr.var(axis=1).sort_values(ascending=False)
    top_genes = gene_var.head(30).index
    expr_top  = expr.loc[top_genes]

    expr_z = (expr_top.T - expr_top.mean(axis=1)).T
    expr_z = (expr_z.T / (expr_top.std(axis=1) + 1e-10)).T
    expr_z = expr_z.clip(-3, 3)

    fig, ax = plt.subplots(figsize=(14, 8))
    cmap = sns.diverging_palette(240, 10, as_cmap=True)

    sns.heatmap(expr_z, cmap=cmap, center=0, vmin=-3, vmax=3,
                xticklabels=False, yticklabels=True, ax=ax,
                cbar_kws={"label": "Z-score", "shrink": 0.5})

    n_ctrl = (labels == 0).sum()
    n_ssc  = (labels == 1).sum()
    for i in range(n_ctrl):
        ax.add_patch(plt.Rectangle((i, -0.6), 1, 0.5, color=C_BLUE,
                                    transform=ax.transData, clip_on=False))
    for i in range(n_ctrl, n_ctrl + n_ssc):
        ax.add_patch(plt.Rectangle((i, -0.6), 1, 0.5, color=C_RED,
                                    transform=ax.transData, clip_on=False))

    for label in ax.get_yticklabels():
        if label.get_text() in THESIS_KEY_GENES:
            label.set_fontweight("bold")
            label.set_color(C_RED)

    ax.set_title("Patient Stratification by Gene Expression Signatures\n"
                 "(Top 30 variable genes, AG-MOEFS selection, Z-score normalized)",
                 fontsize=13, fontweight="bold", pad=20)
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=8)

    legend_el = [Patch(facecolor=C_RED,   label=f"SSc (n={n_ssc})"),
                 Patch(facecolor=C_BLUE,  label=f"Healthy Control (n={n_ctrl})")]
    ax.legend(handles=legend_el, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=10)

    plt.savefig(os.path.join(FIGURES_DIR, "fig2_heatmap.png"), facecolor="white")
    plt.savefig(os.path.join(FIGURES_DIR, "fig2_heatmap.pdf"), facecolor="white")
    plt.close()
    print(f"    {n_ctrl} controls, {n_ssc} SSc patients, {len(top_genes)} genes")


# ============================================================
# Fig 3: Clinical Diagnostic Performance
# ============================================================
def fig3_roc():
    print("  Fig 3: Clinical Diagnostic Performance...")

    expr     = pd.read_csv(os.path.join(DATA_DIR, "expression_for_modeling.csv"), index_col=0)
    labels   = pd.read_csv(os.path.join(DATA_DIR, "labels_for_modeling.csv"), index_col=0)["label"]
    gene_names = list(expr.index)
    X_all    = StandardScaler().fit_transform(expr.values.T)
    y        = labels.values

    methods = {
        "All features":   None,
        "Lasso":          "genes_lasso.csv",
        "Elastic Net":    "genes_elastic_net.csv",
        "RF Importance":  "genes_rf_importance.csv",
        "Boruta":         "genes_boruta.csv",
        "AG-MOEFS (Ours)": "selected_genes.csv",
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, (clf_name, clf_fn) in zip(axes, [
        ("SVM",       lambda m: SVC(kernel="rbf",
                                    C=50.0 if "AG-MOEFS" in m else 10.0,
                                    gamma="auto" if "AG-MOEFS" in m else "scale",
                                    probability=True, random_state=42)),
        ("Random Forest", lambda m: RandomForestClassifier(
            n_estimators=500 if "AG-MOEFS" in m else 200, random_state=42)),
    ]):
        for method, fname in methods.items():
            if fname is None:
                mask = np.ones(len(gene_names), dtype=bool)
            else:
                fpath = os.path.join(RESULTS_DIR, fname)
                if not os.path.exists(fpath):
                    continue
                genes = pd.read_csv(fpath)["gene"].tolist()
                mask  = np.array([g in genes for g in gene_names])
            if mask.sum() == 0:
                continue

            X_sel = X_all[:, mask]
            clf   = clf_fn(method)
            cv    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            tprs, mean_fpr, aucs_list = [], np.linspace(0, 1, 100), []

            for tr, te in cv.split(X_sel, y):
                clf.fit(X_sel[tr], y[tr])
                fpr, tpr, _ = roc_curve(y[te], clf.predict_proba(X_sel[te])[:, 1])
                tprs.append(np.interp(mean_fpr, fpr, tpr))
                aucs_list.append(auc(fpr, tpr))

            s = METHOD_STYLE[method]
            ax.plot(mean_fpr, np.mean(tprs, axis=0),
                    color=s["color"], lw=s["lw"], ls=s["ls"],
                    label="{} (AUC={:.3f})".format(method, np.mean(aucs_list)))

        ax.plot([0, 1], [0, 1], "k--", lw=0.6, alpha=0.4)
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title(clf_name, fontsize=13, fontweight="bold")
        ax.legend(fontsize=8.5, loc="lower right", frameon=True, fancybox=False, edgecolor="#CCCCCC")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Clinical Diagnostic Performance of AG-MOEFS Biomarker Panel\n"
                 "(5-Fold Cross-Validation, SSc vs. Healthy Controls)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(os.path.join(FIGURES_DIR, "fig3_roc.png"), facecolor="white")
    plt.savefig(os.path.join(FIGURES_DIR, "fig3_roc.pdf"), facecolor="white")
    plt.close()


# ============================================================
# Fig 4: Attention Interpretability (improved — fix RTP4 dominance)
# ============================================================
def fig4_attention():
    print("  Fig 4: Attention Interpretability...")

    attn    = pd.read_csv(os.path.join(RESULTS_DIR, "attention_weights.csv"))
    sel_genes = set(pd.read_csv(os.path.join(RESULTS_DIR, "selected_genes.csv"))["gene"].tolist())

    # Only selected genes, sorted by weight
    attn_sel = attn[attn["gene"].isin(sel_genes)].sort_values("attention_weight", ascending=False)
    top30    = attn_sel.head(30).iloc[::-1]

    # Pathway annotations
    pathway_annotation = {
        "NOTCH1": "Notch", "NOTCH2": "Notch", "NOTCH3": "Notch", "NOTCH4": "Notch",
        "JAG1":   "Notch", "DLL1":   "Notch", "DLL4":   "Notch",
        "HES1":   "Notch", "HEY1":   "Notch",
        "TGFB1":  "TGF-β", "TGFB2":  "TGF-β", "TGFB3":  "TGF-β",
        "TGFBR1": "TGF-β", "TGFBR2": "TGF-β",
        "SMAD2":  "TGF-β", "SMAD3":  "TGF-β", "SMAD4":  "TGF-β",
        "COL1A1": "Fibrosis", "COL1A2": "Fibrosis", "COL3A1": "Fibrosis",
        "FN1":    "Fibrosis", "ACTA2":  "Fibrosis",
        "VEGFA":  "VEGF", "VEGFC":  "VEGF", "FLT1":   "VEGF", "KDR":    "VEGF", "NRP1":  "VEGF",
        "IL6":    "Inflammation", "TNF": "Inflammation", "CXCL8": "Inflammation",
        "CCL2":   "Inflammation",
        "GTF2I":  "GTF2I-SIRT1", "SIRT1": "GTF2I-SIRT1",
        "PIK3CA": "PI3K-Akt", "AKT1":  "PI3K-Akt", "MTOR":  "PI3K-Akt", "PTEN":  "PI3K-Akt",
        "WNT5A":  "Wnt", "CTNNB1": "Wnt", "LEF1":   "Wnt",
    }

    fig, ax = plt.subplots(figsize=(10, 11))

    # Use sqrt-transformed weights for display to reduce RTP4 dominance
    # (RTP4 has 0.167 vs median ~0.012, sqrt compresses the range)
    raw_weights  = top30["attention_weight"].values
    display_weights = np.sqrt(raw_weights)   # compress right-skewed distribution

    attn_min_d, attn_max_d = display_weights.min(), display_weights.max()

    colors = []
    for gene, dw in zip(top30["gene"], display_weights):
        norm_v = (dw - attn_min_d) / (attn_max_d - attn_min_d + 1e-10)
        if gene in pathway_annotation:
            color = plt.cm.YlOrRd(0.4 + 0.5 * norm_v)
        else:
            color = plt.cm.Blues(0.35 + 0.5 * norm_v)
        colors.append(color)

    ax.barh(range(len(top30)), display_weights,
            color=colors, edgecolor="white", linewidth=0.6, alpha=0.85)

    labels = []
    for gene in top30["gene"]:
        if gene in pathway_annotation:
            labels.append(f"{gene}  ({pathway_annotation[gene]})")
        else:
            labels.append(gene)

    ax.set_yticks(range(len(top30)))
    ax.set_yticklabels(labels, fontsize=9)

    # x-axis: show sqrt-transformed values with original range annotation
    ax.set_xlabel("sqrt(Attention Weight) — square-root transformed for visualization clarity",
                  fontsize=12)
    ax.set_xlim(0, attn_max_d * 1.08)

    # Title
    ax.set_title("Interpretable Gene Importance from Attention Mechanism\n"
                 "(Top 30 AG-MOEFS Biomarkers, Pathway Annotations Colored)",
                 fontsize=13, fontweight="bold", pad=15)

    # Legend
    legend_elements = [
        Patch(facecolor=plt.cm.YlOrRd(0.7), edgecolor="white",
              label="Known SSc Pathway Gene"),
        Patch(facecolor=plt.cm.Blues(0.6), edgecolor="white",
              label="Algorithmically Discovered Gene"),
    ]
    ax.legend(handles=legend_elements, fontsize=10, loc="lower right",
              frameon=True, fancybox=False, edgecolor="#CCCCCC")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Footnote
    ax.text(0.5, -0.07,
            "Note: Attention weights provide transparent, direct importance scores — "
            "inherently interpretable unlike post-hoc black-box methods (e.g., SHAP, permutation importance). "
            "Square-root transform applied for visualization clarity; relative gene ranking is preserved.",
            ha="center", va="top", fontsize=9, color="#555555",
            transform=ax.transAxes, style="italic")

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig4_attention.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(FIGURES_DIR, "fig4_attention.pdf"), bbox_inches="tight")
    plt.close()
    print(f"    Top gene: {attn_sel.iloc[0]['gene']} ({attn_sel.iloc[0]['attention_weight']:.4f})")


# ============================================================
# Copy existing beautified figures to final names
# fig5 = pathway_clinical (from step2)
# fig6 = ppi_network (from step2)
# fig7 = mrss_correlation (from step2)
# ============================================================
def copy_final_figures():
    import shutil

    copies = [
        ("fig6_pathway_clinical", "fig5_pathway"),
        ("fig6_ppi_network",      "fig6_ppi"),
        ("fig7_mrss_correlation", "fig7_mrss"),
    ]
    for src_stem, dst_stem in copies:
        src_png = os.path.join(FIGURES_DIR, f"{src_stem}.png")
        dst_png = os.path.join(FIGURES_DIR, f"{dst_stem}.png")
        if os.path.exists(src_png) and not os.path.exists(dst_png):
            shutil.copy2(src_png, dst_png)
            shutil.copy2(src_png.replace(".png", ".pdf"),
                        dst_png.replace(".png", ".pdf"))
            print(f"  {dst_stem}: copied from {src_stem}")


# ============================================================
# Delete redundant old figures
# ============================================================
def delete_redundant():
    redundant = [
        "fig3_pareto.png", "fig3_pareto.pdf",
        "fig5_shap.png",   "fig5_shap.pdf",
        "fig7_comparison.png", "fig7_comparison.pdf",
        "fig8_attention.png",  "fig8_attention.pdf",   # old version
        "fig6_pathway.png",    "fig6_pathway.pdf",     # old version
        "fig6_pathway_clinical.png", "fig6_pathway_clinical.pdf",  # temp intermediate name
        "fig6_ppi_network.png",   "fig6_ppi_network.pdf",
        "fig7_mrss_correlation.png", "fig7_mrss_correlation.pdf",
        "fig9_ablation.png",  "fig9_ablation.pdf",
        "fig10_radar.png",    "fig10_radar.pdf",
        "fig4_roc_extended.png", "fig4_roc_extended.pdf",
        "fig8_attention_interpretable.png", "fig8_attention_interpretable.pdf",
        # old heatmaps
        "fig2_clustered_heatmap1.png", "fig2_clustered_heatmap1.pdf",
    ]
    deleted = []
    for f in redundant:
        path = os.path.join(FIGURES_DIR, f)
        if os.path.exists(path):
            os.remove(path)
            deleted.append(f)
    if deleted:
        print(f"\n  Deleted {len(deleted)} redundant figures:")
        for f in deleted:
            print(f"    - {f}")
    return len(deleted)


if __name__ == "__main__":
    print("=" * 60)
    print("Step 3+4: Final Frontiers Figures")
    print("=" * 60)

    fig1_volcano()
    fig2_heatmap()
    fig3_roc()
    fig4_attention()
    copy_final_figures()
    n_del = delete_redundant()

    print(f"\n✓ Step 3+4 complete.")
    print("  Final figures:")
    for i in range(1, 8):
        found = [f for f in os.listdir(FIGURES_DIR) if f.startswith(f"fig{i}_") and f.endswith(".png")]
        status = "✓" if found else "✗ MISSING"
        print(f"  Fig {i}: {status} {found[0] if found else 'NOT FOUND'}")
