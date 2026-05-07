"""
Step 2: 改造现有图标题和注释 - 更符合XAI + 临床转化主题
- fig8_attention → "Interpretable Gene Importance Scores"
- fig6_pathway → "Coverage of Clinically Relevant Signaling Pathways"
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np

C_RED    = "#D1495B"
C_BLUE   = "#4C72B0"
C_GOLD   = "#EDAE49"
C_TEAL   = "#00798C"
C_ORANGE = "#E07A5F"
C_GREEN  = "#81B29A"

RESULTS_DIR = '/Users/duanwenchang/Desktop/SSc_paper/results'
FIGURES_DIR = '/Users/duanwenchang/Desktop/SSc_paper/figures'

# ============================================================
# 改造Fig 8: Attention weights → Interpretable Gene Importance
# ============================================================
def fig8_attention_interpretable():
    print("  Fig 8: Interpretable Gene Importance...")

    attn = pd.read_csv(os.path.join(RESULTS_DIR, "attention_weights.csv"))
    sel_genes = pd.read_csv(os.path.join(RESULTS_DIR, "selected_genes.csv"))['gene'].tolist()

    # 只画selected genes的attention，按weight排序取top 30
    attn_sel = attn[attn['gene'].isin(sel_genes)].sort_values('attention_weight', ascending=False)
    top30 = attn_sel.head(30).iloc[::-1]

    # 标注基因的临床通路归属
    pathway_annotation = {
        # Notch signaling
        "NOTCH1": "Notch", "NOTCH2": "Notch", "NOTCH3": "Notch", "NOTCH4": "Notch",
        "JAG1": "Notch", "JAG2": "Notch", "DLL1": "Notch", "DLL4": "Notch",
        "HES1": "Notch", "HEY1": "Notch", "HEY2": "Notch",
        # TGF-beta
        "TGFB1": "TGF-β", "TGFB2": "TGF-β", "TGFB3": "TGF-β",
        "TGFBR1": "TGF-β", "TGFBR2": "TGF-β",
        "SMAD2": "TGF-β", "SMAD3": "TGF-β", "SMAD4": "TGF-β",
        # Fibrosis / ECM
        "COL1A1": "Fibrosis", "COL1A2": "Fibrosis", "COL3A1": "Fibrosis",
        "FN1": "Fibrosis", "ACTA2": "Fibrosis",
        # VEGF / Vascular
        "VEGFA": "VEGF", "VEGFB": "VEGF", "VEGFC": "VEGF",
        "FLT1": "VEGF", "KDR": "VEGF", "NRP1": "VEGF",
        # Inflammation
        "IL6": "Inflamm.", "IL10": "Inflamm.", "TNF": "Inflamm.",
        "CXCL8": "Inflamm.", "CCL2": "Inflamm.",
        # GTF2I-SIRT1 axis (thesis core)
        "GTF2I": "GTF2I-SIRT1", "SIRT1": "GTF2I-SIRT1",
        # PI3K-Akt
        "PIK3CA": "PI3K-Akt", "AKT1": "PI3K-Akt", "MTOR": "PI3K-Akt", "PTEN": "PI3K-Akt",
        # Wnt
        "WNT1": "Wnt", "WNT3A": "Wnt", "WNT5A": "Wnt",
        "CTNNB1": "Wnt", "LEF1": "Wnt",
    }

    fig, ax = plt.subplots(figsize=(10, 11))

    # 根据attention值设置颜色深浅（attention高的更红）
    attn_vals = top30['attention_weight'].values
    attn_min, attn_max = attn_vals.min(), attn_vals.max()
    norm = lambda v: (v - attn_min) / (attn_max - attn_min + 1e-10)

    colors = []
    for gene, weight in zip(top30['gene'], top30['attention_weight']):
        norm_v = norm(weight)
        if gene in pathway_annotation:
            # 已知通路基因：暖色系（红-橙）
            color = plt.cm.YlOrRd(0.4 + 0.5 * norm_v)
        else:
            # 新发现基因：冷色系（蓝-青）
            color = plt.cm.Blues(0.35 + 0.5 * norm_v)
        colors.append(color)

    ax.barh(range(len(top30)), top30['attention_weight'],
            color=colors, edgecolor='white', linewidth=0.6, alpha=0.85)

    # Y轴标签：基因名 + 通路注释（如果有的话）
    labels = []
    for gene in top30['gene']:
        if gene in pathway_annotation:
            labels.append(f"{gene}  ({pathway_annotation[gene]})")
        else:
            labels.append(gene)

    ax.set_yticks(range(len(top30)))
    ax.set_yticklabels(labels, fontsize=9)

    # X轴
    ax.set_xlabel("Attention Weight (Transparent Gene Importance Score)", fontsize=12)
    ax.set_xlim(0, attn_max * 1.05)

    # 标题
    ax.set_title("Interpretable Gene Importance Scores from Attention Module\n"
                 "(Top 30 Selected Biomarkers, Pathway Annotations Highlighted)",
                 fontsize=13, fontweight='bold', pad=15)

    # Legend
    legend_elements = [
        Patch(facecolor=plt.cm.YlOrRd(0.7), edgecolor='white',
              label='Known SSc Pathway Gene'),
        Patch(facecolor=plt.cm.Blues(0.6), edgecolor='white',
              label='Algorithmically Discovered Gene'),
    ]
    ax.legend(handles=legend_elements, fontsize=10, loc='lower right',
              frameon=True, fancybox=False, edgecolor='#CCCCCC')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 添加底部注释说明XAI特点
    ax.text(0.5, -0.08,
            "Note: Attention weights are directly interpretable importance scores from neural architecture,\n"
            "unlike black-box post-hoc explanation methods (e.g., SHAP values, permutation importance).",
            ha='center', va='top', fontsize=9, color='#555555',
            transform=ax.transAxes, style='italic')

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'fig8_attention_interpretable.png'),
                dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(FIGURES_DIR, 'fig8_attention_interpretable.pdf'),
                bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: {len(top30)} genes with pathway annotations")


# ============================================================
# 改造Fig 6: Pathway coverage → Clinically Relevant Signaling
# ============================================================
def fig6_pathway_clinical():
    print("  Fig 6: Clinical Pathway Coverage...")

    pathway_genes = {
        "Notch signaling": {
            "genes": ["NOTCH1","NOTCH2","NOTCH3","NOTCH4","JAG1","JAG2","DLL1","DLL3","DLL4","HES1","HES5","HEY1","HEY2"],
            "clinical": "Fibrosis & vascular dysfunction"
        },
        "TGF-β signaling": {
            "genes": ["TGFB1","TGFB2","TGFB3","TGFBR1","TGFBR2","SMAD2","SMAD3","SMAD4","SMAD7"],
            "clinical": "Collagen deposition, myofibroblast activation"
        },
        "Wnt signaling": {
            "genes": ["WNT1","WNT3A","WNT5A","FZD1","FZD2","LRP5","LRP6","CTNNB1","APC","AXIN1","GSK3B","LEF1"],
            "clinical": "Tissue remodeling, cell proliferation"
        },
        "VEGF signaling": {
            "genes": ["VEGFA","VEGFB","VEGFC","FLT1","KDR","FLT4","NRP1","NRP2"],
            "clinical": "Endothelial injury, angiogenesis"
        },
        "PI3K-Akt signaling": {
            "genes": ["PIK3CA","PIK3CB","PIK3R1","AKT1","AKT2","MTOR","PTEN","GSK3B","TSC1","TSC2"],
            "clinical": "Cell survival, fibroblast activation"
        },
        "ECM-receptor interaction": {
            "genes": ["COL1A1","COL1A2","COL3A1","COL4A1","FN1","ITGA1","ITGA2","ITGB1","ITGB3","CD44","THBS1"],
            "clinical": "Fibrosis progression, tissue stiffness"
        },
        "Cytokine signaling": {
            "genes": ["IL1A","IL1B","IL6","IL10","TNF","CXCL8","CXCL10","CCL2","TGFB1","IL6R"],
            "clinical": "Inflammation, immune dysregulation"
        },
        "JAK-STAT signaling": {
            "genes": ["JAK1","JAK2","JAK3","STAT1","STAT3","STAT4","SOCS1","SOCS3","IL6","IL10"],
            "clinical": "Autoimmune response, cytokine signaling"
        },
        "Focal adhesion": {
            "genes": ["PTK2","SRC","ROCK1","ROCK2","RAC1","ACTA2","VCL","FN1","ITGB1","ITGA5"],
            "clinical": "Cell-matrix interaction, mechanotransduction"
        },
        "Apoptosis": {
            "genes": ["BAX","BAK1","BCL2","CASP3","CASP8","CASP9","BIRC5","TP53","FAS"],
            "clinical": "Cell death regulation, tissue homeostasis"
        }
    }

    gene_files = [
        ("Lasso", "genes_lasso.csv"),
        ("Elastic Net", "genes_elastic_net.csv"),
        ("RF Importance", "genes_rf_importance.csv"),
        ("Boruta", "genes_boruta.csv"),
        ("AG-MOEFS", "selected_genes.csv"),
    ]

    pathways = list(pathway_genes.keys())
    rows = []
    method_list = []
    gene_counts = []

    for method, fname in gene_files:
        fpath = os.path.join(RESULTS_DIR, fname)
        if not os.path.exists(fpath):
            continue
        genes = set(pd.read_csv(fpath)["gene"].tolist())
        row = [1 if genes & set(pathway_genes[pw]["genes"]) else 0 for pw in pathways]
        rows.append(row)
        method_list.append(method)
        gene_counts.append(len(genes))

    df = pd.DataFrame(rows, index=method_list, columns=pathways)

    fig, ax = plt.subplots(figsize=(13, 5))

    # Heatmap
    cmap = matplotlib.colors.ListedColormap(["#F8F8F8", C_RED])
    sns.heatmap(df, cmap=cmap, linewidths=1.5, linecolor="white",
                cbar=False, annot=False, ax=ax, vmin=0, vmax=1)

    # 手动添加文字和临床注释
    for i in range(len(method_list)):
        for j in range(len(pathways)):
            val = df.iloc[i, j]
            if val == 1:
                ax.text(j + 0.5, i + 0.5, '✓',
                        ha='center', va='center',
                        fontsize=16, fontweight='bold', color=C_RED)

    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=11)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right', fontsize=9)

    # 添加临床注释（第二行）
    ax2 = ax.twiny()
    clinical_labels = [pathway_genes[pw]["clinical"] for pw in pathways]
    ax2.set_xticks(np.arange(len(pathways)) + 0.5)
    ax2.set_xticklabels(clinical_labels, rotation=30, ha='left', fontsize=8, color='#666666')
    ax2.set_xlim(ax.get_xlim())

    # 添加total列和基因数
    totals = df.sum(axis=1)
    for i, (t, n) in enumerate(zip(totals, gene_counts)):
        color = C_RED if t >= 8 else '#333333'
        ax.text(len(pathways) + 0.4, i + 0.5,
                f"{int(t)}/10\n({n} genes)",
                va='center', ha='left', fontsize=10, fontweight='bold', color=color)

    ax.text(len(pathways) + 0.4, -0.4, "Coverage\n(Genes)",
            fontsize=9, fontweight='bold', color='#555555', ha='left')

    # 标题
    ax.set_title("Coverage of Clinically Relevant Signaling Pathways in Selected Biomarkers\n"
                 "(10 SSc-Related Pathways, Clinical Significance Annotated)",
                 fontsize=13, fontweight='bold', pad=25)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'fig6_pathway_clinical.png'),
                dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(FIGURES_DIR, 'fig6_pathway_clinical.pdf'),
                bbox_inches='tight')
    plt.close()

    print(f"  ✓ Saved: 10 pathways with clinical annotations")
    for pw, data in pathway_genes.items():
        count = sum([1 for method, fname in gene_files
                     if os.path.exists(os.path.join(RESULTS_DIR, fname)) and
                     set(pd.read_csv(os.path.join(RESULTS_DIR, fname))['gene'].tolist()) &
                     set(data['genes'])])
        if pw in df.columns:
            covered = df[pw].sum()
            print(f"    {pw}: {covered}/5 methods covered ({data['clinical']})")


if __name__ == "__main__":
    print("="*60)
    print("Step 2: Refine Figure Titles for XAI + Clinical Translation")
    print("="*60)

    fig8_attention_interpretable()
    fig6_pathway_clinical()

    print("\n✓ Step 2 complete. Two figures refined.")
    print("  - fig8_attention_interpretable.png/pdf")
    print("  - fig6_pathway_clinical.png/pdf")