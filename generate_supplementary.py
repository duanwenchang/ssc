"""
Generate supplementary figures:
1. Full 67-gene expression heatmap (sorted by attention weight)
2. Complete gene annotation table (Table S1)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

RESULTS_DIR = '/Users/duanwenchang/Desktop/SSc_paper/results'
FIGURES_DIR = '/Users/duanwenchang/Desktop/SSc_paper/figures'

C_RED    = "#D1495B"
C_BLUE   = "#4C72B0"
C_GOLD   = "#EDAE49"
C_TEAL   = "#00798C"

# Pathway annotation
PATHWAY_MAP = {
    "JAG1": "Notch", "TGFB1": "TGF-β", "TGFB2": "TGF-β",
    "PIK3CB": "PI3K-Akt", "COL1A2": "ECM", "VEGFC": "VEGF",
    "IL6": "Cytokine", "LEF1": "Wnt", "ITGA5": "Focal Adh.",
    "NDUFC2": "Mitoch.", "RTP4": "Interferon", "CXADR": "Viral",
    "ACTR3": "Cytoskel.", "KCNN4": "Ion Channel",
    "GDF15": "TGF-β fam.", "EPHB2": "Ephrin",
    "IFITM3": "Interferon", "ITGB8": "ECM",
}

hub_df = pd.read_csv(os.path.join(RESULTS_DIR, "hub_genes.csv"))
hub_set = set(hub_df["gene"].tolist())
disgenet = pd.read_csv(os.path.join(RESULTS_DIR, "disgenet_comparison.csv"))
disgenet_set = set(disgenet[disgenet["in_ssc_ref"]]["gene"].tolist())

# Load attention and sort genes by weight
attn = pd.read_csv(os.path.join(RESULTS_DIR, "attention_weights.csv"))
sel_genes = pd.read_csv(os.path.join(RESULTS_DIR, "selected_genes.csv"))["gene"].tolist()
attn_sel = attn[attn["gene"].isin(set(sel_genes))].sort_values("attention_weight", ascending=False)
gene_order = attn_sel["gene"].tolist()

# Load expression data
expr = pd.read_csv('/Users/duanwenchang/Desktop/SSc_paper/data/expression_selected.csv', index_col=0)
labels = pd.read_csv('/Users/duanwenchang/Desktop/SSc_paper/data/labels_for_modeling.csv', index_col=0)["label"]

# Reorder expression matrix by attention weight
common_cols = expr.columns.intersection(labels.index)
expr = expr[common_cols]
labels = labels[common_cols]

# Z-score normalize rows
expr_z = expr.copy()
for gene in gene_order:
    if gene in expr_z.index:
        row = expr_z.loc[gene]
        expr_z.loc[gene] = (row - row.mean()) / (row.std() + 1e-10)
expr_z = expr_z.clip(-3, 3)

# Sort columns by label (controls first, then SSc)
order_idx = labels.sort_values().index
expr_z = expr_z[order_idx]
labels_sorted = labels[order_idx]

print(f"Heatmap: {len(gene_order)} genes × {len(order_idx)} samples")
print(f"Controls: {(labels_sorted==0).sum()}, SSc: {(labels_sorted==1).sum()}")

# ============================================================
# Figure S1: Full 67-gene heatmap
# ============================================================
n_genes = len(gene_order)
n_ctrl = (labels_sorted == 0).sum()
n_ssc  = (labels_sorted == 1).sum()

fig_hm, ax_hm = plt.subplots(figsize=(16, 18))

cmap = LinearSegmentedColormap.from_list(
    "ssc_cmap", [C_BLUE, "white", C_RED], N=256
)

ax_hm.set_facecolor("#F5F5F5")

# Draw heatmap
im = ax_hm.imshow(
    expr_z.values,
    aspect='auto',
    cmap=cmap,
    vmin=-3, vmax=3,
    interpolation='nearest'
)

# Top color bar (sample group)
for i in range(n_ctrl):
    ax_hm.add_patch(plt.Rectangle((i-0.5, -1.2), 1, 0.7,
                                    color=C_BLUE, clip_on=False))
for i in range(n_ctrl, n_ctrl + n_ssc):
    ax_hm.add_patch(plt.Rectangle((i-0.5, -1.2), 1, 0.7,
                                    color=C_RED, clip_on=False))

# Y-axis: gene labels with pathway color coding
yticks = []
yticklabels = []
for i, gene in enumerate(gene_order):
    color = "#333333"
    fontweight = "normal"
    if gene in hub_set:
        color = "black"
        fontweight = "bold"
    elif gene in disgenet_set:
        color = C_RED
        fontweight = "bold"
    elif gene in PATHWAY_MAP:
        color = C_TEAL
        fontweight = "normal"

    yticks.append(i)
    lbl = gene
    if gene in PATHWAY_MAP:
        lbl += f"  [{PATHWAY_MAP[gene]}]"
    yticklabels.append(lbl)

ax_hm.set_yticks(yticks)
ax_hm.set_yticklabels(yticklabels, fontsize=8)

for j, label in enumerate(ax_hm.get_yticklabels()):
    gene = gene_order[j]
    if gene in hub_set:
        label.set_color("black")
        label.set_fontweight("bold")
    elif gene in disgenet_set:
        label.set_color(C_RED)
        label.set_fontweight("bold")
    elif gene in PATHWAY_MAP:
        label.set_color(C_TEAL)
        label.set_fontweight("normal")
    else:
        label.set_color("#555555")

# Color bar for samples
ax_hm.axhline(-0.5, color="black", linewidth=0.5)

ax_hm.set_xlim(-0.5, len(order_idx) - 0.5)
ax_hm.set_ylim(n_genes - 0.5, -1.5)
ax_hm.set_xlabel(f"Samples  (n={len(order_idx)}, {n_ctrl} controls + {n_ssc} SSc patients)",
                   fontsize=11)
ax_hm.set_ylabel("Genes  (sorted by attention weight, descending)", fontsize=11)
ax_hm.set_title("Supplementary Figure S1. Gene Expression Heatmap of All 67 AG-MOEFS Biomarker Genes\n"
                 "(Z-score normalized, sorted by attention weight; bold = hub gene, red = DisGeNET SSc gene, teal = pathway-annotated)",
                 fontsize=12, fontweight="bold", pad=12)

# Color bar
cbar = plt.colorbar(im, ax=ax_hm, shrink=0.4, pad=0.02)
cbar.set_label("Z-score", fontsize=10)

# Legend
legend_elements = [
    mpatches.Patch(facecolor=C_RED, edgecolor="none", label=f"SSc patient (n={n_ssc})"),
    mpatches.Patch(facecolor=C_BLUE, edgecolor="none", label=f"Healthy control (n={n_ctrl})"),
    mpatches.Patch(facecolor="none", edgecolor="black", linewidth=2,
                   label="Hub gene (top degree in PPI)"),
    mpatches.Patch(facecolor="none", edgecolor=C_RED, linewidth=2,
                   label="DisGeNET SSc reference gene"),
    mpatches.Patch(facecolor=C_TEAL, edgecolor="none",
                   label="Known pathway gene"),
]
ax_hm.legend(handles=legend_elements, loc="upper left",
             bbox_to_anchor=(1.04, 1), fontsize=9,
             frameon=True, fancybox=False, edgecolor="#CCCCCC")

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "figS1_all_genes_heatmap.png"),
            dpi=300, bbox_inches="tight", facecolor="white")
plt.savefig(os.path.join(FIGURES_DIR, "figS1_all_genes_heatmap.pdf"),
            bbox_inches="tight", facecolor="white")
plt.close()
print("✓ Saved: figS1_all_genes_heatmap.png/pdf")

# ============================================================
# Table S1: Complete 67-gene annotation table
# ============================================================
mrss = pd.read_csv(os.path.join(RESULTS_DIR, "mrss_correlation.csv"))
hub_genes_df = pd.read_csv(os.path.join(RESULTS_DIR, "hub_genes.csv"))
hub_dict = dict(zip(hub_genes_df["gene"], hub_genes_df["degree"]))
mrss_dict = dict(zip(mrss["gene"], mrss["pearson_r"]))
mrss_p_dict = dict(zip(mrss["gene"], mrss["pearson_p"]))

# STRING degree (from PPI network, from step8 output)
# Recalculate quickly
import requests
genes_str = "%0d".join(sel_genes)
url = f"https://string-db.org/api/tsv/network?identifiers={genes_str}&species=9606&required_score=300"
try:
    resp = requests.get(url, timeout=30)
    degree_count = {}
    for line in resp.text.strip().split("\n")[1:]:
        parts = line.split("\t")
        if len(parts) >= 6:
            g1 = parts[2].split(".")[-1] if "." in parts[2] else parts[2]
            g2 = parts[3].split(".")[-1] if "." in parts[3] else parts[3]
            score = float(parts[5])
            if g1 in sel_genes and g2 in sel_genes and score >= 0.3:
                degree_count[g1] = degree_count.get(g1, 0) + 1
                degree_count[g2] = degree_count.get(g2, 0) + 1
    print(f"STRING PPI: {len(degree_count)} genes with edges")
except:
    degree_count = {g: 0 for g in sel_genes}

# Build table
rows = []
for i, (_, r) in enumerate(attn_sel.iterrows(), 1):
    gene = r["gene"]
    attn_w = r["attention_weight"]
    rank = i
    pathway = PATHWAY_MAP.get(gene, "—")
    is_hub = gene in hub_set
    is_disgenet = gene in disgenet_set
    degree = degree_count.get(gene, 0)
    mrss_r = mrss_dict.get(gene, None)
    mrss_p = mrss_p_dict.get(gene, None)
    rows.append({
        "Rank": rank,
        "Gene": gene,
        "Attention Weight": f"{attn_w:.3e}",
        "Attention Rank": rank,
        "Pathway": pathway,
        "Hub Gene (PPI)": "✓" if is_hub else "",
        "DisGeNET SSc": "✓" if is_disgenet else "",
        "PPI Degree": degree,
        "mRSS r": f"{mrss_r:.4f}" if mrss_r is not None else "—",
        "mRSS p": f"{mrss_p:.2e}" if mrss_p is not None else "—",
    })

table_df = pd.DataFrame(rows)

# Save CSV
table_csv = os.path.join(RESULTS_DIR, "table_S1_all_genes.csv")
table_df.to_csv(table_csv, index=False)
print(f"✓ Saved: table_S1_all_genes.csv ({len(table_df)} rows)")

# Save readable text table
out_lines = []
out_lines.append("Supplementary Table S1. Complete Annotation of 67 AG-MOEFS Biomarker Genes")
out_lines.append("=" * 120)
out_lines.append(f"{'Rank':<6}{'Gene':<12}{'Attention Weight':<18}{'Pathway':<16}{'Hub':<6}{'DisGeNET':<10}{'PPI Deg':<10}{'mRSS r':<10}{'mRSS p':<12}")
out_lines.append("-" * 120)
for _, r in table_df.iterrows():
    out_lines.append(
        f"{r['Rank']:<6}{r['Gene']:<12}{r['Attention Weight']:<18}"
        f"{r['Pathway']:<16}{r['Hub Gene (PPI)']:<6}{r['DisGeNET SSc']:<10}"
        f"{r['PPI Degree']:<10}{r['mRSS r']:<10}{r['mRSS p']:<12}"
    )

txt_path = os.path.join(RESULTS_DIR, "table_S1_all_genes.txt")
with open(txt_path, 'w') as f:
    f.write("\n".join(out_lines))
print(f"✓ Saved: table_S1_all_genes.txt")

print("\n--- Top 15 genes ---")
for _, r in table_df.head(15).iterrows():
    print(f"  {r['Rank']:>3}. {r['Gene']:<10} att={r['Attention Weight']:<18} "
          f"pathway={r['Pathway']:<14} hub={r['Hub Gene (PPI)'] or ' '} "
          f"disgenet={r['DisGeNET SSc'] or ' '} deg={r['PPI Degree']}")

print("\n--- Pathway coverage summary ---")
pathway_counts = table_df[table_df['Pathway'] != '—']['Pathway'].value_counts()
for pw, cnt in pathway_counts.items():
    genes = table_df[table_df['Pathway'] == pw]['Gene'].tolist()
    print(f"  {pw}: {cnt} genes — {', '.join(genes)}")
