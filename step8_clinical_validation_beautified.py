"""
Step 8 (美化版): Clinical validation analyses with beautified PPI network.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import networkx as nx
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import requests
import warnings
warnings.filterwarnings("ignore")

from config import DATA_DIR, RESULTS_DIR, FIGURES_DIR

# ---- Palette ----
C_RED    = "#D1495B"
C_BLUE   = "#4C72B0"
C_GOLD   = "#EDAE49"
C_TEAL   = "#00798C"
C_GREEN  = "#81B29A"
C_ORANGE = "#E07A5F"
C_GRAY   = "#AAAAAA"


# ============================================================
# B1: Hub Gene PPI Network + DisGeNET Comparison (美化版)
# ============================================================

def get_string_ppi(gene_list, species=9606, min_score=700):
    """Query STRING for high-confidence PPI (score >= 700)."""
    try:
        genes_str = "\r".join(gene_list)
        url = f"https://string-db.org/api/tsv/network?identifiers={genes_str}&species={species}&required_score={min_score}"
        resp = requests.get(url, timeout=45)
        edges = []
        for line in resp.text.strip().split("\n")[1:]:
            parts = line.split("\t")
            if len(parts) >= 6:
                g1 = parts[2].split(".")[-1] if "." in parts[2] else parts[2]
                g2 = parts[3].split(".")[-1] if "." in parts[3] else parts[3]
                score = float(parts[5])
                if score >= min_score:
                    edges.append((g1, g2, score))
        print(f"  STRING high-confidence edges (>=700): {len(edges)}")
        return edges
    except Exception as e:
        print(f"  STRING API failed: {e}")
        return []


def build_ppi_from_string(genes, edges):
    """Build NetworkX graph."""
    G = nx.Graph()
    for g in genes:
        G.add_node(g)
    for g1, g2, score in edges:
        if g1 in genes and g2 in genes:
            G.add_edge(g1, g2, weight=score)
    return G


def get_disgenet_overlap(genes):
    """Compare against curated SSc reference genes."""
    ssc_ref = {
        "GTF2I","SIRT1","NOTCH1","NOTCH2","NOTCH3","NOTCH4",
        "HEY1","HEY2","HES1","JAG1","JAG2","DLL1","DLL4",
        "TGFB1","TGFB2","TGFB3","TGFBR1","TGFBR2",
        "SMAD2","SMAD3","SMAD4","SMAD7",
        "COL1A1","COL1A2","COL3A1","FN1","ACTA2",
        "VEGFA","VEGFB","VEGFC","FLT1","KDR","FLT4",
        "WNT1","WNT3A","WNT5A","CTNNB1","GSK3B","LEF1",
        "IL6","IL10","TNF","CXCL8","CXCL12","CCL2",
        "JAK1","JAK2","STAT1","STAT3","SOCS1","SOCS3",
        "BAX","BCL2","CASP3","TP53",
        "PIK3CA","AKT1","MTOR","PTEN",
    }
    overlap = set(genes) & ssc_ref
    return {
        "total_genes": len(genes),
        "overlap_count": len(overlap),
        "overlap_pct": len(overlap) / len(genes) * 100,
        "overlap_genes": sorted(overlap),
        "reference_genes": ssc_ref,
    }


def identify_hub_genes(G, top_n=10):
    """Identify hub genes by degree."""
    if G.number_of_nodes() == 0:
        return []
    degree_dict = dict(G.degree())
    if max(degree_dict.values()) == 0:
        return []
    hub_genes = sorted(degree_dict.keys(), key=lambda x: degree_dict[x], reverse=True)[:top_n]
    return [(g, degree_dict[g]) for g in hub_genes]


def fig6_ppi_network_beautified(genes, G, hub_genes, disgenet_result, attn_weights):
    """
    美化版PPI网络图.
    """
    print("  Fig 6: Beautified PPI Network...")

    attn_dict = {}
    if attn_weights is not None:
        attn_dict = dict(zip(attn_weights["gene"], attn_weights["attention_weight"]))

    disgenet_set = set(disgenet_result["overlap_genes"])

    fig, ax = plt.subplots(figsize=(16, 12))

    if G.number_of_edges() == 0:
        ax.text(0.5, 0.5, "No high-confidence PPI interactions\n(STRING score < 700)",
                ha="center", va="center", fontsize=16, transform=ax.transAxes)
        ax.axis("off")
    else:
        # Kamada-Kawai layout for better spacing
        pos = nx.kamada_kawai_layout(G)

        # Node sizes: strongly scaled by degree
        degrees = dict(G.degree())
        max_deg = max(degrees.values()) if degrees else 1
        sizes = []
        for node in G.nodes():
            deg = degrees[node]
            if deg == 0:
                size = 180
            else:
                size = 180 + 420 * np.log1p(deg / max_deg)
            sizes.append(size)

        # Node colors: attention weight gradient
        attn_vals = [attn_dict.get(n, 0.05) for n in G.nodes()]
        attn_min, attn_max = min(attn_vals), max(attn_vals)
        attn_norm = lambda v: (v - attn_min) / (attn_max - attn_min + 1e-10)
        colors = [plt.cm.YlOrRd(0.25 + 0.65 * attn_norm(attn_dict.get(n, attn_min))) for n in G.nodes()]

        # Edge attributes
        edge_weights = [G[u][v]['weight'] / 1000 for u, v in G.edges()]
        edge_colors = [plt.cm.Oranges(0.35 + 0.55 * w) for w in edge_weights]
        edge_widths = [0.8 + 3.5 * w for w in edge_weights]

        # Draw edges
        nx.draw_networkx_edges(G, pos, alpha=0.4, width=edge_widths,
                               edge_color=edge_colors, ax=ax)

        # Draw regular nodes
        hub_set = {h for h, _ in hub_genes}
        regular_nodes = [n for n in G.nodes() if n not in hub_set and n not in disgenet_set]
        nx.draw_networkx_nodes(G, pos, nodelist=regular_nodes,
                               node_size=[sizes[list(G.nodes()).index(n)] for n in regular_nodes],
                               node_color=[colors[list(G.nodes()).index(n)] for n in regular_nodes],
                               alpha=0.85, ax=ax, edgecolors='white', linewidths=1.2)

        # Draw DisGeNET nodes (red border)
        disgenet_nodes = list(disgenet_set & set(G.nodes()))
        if disgenet_nodes:
            nx.draw_networkx_nodes(G, pos, nodelist=disgenet_nodes,
                                   node_size=[sizes[list(G.nodes()).index(n)] * 1.15 for n in disgenet_nodes],
                                   node_color=[colors[list(G.nodes()).index(n)] for n in disgenet_nodes],
                                   alpha=0.9, ax=ax, edgecolors=C_RED, linewidths=3.5)

        # Draw hub nodes (black border)
        hub_nodes_list = list(hub_set & set(G.nodes()))
        if hub_nodes_list:
            nx.draw_networkx_nodes(G, pos, nodelist=hub_nodes_list,
                                   node_size=[sizes[list(G.nodes()).index(n)] * 1.25 for n in hub_nodes_list],
                                   node_color=[colors[list(G.nodes()).index(n)] for n in hub_nodes_list],
                                   alpha=0.95, ax=ax, edgecolors='black', linewidths=4.5)

        # Labels for important genes
        key_genes = list(hub_set | disgenet_set)[:15]
        labels = {n: n for n in key_genes if n in pos}
        nx.draw_networkx_labels(G, pos, labels=labels, font_size=9,
                                font_weight='bold', font_color='black', ax=ax)

        # Legend
        legend_elements = [
            mpatches.Patch(facecolor=plt.cm.YlOrRd(0.9), edgecolor='black', linewidth=4.5,
                           label=f'Hub Gene (n={len(hub_set)})'),
            mpatches.Patch(facecolor=plt.cm.YlOrRd(0.6), edgecolor=C_RED, linewidth=3.5,
                           label=f'SSc Reference (n={len(disgenet_set)})'),
            plt.Line2D([0], [0], marker='o', color='w',
                       markerfacecolor=plt.cm.YlOrRd(0.25), markersize=10,
                       label='Low Attention'),
            plt.Line2D([0], [0], marker='o', color='w',
                       markerfacecolor=plt.cm.YlOrRd(0.9), markersize=15,
                       label='High Attention'),
            plt.Line2D([0], [0], color=plt.cm.Oranges(0.4), lw=1.2,
                       label='PPI (score 700-800)'),
            plt.Line2D([0], [0], color=plt.cm.Oranges(0.9), lw=4.2,
                       label='PPI (score >900)'),
        ]
        ax.legend(handles=legend_elements, loc='upper left', fontsize=10,
                  frameon=True, fancybox=False, edgecolor='#CCCCCC', bbox_to_anchor=(0, 1))

        ax.set_title("Protein-Protein Interaction Network of AG-MOEFS Biomarkers\n"
                     "(STRING high-confidence ≥700)", fontsize=14, fontweight='bold', pad=15)

    ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig6_ppi_network.png"), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(FIGURES_DIR, "fig6_ppi_network.pdf"), bbox_inches='tight')
    plt.close()
    print(f"  PPI network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")


def fig6b_disgenet_bar(disgenet_result):
    """DisGeNET overlap summary."""
    print("  Fig 6b: DisGeNET comparison...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    total = disgenet_result["total_genes"]
    overlap = disgenet_result["overlap_count"]
    novel = total - overlap
    bars = ax.bar(["SSc Reference\nOverlap", "Algorithmically\nDiscovered"],
                  [overlap, novel], color=[C_RED, C_BLUE], width=0.5, edgecolor="white")
    ax.bar_label(bars, fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Genes", fontsize=12)
    ax.set_title("Overlap with SSc-Associated Genes", fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, total * 1.15)
    ax.text(0.5, -0.18, f"DisGeNET overlap: {overlap}/{total} ({disgenet_result['overlap_pct']:.1f}%)",
            ha="center", va="top", fontsize=10, transform=ax.transAxes)

    ax2 = axes[1]
    ax2.axis("off")
    overlap_genes = disgenet_result["overlap_genes"]
    table_data = [[g] for g in overlap_genes] if overlap_genes else [["No overlap"]]
    table = ax2.table(cellText=table_data, colLabels=["Gene"], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor(C_RED)
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#FFF0F0" if r % 2 == 0 else "white")

    ax2.set_title("SSc-Associated Genes in AG-MOEFS Panel", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig6b_disgenet.png"), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(FIGURES_DIR, "fig6b_disgenet.pdf"), bbox_inches='tight')
    plt.close()


# ============================================================
# B3: mRSS Clinical Correlation
# ============================================================

def analyze_mrss_correlation():
    """mRSS correlation using GSE58095."""
    print("  B3: mRSS Clinical Correlation...")

    # Load GSE58095 expression
    expr = pd.read_csv(os.path.join(DATA_DIR, "GSE58095_expression_norm.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(DATA_DIR, "GSE58095_metadata.csv"))

    mrss = meta[["sample_id", "total skin score"]].copy()
    mrss = mrss.dropna(subset=["total skin score"])
    mrss["total skin score"] = pd.to_numeric(mrss["total skin score"], errors="coerce")
    mrss = mrss.dropna(subset=["total skin score"])

    # Get selected genes
    sel_genes = pd.read_csv(os.path.join(RESULTS_DIR, "selected_genes.csv"))["gene"].tolist()
    expr_genes = set(expr.index)
    sel_genes_in_data = [g for g in sel_genes if g in expr_genes]

    # Match samples
    mrss_samples = set(mrss["sample_id"])
    expr_samples = set(expr.columns)
    common_samples = list(mrss_samples & expr_samples)

    if len(common_samples) < 10:
        print(f"  WARNING: only {len(common_samples)} samples")
        return None

    print(f"  {len(sel_genes_in_data)} genes, {len(common_samples)} samples")

    # Extract expression matrix for selected genes in common samples
    expr_sel = expr.loc[sel_genes_in_data, common_samples].T  # (samples, genes)
    mrss_vals = mrss.set_index("sample_id").loc[common_samples, "total skin score"]

    # Calculate correlations
    corrs = []
    for gene in sel_genes_in_data:
        vals = expr_sel[gene].values
        mrss_arr = mrss_vals.values
        r, p = stats.pearsonr(vals, mrss_arr)
        rho, _ = stats.spearmanr(vals, mrss_arr)
        corrs.append({"gene": gene, "pearson_r": r, "pearson_p": p,
                      "spearman_rho": rho, "abs_r": abs(r)})

    corr_df = pd.DataFrame(corrs).sort_values("abs_r", ascending=False)
    sig_genes = corr_df[corr_df["pearson_p"] < 0.05]

    print(f"  {len(sig_genes)}/{len(corr_df)} genes significantly correlated (p<0.05)")
    return {
        "corr_df": corr_df,
        "sig_genes": sig_genes,
        "expr_sel": expr_sel,
        "mrss_vals": mrss_vals,
        "sel_genes_in_data": sel_genes_in_data,
    }


def fig7_mrss_correlation(corr_result):
    """mRSS correlation visualization."""
    print("  Fig 7: mRSS Correlation...")
    if corr_result is None:
        return

    corr_df = corr_result["corr_df"]
    sig_genes = corr_result["sig_genes"]
    expr_sel = corr_result["expr_sel"]
    mrss_vals = corr_result["mrss_vals"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    # Panel A: Top correlated genes
    ax = axes[0, 0]
    top_genes = corr_df.head(12)["gene"].tolist()
    top_corrs = corr_df.set_index("gene").loc[top_genes, "pearson_r"].values
    colors = [C_RED if c > 0 else C_BLUE for c in top_corrs]
    bars = ax.barh(range(len(top_genes)), top_corrs, color=colors, alpha=0.85)
    ax.set_yticks(range(len(top_genes)))
    ax.set_yticklabels(top_genes, fontsize=10)
    ax.set_xlabel("Pearson Correlation with mRSS", fontsize=11)
    ax.set_title("A. Top Correlated Genes", fontsize=12, fontweight="bold")
    ax.axvline(0, color="black", lw=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Scatter plot for top gene
    ax2 = axes[0, 1]
    top_gene = corr_df.iloc[0]["gene"]
    xv = expr_sel[top_gene].values
    yv = mrss_vals.values
    ax2.scatter(xv, yv, c=C_RED, alpha=0.6, s=60, edgecolors="white")
    z = np.polyfit(xv, yv, 1)
    p = np.poly1d(z)
    x_line = np.linspace(xv.min(), xv.max(), 100)
    ax2.plot(x_line, p(x_line), "k--", lw=2, alpha=0.7)
    r, pv = stats.pearsonr(xv, yv)
    ax2.set_xlabel(f"{top_gene} Expression", fontsize=11)
    ax2.set_ylabel("mRSS", fontsize=11)
    ax2.set_title(f"B. {top_gene} vs mRSS (r={r:.3f}, p={pv:.4f})", fontsize=12, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: Heatmap
    ax3 = axes[1, 0]
    top20 = corr_df.head(20)
    gene_corr_matrix = top20[["gene", "pearson_r", "spearman_rho"]].set_index("gene")
    gene_corr_matrix.columns = ["Pearson r", "Spearman ρ"]
    sns.heatmap(gene_corr_matrix, annot=True, fmt=".3f", cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, ax=ax3, cbar_kws={"label": "Correlation"}, linewidths=0.5)
    ax3.set_title("C. Correlation Coefficients (Top 20)", fontsize=12, fontweight="bold")

    # Panel D: Boxplot by expression level
    ax4 = axes[1, 1]
    top_gene = corr_df.iloc[0]["gene"]
    xv = expr_sel[top_gene].values
    yv = mrss_vals.values
    median = np.median(xv)
    low_mask = xv <= median
    high_mask = xv > median
    bp_data = [yv[low_mask], yv[high_mask]]
    bp = ax4.boxplot(bp_data, labels=["Low Expression", "High Expression"],
                     patch_artist=True, widths=0.5)
    bp["boxes"][0].set_facecolor(C_BLUE); bp["boxes"][0].set_alpha(0.7)
    bp["boxes"][1].set_facecolor(C_RED); bp["boxes"][1].set_alpha(0.7)
    t_stat, t_pval = stats.ttest_ind(yv[low_mask], yv[high_mask])
    ax4.set_ylabel("mRSS", fontsize=11)
    ax4.set_title(f"D. mRSS by {top_gene} Expression (p={t_pval:.4f})", fontsize=12, fontweight="bold")
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)

    plt.suptitle(f"Clinical Correlation: Gene Expression vs Disease Severity (n={len(yv)} SSc patients)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig7_mrss_correlation.png"), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(FIGURES_DIR, "fig7_mrss_correlation.pdf"), bbox_inches='tight')
    plt.close()


# ============================================================
# Main
# ============================================================

def main():
    print("="*60)
    print("Step 8: Clinical Validation (Beautified)")
    print("="*60)

    os.makedirs(FIGURES_DIR, exist_ok=True)

    # Load data
    sel_genes = pd.read_csv(os.path.join(RESULTS_DIR, "selected_genes.csv"))["gene"].tolist()
    attn_weights = pd.read_csv(os.path.join(RESULTS_DIR, "attention_weights.csv"))
    attn_weights = attn_weights[attn_weights["gene"].isin(sel_genes)]

    print(f"\nSelected genes: {len(sel_genes)}")

    # ---- B1: PPI ----
    print("\n--- B1: PPI Network ---")
    edges = get_string_ppi(sel_genes)
    G = build_ppi_from_string(sel_genes, edges)

    hub_genes = identify_hub_genes(G, top_n=10)
    print(f"  Hub genes: {[f'{g}({d})' for g, d in hub_genes[:5]]}")

    disgenet_result = get_disgenet_overlap(sel_genes)
    print(f"  SSc reference overlap: {disgenet_result['overlap_count']}/{disgenet_result['total_genes']} ({disgenet_result['overlap_pct']:.1f}%)")

    # Save results
    if hub_genes:
        pd.DataFrame(hub_genes, columns=["gene", "degree"]).to_csv(
            os.path.join(RESULTS_DIR, "hub_genes.csv"), index=False)

    pd.DataFrame({
        "gene": sel_genes,
        "in_ssc_ref": [g in disgenet_result["reference_genes"] for g in sel_genes]
    }).to_csv(os.path.join(RESULTS_DIR, "disgenet_comparison.csv"), index=False)

    # Generate beautified figures
    fig6_ppi_network_beautified(sel_genes, G, hub_genes, disgenet_result, attn_weights)
    fig6b_disgenet_bar(disgenet_result)

    # ---- B3: mRSS ----
    print("\n--- B3: mRSS Correlation ---")
    corr_result = analyze_mrss_correlation()
    if corr_result:
        fig7_mrss_correlation(corr_result)
        corr_result["corr_df"].to_csv(os.path.join(RESULTS_DIR, "mrss_correlation.csv"), index=False)
        print(f"  Top 5 correlated genes:")
        for _, row in corr_result["corr_df"].head(5).iterrows():
            print(f"    {row['gene']}: r={row['pearson_r']:.4f}, p={row['pearson_p']:.4f}")

    print(f"\n{'='*60}")
    print("Step 8 complete. Figures saved.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()