"""
Step 8: Clinical validation analyses.
  B1: Hub gene identification + PPI network + DisGeNET comparison
  B2: mRSS clinical correlation analysis (GSE58095)
"""
import os
import sys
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
# B1: Hub Gene PPI Network + DisGeNET Comparison
# ============================================================

def get_string_ppi(gene_list, species=9606, min_score=400):
    """
    Query STRING database for PPI network.
    STRING API requires identifiers separated by carriage return (%0d).
    """
    try:
        import requests
        genes_str = "\r".join(gene_list[:50])
        url = "https://string-db.org/api/tsv/network"
        params = {"identifiers": genes_str, "species": species, "required_score": min_score}
        resp = requests.get(url, params=params, timeout=60)
        edges = []
        lines = resp.text.strip().split("\n")
        if len(lines) <= 1:
            print(f"  STRING returned empty response")
            return []
        for line in lines[1:]:
            parts = line.split("\t")
            if len(parts) >= 6:
                g1, g2, score = parts[2], parts[3], float(parts[5])
                edges.append((g1, g2, score))
        print(f"  STRING returned {len(edges)} interactions")
        return edges
    except Exception as e:
        print(f"  STRING API failed ({e})")
        return []


def build_ppi_from_string(genes, edges):
    """Build NetworkX graph."""
    G = nx.Graph()
    for g in genes:
        G.add_node(g)
    for g1, g2, score in edges:
        matched = False
        if g1 in genes and g2 in genes:
            G.add_edge(g1, g2, weight=score)
            matched = True
        else:
            # Case-insensitive match
            g1_match = [g for g in genes if g.upper() == g1.upper()]
            g2_match = [g for g in genes if g.upper() == g2.upper()]
            if g1_match and g2_match:
                G.add_edge(g1_match[0], g2_match[0], weight=score)
                matched = True
    return G


def get_disgenet_overlap(genes):
    """Compare with curated SSc-relevant genes."""
    ssc_genes = {
        "GTF2I", "SIRT1", "NOTCH1", "NOTCH2", "NOTCH3", "NOTCH4",
        "HEY1", "HEY2", "HES1", "JAG1", "JAG2", "DLL1", "DLL4",
        "TGFB1", "TGFB2", "TGFB3", "TGFBR1", "TGFBR2",
        "SMAD2", "SMAD3", "SMAD4", "SMAD7",
        "COL1A1", "COL1A2", "COL3A1", "FN1", "ACTA2",
        "VEGFA", "VEGFB", "VEGFC", "FLT1", "KDR",
        "WNT1", "WNT3A", "WNT5A", "CTNNB1", "LEF1",
        "IL6", "IL10", "TNF", "CXCL8", "CCL2",
        "JAK1", "JAK2", "STAT1", "STAT3",
        "BAX", "BCL2", "TP53",
        "PIK3CA", "AKT1", "MTOR",
        "IRF4", "IRF5", "BLK", "STAT4",
    }
    overlap = set(genes) & ssc_genes
    return {
        "total_genes": len(genes),
        "overlap_count": len(overlap),
        "overlap_pct": len(overlap) / len(genes) * 100,
        "overlap_genes": sorted(overlap),
        "reference_genes": ssc_genes,
    }


def identify_hub_genes(G, top_n=10):
    """Hub genes by degree."""
    if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
        return []
    degree_dict = dict(G.degree())
    hub_genes = sorted(degree_dict.keys(), key=lambda x: degree_dict[x], reverse=True)[:top_n]
    return [(g, degree_dict[g]) for g in hub_genes]


def fig6_ppi_network(genes, G, hub_genes, disgenet_result, attn_weights):
    """PPI network visualization."""
    print("  Fig 6: PPI Network...")
    attn_dict = dict(zip(attn_weights["gene"], attn_weights["attention_weight"])) if attn_weights is not None else {}
    disgenet_set = set(disgenet_result["overlap_genes"])

    fig, ax = plt.subplots(figsize=(14, 11))
    if G.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "PPI network unavailable", ha="center", fontsize=16, transform=ax.transAxes)
        ax.axis("off")
        plt.savefig(os.path.join(FIGURES_DIR, "fig6_ppi_network.png"), dpi=300, bbox_inches="tight")
        plt.close()
        return

    pos = nx.spring_layout(G, k=2.0, iterations=100, seed=42)
    attn_vals = [attn_dict.get(n, 0.05) for n in G.nodes()]
    attn_min, attn_max = min(attn_vals), max(attn_vals)
    norm = lambda v: (v - attn_min) / (attn_max - attn_min + 1e-10)

    degrees = dict(G.degree())
    max_deg = max(degrees.values()) if degrees else 0
    sizes = [300 + 600 * (degrees[n] / max_deg) if max_deg > 0 else 300 for n in G.nodes()]
    node_colors = [plt.cm.YlOrRd(0.3 + 0.6 * norm(attn_dict.get(n, attn_min))) for n in G.nodes()]

    if G.number_of_edges() > 0:
        edge_weights = [G[u][v].get("weight", 400) / 1000 for u, v in G.edges()]
        nx.draw_networkx_edges(G, pos, alpha=0.35, width=edge_weights, edge_color=edge_weights,
                               ax=ax, edge_cmap=plt.cm.Oranges, edge_vmin=0.4, edge_vmax=0.9)
    else:
        ax.text(0.5, 0.03, "STRING returned no interactions among selected genes", ha="center", fontsize=10, transform=ax.transAxes)

    nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color=node_colors,
                           alpha=0.9, ax=ax, edgecolors="white", linewidths=0.5)

    hub_set = {h for h, d in hub_genes if d > 0}
    if hub_set:
        nx.draw_networkx_nodes(G, pos, nodelist=list(hub_set),
                               node_size=[sizes[list(G.nodes()).index(n)] for n in hub_set],
                               node_color=[node_colors[list(G.nodes()).index(n)] for n in hub_set],
                               alpha=0.9, ax=ax, edgecolors="black", linewidths=2.5)

    overlap_nodes = list(disgenet_set & set(G.nodes()))
    if overlap_nodes:
        nx.draw_networkx_nodes(G, pos, nodelist=overlap_nodes,
                               node_size=[sizes[list(G.nodes()).index(n)] for n in overlap_nodes],
                               node_color=[node_colors[list(G.nodes()).index(n)] for n in overlap_nodes],
                               alpha=0.9, ax=ax, edgecolors=C_RED, linewidths=3.0)

    hub_labels = {h: h for h, _ in hub_genes if h in pos}
    nx.draw_networkx_labels(G, pos, labels=hub_labels, font_size=9, font_weight="bold", ax=ax)

    legend_elements = [
        mpatches.Patch(facecolor=C_GOLD, edgecolor="black", linewidth=2.5, label=f"Top {len(hub_set)} Hub Genes"),
        mpatches.Patch(facecolor=C_RED, edgecolor=C_RED, linewidth=3, label=f"DisGeNET Overlap ({len(disgenet_set)})"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=9)
    ax.set_title("Protein-Protein Interaction Network\n(STRING database)", fontsize=13, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig6_ppi_network.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(FIGURES_DIR, "fig6_ppi_network.pdf"), bbox_inches="tight")
    plt.close()
    print(f"  PPI: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")


def fig6b_disgenet_bar(disgenet_result):
    """DisGeNET comparison bar."""
    print("  Fig 6b: DisGeNET comparison...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    total = disgenet_result["total_genes"]
    overlap = disgenet_result["overlap_count"]
    bars = ax.bar(["SSc Reference\nOverlap", "Algorithmically\nDiscovered"],
                   [overlap, total - overlap], color=[C_RED, C_BLUE], width=0.5)
    ax.bar_label(bars, fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Genes", fontsize=12)
    ax.set_title("Overlap with SSc-Associated Genes", fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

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

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig6b_disgenet.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(FIGURES_DIR, "fig6b_disgenet.pdf"), bbox_inches="tight")
    plt.close()


# ============================================================
# B3: mRSS Clinical Correlation (GSE58095)
# ============================================================

def analyze_mrss_correlation():
    """Gene expression vs mRSS using GSE58095."""
    print("  B3: mRSS Clinical Correlation...")
    expr_all = pd.read_csv(os.path.join(DATA_DIR, "GSE58095_expression_norm.csv"), index_col=0)
    expr_all.index = expr_all.index.astype(str)
    sel_genes = pd.read_csv(os.path.join(RESULTS_DIR, "selected_genes.csv"))["gene"].astype(str).tolist()
    meta = pd.read_csv(os.path.join(DATA_DIR, "GSE58095_metadata.csv"))

    mrss = meta[["sample_id", "total skin score"]].copy()
    mrss = mrss.dropna(subset=["total skin score"])
    mrss["total skin score"] = pd.to_numeric(mrss["total skin score"], errors="coerce")
    mrss = mrss.dropna(subset=["total skin score"])

    expr_samples = set(expr_all.columns)
    mrss_samples = set(mrss["sample_id"])
    common_samples = list(expr_samples & mrss_samples)
    print(f"  {len(common_samples)} samples with expression + mRSS")

    if len(common_samples) < 10:
        return None

    expr_common = expr_all[common_samples]
    matched_genes = [g for g in sel_genes if g in expr_common.index]
    print(f"  {len(matched_genes)}/{len(sel_genes)} genes matched")

    expr_sel = expr_common.loc[matched_genes]
    mrss_vals = mrss.set_index("sample_id").loc[common_samples, "total skin score"].values

    corrs = []
    for gene in matched_genes:
        vals = expr_sel.loc[gene].values
        r, p = stats.pearsonr(vals, mrss_vals)
        rho, _ = stats.spearmanr(vals, mrss_vals)
        corrs.append({"gene": gene, "pearson_r": r, "pearson_p": p, "spearman_rho": rho, "abs_r": abs(r)})

    corr_df = pd.DataFrame(corrs).sort_values("abs_r", ascending=False)
    sig_genes = corr_df[corr_df["pearson_p"] < 0.05]
    print(f"  {len(sig_genes)}/{len(corr_df)} genes significant (p<0.05)")
    return {"corr_df": corr_df, "sig_genes": sig_genes, "expr_sel": expr_sel,
            "mrss_vals": mrss_vals, "matched_genes": matched_genes, "common_samples": common_samples}


def fig7_mrss_correlation(corr_result):
    """mRSS correlation visualization."""
    print("  Fig 7: mRSS Correlation...")
    if corr_result is None:
        return
    corr_df = corr_result["corr_df"]
    expr_sel = corr_result["expr_sel"]
    mrss_vals = corr_result["mrss_vals"]
    matched_genes = corr_result["matched_genes"]
    common_samples = corr_result["common_samples"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    # A: Top genes
    ax = axes[0, 0]
    top_genes = corr_df.head(12)["gene"].tolist()
    top_corrs = corr_df.set_index("gene").loc[top_genes, "pearson_r"].values
    colors = [C_RED if c > 0 else C_BLUE for c in top_corrs]
    ax.barh(range(len(top_genes)), top_corrs, color=colors, alpha=0.85)
    ax.set_yticks(range(len(top_genes)))
    ax.set_yticklabels(top_genes, fontsize=10)
    ax.set_xlabel("Pearson r", fontsize=11)
    ax.set_title("A. Top Correlated Genes with mRSS", fontsize=12, fontweight="bold")
    ax.axvline(0, color="black", lw=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # B: Scatter
    ax2 = axes[0, 1]
    top_gene = corr_df.iloc[0]["gene"]
    expr_vals = expr_sel.loc[top_gene].values
    ax2.scatter(expr_vals, mrss_vals, c=C_RED, alpha=0.6, s=60)
    z = np.polyfit(expr_vals, mrss_vals, 1)
    p = np.poly1d(z)
    x_line = np.linspace(expr_vals.min(), expr_vals.max(), 100)
    ax2.plot(x_line, p(x_line), "k--", lw=2, alpha=0.7)
    r, pv = stats.pearsonr(expr_vals, mrss_vals)
    ax2.set_xlabel(f"{top_gene} Expression", fontsize=11)
    ax2.set_ylabel("mRSS", fontsize=11)
    ax2.set_title(f"B. {top_gene} vs mRSS (r={r:.3f}, p={pv:.4f})", fontsize=12, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # C: Heatmap
    ax3 = axes[1, 0]
    top20 = corr_df.head(20)
    mat = top20[["gene", "pearson_r", "spearman_rho"]].set_index("gene")
    mat.columns = ["Pearson", "Spearman"]
    sns.heatmap(mat, annot=True, fmt=".3f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax3, linewidths=0.5)
    ax3.set_title("C. Correlation Matrix (Top 20)", fontsize=12, fontweight="bold")

    # D: Boxplot
    ax4 = axes[1, 1]
    top_gene = corr_df.iloc[0]["gene"]
    expr_vals = expr_sel.loc[top_gene].values
    median = np.median(expr_vals)
    low, high = mrss_vals[expr_vals <= median], mrss_vals[expr_vals > median]
    bp = ax4.boxplot([low, high], labels=["Low Expr", "High Expr"], patch_artist=True, widths=0.5)
    bp["boxes"][0].set_facecolor(C_BLUE); bp["boxes"][1].set_facecolor(C_RED)
    t_p = stats.ttest_ind(low, high).pvalue
    ax4.set_ylabel("mRSS", fontsize=11)
    ax4.set_title(f"D. mRSS by {top_gene} Expression (p={t_p:.4f})", fontsize=12, fontweight="bold")
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)

    plt.suptitle(f"Clinical Correlation: Gene Expression vs mRSS (n={len(common_samples)})", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig7_mrss_correlation.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(FIGURES_DIR, "fig7_mrss_correlation.pdf"), bbox_inches="tight")
    plt.close()


# ============================================================
# Main
# ============================================================

def main():
    print("="*60)
    print("Step 8: Clinical Validation")
    print("="*60)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    sel_genes = pd.read_csv(os.path.join(RESULTS_DIR, "selected_genes.csv"))["gene"].astype(str).tolist()
    attn_weights = pd.read_csv(os.path.join(RESULTS_DIR, "attention_weights.csv"))
    attn_weights = attn_weights[attn_weights["gene"].isin(sel_genes)]

    # B1: PPI + DisGeNET
    print("\n--- B1: PPI Network + DisGeNET ---")
    edges = get_string_ppi(sel_genes)
    G = build_ppi_from_string(sel_genes, edges)
    hub_genes = identify_hub_genes(G)
    disgenet_result = get_disgenet_overlap(sel_genes)
    print(f"  DisGeNET overlap: {disgenet_result['overlap_count']}/{disgenet_result['total_genes']} ({disgenet_result['overlap_pct']:.1f}%)")
    print(f"  Overlapping genes: {disgenet_result['overlap_genes']}")

    pd.DataFrame(hub_genes, columns=["gene", "degree"]).to_csv(os.path.join(RESULTS_DIR, "hub_genes.csv"), index=False)
    pd.DataFrame({"gene": sel_genes, "in_ssc_ref": [g in disgenet_result["reference_genes"] for g in sel_genes]}).to_csv(
        os.path.join(RESULTS_DIR, "disgenet_comparison.csv"), index=False)

    fig6_ppi_network(sel_genes, G, hub_genes, disgenet_result, attn_weights)
    fig6b_disgenet_bar(disgenet_result)

    # B3: mRSS
    print("\n--- B3: mRSS Correlation ---")
    corr_result = analyze_mrss_correlation()
    if corr_result:
        fig7_mrss_correlation(corr_result)
        corr_result["corr_df"].to_csv(os.path.join(RESULTS_DIR, "mrss_correlation.csv"), index=False)
        print("  Top 5 correlated genes:")
        for _, row in corr_result["corr_df"].head(5).iterrows():
            print(f"    {row['gene']}: r={row['pearson_r']:.3f}, p={row['pearson_p']:.4f}")

    print(f"\n{'='*60}")
    print("Done. Figures:", FIGURES_DIR)
    print(f"{'='*60}")


if __name__ == "__main__":
    main()