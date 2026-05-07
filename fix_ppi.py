"""
Final PPI network generation with corrected STRING API call.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import requests

C_RED    = "#D1495B"
C_BLUE   = "#4C72B0"
C_GOLD   = "#EDAE49"
C_ORANGE = "#E07A5F"

RESULTS_DIR = '/Users/duanwenchang/Desktop/SSc_paper/results'
FIGURES_DIR = '/Users/duanwenchang/Desktop/SSc_paper/figures'

# Load data
sel_genes = pd.read_csv(os.path.join(RESULTS_DIR, "selected_genes.csv"))["gene"].tolist()
attn_weights = pd.read_csv(os.path.join(RESULTS_DIR, "attention_weights.csv"))
attn_weights = attn_weights[attn_weights["gene"].isin(sel_genes)]
attn_dict = dict(zip(attn_weights["gene"], attn_weights["attention_weight"]))

hub_genes_df = pd.read_csv(os.path.join(RESULTS_DIR, "hub_genes.csv"))
hub_genes_list = hub_genes_df["gene"].tolist()

disgenet_df = pd.read_csv(os.path.join(RESULTS_DIR, "disgenet_comparison.csv"))
disgenet_set = set(disgenet_df[disgenet_df["in_ssc_ref"]]["gene"].tolist())

print(f"Selected genes: {len(sel_genes)}")
print(f"Hub genes: {hub_genes_list}")
print(f"DisGeNET overlap: {sorted(disgenet_set)}")

# Build PPI graph
G = nx.Graph()
for g in sel_genes:
    G.add_node(g)

# Query STRING with corrected parameters
genes_str = "%0d".join(sel_genes)
url = f"https://string-db.org/api/tsv/network?identifiers={genes_str}&species=9606&required_score=300"
try:
    resp = requests.get(url, timeout=45)
    edges = []
    for line in resp.text.strip().split("\n")[1:]:
        parts = line.split("\t")
        if len(parts) >= 6:
            g1 = parts[2].split(".")[-1] if "." in parts[2] else parts[2]
            g2 = parts[3].split(".")[-1] if "." in parts[3] else parts[3]
            score = float(parts[5])  # score in 0-1 range
            if g1 in sel_genes and g2 in sel_genes and score >= 0.3:
                G.add_edge(g1, g2, weight=score * 1000)  # scale to 0-1000
                edges.append((g1, g2, score))
    print(f"STRING edges (score>=0.3): {len(edges)}")
except Exception as e:
    print(f"STRING failed: {e}")

# Identify hub genes
degrees = dict(G.degree())
if degrees and max(degrees.values()) > 0:
    hub_by_deg = sorted(degrees.keys(), key=lambda x: degrees[x], reverse=True)[:10]
else:
    hub_by_deg = []

print(f"PPI network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
print(f"Hub genes (top 10): {hub_by_deg}")

# ============================================================
# Beautified PPI Network
# ============================================================
fig, ax = plt.subplots(figsize=(16, 12))
ax.set_facecolor("#FAFAFA")

if G.number_of_edges() > 0:
    pos = nx.kamada_kawai_layout(G)

    degrees = dict(G.degree())
    max_deg = max(degrees.values())
    hub_set = set(hub_by_deg)

    # Node sizes
    sizes = [180 + 420 * np.log1p(degrees[n] / max_deg) if max_deg > 0 else 180 for n in G.nodes()]

    # Node colors (attention weight)
    attn_vals = [attn_dict.get(n, 0.05) for n in G.nodes()]
    attn_min, attn_max = min(attn_vals), max(attn_vals)
    norm = lambda v: (v - attn_min) / (attn_max - attn_min + 1e-10)
    colors = [plt.cm.YlOrRd(0.25 + 0.65 * norm(attn_dict.get(n, attn_min))) for n in G.nodes()]

    # Edge widths
    edge_weights = [G[u][v]["weight"] / 1000 for u, v in G.edges()]
    edge_widths = [0.8 + 3.5 * w for w in edge_weights]
    edge_colors = [plt.cm.Oranges(0.35 + 0.55 * w) for w in edge_weights]

    # Draw
    nx.draw_networkx_edges(G, pos, alpha=0.45, width=edge_widths,
                          edge_color=edge_colors, ax=ax)

    # Regular nodes
    regular = [n for n in G.nodes() if n not in hub_set and n not in disgenet_set]
    nx.draw_networkx_nodes(G, pos, nodelist=regular,
                          node_size=[sizes[list(G.nodes()).index(n)] for n in regular],
                          node_color=[colors[list(G.nodes()).index(n)] for n in regular],
                          alpha=0.85, ax=ax, edgecolors="white", linewidths=1.0)

    # DisGeNET nodes
    dg_nodes = list(disgenet_set & set(G.nodes()))
    if dg_nodes:
        nx.draw_networkx_nodes(G, pos, nodelist=dg_nodes,
                              node_size=[sizes[list(G.nodes()).index(n)] * 1.15 for n in dg_nodes],
                              node_color=[colors[list(G.nodes()).index(n)] for n in dg_nodes],
                              alpha=0.9, ax=ax, edgecolors=C_RED, linewidths=3.5)

    # Hub nodes
    hub_nodes = list(hub_set & set(G.nodes()))
    if hub_nodes:
        nx.draw_networkx_nodes(G, pos, nodelist=hub_nodes,
                              node_size=[sizes[list(G.nodes()).index(n)] * 1.25 for n in hub_nodes],
                              node_color=[colors[list(G.nodes()).index(n)] for n in hub_nodes],
                              alpha=0.95, ax=ax, edgecolors="black", linewidths=4.5)

    # Labels
    key_genes = list(hub_set | disgenet_set)[:15]
    labels = {n: n for n in key_genes if n in pos}
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=9, font_weight="bold", ax=ax)

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor=plt.cm.YlOrRd(0.9), edgecolor="black", linewidth=4.5,
                       label=f"Hub Gene (top degree, n={len(hub_set)})"),
        mpatches.Patch(facecolor=plt.cm.YlOrRd(0.6), edgecolor=C_RED, linewidth=3.5,
                       label=f"SSc Reference Gene (n={len(disgenet_set)})"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=plt.cm.YlOrRd(0.25),
                   markersize=10, label="Low Attention"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=plt.cm.YlOrRd(0.9),
                   markersize=15, label="High Attention"),
        plt.Line2D([0], [0], color=plt.cm.Oranges(0.4), lw=1.2,
                   label="PPI (score 0.30-0.70)"),
        plt.Line2D([0], [0], color=plt.cm.Oranges(0.9), lw=4.2,
                   label="PPI (score >0.70)"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=10,
              frameon=True, fancybox=False, edgecolor="#CCCCCC", bbox_to_anchor=(0, 1))

    ax.set_title("Protein-Protein Interaction Network of AG-MOEFS Biomarkers\n"
                 "(STRING database, score ≥ 0.30)", fontsize=14, fontweight="bold", pad=15)

else:
    ax.text(0.5, 0.5, "No PPI interactions retrieved",
            ha="center", va="center", fontsize=16, transform=ax.transAxes)
    ax.axis("off")

ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "fig6_ppi_network.png"), dpi=300, bbox_inches="tight", facecolor="white")
plt.savefig(os.path.join(FIGURES_DIR, "fig6_ppi_network.pdf"), bbox_inches="tight", facecolor="white")
plt.close()
print(f"\nSaved: fig6_ppi_network.png/pdf ({G.number_of_edges()} edges)")