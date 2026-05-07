"""
美化PPI网络图 - 更适合正文发表的版本
"""
import os
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

C_RED    = "#D1495B"
C_BLUE   = "#4C72B0"
C_GOLD   = "#EDAE49"
C_ORANGE = "#E07A5F"

sel_genes = pd.read_csv('/Users/duanwenchang/Desktop/SSc_paper/results/selected_genes.csv')['gene'].tolist()
hub_genes = pd.read_csv('/Users/duanwenchang/Desktop/SSc_paper/results/hub_genes.csv')
disgenet = pd.read_csv('/Users/duanwenchang/Desktop/SSc_paper/results/disgenet_comparison.csv')
attn = pd.read_csv('/Users/duanwenchang/Desktop/SSc_paper/results/attention_weights.csv')

# Load STRING edges from previous run
G = nx.Graph()
G.add_nodes_from(sel_genes)

# Re-query STRING with better parameters
import requests
try:
    # Use gene symbols directly (STRING accepts common gene names)
    genes_str = "\r".join(sel_genes)
    url = f"https://string-db.org/api/tsv/network?identifiers={genes_str}&species=9606&required_score=700"
    resp = requests.get(url, timeout=45)

    edges_data = []
    for line in resp.text.strip().split("\n")[1:]:
        parts = line.split("\t")
        if len(parts) >= 6:
            g1 = parts[2].split(".")[-1] if "." in parts[2] else parts[2]
            g2 = parts[3].split(".")[-1] if "." in parts[3] else parts[3]
            score = float(parts[5])
            if g1 in sel_genes and g2 in sel_genes and score >= 700:
                G.add_edge(g1, g2, weight=score)
                edges_data.append({'gene1': g1, 'gene2': g2, 'score': score})

    print(f"STRING high-confidence edges (>=700): {len(edges_data)}")
except Exception as e:
    print(f"STRING failed: {e}")

# Calculate node attributes
degrees = dict(G.degree())
hub_set = set(hub_genes['gene'].tolist())
disgenet_set = set(disgenet[disgenet['in_disgenet_ssc']]['gene'].tolist())

attn_dict = dict(zip(attn['gene'], attn['attention_weight']))

# Create figure with improved layout
fig, ax = plt.subplots(figsize=(16, 12))

if G.number_of_edges() == 0:
    ax.text(0.5, 0.5, "No high-confidence PPI interactions\namong selected genes",
            ha='center', va='center', fontsize=16, transform=ax.transAxes)
    ax.axis('off')
else:
    # Use Kamada-Kawai layout for better spacing
    pos = nx.kamada_kawai_layout(G)

    # Calculate node attributes
    max_deg = max(degrees.values()) if degrees else 1
    min_deg = min(degrees.values()) if degrees else 0

    # Node sizes: strongly scaled by degree (hub genes much larger)
    sizes = []
    for node in G.nodes():
        deg = degrees[node]
        if deg == 0:
            size = 180
        else:
            # Logarithmic scaling for better visualization
            size = 180 + 420 * np.log1p(deg / max_deg)
        sizes.append(size)

    # Node colors: gradient based on attention weight
    attn_vals = [attn_dict.get(n, 0.05) for n in G.nodes()]
    attn_min, attn_max = min(attn_vals), max(attn_vals)
    attn_norm = lambda v: (v - attn_min) / (attn_max - attn_min + 1e-10)

    colors = []
    for node in G.nodes():
        attn_v = attn_dict.get(node, attn_min)
        norm_v = attn_norm(attn_v)
        # Use warm colormap (low=light gold, high=deep red)
        color = plt.cm.YlOrRd(0.25 + 0.65 * norm_v)
        colors.append(color)

    # Edge attributes
    edge_weights = [G[u][v]['weight'] / 1000 for u, v in G.edges()]
    edge_colors = [plt.cm.Oranges(0.35 + 0.55 * w) for w in edge_weights]
    edge_widths = [0.8 + 3.5 * w for w in edge_weights]

    # Draw edges first (below nodes)
    nx.draw_networkx_edges(G, pos, alpha=0.4,
                           width=edge_widths,
                           edge_color=edge_colors,
                           ax=ax)

    # Draw regular nodes
    regular_nodes = [n for n in G.nodes() if n not in hub_set and n not in disgenet_set]
    nx.draw_networkx_nodes(G, pos,
                           nodelist=regular_nodes,
                           node_size=[sizes[list(G.nodes()).index(n)] for n in regular_nodes],
                           node_color=[colors[list(G.nodes()).index(n)] for n in regular_nodes],
                           alpha=0.85,
                           ax=ax,
                           edgecolors='white',
                           linewidths=1.2)

    # Draw DisGeNET overlap nodes (red border, second layer)
    disgenet_nodes = list(disgenet_set & set(G.nodes()))
    if disgenet_nodes:
        nx.draw_networkx_nodes(G, pos,
                               nodelist=disgenet_nodes,
                               node_size=[sizes[list(G.nodes()).index(n)] * 1.15 for n in disgenet_nodes],
                               node_color=[colors[list(G.nodes()).index(n)] for n in disgenet_nodes],
                               alpha=0.9,
                               ax=ax,
                               edgecolors=C_RED,
                               linewidths=3.5)

    # Draw hub nodes (black border, top layer)
    hub_nodes_list = list(hub_set & set(G.nodes()))
    if hub_nodes_list:
        nx.draw_networkx_nodes(G, pos,
                               nodelist=hub_nodes_list,
                               node_size=[sizes[list(G.nodes()).index(n)] * 1.25 for n in hub_nodes_list],
                               node_color=[colors[list(G.nodes()).index(n)] for n in hub_nodes_list],
                               alpha=0.95,
                               ax=ax,
                               edgecolors='black',
                               linewidths=4.5)

    # Add labels for hub genes and key genes
    key_genes_to_label = list(hub_set | disgenet_set)[:15]  # Limit to avoid clutter
    labels = {n: n for n in key_genes_to_label if n in pos}
    nx.draw_networkx_labels(G, pos, labels=labels,
                            font_size=9, font_weight='bold',
                            font_color='black', ax=ax)

# Legend
legend_elements = [
    mpatches.Patch(facecolor=plt.cm.YlOrRd(0.9), edgecolor='black', linewidth=4.5,
                   label=f'Hub Gene (top degree, n={len(hub_set)})'),
    mpatches.Patch(facecolor=plt.cm.YlOrRd(0.6), edgecolor=C_RED, linewidth=3.5,
                   label=f'DisGeNET/SSc Reference (n={len(disgenet_set)})'),
    plt.Line2D([0], [0], marker='o', color='w',
               markerfacecolor=plt.cm.YlOrRd(0.25), markersize=10,
               label='Low Attention Weight'),
    plt.Line2D([0], [0], marker='o', color='w',
               markerfacecolor=plt.cm.YlOrRd(0.9), markersize=15,
               label='High Attention Weight'),
    plt.Line2D([0], [0], color=plt.cm.Oranges(0.4), lw=1.2,
               label='PPI (STRING score 700-800)'),
    plt.Line2D([0], [0], color=plt.cm.Oranges(0.9), lw=4.2,
               label='PPI (STRING score >900)'),
]
ax.legend(handles=legend_elements, loc='upper left', fontsize=10,
          frameon=True, fancybox=False, edgecolor='#CCCCCC',
          bbox_to_anchor=(0, 1))

ax.set_title("Protein-Protein Interaction Network of AG-MOEFS Selected Biomarkers\n"
             "(STRING database, high-confidence interactions ≥700)",
             fontsize=14, fontweight='bold', pad=15)
ax.axis('off')

plt.tight_layout()
plt.savefig('/Users/duanwenchang/Desktop/SSc_paper/figures/fig6_ppi_network_beautified.png',
            dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('/Users/duanwenchang/Desktop/SSc_paper/figures/fig6_ppi_network_beautified.pdf',
            bbox_inches='tight', facecolor='white')
plt.close()

print(f"\n✓ Beautified PPI network saved:")
print(f"  {len(G.nodes())} nodes, {len(G.edges())} edges")
print(f"  Hub genes highlighted: {len(hub_set)}")
print(f"  DisGeNET overlap: {len(disgenet_set)}")