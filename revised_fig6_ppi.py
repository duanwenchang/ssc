"""
Fig 6: PPI network — cluster-style, matching the user's reference figure.

Style:
  - Community/cluster detection → 4+ colored clusters
  - Semi-transparent elliptical background per cluster
  - Nodes colored by cluster membership
  - Thin, light-grey edges
  - External labels with lead lines (only hub/important genes)
  - Simple legend (top-left)
  - Clean white background
"""
import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.path import Path
from matplotlib.patches import Polygon
from matplotlib.spines import Spines
import networkx as nx
import requests
from networkx.algorithms.community import greedy_modularity_communities
from scipy.spatial import ConvexHull
warnings.filterwarnings("ignore")

RESULTS_DIR = '/Users/duanwenchang/Desktop/SSc_paper/results'
FIGURES_DIR = '/Users/duanwenchang/Desktop/SSc_paper/figures'

# Cluster colors (Nature-journal palettes, muted plus a bright accent)
CLUSTER_COLORS = [
    "#3E77B6",   # blue      — C1 (inflammation)
    "#3B8C6A",   # green     — C2 (ECM/fibrosis)
    "#D98C2A",   # orange    — C3 (Notch/VEGF)
    "#7B5EA7",   # purple    — C4 (PI3K/Apoptosis)
    "#A0A0A0",   # grey      — small C5
    "#B07C7C",   # muted rose— small C6
    "#7CA0A0",   # muted teal— small C7
]
BLOB_ALPHA = 0.10        # very faint background
NODE_EDGE_COLOR = "#444444"
EDGE_COLOR = "#DDDDDD"
EDGE_WIDTH = 1.0

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def _build_graph(sel_genes):
    G = nx.Graph()
    for g in sel_genes:
        G.add_node(g)
    genes_str = "%0d".join(sel_genes)
    url = f"https://string-db.org/api/tsv/network?identifiers={genes_str}&species=9606&required_score=300"
    try:
        resp = requests.get(url, timeout=45)
        for line in resp.text.strip().split("\n")[1:]:
            parts = line.split("\t")
            if len(parts) >= 6:
                g1 = parts[2].split(".")[-1] if "." in parts[2] else parts[2]
                g2 = parts[3].split(".")[-1] if "." in parts[3] else parts[3]
                score = float(parts[5])
                if g1 in sel_genes and g2 in sel_genes and score >= 0.3:
                    G.add_edge(g1, g2, weight=score)
    except Exception as e:
        print(f"    STRING failed: {e}")
    return G


def _cluster_name(members, hub_genes, disgenet_set):
    """Name a cluster based on its known genes."""
    for g in members:
        if g == "IL6":
            return "Inflammation"
        if g == "TGFB1":
            return "ECM / Fibrosis"
        if g == "JAG1":
            return "Notch / Development"
    return ""


def fig6_ppi():
    print("  Fig 6: Cluster-style PPI network...")

    # Load
    sel_genes    = pd.read_csv(os.path.join(RESULTS_DIR, "selected_genes.csv"))["gene"].tolist()
    hub_df       = pd.read_csv(os.path.join(RESULTS_DIR, "hub_genes.csv"))
    hub_set      = set(hub_df["gene"].tolist())
    disgenet_df  = pd.read_csv(os.path.join(RESULTS_DIR, "disgenet_comparison.csv"))
    disgenet_set = set(disgenet_df[disgenet_df["in_ssc_ref"]]["gene"].tolist())

    G = _build_graph(sel_genes)
    isolated = [n for n, d in dict(G.degree()).items() if d == 0]
    G.remove_nodes_from(isolated)
    n_nodes, n_edges = G.number_of_nodes(), G.number_of_edges()
    print(f"    {n_nodes} nodes, {n_edges} edges ({len(isolated)} isolated removed)")

    if n_edges == 0:
        fig, ax = plt.subplots(figsize=(12, 10))
        ax.text(0.5, 0.5, "No PPI interactions", ha="center", va="center", fontsize=16)
        ax.axis("off")
        plt.savefig(os.path.join(FIGURES_DIR, "fig6_ppi.png"), dpi=300, bbox_inches="tight", facecolor="white")
        plt.savefig(os.path.join(FIGURES_DIR, "fig6_ppi.pdf"), bbox_inches="tight", facecolor="white")
        plt.close()
        return

    # Community detection
    communities = sorted(greedy_modularity_communities(G), key=len, reverse=True)
    node_to_com = {}
    for ci, members in enumerate(communities):
        for g in members:
            node_to_com[g] = ci

    # Layout
    pos = nx.spring_layout(G, k=1.0, iterations=200, seed=42)

    # Degree
    degrees = dict(G.degree())
    max_deg = max(degrees.values()) if degrees else 1

    # ---- Figure (reference-style: wider, generous margins) ----
    fig, ax = plt.subplots(figsize=(14, 10.5))

    # --- Draw cluster background blobs (convex hull) ---
    hull_patches = []
    hull_colors = []
    for ci, members in enumerate(communities):
        pts = np.array([pos[g] for g in members if g in pos])
        if len(pts) < 3:
            continue
        # Expand the hull outward
        centroid = pts.mean(axis=0)
        expand_pts = centroid + (pts - centroid) * 1.25
        hull = ConvexHull(expand_pts)
        verts = expand_pts[hull.vertices]
        cc = CLUSTER_COLORS[ci % len(CLUSTER_COLORS)]
        hull_colors.append(cc)
        poly = Polygon(verts, closed=True, facecolor=cc, edgecolor="none",
                       alpha=BLOB_ALPHA, zorder=1)
        ax.add_patch(poly)
        # Also a thin outline
        poly2 = Polygon(verts, closed=True, facecolor="none",
                        edgecolor=cc, alpha=0.25, lw=0.8, zorder=1)
        ax.add_patch(poly2)

    # --- Draw edges (thin, light, uniform) ---
    nx.draw_networkx_edges(
        G, pos, alpha=0.45, width=EDGE_WIDTH,
        edge_color=EDGE_COLOR, ax=ax,
    )

    # --- Draw nodes by cluster ---
    nodelist_all = list(G.nodes())
    for ci in range(len(communities)):
        nodes_in = [n for n in nodelist_all if n in communities[ci]]
        if not nodes_in:
            continue
        sizes = [120 + 500 * np.log1p(degrees[n]) / np.log1p(max_deg) for n in nodes_in]
        cc = CLUSTER_COLORS[ci % len(CLUSTER_COLORS)]
        nx.draw_networkx_nodes(
            G, pos, nodelist=nodes_in,
            node_color=cc, node_size=sizes,
            edgecolors=NODE_EDGE_COLOR, linewidths=1.0,
            alpha=0.88, ax=ax,
        )

    # --- External labels for key genes ---
    # Label: all hub genes + all DisGeNET genes, up to ~12
    label_set = set()
    for g in hub_set:
        if g in G:
            label_set.add(g)
    for g in disgenet_set:
        if g in G:
            label_set.add(g)
    label_list = sorted(label_set,
                        key=lambda n: degrees.get(n, 0), reverse=True)[:12]

    # Place labels on a ring around the network
    xs = np.array([pos[n][0] for n in G.nodes()])
    ys = np.array([pos[n][1] for n in G.nodes()])
    cx, cy = xs.mean(), ys.mean()
    r_scale = max(xs.max() - xs.min(), ys.max() - ys.min()) * 0.42

    for n in label_list:
        x, y = pos[n]
        dx, dy = x - cx, y - cy
        dist = np.hypot(dx, dy)
        if dist < 0.01:
            dx, dy, dist = 0, 1, 1.0
        ux, uy = dx / dist, dy / dist
        lx = x + ux * r_scale
        ly = y + uy * r_scale
        ha = "left" if ux >= 0 else "right"
        # line
        ax.plot([x, lx], [y, ly], color="#888888", lw=0.6, alpha=0.6, zorder=4)
        # label
        ax.text(lx, ly, n, fontsize=9.5, fontweight="bold",
                color="#2F2F2F", ha=ha, va="center", zorder=5)

    # --- Legend (reference-style: compact, top-left) ---
    legend_els = []
    for ci, members in enumerate(communities):
        if ci >= 4:
            break
        cc = CLUSTER_COLORS[ci % len(CLUSTER_COLORS)]
        names_in = [g for g in members if g in hub_set or g in disgenet_set]
        name_str = ", ".join(sorted(names_in)[:3])
        label = f"Cluster {ci+1}"
        if name_str:
            label += f" ({name_str})"
        legend_els.append(mpatches.Patch(
            facecolor=cc, edgecolor=NODE_EDGE_COLOR, linewidth=0.8,
            alpha=0.8, label=label))

    legend_els.append(mpatches.Patch(
        facecolor="white", edgecolor=NODE_EDGE_COLOR, linewidth=0.8,
        label=f"Other ({n_nodes - sum(len(c) for c in communities[:4])} genes)"))
    legend_els.append(plt.Line2D([0], [0], color=EDGE_COLOR, lw=2.5,
                                 label=f"PPI (STRING ≥0.30, {n_edges} edges)"))

    ax.legend(handles=legend_els, loc="upper left", fontsize=8.5,
              frameon=True, fancybox=True, edgecolor="#CFCFCF",
              borderpad=0.6, labelspacing=0.5)

    ax.set_title(
        "Protein–Protein Interaction Network of AG-MOEFS Biomarkers\n"
        f"({n_nodes} genes; STRING confidence ≥ 0.30)",
        fontsize=12, fontweight="bold", pad=14, loc="left",
    )
    ax.axis("off")
    ax.set_xlim(xs.min() - 0.4, xs.max() + 0.6)
    ax.set_ylim(ys.min() - 0.4, ys.max() + 0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig6_ppi.png"), dpi=300,
                bbox_inches="tight", facecolor="white")
    plt.savefig(os.path.join(FIGURES_DIR, "fig6_ppi.pdf"),
                bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"    Saved fig6_ppi  ({n_nodes} nodes, {n_edges} edges)")


if __name__ == "__main__":
    fig6_ppi()
