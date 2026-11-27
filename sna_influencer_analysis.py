"""
Identification of Social Influencers using Social Network Analysis (SNA)
------------------------------------------------------------------------
Course work final project - Advanced Python Programming

Loads the Epinions signed social network dataset (SNAP), computes centrality
measures, ranks the top social influencers, and saves a multi-panel
visualisation as output.jpeg plus a text report.

Dataset: soc-sign-epinions (who-trusts-whom)
Source: https://snap.stanford.edu/data/soc-sign-epinions.html
"""

import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

DATA_FILE = "epinions.txt"
OUTPUT_IMAGE = "output.jpeg"
REPORT_FILE = "top_influencers_report.txt"
TOP_N = 15
CENTRALITY_SUBGRAPH_NODES = 400   # nodes for the detailed centrality profile


def log(msg):
    print(msg, flush=True)


def load_epinions_graph(path):
    """Load the signed Epinions network into a directed graph.

    File format (comments start with '#'):
        source_node target_node sign     (sign = +1 trust, -1 distrust)
    """
    edges = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            src, tgt, sign = int(parts[0]), int(parts[1]), int(parts[2])
            edges.append((src, tgt, int(sign)))

    G = nx.DiGraph()
    G.add_edges_from((s, t, {"sign": sg}) for s, t, sg in edges)
    return G


def compute_fast_centrality(G):
    """Degree and PageRank centrality on the full graph (fast)."""
    n = G.number_of_nodes()
    in_deg = dict(G.in_degree())
    out_deg = dict(G.out_degree())

    log("Computing PageRank on full graph...")
    t0 = time.time()
    pagerank = nx.pagerank(G, alpha=0.85, max_iter=100, tol=1e-04)
    log(f"  PageRank done in {time.time()-t0:.1f}s")

    degree_centrality = {node: in_deg[node] / (n - 1) if n > 1 else 0 for node in G.nodes()}

    df = pd.DataFrame({
        "node": list(G.nodes()),
        "degree_centrality": [degree_centrality.get(node, 0) for node in G.nodes()],
        "in_degree": [in_deg.get(node, 0) for node in G.nodes()],
        "out_degree": [out_deg.get(node, 0) for node in G.nodes()],
        "pagerank": [pagerank.get(node, 0) for node in G.nodes()],
    })
    return df


def compute_rich_centrality(G, nodes):
    """Betweenness, closeness, eigenvector on an induced subgraph (manageable)."""
    sub_nodes = set(nodes)
    for node in list(nodes):
        sub_nodes.update(G.predecessors(node))
        sub_nodes.update(G.successors(node))
    sub_nodes = list(sub_nodes)
    H = G.subgraph(sub_nodes).copy()
    log(f"Rich-centrality subgraph: {H.number_of_nodes():,} nodes, {H.number_of_edges():,} edges")

    betweenness = nx.betweenness_centrality(H, k=min(200, H.number_of_nodes()), seed=42)
    closeness = nx.closeness_centrality(H)
    H_und = H.to_undirected()
    try:
        eigenvector = nx.eigenvector_centrality_numpy(H_und)
    except (nx.NetworkXError, np.linalg.LinAlgError):
        eigenvector = nx.eigenvector_centrality(H_und, max_iter=500, tol=1e-03)

    return {
        "betweenness": betweenness,
        "closeness": closeness,
        "eigenvector": eigenvector,
    }


def rank_influencers(df, top_n=TOP_N):
    ranked = df.sort_values("pagerank", ascending=False).reset_index(drop=True)
    ranked["rank"] = ranked.index + 1
    return ranked.head(top_n)


def plot_results(G, df, top_influencers, rich, output_image):
    top_nodes = set(top_influencers["node"].tolist())

    plt.style.use("default")
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(
        "Identification of Social Influencers using Social Network Analysis (SNA)\n"
        "Epinions Signed Trust Network - Top Influencers",
        fontsize=16, fontweight="bold", y=0.985
    )

    # Panel 1: Network graph around top influencers
    ax1 = plt.subplot(2, 2, 1)
    sub_nodes = set(top_nodes)
    for node in list(top_nodes)[:8]:
        sub_nodes.update(list(G.predecessors(node))[:15])
        sub_nodes.update(list(G.successors(node))[:15])
    sub_nodes = list(sub_nodes)[:500]
    H = G.subgraph(sub_nodes).copy()

    pos = nx.spring_layout(H, seed=42, k=0.45)
    node_colors = ["#e74c3c" if n in top_nodes else "#3498db" for n in H.nodes()]
    node_sizes = [350 if n in top_nodes else 110 for n in H.nodes()]

    nx.draw_networkx_edges(H, pos, ax=ax1, alpha=0.25, width=0.7, edge_color="#95a5a6")
    nx.draw_networkx_nodes(H, pos, ax=ax1, node_color=node_colors, node_size=node_sizes,
                           linewidths=0.5, edgecolors="black")
    labels = {n: str(n) for n in H.nodes() if n in top_nodes}
    nx.draw_networkx_labels(H, pos, labels=labels, font_size=7, font_color="black", ax=ax1)
    ax1.set_title("Network Graph - Top Influencers (red) & Neighbours", fontsize=12)
    ax1.axis("off")

    # Panel 2: Top influencers by PageRank
    ax2 = plt.subplot(2, 2, 2)
    top10 = top_influencers.head(10).iloc[::-1]
    ax2.barh(range(len(top10)), top10["pagerank"], color="#2ecc71", edgecolor="black")
    ax2.set_yticks(range(len(top10)))
    ax2.set_yticklabels([f"Node {int(n)}" for n in top10["node"]], fontsize=9)
    ax2.set_xlabel("PageRank Score", fontsize=10)
    ax2.set_title("Top 10 Influencers by PageRank", fontsize=12, fontweight="bold")
    ax2.grid(axis="x", alpha=0.3)
    for i, v in enumerate(top10["pagerank"]):
        ax2.text(v + 1e-6, i, f"{v:.5f}", va="center", fontsize=8)

    # Panel 3: Centrality profile of top influencers
    ax3 = plt.subplot(2, 2, 3)
    metrics = ["degree_centrality", "betweenness", "closeness", "eigenvector", "pagerank"]
    rows = []
    for _, row in top_influencers.head(8).iterrows():
        nid = int(row["node"])
        rows.append({
            "node": nid,
            "degree_centrality": row["degree_centrality"],
            "betweenness": rich["betweenness"].get(nid, 0),
            "closeness": rich["closeness"].get(nid, 0),
            "eigenvector": rich["eigenvector"].get(nid, 0),
            "pagerank": row["pagerank"],
        })
    comp = pd.DataFrame(rows).set_index("node")[metrics]
    if comp.max().max() > 0:
        comp_normalized = comp / comp.max()
    else:
        comp_normalized = comp
    comp_normalized.T.plot(kind="bar", ax=ax3, width=0.8, alpha=0.85)
    ax3.set_xlabel("Centrality Measure", fontsize=10)
    ax3.set_ylabel("Normalized Score", fontsize=10)
    ax3.set_title("Centrality Profile of Top 8 Influencers", fontsize=12, fontweight="bold")
    ax3.legend(title="Node", fontsize=8, title_fontsize=9, loc="upper right",
               bbox_to_anchor=(1.18, 1))
    ax3.tick_params(axis="x", rotation=45, labelsize=8)
    ax3.tick_params(axis="y", labelsize=8)
    ax3.grid(axis="y", alpha=0.3)

    # Panel 4: In-degree distribution (log-log)
    ax4 = plt.subplot(2, 2, 4)
    in_degrees = [d for _, d in G.in_degree() if d > 0]
    if in_degrees:
        counts = np.bincount(in_degrees)
        degrees = np.arange(1, len(counts))
        ax4.scatter(degrees, counts[1:], c="#9b59b6", s=20, alpha=0.6, edgecolors="none")
        ax4.set_xscale("log")
        ax4.set_yscale("log")
        ax4.set_xlabel("In-Degree (log)", fontsize=10)
        ax4.set_ylabel("Count (log)", fontsize=10)
        ax4.set_title("In-Degree Distribution (Power Law)", fontsize=12, fontweight="bold")
        ax4.grid(alpha=0.3, which="both")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_image, dpi=150, bbox_inches="tight", format="jpeg")
    plt.close()
    log(f"Saved visualization: {output_image}")


def write_report(G, df, top_influencers, rich, report_file):
    trust_edges = sum(1 for _, _, d in G.edges(data=True) if d.get("sign", 1) == 1)
    distrust_edges = sum(1 for _, _, d in G.edges(data=True) if d.get("sign", 1) == -1)
    in_degs = list(dict(G.in_degree()).values())
    out_degs = list(dict(G.out_degree()).values())

    lines = []
    lines.append("=" * 72)
    lines.append("SOCIAL INFLUENCER IDENTIFICATION - SNA ANALYSIS REPORT")
    lines.append("=" * 72)
    lines.append("")
    lines.append("Dataset: Epinions Signed Social Network (Stanford SNAP)")
    lines.append("Source: https://snap.stanford.edu/data/soc-sign-epinions.html")
    lines.append("")
    lines.append("Network Statistics:")
    lines.append(f"  Nodes (users):          {G.number_of_nodes():,}")
    lines.append(f"  Edges (trust/distrust): {G.number_of_edges():,}")
    lines.append(f"  Trust edges (+1):       {trust_edges:,}")
    lines.append(f"  Distrust edges (-1):    {distrust_edges:,}")
    lines.append(f"  Avg in-degree:          {np.mean(in_degs):.2f}")
    lines.append(f"  Avg out-degree:         {np.mean(out_degs):.2f}")
    lines.append("")
    lines.append(f"Top {TOP_N} Social Influencers (ranked by PageRank):")
    lines.append("-" * 72)
    header = f"{'Rank':<6}{'Node ID':<12}{'PageRank':<14}{'In-Degree':<12}"
    header += f"{'Betweenness':<16}{'Closeness':<14}{'Eigenvector':<14}"
    lines.append(header)
    lines.append("-" * 72)
    for _, row in top_influencers.iterrows():
        nid = int(row["node"])
        lines.append(f"{int(row['rank']):<6}{nid:<12}{row['pagerank']:<14.6f}"
                     f"{int(row['in_degree']):<12}{rich['betweenness'].get(nid, 0):<16.6f}"
                     f"{rich['closeness'].get(nid, 0):<14.6f}{rich['eigenvector'].get(nid, 0):<14.6f}")
    lines.append("-" * 72)
    lines.append("")
    lines.append("Interpretation:")
    lines.append(" - High in-degree: trusted by many users (candidate influencer).")
    lines.append(" - High PageRank: connected to other important/trusted users.")
    lines.append(" - High betweenness: bridges different communities (information broker).")
    lines.append(" - High eigenvector: connected to well-connected neighbours.")
    lines.append(" - The PageRank top node is identified as the leading social influencer.")
    lines.append("")
    lines.append("=" * 72)

    with open(report_file, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    log(f"Saved report: {report_file}")
    log("\n".join(lines[:16]))


def main():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            f"Dataset '{DATA_FILE}' not found. Download it from:\n"
            f"  https://snap.stanford.edu/data/soc-sign-epinions.txt.gz"
        )

    log("Loading dataset...")
    G = load_epinions_graph(DATA_FILE)
    log(f"Loaded graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")

    df = compute_fast_centrality(G)
    top_influencers = rank_influencers(df, TOP_N)

    top_nodes = set(top_influencers["node"].tolist())
    log("Computing rich centrality (betweenness/closeness/eigenvector) on candidate subgraph...")
    rich = compute_rich_centrality(G, top_nodes)

    # Merge rich centrality into the full dataframe for the CSV export
    for metric in ("betweenness", "closeness", "eigenvector"):
        df[metric] = df["node"].map(rich[metric]).fillna(0)

    plot_results(G, df, top_influencers, rich, OUTPUT_IMAGE)
    write_report(G, df, top_influencers, rich, REPORT_FILE)

    df.to_csv("all_centrality_scores.csv", index=False)
    log("Saved centrality scores: all_centrality_scores.csv")
    log("\nAnalysis complete.")


if __name__ == "__main__":
    main()
