"""Drug-Condition bipartite graph (Phase 9, decision D15).

Nodes are drugs and conditions. An edge joins a drug to a condition when at least one review lists that
pair; its weight is the NUMBER OF REVIEWS (rows) for the pair. It is a description of the data: it does
not say that a drug treats a condition, nor that drugs were prescribed together. Reviews whose condition is
"Unknown" are left out, because "Unknown" would become one fake hub joined to hundreds of drugs.

Train and test are combined: nothing is fitted here, so there is nothing to leak.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import pandas as pd  # noqa: E402
from networkx.algorithms import bipartite  # noqa: E402

from adr import eda

DRUG, COND = "drug:", "cond:"


def build_drug_condition_graph(df: pd.DataFrame, exclude=("Unknown",)) -> nx.Graph:
    """Bipartite graph. Node names carry a prefix ("drug:", "cond:") so that a string that is both a drug
    and a condition does not silently merge into one node. Attributes: bipartite (0 drug, 1 condition),
    label, n_reviews (total reviews of the node). Edge attribute: weight = number of reviews."""
    d = df[~df["condition"].isin(exclude)]
    pairs = d.groupby(["drugName", "condition"]).size()
    G = nx.Graph()
    for (drug, cond), w in pairs.items():
        G.add_edge(DRUG + drug, COND + cond, weight=int(w))
    drug_n, cond_n = d["drugName"].value_counts(), d["condition"].value_counts()
    for node in G.nodes:
        if node.startswith(DRUG):
            G.nodes[node].update(bipartite=0, label=node[len(DRUG):], n_reviews=int(drug_n[node[len(DRUG):]]))
        else:
            G.nodes[node].update(bipartite=1, label=node[len(COND):], n_reviews=int(cond_n[node[len(COND):]]))
    return G


def _side(G: nx.Graph, b: int) -> list:
    return [n for n, a in G.nodes(data="bipartite") if a == b]


def graph_metrics(G: nx.Graph, top: int = 10) -> dict:
    """Plain numbers describing the graph (all computed, none assumed)."""
    drugs, conds = _side(G, 0), _side(G, 1)
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    lab = lambda n: G.nodes[n]["label"]  # noqa: E731
    top_edges = sorted(G.edges(data="weight"), key=lambda e: -e[2])[:top]
    total_w = sum(w for _, _, w in G.edges(data="weight"))
    return {
        "n_drugs": len(drugs), "n_conditions": len(conds), "n_edges": G.number_of_edges(),
        "total_edge_weight": int(total_w),
        "bipartite_density": float(bipartite.density(G, drugs)),
        "n_connected_components": len(comps), "largest_component_nodes": len(comps[0]),
        "drugs_in_exactly_one_condition": int(sum(1 for n in drugs if G.degree(n) == 1)),
        "conditions_with_exactly_one_drug": int(sum(1 for n in conds if G.degree(n) == 1)),
        "top_drugs_by_n_conditions": [(lab(n), int(G.degree(n))) for n in sorted(drugs, key=lambda n: -G.degree(n))[:top]],
        "top_conditions_by_n_drugs": [(lab(n), int(G.degree(n))) for n in sorted(conds, key=lambda n: -G.degree(n))[:top]],
        "top_conditions_by_reviews": [(lab(n), G.nodes[n]["n_reviews"]) for n in sorted(conds, key=lambda n: -G.nodes[n]["n_reviews"])[:top]],
        "top_edges_by_reviews": [(lab(u if u.startswith(DRUG) else v), lab(v if u.startswith(DRUG) else u), int(w)) for u, v, w in top_edges],
        "share_of_reviews_in_top10_conditions": float(
            sum(G.nodes[n]["n_reviews"] for n in sorted(conds, key=lambda n: -G.nodes[n]["n_reviews"])[:10])
            / sum(G.nodes[n]["n_reviews"] for n in conds)),
    }


def edge_table(G: nx.Graph) -> pd.DataFrame:
    """Every edge as a row (drugName, condition, n_reviews), heaviest first."""
    rows = [(u[len(DRUG):], v[len(COND):], int(w)) if u.startswith(DRUG) else (v[len(DRUG):], u[len(COND):], int(w))
            for u, v, w in G.edges(data="weight")]
    return pd.DataFrame(rows, columns=["drugName", "condition", "n_reviews"]).sort_values(
        ["n_reviews", "drugName", "condition"], ascending=[False, True, True]).reset_index(drop=True)


def condition_similarity(G: nx.Graph, min_drugs: int = 5, top: int = 15) -> pd.DataFrame:
    """Pairs of conditions that share drugs: Jaccard = shared drugs / drugs of either (conditions with at
    least ``min_drugs`` drugs only, so tiny sets do not give silly 1.0 scores)."""
    conds = [n for n in _side(G, 1) if G.degree(n) >= min_drugs]
    sets = {c: set(G[c]) for c in conds}
    rows = []
    for i, a in enumerate(conds):
        for b in conds[i + 1:]:
            inter = len(sets[a] & sets[b])
            if inter:
                rows.append((G.nodes[a]["label"], G.nodes[b]["label"], inter, inter / len(sets[a] | sets[b])))
    out = pd.DataFrame(rows, columns=["condition_a", "condition_b", "shared_drugs", "jaccard"])
    return out.sort_values(["jaccard", "shared_drugs"], ascending=False).head(top).reset_index(drop=True)


def top_subgraph(G: nx.Graph, n_conditions: int = 10, drugs_per_condition: int = 4) -> nx.Graph:
    """The ``n_conditions`` conditions with most reviews and, for each, its ``drugs_per_condition`` heaviest drugs."""
    conds = sorted(_side(G, 1), key=lambda n: -G.nodes[n]["n_reviews"])[:n_conditions]
    keep = set(conds)
    for c in conds:
        nbrs = sorted(G[c], key=lambda d: -G[c][d]["weight"])[:drugs_per_condition]
        keep.update(nbrs)
    return G.subgraph(keep).copy()


def plot_bipartite(Gs: nx.Graph, path: Path, subtitle: str) -> None:
    """Conditions on the left, drugs on the right. Edge width grows with log(reviews); node area with the
    node's total reviews."""
    conds = sorted(_side(Gs, 1), key=lambda n: -Gs.nodes[n]["n_reviews"])
    drugs = sorted(_side(Gs, 0), key=lambda n: -max(Gs[n][c]["weight"] for c in Gs[n]))
    pos = {}
    for i, n in enumerate(conds):
        pos[n] = (0.0, 1 - (i + 0.5) / len(conds))
    # order drugs by the mean height of their conditions so lines cross as little as possible
    drugs.sort(key=lambda d: sum(pos[c][1] for c in Gs[d]) / len(Gs[d]), reverse=True)
    for i, n in enumerate(drugs):
        pos[n] = (1.0, 1 - (i + 0.5) / len(drugs))
    fig, ax = eda._new(figsize=(11, 7.6))
    ax.axis("off")
    wmax = max(w for _, _, w in Gs.edges(data="weight"))
    nx.draw_networkx_edges(Gs, pos, ax=ax, edge_color=eda.INK_2, alpha=0.35,
                           width=[0.4 + 4.0 * math.log1p(w) / math.log1p(wmax) for _, _, w in Gs.edges(data="weight")])
    nmax = max(n for _, n in Gs.nodes(data="n_reviews"))
    size = lambda n: 50 + 420 * math.sqrt(Gs.nodes[n]["n_reviews"] / nmax)  # noqa: E731
    nx.draw_networkx_nodes(Gs, pos, nodelist=conds, node_color=eda.BLUE, node_size=[size(n) for n in conds], ax=ax)
    nx.draw_networkx_nodes(Gs, pos, nodelist=drugs, node_color=eda.ORANGE, node_size=[size(n) for n in drugs], ax=ax)
    for n in conds:
        ax.text(pos[n][0] - 0.03, pos[n][1], Gs.nodes[n]["label"], ha="right", va="center", fontsize=9, color=eda.INK)
    for n in drugs:
        ax.text(pos[n][0] + 0.03, pos[n][1], Gs.nodes[n]["label"], ha="left", va="center", fontsize=8, color=eda.INK)
    ax.set_xlim(-0.55, 1.6)
    ax.set_ylim(-0.02, 1.02)
    ax.text(0.0, 1.04, "Conditions (blue)", ha="center", fontsize=9.5, color=eda.BLUE, fontweight="bold")
    ax.text(1.0, 1.04, "Drugs (orange)", ha="center", fontsize=9.5, color=eda.ORANGE, fontweight="bold")
    eda._finish(fig, ax, path, "Which drugs are reviewed for which conditions", subtitle, "", "", grid_axis="none")
