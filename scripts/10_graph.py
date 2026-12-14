"""Phase 9 - the weighted bipartite Drug-Condition graph (D15).

Reads data/interim/reviews_clean.parquet (train + test; nothing is fitted, so combining is safe).
Leaves out the catch-all conditions "Unknown" and "Not Listed / Other".
Writes:
  reports/tables/graph_metrics.json         node/edge counts, density, components, top drugs/conditions/edges
  reports/tables/graph_top_edges.csv        every drug-condition edge with its review count, heaviest first
  reports/tables/graph_condition_similarity.csv  condition pairs that share drugs (Jaccard)
  reports/figures/graph_drug_condition.png  readable top-10-conditions subgraph
  data/processed/drug_condition.graphml     full graph (opens in Gephi)

Usage:
    python scripts/10_graph.py
"""

from __future__ import annotations

import json
import sys

import networkx as nx
import pandas as pd

from adr import config, graph

SUB_CONDITIONS, SUB_DRUGS = 10, 4
EXCLUDE = ("Unknown", "Not Listed / Other")     # catch-all labels would become fake hubs (D38)


def main() -> int:
    config.ensure_dirs()
    src = config.DATA_INTERIM / "reviews_clean.parquet"
    if not src.exists():
        print(f"STOPPED: {src} not found. Run scripts/03_preprocess.py first.")
        return 1
    df = pd.read_parquet(src, columns=["drugName", "condition"])
    known = df[~df["condition"].isin(EXCLUDE)]
    G = graph.build_drug_condition_graph(df, exclude=EXCLUDE)

    # invariants: the graph must match the table it was built from
    pairs = known.drop_duplicates(["drugName", "condition"])
    assert G.number_of_edges() == len(pairs), "edges != distinct (drug, condition) pairs"
    total_w = sum(w for _, _, w in G.edges(data="weight"))
    assert total_w == len(known), "sum of edge weights != reviews with a specific condition"
    assert all(a in (0, 1) for _, a in G.nodes(data="bipartite")) and nx.is_bipartite(G)
    print(f"checks passed: {G.number_of_edges():,} edges = distinct pairs; weights sum to {total_w:,} = reviews with a specific condition")

    m = graph.graph_metrics(G)
    m["reviews_total"] = int(len(df))
    m["reviews_excluded_catch_all_condition"] = int(len(df) - len(known))
    m["excluded_condition_labels"] = list(EXCLUDE)
    (config.TABLES / "graph_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    graph.edge_table(G).to_csv(config.TABLES / "graph_top_edges.csv", index=False)
    sim = graph.condition_similarity(G)
    sim.to_csv(config.TABLES / "graph_condition_similarity.csv", index=False)

    Gs = graph.top_subgraph(G, SUB_CONDITIONS, SUB_DRUGS)
    sub_w = sum(w for _, _, w in Gs.edges(data="weight"))
    graph.plot_bipartite(
        Gs, config.FIGURES / "graph_drug_condition.png",
        f"The {SUB_CONDITIONS} conditions with most reviews and, for each, its {SUB_DRUGS} most-reviewed drugs "
        f"({Gs.number_of_nodes()} of {G.number_of_nodes():,} nodes shown). Line width = number of reviews for the pair "
        f"(log scale); circle area = the node's total reviews. Train and test combined.")
    out = config.DATA_PROCESSED / "drug_condition.graphml"
    out.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(G, out)

    print(json.dumps(m, indent=2))
    print(f"\nsubgraph: {Gs.number_of_nodes()} nodes, {Gs.number_of_edges()} edges, {sub_w:,} reviews ({100 * sub_w / total_w:.1f}% of all edge weight)")
    print("\nTop 10 edges:")
    print(graph.edge_table(G).head(10).to_string(index=False))
    print("\nConditions that share the most drugs (Jaccard):")
    print(sim.head(8).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
