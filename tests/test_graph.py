"""Tests for src/adr/graph.py (Phase 9)."""

import networkx as nx
import pandas as pd

from adr import graph


def toy():
    return pd.DataFrame({
        "drugName": ["A", "A", "A", "B", "B", "C"],
        "condition": ["X", "X", "Y", "X", "Unknown", "Y"],
    })


def test_nodes_edges_weights_and_exclusion():
    G = graph.build_drug_condition_graph(toy())
    assert set(G.nodes) == {"drug:A", "drug:B", "drug:C", "cond:X", "cond:Y"}      # Unknown dropped
    assert G["drug:A"]["cond:X"]["weight"] == 2                                  # duplicated pair
    assert G.number_of_edges() == 4 and sum(w for _, _, w in G.edges(data="weight")) == 5
    assert nx.is_bipartite(G)
    assert G.nodes["drug:A"]["bipartite"] == 0 and G.nodes["cond:X"]["bipartite"] == 1
    assert G.nodes["drug:A"]["n_reviews"] == 3 and G.nodes["cond:X"]["label"] == "X"


def test_prefix_prevents_merging_same_string():
    df = pd.DataFrame({"drugName": ["Acne", "Z"], "condition": ["Z", "Acne"]})
    G = graph.build_drug_condition_graph(df)
    assert "drug:Acne" in G and "cond:Acne" in G and "drug:Z" in G and "cond:Z" in G


def test_metrics_and_edge_table():
    G = graph.build_drug_condition_graph(toy())
    m = graph.graph_metrics(G, top=3)
    assert (m["n_drugs"], m["n_conditions"], m["n_edges"], m["total_edge_weight"]) == (3, 2, 4, 5)
    assert m["bipartite_density"] == 4 / 6
    assert m["n_connected_components"] == 1 and m["largest_component_nodes"] == 5
    assert m["top_edges_by_reviews"][0] == ("A", "X", 2)
    assert m["drugs_in_exactly_one_condition"] == 2                              # B and C
    t = graph.edge_table(G)
    assert t.iloc[0].tolist() == ["A", "X", 2] and len(t) == 4


def test_condition_similarity():
    G = graph.build_drug_condition_graph(toy())
    s = graph.condition_similarity(G, min_drugs=2)
    # X has drugs {A, B}, Y has {A, C}: 1 shared of 3 different drugs
    assert len(s) == 1 and s.iloc[0]["shared_drugs"] == 1 and abs(s.iloc[0]["jaccard"] - 1 / 3) < 1e-9
    assert graph.condition_similarity(G, min_drugs=3).empty
