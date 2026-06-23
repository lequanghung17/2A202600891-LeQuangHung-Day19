import networkx as nx

from src.graph_builder import build_graph, validate_graph


def test_build_graph_merges_multiple_relations_same_pair():
    triples = [
        {
            "subject": "VinFast",
            "subject_type": "Company",
            "relation": "REPORTS_REVENUE",
            "object": "US$511.6 million",
            "object_type": "Metric",
            "source_ids": ["doc_13"],
            "chunk_ids": ["doc_13_chunk_0001"],
        },
        {
            "subject": "VinFast",
            "subject_type": "Company",
            "relation": "DELIVERED",
            "object": "US$511.6 million",
            "object_type": "Metric",
            "source_ids": ["doc_13"],
            "chunk_ids": ["doc_13_chunk_0002"],
        },
    ]
    graph = build_graph(triples)
    assert isinstance(graph, nx.DiGraph)
    assert graph.nodes["VinFast"]["entity_type"] == "Company"
    assert set(graph["VinFast"]["US$511.6 million"]["relations"]) == {"REPORTS_REVENUE", "DELIVERED"}
    metrics = validate_graph(graph)
    assert metrics["node_count"] == 2
    assert metrics["edge_count"] == 1
