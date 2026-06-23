from src.graph_builder import build_graph
from src.graph_query import find_seed_nodes, retrieve_graph_context


def sample_graph():
    return build_graph(
        [
            {
                "subject": "ZEEKR",
                "subject_type": "Company",
                "relation": "DELIVERED",
                "object": "33,059 vehicles",
                "object_type": "Metric",
                "source_ids": ["doc_14"],
                "chunk_ids": ["doc_14_chunk_0001"],
            },
            {
                "subject": "ZEEKR",
                "subject_type": "Company",
                "relation": "BACKED_BY",
                "object": "Geely Group",
                "object_type": "Company",
                "source_ids": ["doc_14"],
                "chunk_ids": ["doc_14_chunk_0001"],
            },
        ]
    )


def test_find_seed_nodes():
    graph = sample_graph()
    assert find_seed_nodes("ZEEKR giao bao nhiêu xe?", graph) == ["ZEEKR"]


def test_retrieve_graph_context_two_hop():
    graph = sample_graph()
    context = retrieve_graph_context("ZEEKR giao bao nhiêu xe?", graph, max_hops=2)
    assert "ZEEKR --DELIVERED--> 33,059 vehicles" in context["context_text"]
    assert "ZEEKR --BACKED_BY--> Geely Group" in context["context_text"]
