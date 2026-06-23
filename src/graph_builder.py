from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

from src.config import load_settings
from src.utils import read_json, write_json


def build_graph(triples: list[dict]) -> nx.DiGraph:
    graph = nx.DiGraph()
    for triple in triples:
        subject = triple["subject"]
        object_ = triple["object"]
        relation = triple["relation"]

        graph.add_node(subject, entity_type=triple.get("subject_type", "Other"))
        graph.add_node(object_, entity_type=triple.get("object_type", "Other"))

        if graph.has_edge(subject, object_):
            edge = graph[subject][object_]
            edge["relations"] = sorted(set(edge.get("relations", [])) | {relation})
            edge["source_ids"] = sorted(set(edge.get("source_ids", [])) | set(triple.get("source_ids", [])))
            edge["chunk_ids"] = sorted(set(edge.get("chunk_ids", [])) | set(triple.get("chunk_ids", [])))
        else:
            graph.add_edge(
                subject,
                object_,
                relations=[relation],
                source_ids=triple.get("source_ids", []),
                chunk_ids=triple.get("chunk_ids", []),
            )
    return graph


def validate_graph(graph: nx.DiGraph) -> dict:
    type_counts = Counter(nx.get_node_attributes(graph, "entity_type").values())
    relation_counts: Counter[str] = Counter()
    for _, _, data in graph.edges(data=True):
        relation_counts.update(data.get("relations", []))
    return {
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "isolated_node_count": len(list(nx.isolates(graph))),
        "entity_type_counts": dict(sorted(type_counts.items())),
        "relation_counts": dict(sorted(relation_counts.items())),
    }


def graph_for_graphml(graph: nx.DiGraph) -> nx.DiGraph:
    export_graph = graph.copy()
    for _, data in export_graph.nodes(data=True):
        for key, value in list(data.items()):
            if isinstance(value, (list, dict)):
                data[key] = json.dumps(value, ensure_ascii=False)
    for _, _, data in export_graph.edges(data=True):
        for key, value in list(data.items()):
            if isinstance(value, (list, dict)):
                data[key] = json.dumps(value, ensure_ascii=False)
    return export_graph


def save_graphml(graph: nx.DiGraph, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph_for_graphml(graph), output_path)


def save_graph_image(graph: nx.DiGraph, output_path: Path, max_nodes: int = 80) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if graph.number_of_nodes() > max_nodes:
        degree_nodes = sorted(graph.degree, key=lambda pair: pair[1], reverse=True)[:max_nodes]
        subgraph = graph.subgraph([node for node, _ in degree_nodes]).copy()
    else:
        subgraph = graph

    plt.figure(figsize=(22, 16))
    pos = nx.spring_layout(subgraph, seed=42, k=0.8)
    nx.draw_networkx_nodes(subgraph, pos, node_size=900, node_color="#dbeafe", edgecolors="#1f2937", linewidths=0.8)
    nx.draw_networkx_labels(subgraph, pos, font_size=8)
    nx.draw_networkx_edges(subgraph, pos, arrows=True, arrowstyle="-|>", arrowsize=14, edge_color="#64748b")
    labels = {
        (u, v): "/".join(data.get("relations", [])[:2])
        for u, v, data in subgraph.edges(data=True)
    }
    nx.draw_networkx_edge_labels(subgraph, pos, edge_labels=labels, font_size=6)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def build_and_save_graph(force_rebuild: bool = True) -> tuple[nx.DiGraph, dict]:
    settings = load_settings()
    triples = read_json(settings.output_dir / "normalized_triples.json")
    graph = build_graph(triples)
    metrics = validate_graph(graph)
    save_graphml(graph, settings.output_dir / "knowledge_graph.graphml")
    save_graph_image(graph, settings.output_dir / "knowledge_graph.png")
    write_json(settings.output_dir / "graph_metrics.json", metrics)
    return graph, metrics


if __name__ == "__main__":
    graph_, metrics_ = build_and_save_graph(force_rebuild=True)
    print(f"nodes={metrics_['node_count']} edges={metrics_['edge_count']}")
