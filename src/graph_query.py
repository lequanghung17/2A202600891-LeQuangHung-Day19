from __future__ import annotations

import json
import time
from pathlib import Path

import networkx as nx

from src.config import load_settings
from src.generation import generate_answer


def find_seed_nodes(question: str, graph: nx.DiGraph) -> list[str]:
    question_cf = question.casefold()
    matches = [node for node in graph.nodes if node.casefold() in question_cf]
    matches.sort(key=len, reverse=True)
    selected: list[str] = []
    for node in matches:
        node_cf = node.casefold()
        if not any(node_cf in chosen.casefold() and node_cf != chosen.casefold() for chosen in selected):
            selected.append(node)
    return selected[:5]


def triples_from_subgraph(graph: nx.DiGraph, selected_nodes: set[str]) -> list[tuple[str, str, str]]:
    triples: set[tuple[str, str, str]] = set()
    for source, target, data in graph.edges(data=True):
        if source in selected_nodes and target in selected_nodes:
            for relation in data.get("relations", []):
                triples.add((source, relation, target))
    return sorted(triples, key=lambda item: (item[0].casefold(), item[1], item[2].casefold()))


def textualize_triples(triples: list[tuple[str, str, str]]) -> str:
    return "\n".join(f"{subject} --{relation}--> {object_}" for subject, relation, object_ in triples)


def retrieve_graph_context(question: str, graph: nx.DiGraph, max_hops: int = 2) -> dict:
    seed_nodes = find_seed_nodes(question, graph)
    if not seed_nodes:
        return {
            "seed_nodes": [],
            "selected_nodes": [],
            "triples": [],
            "context_text": "",
        }

    undirected = graph.to_undirected()
    selected_nodes: set[str] = set(seed_nodes)
    for seed in seed_nodes:
        lengths = nx.single_source_shortest_path_length(undirected, seed, cutoff=max_hops)
        selected_nodes.update(lengths.keys())

    triples = triples_from_subgraph(graph, selected_nodes)
    return {
        "seed_nodes": seed_nodes,
        "selected_nodes": sorted(selected_nodes, key=str.casefold),
        "triples": triples,
        "context_text": textualize_triples(triples),
    }


def ask_graph_rag(question: str, graph: nx.DiGraph, max_hops: int | None = None) -> dict:
    settings = load_settings()
    started = time.perf_counter()
    context = retrieve_graph_context(question, graph, max_hops=max_hops or settings.graph_max_hops)
    answer, metrics = generate_answer(question, context["context_text"])
    elapsed = round(time.perf_counter() - started, 4)
    return {
        "question": question,
        "answer": answer,
        "seed_nodes": context["seed_nodes"],
        "selected_nodes": context["selected_nodes"],
        "context": context["context_text"],
        "elapsed_seconds": elapsed,
        "input_tokens": metrics["input_tokens"],
        "output_tokens": metrics["output_tokens"],
        "total_tokens": metrics["total_tokens"],
    }


def load_graphml(path: Path) -> nx.DiGraph:
    raw_graph = nx.read_graphml(path)
    graph = nx.DiGraph()
    for node, data in raw_graph.nodes(data=True):
        graph.add_node(node, **data)
    for source, target, data in raw_graph.edges(data=True):
        edge = dict(data)
        for key in ("relations", "source_ids", "chunk_ids"):
            value = edge.get(key, "[]")
            if isinstance(value, str):
                try:
                    edge[key] = json.loads(value)
                except json.JSONDecodeError:
                    edge[key] = [value] if value else []
        graph.add_edge(source, target, **edge)
    return graph
