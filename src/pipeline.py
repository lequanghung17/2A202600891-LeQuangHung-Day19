from __future__ import annotations

import argparse

from src.benchmark import load_benchmark_questions
from src.config import load_settings
from src.corpus import prepare_corpus_files
from src.extraction import extract_triples_from_chunks
from src.normalization import deduplicate_triples
from src.utils import configure_logging, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GraphRAG lab preparation pipeline.")
    parser.add_argument("--extract", action="store_true", help="Call OpenAI to extract raw triples from chunks.")
    parser.add_argument("--force", action="store_true", help="Force rebuild cached files.")
    parser.add_argument("--max-chunks", type=int, default=None, help="Limit extraction chunks for cost control.")
    args = parser.parse_args()

    configure_logging()
    settings = load_settings()

    documents, chunks = prepare_corpus_files(force=args.force)
    questions = load_benchmark_questions()
    print(f"Prepared corpus: documents={len(documents)} chunks={len(chunks)}")
    print(f"Validated benchmark questions: {len(questions)}")

    if not args.extract:
        print("Skipping LLM extraction. Re-run with --extract when ready to spend API tokens.")
        return

    selected_chunks = chunks[: args.max_chunks] if args.max_chunks else chunks
    triples, extraction_metrics = extract_triples_from_chunks(selected_chunks, force_rebuild=args.force)
    normalized = deduplicate_triples(triples)
    write_json(settings.output_dir / "normalized_triples.json", normalized)

    from src.graph_builder import build_and_save_graph

    graph, graph_metrics = build_and_save_graph(force_rebuild=True)

    print(f"Raw triples: {len(triples)}")
    print(f"Normalized triples: {len(normalized)}")
    print(f"Graph: nodes={graph_metrics['node_count']} edges={graph_metrics['edge_count']}")
    print(f"Extraction total tokens: {extraction_metrics.get('total_tokens', 0)}")


if __name__ == "__main__":
    main()
