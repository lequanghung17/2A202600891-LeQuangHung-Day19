from __future__ import annotations

import argparse
import statistics
import unicodedata
from pathlib import Path

import pandas as pd

from src.benchmark import load_benchmark_questions
from src.config import load_settings
from src.flat_rag import load_flat_rag
from src.graph_query import ask_graph_rag, load_graphml
from src.utils import configure_logging, write_json

ABSTENTION = "Không đủ thông tin trong corpus."


def normalize_answer(text: str) -> str:
    normalized = str(text).replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFKD", normalized)
    normalized = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return " ".join(normalized.casefold().split())


def check_required_keywords(answer: str, keywords: list[str]) -> bool:
    answer_norm = normalize_answer(answer)
    return all(normalize_answer(keyword) in answer_norm for keyword in keywords)


def is_abstention(answer: str) -> bool:
    answer_norm = normalize_answer(answer)
    return "khong du thong tin trong corpus" in answer_norm


def evaluate_case(case: dict, flat_result: dict, graph_result: dict) -> dict:
    is_insufficient = case.get("question_type") == "insufficient"
    keywords = case.get("required_keywords", [])

    if is_insufficient:
        flat_correct = is_abstention(flat_result["answer"])
        graph_correct = is_abstention(graph_result["answer"])
    else:
        flat_correct = check_required_keywords(flat_result["answer"], keywords)
        graph_correct = check_required_keywords(graph_result["answer"], keywords)

    if graph_correct and not flat_correct:
        winner = "graph_rag"
    elif flat_correct and not graph_correct:
        winner = "flat_rag"
    elif flat_correct and graph_correct:
        winner = "tie_correct"
    else:
        winner = "tie_incorrect"

    if is_insufficient and flat_correct and graph_correct:
        notes = "correct_abstention"
    elif flat_correct and graph_correct:
        notes = "correct"
    elif graph_correct and not flat_correct:
        notes = "flat_retrieval_or_hallucination"
    elif flat_correct and not graph_correct:
        notes = "graph_retrieval_miss"
    elif not graph_result.get("seed_nodes"):
        notes = "entity_not_found"
    else:
        notes = "incorrect"

    return {
        "question_id": case["id"],
        "question": case["question"],
        "question_type": case["question_type"],
        "expected_answer": case["expected_answer"],
        "flat_answer": flat_result["answer"],
        "flat_context": flat_result["context"],
        "flat_retrieved_ids": ";".join(flat_result.get("retrieved_ids", [])),
        "flat_correct": flat_correct,
        "flat_elapsed_seconds": flat_result["elapsed_seconds"],
        "flat_input_tokens": flat_result["input_tokens"],
        "flat_output_tokens": flat_result["output_tokens"],
        "flat_total_tokens": flat_result["total_tokens"],
        "graph_answer": graph_result["answer"],
        "graph_context": graph_result["context"],
        "graph_seed_nodes": ";".join(graph_result.get("seed_nodes", [])),
        "graph_correct": graph_correct,
        "graph_elapsed_seconds": graph_result["elapsed_seconds"],
        "graph_input_tokens": graph_result["input_tokens"],
        "graph_output_tokens": graph_result["output_tokens"],
        "graph_total_tokens": graph_result["total_tokens"],
        "winner": winner,
        "notes": notes,
    }


def run_benchmark(cases: list[dict], flat_rag, graph, top_k: int) -> pd.DataFrame:
    rows = []
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case['id']}")
        flat_result = flat_rag.ask(case["question"], top_k=top_k)
        graph_result = ask_graph_rag(case["question"], graph)
        rows.append(evaluate_case(case, flat_result, graph_result))
    return pd.DataFrame(rows)


def _system_summary(df: pd.DataFrame, system: str) -> dict:
    correct_col = f"{system}_correct"
    elapsed_col = f"{system}_elapsed_seconds"
    input_col = f"{system}_input_tokens"
    output_col = f"{system}_output_tokens"
    total_col = f"{system}_total_tokens"

    elapsed = df[elapsed_col].astype(float).tolist()
    correct = df[correct_col].astype(bool)
    total = len(df)

    def accuracy_for(question_type: str) -> float:
        subset = df[df["question_type"] == question_type]
        if subset.empty:
            return 0.0
        return round(float(subset[correct_col].mean()), 4)

    return {
        "system": system,
        "total_questions": total,
        "correct_answers": int(correct.sum()),
        "accuracy": round(float(correct.mean()), 4) if total else 0.0,
        "average_time_seconds": round(statistics.mean(elapsed), 4) if elapsed else 0.0,
        "median_time_seconds": round(statistics.median(elapsed), 4) if elapsed else 0.0,
        "total_input_tokens": int(df[input_col].sum()),
        "total_output_tokens": int(df[output_col].sum()),
        "total_tokens": int(df[total_col].sum()),
        "abstention_accuracy": accuracy_for("insufficient"),
        "multi_hop_accuracy": accuracy_for("multi_hop"),
        "direct_accuracy": accuracy_for("direct"),
    }


def summarize_results(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([
        _system_summary(df, "flat"),
        _system_summary(df, "graph"),
    ])


def save_query_metrics(summary_df: pd.DataFrame, output_path: Path) -> None:
    metrics = {}
    for _, row in summary_df.iterrows():
        key = "flat_rag" if row["system"] == "flat" else "graph_rag"
        metrics[key] = {
            "question_count": int(row["total_questions"]),
            "average_elapsed_seconds": float(row["average_time_seconds"]),
            "median_elapsed_seconds": float(row["median_time_seconds"]),
            "total_input_tokens": int(row["total_input_tokens"]),
            "total_output_tokens": int(row["total_output_tokens"]),
            "total_tokens": int(row["total_tokens"]),
            "accuracy": float(row["accuracy"]),
        }
    write_json(output_path, metrics)


def ensure_graph_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Build the graph first, for example:\n"
            f"  python -m src.pipeline --extract --max-chunks 20\n"
            f"or for full extraction:\n"
            f"  python -m src.pipeline --extract"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Flat RAG vs GraphRAG.")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N benchmark questions.")
    parser.add_argument("--dry-run", action="store_true", help="Only validate inputs and prerequisites.")
    args = parser.parse_args()

    configure_logging()
    settings = load_settings()
    graph_path = settings.output_dir / "knowledge_graph.graphml"

    cases = load_benchmark_questions()
    if args.limit:
        cases = cases[: args.limit]

    ensure_graph_exists(graph_path)
    print(f"Benchmark questions ready: {len(cases)}")
    print(f"Graph file ready: {graph_path}")

    if args.dry_run:
        print("Dry run complete. No LLM calls were made.")
        return

    flat_rag = load_flat_rag()
    graph = load_graphml(graph_path)

    results_df = run_benchmark(cases, flat_rag, graph, top_k=settings.flat_rag_top_k)
    summary_df = summarize_results(results_df)

    results_path = settings.output_dir / "benchmark_results.csv"
    summary_path = settings.output_dir / "benchmark_summary.csv"
    metrics_path = settings.output_dir / "query_metrics.json"

    results_df.to_csv(results_path, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    save_query_metrics(summary_df, metrics_path)

    print(f"Saved {results_path}")
    print(f"Saved {summary_path}")
    print(f"Saved {metrics_path}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
