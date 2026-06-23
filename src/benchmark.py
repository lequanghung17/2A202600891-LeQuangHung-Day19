from __future__ import annotations

from src.config import load_settings
from src.utils import read_json, write_json


BENCHMARK_QUESTION_COUNT = 20


def load_benchmark_questions(path=None) -> list[dict]:
    settings = load_settings()
    benchmark_path = path or settings.data_dir / "benchmark_questions.json"
    questions = read_json(benchmark_path)
    validate_benchmark_questions(questions)
    return questions


def validate_benchmark_questions(questions: list[dict]) -> None:
    if len(questions) != BENCHMARK_QUESTION_COUNT:
        raise ValueError(f"Expected {BENCHMARK_QUESTION_COUNT} questions, got {len(questions)}")
    seen_ids: set[str] = set()
    type_counts: dict[str, int] = {}
    for case in questions:
        case_id = case.get("id")
        if not case_id or case_id in seen_ids:
            raise ValueError(f"Invalid or duplicate benchmark id: {case_id}")
        seen_ids.add(case_id)
        for field in ("question", "expected_answer", "required_keywords", "question_type", "hops"):
            if field not in case:
                raise ValueError(f"{case_id} missing field: {field}")
        type_counts[case["question_type"]] = type_counts.get(case["question_type"], 0) + 1

    if type_counts.get("direct", 0) < 5:
        raise ValueError("Benchmark needs at least 5 direct questions.")
    if type_counts.get("multi_hop", 0) < 12:
        raise ValueError("Benchmark needs at least 12 multi_hop questions.")
    if type_counts.get("insufficient", 0) < 3:
        raise ValueError("Benchmark needs at least 3 insufficient questions.")


def copy_default_benchmark() -> None:
    settings = load_settings()
    src_path = settings.data_dir / "benchmark_questions.json"
    questions = read_json(src_path)
    validate_benchmark_questions(questions)
    write_json(src_path, questions)


if __name__ == "__main__":
    loaded = load_benchmark_questions()
    print(f"benchmark_questions={len(loaded)}")
