from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

from src.config import load_settings
from src.schemas import TripleBatch
from src.utils import configure_logging, estimate_tokens, read_json, write_json

LOGGER = logging.getLogger(__name__)

EXTRACTION_SYSTEM_PROMPT = """You extract knowledge graph triples from an EV industry corpus.

Rules:
- Use only facts explicitly present in the text.
- Return strict JSON with this shape: {"triples": [...]}
- Each triple has: subject, subject_type, relation, object, object_type.
- Relation must be English UPPER_SNAKE_CASE.
- Prefer concise canonical entities, not full sentences.
- Do not infer facts from outside the text.
- If the text has no useful relation, return {"triples": []}.

Allowed entity types:
Company, Person, Product, Technology, Platform, Market, Country, City, Policy,
Metric, Year, Organization, Sector, Other.

Useful relations for this corpus include:
REPORTS_REVENUE, REPORTS_LOSS, REPORTS_GROSS_MARGIN, DELIVERED,
PRODUCES, DEVELOPS, SELLS, OPERATES_IN, HEADQUARTERED_IN, INVESTS_IN,
RAISED_FUNDING, PARTNERS_WITH, COMPETES_WITH, HAS_MARKET_SHARE,
SUPPORTED_BY_POLICY, AFFECTED_BY, REQUIRES_INFRASTRUCTURE,
HAS_CHARGING_PORTS, FORECASTS, LEADS, FOUNDED_IN.
"""


def _client() -> OpenAI:
    settings = load_settings()
    if not settings.has_openai_key:
        raise RuntimeError("OPENAI_API_KEY is missing or still a placeholder in .env")
    return OpenAI(api_key=settings.openai_api_key)


def extract_triples_from_text(text: str, source_id: str, chunk_id: str | None = None) -> tuple[list[dict], dict]:
    settings = load_settings()
    client = _client()
    user_prompt = (
        f"source_id: {source_id}\n"
        f"chunk_id: {chunk_id or ''}\n\n"
        "TEXT:\n"
        f"{text}"
    )
    started = time.perf_counter()
    last_error: Exception | None = None

    for attempt in range(1, 4):
        try:
            response = client.chat.completions.create(
                model=settings.openai_model,
                response_format={"type": "json_object"},
                temperature=0,
                messages=[
                    {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                timeout=60,
            )
            content = response.choices[0].message.content or '{"triples":[]}'
            payload = json.loads(content)
            batch = TripleBatch.model_validate(payload)
            triples = []
            for triple in batch.triples:
                item = triple.model_dump()
                item["source_id"] = source_id
                item["chunk_id"] = chunk_id
                triples.append(item)

            usage = response.usage
            metrics = {
                "document_count": 1,
                "chunk_count": 1 if chunk_id else 0,
                "triple_count": len(triples),
                "elapsed_seconds": round(time.perf_counter() - started, 4),
                "input_tokens": getattr(usage, "prompt_tokens", 0) if usage else estimate_tokens(user_prompt),
                "output_tokens": getattr(usage, "completion_tokens", 0) if usage else estimate_tokens(content),
                "total_tokens": getattr(usage, "total_tokens", 0) if usage else estimate_tokens(user_prompt + content),
            }
            return triples, metrics
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            LOGGER.warning("Extraction failed for %s attempt %s/3: %s", chunk_id or source_id, attempt, exc)
            time.sleep(2 * attempt)

    raise RuntimeError(f"Extraction failed for {chunk_id or source_id}") from last_error


def combine_metrics(metrics: list[dict[str, Any]]) -> dict:
    return {
        "document_count": len({m.get("source_id") for m in metrics if m.get("source_id")}),
        "chunk_count": len(metrics),
        "triple_count": sum(int(m.get("triple_count", 0)) for m in metrics),
        "elapsed_seconds": round(sum(float(m.get("elapsed_seconds", 0.0)) for m in metrics), 4),
        "input_tokens": sum(int(m.get("input_tokens", 0)) for m in metrics),
        "output_tokens": sum(int(m.get("output_tokens", 0)) for m in metrics),
        "total_tokens": sum(int(m.get("total_tokens", 0)) for m in metrics),
    }


def extract_triples_from_chunks(chunks: list[dict], force_rebuild: bool = False) -> tuple[list[dict], dict]:
    settings = load_settings()
    output_path = settings.output_dir / "raw_triples.json"
    metrics_path = settings.output_dir / "extraction_metrics.json"
    partial_path = settings.output_dir / "raw_triples.partial.json"
    partial_metrics_path = settings.output_dir / "extraction_metrics.partial.json"

    if output_path.exists() and not force_rebuild:
        triples = read_json(output_path)
        metrics = read_json(metrics_path) if metrics_path.exists() else {}
        return triples, metrics

    selected_chunks = chunks[: settings.max_extraction_chunks] if settings.max_extraction_chunks else chunks
    all_triples: list[dict] = []
    metrics_rows: list[dict] = []
    completed_chunk_ids: set[str] = set()

    if partial_path.exists() and partial_metrics_path.exists():
        all_triples = read_json(partial_path)
        partial_metrics = read_json(partial_metrics_path)
        metrics_rows = partial_metrics.get("chunks", [])
        completed_chunk_ids = {row["chunk_id"] for row in metrics_rows if row.get("chunk_id")}
        LOGGER.info("Resuming extraction from partial cache with %s completed chunks", len(completed_chunk_ids))

    for chunk in selected_chunks:
        if chunk["id"] in completed_chunk_ids:
            continue
        triples, metrics = extract_triples_from_text(
            chunk["text"],
            source_id=chunk["source_id"],
            chunk_id=chunk["id"],
        )
        metrics["source_id"] = chunk["source_id"]
        metrics["chunk_id"] = chunk["id"]
        all_triples.extend(triples)
        metrics_rows.append(metrics)
        LOGGER.info("Extracted %s triples from %s", len(triples), chunk["id"])
        partial_combined = combine_metrics(metrics_rows)
        write_json(partial_path, all_triples)
        write_json(partial_metrics_path, {"summary": partial_combined, "chunks": metrics_rows})

    combined = combine_metrics(metrics_rows)
    write_json(output_path, all_triples)
    write_json(metrics_path, {"summary": combined, "chunks": metrics_rows})
    if partial_path.exists():
        partial_path.unlink()
    if partial_metrics_path.exists():
        partial_metrics_path.unlink()
    return all_triples, combined


def load_or_extract_from_chunks_file(chunks_path: Path | None = None, force_rebuild: bool = False) -> tuple[list[dict], dict]:
    settings = load_settings()
    path = chunks_path or settings.data_dir / "tech_company_chunks.json"
    chunks = read_json(path)
    return extract_triples_from_chunks(chunks, force_rebuild=force_rebuild)


if __name__ == "__main__":
    configure_logging()
    triples_, metrics_ = load_or_extract_from_chunks_file(force_rebuild=False)
    print(f"triples={len(triples_)} tokens={metrics_.get('total_tokens', 0)}")
