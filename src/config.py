from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    return int(raw)


@dataclass(frozen=True)
class Settings:
    project_root: Path
    dataset_dir: Path
    data_dir: Path
    output_dir: Path
    openai_api_key: str
    openai_model: str
    graph_max_hops: int
    flat_rag_top_k: int
    chunk_size_chars: int
    chunk_overlap_chars: int
    max_extraction_chunks: int | None

    @property
    def has_openai_key(self) -> bool:
        return bool(self.openai_api_key) and not self.openai_api_key.startswith("replace_with")


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    data_dir = PROJECT_ROOT / os.getenv("DATA_DIR", "data")
    output_dir = PROJECT_ROOT / os.getenv("OUTPUT_DIR", "outputs")
    dataset_dir = PROJECT_ROOT / os.getenv("DATASET_DIR", "dataset/dataset")

    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    max_chunks_raw = os.getenv("MAX_EXTRACTION_CHUNKS", "").strip()
    max_chunks = int(max_chunks_raw) if max_chunks_raw else None

    return Settings(
        project_root=PROJECT_ROOT,
        dataset_dir=dataset_dir,
        data_dir=data_dir,
        output_dir=output_dir,
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        graph_max_hops=_env_int("GRAPH_MAX_HOPS", 2),
        flat_rag_top_k=_env_int("FLAT_RAG_TOP_K", 5),
        chunk_size_chars=_env_int("CHUNK_SIZE_CHARS", 6000),
        chunk_overlap_chars=_env_int("CHUNK_OVERLAP_CHARS", 600),
        max_extraction_chunks=max_chunks,
    )
