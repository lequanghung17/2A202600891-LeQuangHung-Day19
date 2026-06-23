from __future__ import annotations

import logging
import re
from pathlib import Path

from src.config import load_settings
from src.utils import configure_logging, read_json, write_json

LOGGER = logging.getLogger(__name__)


def parse_dataset_file(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8", errors="replace").replace("\ufeff", "")
    lines = raw.splitlines()
    metadata = {"query": "", "title": "", "link": "", "snippet": ""}
    full_start = 0

    for index, line in enumerate(lines[:30]):
        stripped = line.strip()
        if stripped.startswith("Query:"):
            metadata["query"] = stripped.removeprefix("Query:").strip()
        elif stripped.startswith("Title:"):
            metadata["title"] = stripped.removeprefix("Title:").strip()
        elif stripped.startswith("Link:"):
            metadata["link"] = stripped.removeprefix("Link:").strip()
        elif stripped.startswith("Snippet:"):
            metadata["snippet"] = stripped.removeprefix("Snippet:").strip()
        elif stripped == "Full Content:":
            full_start = index + 1
            break

    text = "\n".join(lines[full_start:]).strip() if full_start else raw.strip()
    text = normalize_text(text)
    return {
        "id": path.stem,
        **metadata,
        "text": text,
    }


def normalize_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def validate_corpus(documents: list[dict]) -> None:
    if not documents:
        raise ValueError("Corpus is empty.")
    seen_ids: set[str] = set()
    for doc in documents:
        doc_id = str(doc.get("id", "")).strip()
        text = str(doc.get("text", "")).strip()
        if not doc_id:
            raise ValueError("A document is missing id.")
        if doc_id in seen_ids:
            raise ValueError(f"Duplicate document id: {doc_id}")
        if not text:
            raise ValueError(f"Document {doc_id} has empty text.")
        seen_ids.add(doc_id)


def load_corpus(path: Path) -> list[dict]:
    documents = read_json(path)
    validate_corpus(documents)
    return documents


def build_corpus_from_dataset(dataset_dir: Path) -> list[dict]:
    files = sorted(dataset_dir.glob("*.txt"), key=lambda p: natural_sort_key(p.stem))
    if not files:
        raise FileNotFoundError(f"No .txt files found in {dataset_dir}")
    documents = [parse_dataset_file(path) for path in files]
    validate_corpus(documents)
    return documents


def natural_sort_key(value: str) -> list[int | str]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", value)]


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size.")

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(split_long_text(paragraph, chunk_size, overlap))
            continue

        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current.strip())
            prefix = current[-overlap:].strip() if overlap and current else ""
            current = f"{prefix}\n\n{paragraph}".strip() if prefix else paragraph

    if current:
        chunks.append(current.strip())

    return [chunk for chunk in chunks if chunk]


def split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start + chunk_size // 2:
                end = space
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def build_chunks(documents: list[dict], chunk_size: int, overlap: int) -> list[dict]:
    chunks: list[dict] = []
    for doc in documents:
        doc_chunks = chunk_text(doc["text"], chunk_size=chunk_size, overlap=overlap)
        for index, text in enumerate(doc_chunks, start=1):
            chunk_id = f"{doc['id']}_chunk_{index:04d}"
            chunks.append(
                {
                    "id": chunk_id,
                    "source_id": doc["id"],
                    "query": doc.get("query", ""),
                    "title": doc.get("title", ""),
                    "link": doc.get("link", ""),
                    "text": text,
                }
            )
    return chunks


def prepare_corpus_files(force: bool = True) -> tuple[list[dict], list[dict]]:
    settings = load_settings()
    corpus_path = settings.data_dir / "tech_company_corpus.json"
    chunks_path = settings.data_dir / "tech_company_chunks.json"

    if not force and corpus_path.exists() and chunks_path.exists():
        return load_corpus(corpus_path), read_json(chunks_path)

    LOGGER.info("Loading source dataset from %s", settings.dataset_dir)
    documents = build_corpus_from_dataset(settings.dataset_dir)
    chunks = build_chunks(
        documents,
        chunk_size=settings.chunk_size_chars,
        overlap=settings.chunk_overlap_chars,
    )

    write_json(corpus_path, documents)
    write_json(chunks_path, chunks)
    LOGGER.info("Saved %s documents and %s chunks", len(documents), len(chunks))
    return documents, chunks


if __name__ == "__main__":
    configure_logging()
    docs, chunks_ = prepare_corpus_files(force=True)
    print(f"documents={len(docs)} chunks={len(chunks_)}")
