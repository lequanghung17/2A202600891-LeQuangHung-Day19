from __future__ import annotations

import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import load_settings
from src.generation import generate_answer
from src.utils import read_json


class FlatRAG:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=50000,
        )
        self.matrix = self.vectorizer.fit_transform(self._chunk_to_text(chunk) for chunk in chunks)

    @staticmethod
    def _chunk_to_text(chunk: dict) -> str:
        return "\n".join(
            part
            for part in [
                chunk.get("title", ""),
                chunk.get("query", ""),
                chunk.get("text", ""),
            ]
            if part
        )

    def retrieve(self, question: str, top_k: int = 5) -> dict:
        query_vector = self.vectorizer.transform([question])
        scores = cosine_similarity(query_vector, self.matrix).ravel()
        top_indices = scores.argsort()[::-1][:top_k]
        selected = [self.chunks[int(index)] for index in top_indices if scores[int(index)] > 0]
        context_parts = []
        for chunk in selected:
            context_parts.append(
                f"[{chunk['id']} | {chunk.get('title', '')}]\n{chunk['text']}"
            )
        return {
            "documents": [chunk["text"] for chunk in selected],
            "ids": [chunk["id"] for chunk in selected],
            "source_ids": [chunk["source_id"] for chunk in selected],
            "scores": [float(scores[int(index)]) for index in top_indices if scores[int(index)] > 0],
            "context_text": "\n\n---\n\n".join(context_parts),
        }

    def ask(self, question: str, top_k: int = 5) -> dict:
        started = time.perf_counter()
        retrieved = self.retrieve(question, top_k=top_k)
        answer, metrics = generate_answer(question, retrieved["context_text"])
        return {
            "question": question,
            "answer": answer,
            "context": retrieved["context_text"],
            "retrieved_ids": retrieved["ids"],
            "retrieved_source_ids": retrieved["source_ids"],
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "input_tokens": metrics["input_tokens"],
            "output_tokens": metrics["output_tokens"],
            "total_tokens": metrics["total_tokens"],
        }


def build_flat_rag_from_chunks(chunks: list[dict]) -> FlatRAG:
    return FlatRAG(chunks)


def load_flat_rag() -> FlatRAG:
    settings = load_settings()
    chunks = read_json(settings.data_dir / "tech_company_chunks.json")
    return build_flat_rag_from_chunks(chunks)


if __name__ == "__main__":
    settings_ = load_settings()
    rag = load_flat_rag()
    result = rag.retrieve("What did VinFast report for third quarter 2024?", top_k=settings_.flat_rag_top_k)
    print(result["ids"][: settings_.flat_rag_top_k])
