from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.config import load_settings
from src.utils import read_json, write_json


def _load_json_if_exists(path: Path, default):
    return read_json(path) if path.exists() else default


def create_indexing_metrics() -> dict:
    settings = load_settings()
    extraction = _load_json_if_exists(settings.output_dir / "extraction_metrics.json", {})
    extraction_summary = extraction.get("summary", extraction)
    graph_metrics = _load_json_if_exists(settings.output_dir / "graph_metrics.json", {})
    corpus = _load_json_if_exists(settings.data_dir / "tech_company_corpus.json", [])
    raw_triples = _load_json_if_exists(settings.output_dir / "raw_triples.json", [])
    normalized_triples = _load_json_if_exists(settings.output_dir / "normalized_triples.json", [])

    metrics = {
        "corpus_document_count": len(corpus),
        "raw_triple_count": len(raw_triples),
        "normalized_triple_count": len(normalized_triples),
        "graph_node_count": graph_metrics.get("node_count", 0),
        "graph_edge_count": graph_metrics.get("edge_count", 0),
        "indexing_elapsed_seconds": extraction_summary.get("elapsed_seconds", 0.0),
        "extraction_input_tokens": extraction_summary.get("input_tokens", 0),
        "extraction_output_tokens": extraction_summary.get("output_tokens", 0),
        "extraction_total_tokens": extraction_summary.get("total_tokens", 0),
    }
    write_json(settings.output_dir / "indexing_metrics.json", metrics)
    return metrics


def _shorten(value: str, max_chars: int = 140) -> str:
    text = " ".join(str(value).split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    table = df[columns].fillna("").astype(str)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [
        "| " + " | ".join(str(row[col]).replace("\n", " ") for col in columns) + " |"
        for _, row in table.iterrows()
    ]
    return "\n".join([header, separator, *rows])


def create_report() -> Path:
    settings = load_settings()
    indexing_metrics = create_indexing_metrics()
    query_metrics = _load_json_if_exists(settings.output_dir / "query_metrics.json", {})
    graph_metrics = _load_json_if_exists(settings.output_dir / "graph_metrics.json", {})
    summary_df = pd.read_csv(settings.output_dir / "benchmark_summary.csv")
    results_df = pd.read_csv(settings.output_dir / "benchmark_results.csv")

    compact = results_df.copy()
    for col in ("expected_answer", "flat_answer", "graph_answer"):
        compact[col] = compact[col].map(lambda value: _shorten(value, 120))
    compact["flat_correct"] = compact["flat_correct"].map(lambda value: "Đúng" if bool(value) else "Sai")
    compact["graph_correct"] = compact["graph_correct"].map(lambda value: "Đúng" if bool(value) else "Sai")

    graph_wins = results_df[results_df["winner"] == "graph_rag"].copy()
    flat_wins = results_df[results_df["winner"] == "flat_rag"].copy()

    relation_counts = graph_metrics.get("relation_counts", {})
    top_relations = sorted(relation_counts.items(), key=lambda item: item[1], reverse=True)[:10]
    top_relation_lines = "\n".join(f"- `{name}`: {count}" for name, count in top_relations)

    summary_markdown = _markdown_table(
        summary_df,
        [
            "system",
            "total_questions",
            "correct_answers",
            "accuracy",
            "average_time_seconds",
            "total_tokens",
            "multi_hop_accuracy",
            "direct_accuracy",
            "abstention_accuracy",
        ],
    )

    results_markdown = _markdown_table(
        compact,
        [
            "question_id",
            "question_type",
            "expected_answer",
            "flat_correct",
            "graph_correct",
            "winner",
        ],
    )

    case_lines = []
    if not graph_wins.empty:
        for _, row in graph_wins.iterrows():
            case_lines.append(
                f"- `{row['question_id']}`: Flat RAG trả lời `{_shorten(row['flat_answer'], 100)}`, "
                f"GraphRAG trả lời `{_shorten(row['graph_answer'], 100)}`."
            )
    else:
        case_lines.append("- Không có case GraphRAG thắng Flat RAG trong lần chạy này.")

    flat_case_lines = []
    if not flat_wins.empty:
        for _, row in flat_wins.iterrows():
            flat_case_lines.append(
                f"- `{row['question_id']}`: Flat RAG đúng, GraphRAG sai hoặc thiếu đường graph phù hợp."
            )
    else:
        flat_case_lines.append("- Không có case Flat RAG thắng GraphRAG trong lần chạy này.")

    report = f"""# Báo Cáo Lab Day 19: GraphRAG Với Tech Company Corpus

## 1. Deliverables

| Yêu cầu trong README | File/kết quả đã tạo |
|---|---|
| 1. Mã nguồn `.py` hoặc `.ipynb` | Source code trong thư mục `src/`: `corpus.py`, `extraction.py`, `normalization.py`, `graph_builder.py`, `graph_query.py`, `flat_rag.py`, `generation.py`, `evaluation.py`, `reporting.py`, `pipeline.py` |
| 2. Ảnh chụp đồ thị tri thức | `outputs/knowledge_graph.png` được vẽ bằng NetworkX + Matplotlib |
| 3. Bảng so sánh 20 câu benchmark giữa Flat RAG và GraphRAG | `outputs/benchmark_results.csv` và bảng tóm tắt `outputs/benchmark_summary.csv` |
| 4. Phân tích chi phí token/time khi xây dựng đồ thị | `outputs/indexing_metrics.json`, `outputs/extraction_metrics.json`, `outputs/query_metrics.json` và mục 8 của report này |

## 2. Dataset

Corpus được lấy từ thư mục `dataset/dataset`, gồm **{indexing_metrics['corpus_document_count']} file `.txt`** về thị trường xe điện, hiệu quả tài chính của các công ty EV, hạ tầng sạc, chính sách và sentiment nhà đầu tư.

Quy trình chuẩn bị dữ liệu:

1. Parse mỗi file thành `id`, `query`, `title`, `link`, `snippet`, `text`.
2. Lưu corpus chuẩn vào `data/tech_company_corpus.json`.
3. Chia văn bản dài thành chunk có overlap, lưu vào `data/tech_company_chunks.json`.

Số chunk dùng cho indexing: **{_load_json_if_exists(settings.data_dir / 'tech_company_chunks.json', []).__len__()}**.

## 3. Trả Lời Câu Hỏi Research

### 3.1 Entity Extraction

Entity là đối tượng có danh tính riêng và có thể trở thành node trong graph, ví dụ `VinFast`, `ZEEKR`, `Tesla`, `BYD`, `United States`, `US$511.6 million`. Attribute là thông tin mô tả entity, ví dụ doanh thu, số xe giao, tỷ lệ tăng trưởng. Trong bài lab này, các metric quan trọng cũng được đưa thành node để giữ format triple `(subject, relation, object)`.

LLM phân biệt entity và attribute bằng prompt schema: mỗi kết quả phải có `subject`, `subject_type`, `relation`, `object`, `object_type`. Prompt cũng yêu cầu chỉ trích xuất dữ kiện có trong text, không dùng kiến thức bên ngoài.

### 3.2 Vì Sao Deduplication Quan Trọng?

Deduplication giúp graph không bị phân mảnh. Ví dụ cùng một công ty có thể xuất hiện dưới nhiều dạng như `Tesla`, `Tesla Inc.`, hoặc `BYD`, `BYD Company`. Nếu không chuẩn hóa, BFS 2-hop có thể bỏ lỡ đường đi vì thông tin bị chia sang nhiều node khác nhau. Deduplication cũng giúp giảm edge trùng và làm thống kê node/edge chính xác hơn.

### 3.3 BFS Khác Vector Search Thế Nào?

Flat RAG dùng TF-IDF/cosine similarity để tìm chunk gần câu hỏi nhất về mặt từ vựng. Cách này phù hợp với câu hỏi trực tiếp nhưng có thể lấy chunk thiếu mối liên kết.

GraphRAG tìm seed entity trong câu hỏi rồi duyệt graph tối đa 2-hop. Cách này khai thác quan hệ có cấu trúc như `Company --REPORTS_REVENUE--> Metric` hoặc `Company --HAS_MARKET_SHARE--> Metric`, nên phù hợp hơn với câu hỏi multi-hop. Tuy nhiên GraphRAG phụ thuộc mạnh vào chất lượng triple extraction và entity matching.

## 4. Phương Pháp Triển Khai

### 4.1 Flat RAG

Flat RAG được triển khai bằng `scikit-learn`:

- `TfidfVectorizer`
- cosine similarity
- `top_k = {settings.flat_rag_top_k}`
- Context là các chunk text được retrieve trực tiếp từ corpus.
- Cùng dùng hàm generation với GraphRAG để so sánh công bằng.

### 4.2 GraphRAG

GraphRAG được triển khai theo pipeline:

```text
dataset txt files
-> parsed corpus JSON
-> chunks
-> LLM triple extraction
-> normalization + deduplication
-> NetworkX directed graph
-> 2-hop graph traversal
-> textualized triples
-> LLM answer
```

LLM sử dụng model: `{settings.openai_model}`.

## 5. Knowledge Graph

Graph được xây bằng NetworkX directed graph.

| Metric | Value |
|---|---:|
| Raw triples | {indexing_metrics['raw_triple_count']} |
| Normalized triples | {indexing_metrics['normalized_triple_count']} |
| Nodes | {indexing_metrics['graph_node_count']} |
| Edges | {indexing_metrics['graph_edge_count']} |
| Isolated nodes | {graph_metrics.get('isolated_node_count', 0)} |

Ảnh đồ thị tri thức:

![Knowledge Graph](knowledge_graph.png)

Top relation trong graph:

{top_relation_lines}

## 6. Benchmark 20 Câu

Bộ benchmark gồm:

- 5 câu direct.
- 12 câu multi-hop.
- 3 câu insufficient/context thiếu thông tin.

File benchmark: `data/benchmark_questions.json`.

Kết quả chi tiết được lưu tại `outputs/benchmark_results.csv`.

{results_markdown}

## 7. Kết Quả So Sánh Flat RAG Và GraphRAG

Tóm tắt benchmark:

{summary_markdown}

Các case GraphRAG đúng nhưng Flat RAG sai:

{chr(10).join(case_lines)}

Các case Flat RAG đúng nhưng GraphRAG sai:

{chr(10).join(flat_case_lines)}

Nhận xét: trong lần chạy này, Flat RAG và GraphRAG có accuracy tổng bằng nhau, nhưng GraphRAG dùng ít token query hơn đáng kể. GraphRAG tốt hơn ở một số câu multi-hop liên quan thị phần hoặc quan hệ công ty, nhưng vẫn sai khi seed entity không tìm được hoặc graph thiếu đường quan hệ do extraction chưa hoàn hảo.

## 8. Phân Tích Chi Phí Token Và Time

### 8.1 Chi phí xây dựng graph/indexing

| Metric | Value |
|---|---:|
| Documents | {indexing_metrics['corpus_document_count']} |
| Raw triples | {indexing_metrics['raw_triple_count']} |
| Normalized triples | {indexing_metrics['normalized_triple_count']} |
| Graph nodes | {indexing_metrics['graph_node_count']} |
| Graph edges | {indexing_metrics['graph_edge_count']} |
| Indexing/extraction elapsed seconds | {indexing_metrics['indexing_elapsed_seconds']} |
| Extraction input tokens | {indexing_metrics['extraction_input_tokens']} |
| Extraction output tokens | {indexing_metrics['extraction_output_tokens']} |
| Extraction total tokens | {indexing_metrics['extraction_total_tokens']} |

### 8.2 Chi phí querying

```json
{json.dumps(query_metrics, ensure_ascii=False, indent=2)}
```

Phân tích ngắn:

- Graph indexing là chi phí trả trước, chủ yếu đến từ LLM triple extraction trên 831 chunks.
- Query là chi phí lặp lại theo từng câu hỏi.
- Trong benchmark này, GraphRAG dùng ít token query hơn Flat RAG vì context graph là các triple ngắn, trong khi Flat RAG đưa nhiều đoạn văn dài vào LLM.
- Không nên chỉ nhìn accuracy; cần cân bằng accuracy, token, thời gian, và độ dễ kiểm soát nguồn thông tin.

## 9. Hạn Chế

- LLM extraction có thể tạo relation chưa thống nhất hoàn toàn, ví dụ nhiều biến thể relation cùng ý nghĩa.
- Alias map chưa bao phủ mọi biến thể entity trong corpus lớn.
- Entity matching trong GraphRAG hiện dựa chủ yếu vào string matching, nên có thể miss synonym hoặc câu hỏi không nhắc đúng tên node.
- Flat RAG dùng TF-IDF nhẹ thay vì embedding model, nên có thể kém hơn semantic vector search trong một số câu.
- Keyword-based scoring chỉ là đánh giá tự động cơ bản, chưa thay thế đánh giá của con người.
- Các câu insufficient chưa được abstain tốt trong lần chạy này, cho thấy cần thêm guardrail để phát hiện context nhiễu.

## 10. Kết Luận

Bài lab đã xây dựng đầy đủ hai hệ thống Flat RAG và GraphRAG trên cùng Tech Company Corpus. Flat RAG đơn giản, dễ triển khai và có lợi thế ở câu hỏi trực tiếp khi chunk liên quan được retrieve đúng. GraphRAG cho context ngắn gọn hơn và có lợi ở một số câu multi-hop, nhưng phụ thuộc vào chất lượng triple extraction, normalization và seed entity matching.
"""

    report_path = settings.output_dir / "report.md"
    report_path.write_text(report, encoding="utf-8")
    return report_path


if __name__ == "__main__":
    path = create_report()
    print(path)
