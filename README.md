# Lab Day 19: GraphRAG Với Tech Company Corpus

Project này xây dựng hai hệ thống hỏi đáp trên cùng corpus ngành xe điện:

- Flat RAG: TF-IDF + cosine similarity trên text chunks.
- GraphRAG: LLM trích xuất triples, chuẩn hóa, dựng NetworkX knowledge graph, truy vấn 2-hop.

## Cài Đặt

```powershell
python -m pip install -r requirements.txt
```

## Cấu Hình

Sửa file `.env`:

```env
OPENAI_API_KEY=your_key
OPENAI_MODEL=gpt-4o-mini
GRAPH_MAX_HOPS=2
FLAT_RAG_TOP_K=5
```

## Chạy Pipeline

Chuẩn bị corpus và benchmark, không gọi LLM:

```powershell
.\.venv312\Scripts\python.exe -m src.pipeline
```

Build GraphRAG đầy đủ, có gọi LLM extraction:

```powershell
.\.venv312\Scripts\python.exe -m src.pipeline --extract --force
```

Chạy benchmark 20 câu:

```powershell
.\.venv312\Scripts\python.exe -m src.evaluation
```

Tạo report và metrics:

```powershell
.\.venv312\Scripts\python.exe -m src.reporting
```

## Outputs Chính

- `outputs/knowledge_graph.png`
- `outputs/knowledge_graph.graphml`
- `outputs/raw_triples.json`
- `outputs/normalized_triples.json`
- `outputs/benchmark_results.csv`
- `outputs/benchmark_summary.csv`
- `outputs/indexing_metrics.json`
- `outputs/query_metrics.json`
- `outputs/report.md`

## Kiểm Thử

```powershell
.\.venv312\Scripts\python.exe -m pytest -q
```
