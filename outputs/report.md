# Báo Cáo Lab Day 19: GraphRAG Với Tech Company Corpus

## 1. Deliverables

| Yêu cầu trong README | File/kết quả đã tạo |
|---|---|
| 1. Mã nguồn `.py` hoặc `.ipynb` | Source code trong thư mục `src/`: `corpus.py`, `extraction.py`, `normalization.py`, `graph_builder.py`, `graph_query.py`, `flat_rag.py`, `generation.py`, `evaluation.py`, `reporting.py`, `pipeline.py` |
| 2. Ảnh chụp đồ thị tri thức | `outputs/knowledge_graph.png` được vẽ bằng NetworkX + Matplotlib |
| 3. Bảng so sánh 20 câu benchmark giữa Flat RAG và GraphRAG | `outputs/benchmark_results.csv` và bảng tóm tắt `outputs/benchmark_summary.csv` |
| 4. Phân tích chi phí token/time khi xây dựng đồ thị | `outputs/indexing_metrics.json`, `outputs/extraction_metrics.json`, `outputs/query_metrics.json` và mục 8 của report này |

## 2. Dataset

Corpus được lấy từ thư mục `dataset/dataset`, gồm **70 file `.txt`** về thị trường xe điện, hiệu quả tài chính của các công ty EV, hạ tầng sạc, chính sách và sentiment nhà đầu tư.

Quy trình chuẩn bị dữ liệu:

1. Parse mỗi file thành `id`, `query`, `title`, `link`, `snippet`, `text`.
2. Lưu corpus chuẩn vào `data/tech_company_corpus.json`.
3. Chia văn bản dài thành chunk có overlap, lưu vào `data/tech_company_chunks.json`.

Số chunk dùng cho indexing: **831**.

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
- `top_k = 5`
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

LLM sử dụng model: `gpt-4o-mini`.

## 5. Knowledge Graph

Graph được xây bằng NetworkX directed graph.

| Metric | Value |
|---|---:|
| Raw triples | 1589 |
| Normalized triples | 1333 |
| Nodes | 1420 |
| Edges | 1285 |
| Isolated nodes | 0 |

Ảnh đồ thị tri thức:

![Knowledge Graph](knowledge_graph.png)

Top relation trong graph:

- `HAS_MARKET_SHARE`: 192
- `FORECASTS`: 129
- `SUPPORTED_BY_POLICY`: 89
- `DEVELOPS`: 87
- `REPORTS_LOSS`: 74
- `REPORTS_REVENUE`: 68
- `AFFECTED_BY`: 55
- `RAISED_FUNDING`: 54
- `DELIVERED`: 52
- `INVESTS_IN`: 47

## 6. Benchmark 20 Câu

Bộ benchmark gồm:

- 5 câu direct.
- 12 câu multi-hop.
- 3 câu insufficient/context thiếu thông tin.

File benchmark: `data/benchmark_questions.json`.

Kết quả chi tiết được lưu tại `outputs/benchmark_results.csv`.

| question_id | question_type | expected_answer | flat_correct | graph_correct | winner |
| --- | --- | --- | --- | --- | --- |
| q01 | direct | US$511.6 million | Sai | Sai | tie_incorrect |
| q02 | direct | 21,912 electric vehicles | Sai | Sai | tie_incorrect |
| q03 | direct | 33,059 vehicles | Đúng | Đúng | tie_correct |
| q04 | direct | North American market, hydrogen fuel cell trucks, HYLA hydrogen ecosystem, autonomous technologies, vehicle controls... | Sai | Sai | tie_incorrect |
| q05 | direct | 935 public chargers per million population | Đúng | Sai | flat_rag |
| q06 | multi_hop | VinFast | Đúng | Đúng | tie_correct |
| q07 | multi_hop | ZEEKR | Đúng | Đúng | tie_correct |
| q08 | multi_hop | BYD and Tesla | Đúng | Đúng | tie_correct |
| q09 | multi_hop | BYD | Đúng | Đúng | tie_correct |
| q10 | multi_hop | Hyundai-Kia | Sai | Đúng | graph_rag |
| q11 | multi_hop | Strong policy supports, consumer incentives, and greater availability of public and workplace charging | Sai | Sai | tie_incorrect |
| q12 | multi_hop | Polestar | Sai | Đúng | graph_rag |
| q13 | multi_hop | Polestar | Đúng | Đúng | tie_correct |
| q14 | multi_hop | Nikola | Đúng | Đúng | tie_correct |
| q15 | multi_hop | Jolt Energy | Sai | Sai | tie_incorrect |
| q16 | multi_hop | Numbat | Đúng | Sai | flat_rag |
| q17 | multi_hop | About 2.6 million ports in 2022 and 28.0 million by 2030 | Sai | Sai | tie_incorrect |
| q18 | insufficient | Không đủ thông tin trong corpus. | Đúng | Đúng | tie_correct |
| q19 | insufficient | Không đủ thông tin trong corpus. | Đúng | Đúng | tie_correct |
| q20 | insufficient | Không đủ thông tin trong corpus. | Sai | Sai | tie_incorrect |

## 7. Kết Quả So Sánh Flat RAG Và GraphRAG

Tóm tắt benchmark:

| system | total_questions | correct_answers | accuracy | average_time_seconds | total_tokens | multi_hop_accuracy | direct_accuracy | abstention_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat | 20 | 11 | 0.55 | 3.8944 | 150176 | 0.5833 | 0.4 | 0.6667 |
| graph | 20 | 11 | 0.55 | 1.2947 | 36224 | 0.6667 | 0.2 | 0.6667 |

Các case GraphRAG đúng nhưng Flat RAG sai:

- `q10`: Flat RAG trả lời `Hãng đứng thứ hai sau Tesla trong thị trường xe điện Mỹ và chiếm 8% doanh số xe điện là Ford.`, GraphRAG trả lời `Hãng đứng thứ hai sau Tesla trong thị trường xe điện Mỹ và chiếm 8% doanh số xe điện là Hyundai-Kia.`.
- `q12`: Flat RAG trả lời `Công ty kỳ vọng giao khoảng 60,000 xe trong năm 2023 và có trụ sở tại Gothenburg, Sweden là Volvo.`, GraphRAG trả lời `Công ty kỳ vọng giao khoảng 60,000 xe trong năm 2023 và có trụ sở tại Gothenburg, Sweden là Poles...`.

Các case Flat RAG đúng nhưng GraphRAG sai:

- `q05`: Flat RAG đúng, GraphRAG sai hoặc thiếu đường graph phù hợp.
- `q16`: Flat RAG đúng, GraphRAG sai hoặc thiếu đường graph phù hợp.

Nhận xét: trong lần chạy này, Flat RAG và GraphRAG có accuracy tổng bằng nhau, nhưng GraphRAG dùng ít token query hơn đáng kể. GraphRAG tốt hơn ở một số câu multi-hop liên quan thị phần hoặc quan hệ công ty, nhưng vẫn sai khi seed entity không tìm được hoặc graph thiếu đường quan hệ do extraction chưa hoàn hảo.

## 8. Phân Tích Chi Phí Token Và Time

### 8.1 Chi phí xây dựng graph/indexing

| Metric | Value |
|---|---:|
| Documents | 70 |
| Raw triples | 1589 |
| Normalized triples | 1333 |
| Graph nodes | 1420 |
| Graph edges | 1285 |
| Indexing/extraction elapsed seconds | 6120.0267 |
| Extraction input tokens | 2398747 |
| Extraction output tokens | 66505 |
| Extraction total tokens | 2465252 |

### 8.2 Chi phí querying

```json
{
  "flat_rag": {
    "question_count": 20,
    "average_elapsed_seconds": 3.8944,
    "median_elapsed_seconds": 3.7443,
    "total_input_tokens": 149634,
    "total_output_tokens": 542,
    "total_tokens": 150176,
    "accuracy": 0.55
  },
  "graph_rag": {
    "question_count": 20,
    "average_elapsed_seconds": 1.2947,
    "median_elapsed_seconds": 1.3594,
    "total_input_tokens": 35787,
    "total_output_tokens": 437,
    "total_tokens": 36224,
    "accuracy": 0.55
  }
}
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
