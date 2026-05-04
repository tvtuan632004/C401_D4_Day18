# Group Report — Lab 18: Production RAG

**Nhóm:** C401_D4_Day18 
**Ngày:** 04/05/2026

## Thành viên & Phân công

| Tên | Module | Hoàn thành | Tests pass |
|-----|--------|-----------|-----------|
| | M1: Chunking | v | 8/8 |
| | M2: Hybrid Search | v | 5/5 |
| | M3: Reranking | v | 5/5 |
| | M4: Evaluation | v | 4/4 |

## Kết quả RAGAS

| Metric | Naive | Production | Δ |
|--------|-------|-----------|---|
| Faithfulness | | | |
| Answer Relevancy | | | |
| Context Precision | | | |
| Context Recall | | | |

## Kết quả RAGAS (Tóm tắt)

| Metric | Naive | Production | Δ |
|--------|-------:|----------:|----:|
| Faithfulness | 1.0000 | 1.0000 | 0.0000 |
| Answer Relevancy | 0.2819 | 0.4566 | +0.1747 |
| Context Precision | 0.9667 | 0.9292 | -0.0375 |
| Context Recall | 1.0000 | 1.0000 | 0.0000 |


## Key Findings

1. **Biggest improvement:**
1. **Biggest improvement:** Tăng mạnh ở **Answer Relevancy** (~+0.175). Điều này cho thấy pipeline production (hybrid search + enrichment + reranker + LLM prompt) cải thiện chất lượng câu trả lời so với baseline naive.
2. **Biggest challenge:** **Context Precision** giảm nhẹ (~-0.0375). Nghĩa là có nhiều thông tin không liên quan hơn trong context được dùng để sinh câu trả lời — cần lọc/ngưỡng reranker hoặc tinh chỉnh metadata filter.
3. **Surprise finding:** **Faithfulness** và **Context Recall** đạt 1.0 cả ở naive và production — tức nguồn context đã bao phủ tốt thông tin cần thiết, nhưng model đôi khi chọn hoặc sinh câu trả lời không khớp (answer relevancy thấp ở naive, được cải thiện ở production).

## Presentation Notes (5 phút)

1. RAGAS scores (naive vs production):
2. Biggest win — module nào, tại sao:
3. Case study — 1 failure, Error Tree walkthrough:
4. Next optimization nếu có thêm 1 giờ:
1. RAGAS scores (naive vs production): production cải thiện rõ rệt ở `answer_relevancy` (0.2819 → 0.4566).
2. Biggest win — module nào, tại sao: `M3: Reranking` + M5 enrichment có đóng góp lớn; reranker giúp chọn context liên quan hơn cho LLM.
3. Case study — 1 failure, Error Tree walkthrough: nhiều lỗi trong báo cáo RAGAS có `worst_metric=answer_relevancy` và chẩn đoán chung là "Answer doesn't match question" → Suggested fix: cải thiện prompt template (ràng buộc định dạng trả lời, giảm temperature, rõ ràng về dựa trên context). Quy trình debug: (1) kiểm tra context được chọn, (2) kiểm tra prompt template, (3) kiểm tra LLM settings/temperature.
4. Next optimization nếu có thêm 1 giờ:
	- Tinh chỉnh prompt: bắt buộc trích dẫn nguồn / trả về câu ngắn, giảm temperature.
	- Tăng threshold cho reranker hoặc giảm số context trước khi gửi tới LLM.
	- Thêm template post-processing (rule-based) để phát hiện trả lời không liên quan và fallback.
