# Individual Reflection — Lab 18

**Tên:** Lê Đình Việt  
**Module phụ trách:** [M4]

---

## 1. Đóng góp kỹ thuật

- **Module đã implement:** `M4_enrichment` (chức năng enrichment cho indexing) và một số sửa compat cho `M3_rerank` / `M4_eval` để đảm bảo pipeline chạy ổn định.

- **Các hàm/class chính đã viết:**
	- `create_chunk_summaries()` — sinh summary ngắn cho mỗi chunk để embed.
	- `apply_enrichment_to_index()` — áp dụng summary/metadata/question-generation vào index.
	- `robust_rerank()` (wrapper trong `src/m3_rerank.py`) — try/except để fallback từ `FlagReranker` sang `CrossEncoder` khi tokenizer không tương thích.
	- `patch_openai_embeddings_shim()` (trong `src/m4_eval.py`) — thêm các phương thức `embed_query`/`embed_documents` nếu thiếu để tương thích với RAGAS.
	- `save_eval_outputs()` (trong `src/pipeline.py`) — lưu `eval_outputs.json` cho phân tích offline.

- **Số tests pass:** Chưa thêm unit tests mới cho các thay đổi; tôi đã chạy pipeline end-to-end (`src/pipeline.py`) và thu được `ragas_report.json`/`eval_outputs.json`.

## 2. Kiến thức học được

- **Khái niệm mới nhất:** Enrichment techniques — 4 kỹ thuật chính để tăng chất lượng retrieval và giảm noise trước khi gửi context đến LLM.

- **Điều bất ngờ nhất:** LLM generate các câu hỏi mà chunk có thể trả lời (index questions cùng chunk)
	

- **Kết nối với bài giảng (slide):** 19 

## 3. Khó khăn & Cách giải quyết

- **Khó khăn lớn nhất:**
	- Tương thích API giữa các thư viện LLM/Tokenizer (ví dụ XLMRobertaTokenizer thiếu `prepare_for_model`) gây crash tại bước rerank.
	- Thay đổi API của thư viện embeddings (OpenAIEmbeddings không còn `embed_query`) làm RAGAS báo lỗi khi chạy đánh giá.
	- Thời gian chờ tải model HuggingFace và chi phí truy vấn LLM khi chạy enrichment/rerank (latency và chi phí) ảnh hưởng đến vòng lặp debug.

- **Cách giải quyết:**
	- Thêm cơ chế fallback/try-except trong `src/m3_rerank.py`: bắt AttributeError từ FlagReranker và dùng `CrossEncoder` làm fallback; chuẩn hóa kiểu trả về (list/float).
	- Thêm shim tương thích trong `src/m4_eval.py` để patch các lớp `OpenAIEmbeddings` thiếu phương thức `embed_query`/`embed_documents`, đồng thời bổ sung fallback tính toán aggregate nếu đối tượng trả về không có `.get()`.
	- Lưu outputs trung gian (`eval_outputs.json`, `ragas_report.json`) để phân tích offline, giúp tái lặp lỗi nhanh mà không cần chạy full pipeline nhiều lần.
	- Sử dụng model nhỏ / cheap cho bước enrichment khi thử nghiệm; chỉ dùng model lớn cho chạy final. Đồng thời giới hạn `max_tokens` và giảm `temperature` khi cần tính nhất quán.

- **Thời gian debug:**
	- Tổng thời gian dự kiến dành cho chẩn đoán và sửa lỗi: ~6 giờ (phân bố: 2h reproduce + log, 2h sửa code + test, 2h chạy pipeline & phân tích kết quả).

## 4. Nếu làm lại

- Sẽ làm khác điều gì:
- Module nào muốn thử tiếp:

- **Sẽ làm khác điều gì:**
	- Thiết kế bộ test tích hợp (integration tests) cho pipeline (chunking → indexing → retrieval → rerank → generate → evaluate) để nhanh chóng phát hiện breaking changes từ thư viện bên ngoài.
	- Thực hiện enrichment offline đầy đủ trước khi thử nghiệm RAG để giảm latency vòng lặp và tránh tải model lớn nhiều lần.
	- Thêm validator nhỏ sau bước generate: so sánh presence các keyword bắt buộc (ví dụ các clause ràng buộc) và flag trả lời thiếu chi tiết để có thể auto-postprocess.
	- Document hoá rõ ràng các fallback patches (shim) và cân nhắc đóng góp patch upstream hoặc hướng dẫn cài đặt dependency version để tránh monkey-patch lâu dài.

- **Module muốn thử tiếp:**
	- `M5_enrichment`: thử kết hợp summary-embedding + metadata extraction và so sánh hiệu năng retrieval/precision.
	- `M3_rerank`: tinh chỉnh threshold và thử cross-encoder lớn hơn/nhỏ hơn để cân bằng quality vs. latency.
	- `M4_eval`: mở rộng pipeline để ghi thêm trace per-question (top-k contexts, reranker scores) phục vụ debugging và presentation.

## 5. Tự đánh giá

| Tiêu chí | Tự chấm (1-5) |
|----------|---------------|
| Hiểu bài giảng | 5 |
| Code quality | 5 |
| Teamwork | 5 |
| Problem solving | 5 |
