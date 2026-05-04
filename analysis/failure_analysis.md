# Failure Analysis — Lab 18: Production RAG

**Nhóm:** [Tên nhóm]  
**Thành viên:** [Trần Văn Tuấn → M1] · [Trần Văn Tuấn → M2] · [Trần Văn Tuấn → M3] · [Lê Đình Việt → M4]

---

## Kết quả RAGAS (Tóm tắt)

| Metric | Naive | Production | Δ |
|--------|-------:|----------:|----:|
| Faithfulness | 1.0000 | 1.0000 | 0.0000 |
| Answer Relevancy | 0.2819 | 0.4566 | +0.1747 |
| Context Precision | 0.9667 | 0.9292 | -0.0375 |
| Context Recall | 1.0000 | 1.0000 | 0.0000 |

## Bottom-5 Failures

### Bottom-5 (concrete)

#### 1.
- **Question:** Mật khẩu đăng nhập hệ thống phải thay đổi bao lâu một lần?
- **Expected:** Mật khẩu đăng nhập hệ thống phải thay đổi mỗi 90 ngày và đáp ứng các yêu cầu: tối thiểu 12 ký tự, bao gồm chữ hoa, chữ thường, số và ký tự đặc biệt.
- **Got:** Mật khẩu đăng nhập hệ thống phải thay đổi mỗi 90 ngày.
- **Worst metric:** answer_relevancy (relevancy=0.3438)
- **Context precision / recall (approx):** 0.216 / 1.0
- **Cây lỗi:** Output sai → Context đúng? Có (recall=1.0) → Context chứa nhiều đoạn không liên quan (precision thấp) → Prompt không bắt buộc trích dẫn/giới hạn nguồn → LLM trả lời ngắn gọn, thiếu chi tiết yêu cầu mật khẩu.
- **Nguyên nhân gốc:** Prompt / cấu hình cho phép LLM trả lời ngắn gọn, bỏ qua các ràng buộc mật khẩu; các đoạn context thừa làm giảm tầm quan trọng các token quan trọng.
- **Khắc phục đề xuất:** Thêm ràng buộc trong prompt: "Chỉ dùng Context; nếu có thông tin chi tiết về yêu cầu mật khẩu thì liệt kê đầy đủ các yêu cầu." Giảm temperature, yêu cầu trả lời ở dạng bullet hoặc 1 câu kèm trích dẫn (citation).

#### 2.
- **Question:** Sự cố P1 khẩn cấp phải xử lý trong bao lâu?
- **Expected:** P1 (Khẩn cấp): Hệ thống sản xuất bị gián đoạn — xử lý trong 1 giờ.
- **Got:** Sự cố P1 (Khẩn cấp) phải được xử lý trong 1 giờ.
- **Worst metric:** answer_relevancy (relevancy=0.4375)
- **Context precision / recall (approx):** 0.110 / 0.9375
- **Cây lỗi:** Output đúng một phần → Context đúng? Hầu như có (recall cao) nhưng precision thấp → LLM trả lời ngắn gọn đúng nhưng thiếu ngôn từ/chi tiết chính xác.
- **Nguyên nhân gốc:** Context chứa nhiều đoạn không liên quan; LLM trả lời đúng nhưng độ tương đồng so với từ ngữ chính xác trong ground-truth thấp.
- **Khắc phục đề xuất:** Yêu cầu LLM trích dẫn câu chính thức từ Context hoặc thêm bước kiểm tra hậu xử lý để đảm bảo chứa các từ khóa bắt buộc (ví dụ '1 giờ').

#### 3.
- **Question:** Lương được trả vào ngày nào hàng tháng?
- **Expected:** Lương cơ bản được trả vào ngày 25 hàng tháng qua chuyển khoản ngân hàng.
- **Got:** Lương được trả vào ngày 25 hàng tháng.
- **Worst metric:** answer_relevancy (relevancy=0.4667)
- **Context precision / recall (approx):** 0.106 / 1.0
- **Cây lỗi:** Context đúng nhưng có nhiễu → LLM trả lời đúng nhưng bỏ chi tiết "qua chuyển khoản ngân hàng".
- **Nguyên nhân gốc:** LLM có xu hướng trả lời ngắn gọn; metric chồng từ chính xác (token-overlap) phạt việc bỏ cụm từ có trong ground-truth.
- **Khắc phục đề xuất:** Bắt buộc LLM đưa phương thức thanh toán nếu có trong Context, hoặc hậu xử lý để phát hiện và bổ sung cụm từ thiếu.

#### 4.
- **Question:** Ngân sách đào tạo cá nhân mỗi năm là bao nhiêu?
- **Expected:** Ngân sách đào tạo cá nhân: 10 triệu VNĐ/năm cho các khóa học chuyên môn.
- **Got:** Ngân sách đào tạo cá nhân mỗi năm là 10 triệu VNĐ.
- **Worst metric:** answer_relevancy (relevancy=0.4667)
- **Context precision / recall (approx):** 0.091 / 1.0
- **Cây lỗi:** Output thiếu cụm bổ nghĩa ("cho các khóa học chuyên môn") → kết quả đo lường cho thấy chỉ chồng một phần.
- **Nguyên nhân gốc:** LLM trả lời ngắn gọn và có thể bỏ cụm bổ nghĩa; context chứa nhiều đoạn không liên quan.
- **Khắc phục đề xuất:** Yêu cầu trong prompt: trả lời ngắn kèm 1 cụm trích dẫn verbatim từ Context; hoặc thực hiện bước trích xuất ngắn từ Context khi kiểu câu trả lời là số/nguyên.

#### 5.
- **Question:** VPN công ty sử dụng giao thức gì?
- **Expected:** VPN sử dụng giao thức WireGuard với mã hóa AES-256.
- **Got:** VPN công ty sử dụng giao thức WireGuard.
- **Worst metric:** answer_relevancy (relevancy=0.5)
- **Context precision / recall (approx):** 0.064 / 1.0
- **Cây lỗi:** Trả lời đúng phần cốt lõi nhưng thiếu chi tiết mã hóa → metric chồng token phạt thiếu chi tiết phụ.
- **Nguyên nhân gốc:** LLM trả về thông tin cốt lõi ngắn gọn; metric đánh giá trừng phạt việc thiếu thuộc tính bổ sung có trong Context.
- **Khắc phục đề xuất:** Với câu hỏi dạng entity, yêu cầu LLM trả về cả câu đầy đủ từ Context hoặc thêm bước trích xuất lấy câu gần nhất chứa entity và thuộc tính.

## Case Study (cho presentation)

**Question chọn phân tích:**
## Case Study (cho presentation)

**Question chọn phân tích:** Mật khẩu đăng nhập hệ thống phải thay đổi bao lâu một lần?

**Error Tree walkthrough:**
1. Output đúng? → Không (bỏ chi tiết ràng buộc mật khẩu như: tối thiểu 12 ký tự, chữ hoa/chữ thường, số, ký tự đặc biệt)
2. Context đúng? → Có (các thông tin cần thiết có trong context; recall ≈ 1.0) nhưng context chứa nhiều đoạn không liên quan (precision thấp)
3. Query rewrite OK? → Có (câu hỏi rõ ràng, không cần viết lại)
4. Fix ở bước: Điều chỉnh `prompt` để bắt buộc trích dẫn và nêu rõ các yêu cầu; lọc/giảm nhiễu context (tăng threshold reranker); thêm bước hậu xử lý kiểm tra presence của từ khóa quan trọng và bổ sung khi cần.

**Nếu có thêm 1 giờ, sẽ optimize:**
- Sửa `prompt` template: thêm dòng hướng dẫn rõ ràng như "Chỉ dùng Context; nếu Context có thông tin chi tiết, liệt kê nguyên văn các yêu cầu. Nếu không có, trả lời ‘Không tìm thấy thông tin.’" và yêu cầu trích dẫn số context.
- Giảm `temperature` xuống 0.0–0.2 và giới hạn `max_tokens` để tránh câu trả lời lan man.
- Tinh chỉnh reranker: giảm số context gửi tới LLM (ví dụ top-3 → top-1) hoặc tăng threshold lọc để cải thiện `context_precision`.
- Thêm bước hậu xử lý (validator): kiểm tra xem câu trả lời có chứa các keyword bắt buộc (ví dụ "12 ký tự", "chữ hoa", "số", "ký tự đặc biệt"); nếu thiếu, tìm câu nguyên văn trong contexts và thêm vào câu trả lời hoặc trả về "Không tìm thấy chi tiết".
