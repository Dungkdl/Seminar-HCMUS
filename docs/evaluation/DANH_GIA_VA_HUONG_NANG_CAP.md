# Đánh giá và hướng mở rộng — cập nhật sau Run 1–10

**Ngày:** 11/12/2026 (thay bản 14/11/2026)
**Dựa trên:** kết quả thật của Run 1–9 trên Kaggle, xem chi tiết ở [DANH_GIA_KET_QUA_KAGGLE_RUN1_RUN10.md](DANH_GIA_KET_QUA_KAGGLE_RUN1_RUN10.md).

---

## 1. Thay đổi so với bản đánh giá 14/11

| Dự đoán ngày 14/11 | Kết quả thật |
|---|---|
| Chief complaint gần như là đáp án (TF-IDF đạt 0,796) | **Xác nhận.** `teacher_clinical` (chỉ text) đạt 0,810; Teacher ảnh + text 0,821; Teacher chỉ ảnh 0,629 |
| KD khó tạo khác biệt đo được với encoder đóng băng | **Xác nhận.** 6 biến thể KD 0,617–0,627, ngang không KD 0,619 |
| Trọng số tin cậy có thể bỏ đúng ca khó | **Xác nhận.** Loại 41% Caries, 52,5% Pulpitis khỏi KD; trên cohort X-quang KD làm F1 Tooth Structure Loss về 0 |
| Số ảnh là shortcut | Chưa kiểm tra trực tiếp; nhóm "1 ảnh" có F1 cao hơn "nhiều ảnh" ở `student_mean` (0,677 vs 0,616, seed 2026 của Run 1) — cần xem lại |
| 30 epoch có thể chưa đủ | Không đúng lo ngại: best epoch ≤ 23 ở mọi lượt; 30/8 là đủ |

**Kết luận chung:** câu hỏi nghiên cứu ban đầu đã có câu trả lời, và câu trả lời là **âm tính có giải thích được**. Đây vẫn là một kết quả khóa luận có giá trị nếu được trình bày đúng. Không nên tiếp tục thêm biến thể KD trên cùng dữ liệu với hy vọng tìm được một số dương.

---

## 2. Đánh giá hướng đi hiện tại (Run 5 → Run 10)

Sau Run 4, dự án chuyển sang X-quang và thử lần lượt: ghép sớm → hai nhánh → KD → logit adjustment → độ phân giải → học trước bằng ảnh chụp (Run 10).

**Ưu điểm:** mỗi run đổi đúng một yếu tố, có đối chứng ghép cặp, code và tài liệu chặt chẽ, tái lập tốt.

**Vấn đề:**
1. **Không run nào cho khác biệt có ý nghĩa thống kê** (mọi CI cắt 0), nhưng run sau vẫn xây trên lựa chọn của run trước. Đây là tìm kiếm tuần tự trên cùng 429 ca validation — càng thử nhiều, càng dễ chọn nhầm một biến thể chỉ tốt do may mắn.
2. **Cohort X-quang quá nhỏ cho các lớp hiếm:** 12–14 ca validation và 4–12 ca test cho Tooth Structure Loss, Tooth Loss, Pulpitis.
3. **Lệch khỏi câu hỏi khóa luận:** nhánh X-quang không còn là "chuyển tri thức lâm sàng sang Student chỉ ảnh", mà là "thêm một phương thức ảnh". Run 7 lại dùng Teacher có text, nên lặp lại đúng vấn đề rò rỉ của Run 2–4.
4. **Run 10** (học trước bằng ảnh chụp) là ý tưởng hợp lý, nhưng giá trị kỳ vọng thấp nếu chỉ đánh giá trên 429 ca với 3 seed.

**Đề xuất:** **tạm dừng mở rộng X-quang**. Giữ Run 5–9 như một phần phân tích bổ sung, không chạy thêm biến thể cho đến khi có kế hoạch đánh giá chặt hơn (mục 4.3).

---

## 3. Ba hướng có thể chọn cho khóa luận

| Hướng | Nội dung | Ưu | Nhược | Khuyến nghị |
|---|---|---|---|---|
| **A. Chốt kết quả âm tính có giải thích** | "KD từ thông tin lâm sàng đặc quyền không giúp Student chỉ ảnh trên CODe, vì thông tin đặc quyền là ngữ cảnh sau chẩn đoán mà ảnh không chứa" | Dữ liệu đã có gần đủ; đóng góp rõ; trung thực | Cần trình bày khéo để không bị xem là "thất bại" | ✅ **Nên làm — là xương sống** |
| **B. Sửa text rồi kiểm tra lại giả thuyết** | Lọc ngữ cảnh điều trị khỏi chief complaint / chỉ dùng lượt khám đầu; xem Teacher còn hơn Teacher ảnh không; nếu còn, chạy lại KD | Kiểm tra đúng giả thuyết LUPI; tăng giá trị khoa học | Có thể Teacher mất hết lợi thế → vẫn âm tính | ✅ **Nên làm — 1–2 run** |
| **C. Cải thiện mô hình chỉ ảnh** | Tăng độ phân giải ảnh chụp, LoRA trên DINOv3-B, xử lý mất cân bằng lớp | Có thể nâng điểm thật; có ích cho triển khai | Không còn trả lời câu hỏi KD | ⚠️ Làm nếu còn thời gian |
| D. Tiếp tục X-quang | Run 10 và các biến thể sau | Có tín hiệu ở Tooth Loss | Cohort nhỏ, lệch; nhiều lần dùng lại validation | ❌ Tạm dừng |

Đề xuất kết hợp: **A + B**, thêm **C** nếu còn thời gian, giữ X-quang làm phụ lục.

---

## 4. Kế hoạch cụ thể

### 4.1. Bước 1 — Hoàn thiện số liệu đã có (1–2 ngày, gần như không tốn GPU)

1. **Chạy notebook 03 cho `code_controls_v6` (Run 4).** Đây là study đầy đủ nhất trên cohort 917 ca. Cần nó để có:
   - CI ghép cặp cho 5 so sánh chính và 10 so sánh ablation, đặc biệt `teacher_multimodal − teacher_clinical`, `kd_multimodal − student_no_kd`, `kd_reliability − kd_multimodal`;
   - F1 theo lớp cho mọi hệ thống;
   - `teacher_strata.json`: Student KD có tốt hơn ở nhóm 452 ca "chỉ Teacher đa phương thức đúng" không.
2. **Đo shortcut số ảnh trên cùng cohort:** một baseline chỉ dùng số ảnh / lượt khám (có thể làm local bằng scikit-learn), và báo cáo kết quả theo nhóm số ảnh cho `student_mean`.
3. **Ghi bảng đăng ký các run** (Run ID → notebook Kaggle → config → commit → kết quả) vào repo, để khóa luận trích dẫn được.

### 4.2. Bước 2 — Kiểm tra lại giả thuyết với text đã lọc (Hướng B, 3–5 ngày)

Mục tiêu: tạo một phiên bản thông tin lâm sàng **thật sự có trước chẩn đoán**, rồi hỏi lại RQ1–RQ2.

1. Xây quy tắc lọc **có ghi chép**, chọn một trong hai hoặc cả hai:
   - **Lọc ngữ cảnh điều trị:** chặn câu/cụm có dấu hiệu điều trị đã diễn ra (ví dụ *after …, follow-up, orthodontic treatment, retainer, implant, extraction, filling, inlay, root canal*). Báo cáo tỷ lệ bị lọc theo lớp.
   - **Chỉ lượt khám đầu của mỗi bệnh nhân** làm cohort chính (giảm tái khám trong liệu trình).
2. Dựng cache text mới (version mới, không sửa cache cũ), chạy lại **chỉ giai đoạn clinical** (18 fits, ~6 phút).
3. Quyết định:

| Kết quả `teacher_clinical` (text đã lọc) | Ý nghĩa | Làm tiếp |
|---|---|---|
| Rơi về ≈ `teacher_demographics` (~0,64) | Toàn bộ lợi thế cũ là rò rỉ | Viết kết luận A, không chạy KD nữa |
| `teacher_multimodal` vẫn > `teacher_visual` rõ (CI loại 0) | Có thông tin trước chẩn đoán hữu ích | Chạy lại transfer (45 fits) với text đã lọc |

4. Nhờ người có chuyên môn nha khoa xem 50–100 câu chief complaint ngẫu nhiên (đã ẩn danh) để xác nhận quy tắc lọc — đây là bằng chứng mạnh nhất cho hội đồng.

### 4.3. Bước 3 — Thống kê chặt hơn trước khi mở test (2–3 ngày)

1. **Đóng băng danh sách so sánh chính** trước khi chạy bất cứ gì thêm (tối đa 3–4 so sánh).
2. **Repeated grouped CV** trên train + validation (ví dụ 5 fold × 3 lần lặp, theo `split_group`) cho các so sánh chính. Head nhỏ nên chi phí thấp. Thay cho việc dùng mãi một tập validation.
3. Tăng lên **5–10 seed** cho các hệ thống chính.
4. Báo cáo F1 theo lớp kèm số ca; không kết luận về lớp có < 20 ca.
5. **Mở test đúng một lần** (quy trình Run 4 locked test đã chuẩn bị sẵn) cho các hệ thống đã chốt trên cohort ảnh chụp 910 ca.

### 4.4. Bước 4 — Cải thiện mô hình chỉ ảnh (Hướng C, tùy thời gian)

Ưu tiên theo chi phí:
1. **Xử lý mất cân bằng lớp** trên cohort ảnh chụp: class-balanced CE hoặc logit adjustment (Run 8 đã có code, nhưng chỉ thử trên cohort X-quang).
2. **Ảnh chụp 448 px** (trích lại feature, đóng băng) — Run 9 chỉ thử độ phân giải cho X-quang.
3. **LoRA trên DINOv3-B** của Student (fine-tune thật, Stage 2). Đây cũng là chỗ KD có cơ hội thể hiện nếu Bước 2 cho Teacher hợp lệ.
4. Giữ `student_mean` làm baseline chính (đang là mô hình chỉ ảnh tốt nhất).

### 4.5. Nếu vẫn muốn làm X-quang

Chỉ làm sau Bước 1–3, và đổi cách đánh giá:
- Báo cáo theo lớp với Tooth Loss là kết quả chính (lớp X-quang giúp rõ nhất), thay vì macro-F1 sáu lớp.
- Dùng repeated grouped CV trên 2.098 + 429 ca thay vì một validation.
- Xử lý X-quang đúng loại ảnh: phân loại phim (toàn cảnh / quanh chóp), cắt ô thay vì ép vuông, cân nhắc encoder đã thấy ảnh y khoa.
- Không dùng Teacher có text lâm sàng cho KD trên nhánh này.

---

## 5. Cách trình bày trong khóa luận

**Tên đề tài có thể giữ**, nhưng thông điệp chính nên là:

> Trên CODe, thông tin lâm sàng làm Teacher mạnh hơn rất nhiều (0,63 → 0,82), nhưng các đối chứng cho thấy gần như toàn bộ lợi ích đến từ text chief complaint — chính text đó đã đạt 0,81 khi không cần ảnh — và có dấu hiệu là ngữ cảnh sau chẩn đoán. Tri thức này không truyền được sang Student chỉ ảnh: sáu biến thể KD, kể cả KD có trọng số tin cậy, không khác Student không KD. [Kết quả Bước 2: với text đã lọc, …]

Cấu trúc chương kết quả gợi ý:
1. Baseline chỉ ảnh: 1 ảnh / mean / attention; DINOv3-B vs L vs ResNet vs Swin.
2. Teacher và các đối chứng lâm sàng → phát hiện rò rỉ.
3. KD: vanilla, các trọng số, weighted CE → kết quả âm tính + phân tích theo nhóm Teacher và theo lớp.
4. (Bước 2) Text đã lọc.
5. Phụ lục: X-quang (Run 5–9) như phân tích khám phá, nêu rõ giới hạn cohort.
6. Test: một lần, cho các hệ thống đã chốt.

Phần đóng góp nên nhấn mạnh: **quy trình kiểm tra rò rỉ thông tin đặc quyền** (đối chứng text-only, shuffled, masked) và **bằng chứng định lượng** về việc vì sao privileged KD thất bại khi thông tin đặc quyền không quan sát được từ ảnh.

---

## 6. Việc kỹ thuật cần làm

| Việc | Ưu tiên |
|---|---|
| Thu hồi token Kaggle đã chia sẻ trong hội thoại và tạo token mới | **Ngay** |
| Gộp 6 PR xếp chồng (#8 → #18) theo thứ tự hoặc gộp thành một PR, để `main` phản ánh code đã chạy | Cao |
| Đổi tên notebook Kaggle cho đúng nội dung (Run 2–4 không phải 120 epoch); xóa 3 notebook trống và bản Run 8 lỗi | Trung bình |
| Thêm bảng đăng ký run vào repo (mục 4.1.3) | Trung bình |
| Thống nhất một cấu hình huấn luyện (30 epoch / patience 8) cho mọi so sánh trong khóa luận; chạy lại Run 1 ở 30/8 nếu dùng làm bảng chính | Thấp (Run 4 đã có các hệ thống của Run 1 ở 30/8) |
| Giữ test khóa cho đến Bước 3.5 | Bắt buộc |
