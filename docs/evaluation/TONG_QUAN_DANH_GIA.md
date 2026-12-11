# Tổng quan đánh giá dự án ClinDistill — đang ở đâu, vướng gì, đi tiếp thế nào

> Viết ngày 11/12/2026, sau khi đọc kết quả thật của Run 1–9 trên Kaggle.
> File này để **hiểu bức tranh chung**. Số liệu đầy đủ: [DANH_GIA_KET_QUA_KAGGLE_RUN1_RUN10.md](DANH_GIA_KET_QUA_KAGGLE_RUN1_RUN10.md). Kế hoạch chi tiết: [DANH_GIA_VA_HUONG_NANG_CAP.md](DANH_GIA_VA_HUONG_NANG_CAP.md).
> Mọi con số dưới đây là trên **validation** (tập dùng để chọn mô hình). Tập **test chưa mở**.

---

## 0. Đọc nhanh trong 1 phút

- **Ý tưởng ban đầu:** dạy một mô hình "thầy" (Teacher) nhìn cả ảnh lẫn hồ sơ lâm sàng, rồi để thầy dạy lại cho mô hình "trò" (Student) chỉ nhìn ảnh. Hy vọng trò giỏi hơn nhờ thầy.
- **Kết quả thật:** thầy giỏi hơn hẳn (82 điểm so với 63), nhưng **giỏi nhờ đọc hồ sơ chứ không nhờ nhìn ảnh** — chỉ đọc hồ sơ mà không nhìn ảnh đã được 81 điểm. Vì cái thầy biết thêm không nằm trong ảnh, trò **không học được gì thêm** (mọi cách dạy đều ~62 điểm, bằng trò tự học).
- **Sau đó** dự án chuyển sang thêm ảnh X-quang (Run 5–10). Có tín hiệu tốt ở một bệnh (mất răng), nhưng dữ liệu X-quang quá ít và lệch, chưa có kết luận chắc chắn nào.
- **Vấn đề lớn nhất bây giờ không phải code** (code rất tốt) mà là **cách đặt câu hỏi và cách đánh giá**: hồ sơ lâm sàng có thể chứa đáp án, và tập validation nhỏ bị dùng đi dùng lại để chọn hướng.
- **Nên làm:** dừng thử biến thể mới → hoàn thiện số liệu đã có → kiểm tra lại với hồ sơ đã lọc "đáp án" → đánh giá chặt hơn → mở test một lần → viết khóa luận như một **kết quả âm tính có giải thích**.

---

## 1. Nhắc lại: dự án muốn chứng minh điều gì

```text
                 LÚC HUẤN LUYỆN                              LÚC SỬ DỤNG
   Ảnh răng ──┐
              ├──► TEACHER (ảnh + hồ sơ) ──dạy lại──► STUDENT (chỉ ảnh) ◄── Ảnh răng
   Hồ sơ    ──┘         "thầy"                          "trò"
   (tuổi, giới, lý do đến khám)
```

Ba câu hỏi:

| Câu hỏi | Nói đơn giản | Giả thuyết |
|---|---|---|
| RQ1 | Thầy có hồ sơ có giỏi hơn thầy chỉ nhìn ảnh? | Có |
| RQ2 | Trò học từ thầy có hồ sơ có giỏi hơn trò tự học? | Có |
| RQ3 | Dạy "có chọn lọc" (chỉ dạy những ca thầy chắc chắn và ảnh có dấu hiệu) có tốt hơn dạy đại trà? | Có — đây là đóng góp đề xuất |

Thước đo chính: **Macro-F1** — trung bình điểm của 6 bệnh, bệnh nào cũng quan trọng như nhau (kể cả bệnh hiếm). Thang 0–1; ở đây viết thành "điểm" cho dễ đọc (0,63 = 63 điểm).

---

## 2. Hành trình các lần chạy — kể lại như một câu chuyện

### Giai đoạn 1: Làm đúng câu hỏi ban đầu (Run 1–4, 19–20/11)

**Run 1 — Trò tự học bằng ảnh được bao nhiêu điểm?**
- Thử 3 cách gộp nhiều ảnh của một lượt khám: lấy 1 ảnh, lấy trung bình, dùng "attention" (tự chọn ảnh quan trọng).
- Kết quả: **trung bình đơn giản tốt nhất (~63–64 điểm)**, hơn attention (~61) và 1 ảnh (~58). Thầy chỉ nhìn ảnh (encoder lớn hơn) cũng chỉ ~63 — encoder lớn hơn không giúp.
- Bệnh nhận ra tốt: Malocclusion (sai khớp cắn), Gingivitis (viêm nướu), Tooth Structure Loss. Bệnh yếu: **Caries (sâu răng), Pulpitis (viêm tủy), Tooth Loss (mất răng)** — chỉ 30–50 điểm.

**Run 2 — Hồ sơ lâm sàng giúp thầy đến đâu?** (đây là run quan trọng nhất)

| Thầy | Điểm |
|---|---:|
| Nhìn ảnh + đọc hồ sơ | **82** |
| **Chỉ đọc hồ sơ, không nhìn ảnh** | **81** |
| Nhìn ảnh + hồ sơ bị xáo trộn (hồ sơ của người khác) | 64 |
| Nhìn ảnh + chỉ tuổi/giới | 64 |
| Chỉ nhìn ảnh | 63 |

→ Hồ sơ giúp rất nhiều, **nhưng chỉ đọc hồ sơ đã gần bằng tất cả**. Ảnh gần như không thêm được gì. Và lợi ích đến từ **nội dung câu chữ** của đúng lượt khám đó (xáo trộn là mất).

**Run 3 và Run 4 — Thầy dạy trò thì sao?**
- Thử 6 cách dạy: dạy đại trà, dạy từ thầy chỉ nhìn ảnh, chỉ dạy ca thầy chắc chắn, chỉ dạy ca thầy đoán đúng, chỉ dạy ca ảnh có dấu hiệu, và cách đề xuất (kết hợp cả ba).
- Kết quả: **tất cả nằm trong 61,7–62,7 điểm**, trò tự học được 61,9. Chênh lệch nhỏ hơn mức dao động khi chỉ đổi số ngẫu nhiên (seed).
- Cách đề xuất "có chọn lọc" bỏ không dạy **41% ca sâu răng và 52,5% ca viêm tủy** — đúng những bệnh trò đang yếu nhất.

**Kết luận giai đoạn 1:** cả RQ2 và RQ3 đều **không được ủng hộ**, và Run 2 cho biết lý do.

### Giai đoạn 2: Chuyển sang X-quang (Run 5–10, 22/11–11/12)

Thay vì xử lý vấn đề hồ sơ, dự án thử hướng khác: thêm phim X-quang cho trò.

| Run | Câu hỏi | Trả lời |
|---|---|---|
| 5 | Thêm X-quang có giúp? | 50 → 56 điểm; khoảng tin cậy vẫn có thể là 0 |
| 6 | Xử lý X-quang bằng nhánh riêng có tốt hơn trộn chung? | 56 → 57; chưa chắc |
| 7 | Thầy (ảnh + X-quang + hồ sơ) dạy trò? | Thầy 79 điểm, nhưng **trò bị kéo xuống** 57 → 54; bệnh Tooth Structure Loss về 0 |
| 8 | Kiểm tra lại Run 7 + chỉnh lệch nhãn | Tái tạo đúng kết quả trên GPU khác (tốt); chỉnh lệch nhãn không giúp |
| 9 | X-quang độ phân giải cao hơn (448 vs 224)? | Không giúp (57 → 56) |
| 10 | Học trước bằng nhiều ảnh chụp hơn | **Chưa chạy** |

Điểm sáng duy nhất rõ ràng: **X-quang giúp nhận ra mất răng** (15 → 56 điểm) — hợp lý vì răng mất thấy rõ trên phim. Nhưng con số này dựa trên **14 ca**.

Lưu ý: các con số X-quang **không so được** với Run 1–4, vì chỉ dùng các lượt khám có X-quang — một nhóm bệnh nhân khác hẳn (xem vấn đề 5).

---

## 3. Hiện trạng: biết chắc gì, có tín hiệu gì, chưa biết gì

| Mức độ | Nội dung |
|---|---|
| ✅ **Biết chắc** (nhiều đối chứng, nhất quán) | Hồ sơ lâm sàng làm thầy mạnh hơn hẳn, nhưng gần như do câu chữ hồ sơ — đọc hồ sơ một mình đã đạt 81 điểm |
| ✅ **Biết chắc** | Dạy trò từ thầy có hồ sơ không giúp trò chỉ nhìn ảnh, ở mọi cách dạy đã thử |
| ✅ **Biết chắc** | Trung bình đơn giản các ảnh ≥ attention; trò chỉ nhìn ảnh ~62–64 điểm |
| ✅ **Biết chắc** | Pipeline tái lập hoàn hảo; test chưa bị nhìn trộm |
| ⚠️ **Có tín hiệu** | X-quang giúp nhận ra mất răng |
| ⚠️ **Có tín hiệu** | KD có thể **có hại** cho bệnh hiếm khi thầy đoán sai nhiều |
| ❓ **Chưa biết** | Nếu lọc bỏ phần "đáp án" trong hồ sơ, thầy còn giỏi hơn không? (đây là câu hỏi cần trả lời tiếp) |
| ❓ **Chưa biết** | Điểm trên test (tập chưa từng dùng) |
| ❓ **Chưa biết** | Các so sánh KD trên nhóm ảnh chụp có khoảng tin cậy bao nhiêu (chưa chạy bước đánh giá) |

---

## 4. Các vấn đề — là gì, vì sao nguy hiểm, sửa thế nào

### Vấn đề 1 — Hồ sơ lâm sàng "lộ đề" *(nghiêm trọng nhất)*

**Là gì:** câu "lý do đến khám" (chief complaint) trong CODe thường chứa thông tin về **điều trị đã/đang diễn ra**: "đang chỉnh nha", "đeo hàm duy trì", "sau khi trồng implant", "sau chữa tủy", "gắn inlay"… Những câu này gần như nói ra bệnh.

**Ví dụ dễ hiểu:** giống như cho học sinh làm bài thi có kèm tờ ghi chú của giáo viên chấm bài. Học sinh đó điểm cao, nhưng không phải vì giỏi môn.

**Bằng chứng:**
- Mô hình chỉ đọc hồ sơ: 81 điểm (Run 2). Một mô hình đếm từ đơn giản (TF-IDF) cũng được 80 (kiểm tra ngày 14/11).
- Hồ sơ của người khác (xáo trộn) → mất hết lợi ích.
- Bộ lọc từ khóa hiện tại chỉ chặn tên 6 bệnh, loại được 0,5% hồ sơ.

**Vì sao nguy hiểm:**
- Câu hỏi RQ1 nói về thông tin **có trước khi chẩn đoán**. Nếu hồ sơ ghi sau khi đã chẩn đoán/điều trị thì thí nghiệm không còn trả lời RQ1.
- Hội đồng sẽ hỏi ngay: "Teacher giỏi vì kết hợp ảnh và lâm sàng, hay vì đọc được đáp án?"

**Sửa thế nào:**
1. Lọc các câu mang ngữ cảnh điều trị, **có ghi lại quy tắc**, báo cáo bao nhiêu % bị lọc theo từng bệnh.
2. Hoặc chỉ dùng **lượt khám đầu tiên** của mỗi bệnh nhân (ít tái khám trong liệu trình hơn).
3. Chạy lại riêng phần thầy (Run 2, ~6 phút) với hồ sơ đã lọc.
4. Nhờ người có chuyên môn nha khoa xem 50–100 câu mẫu để xác nhận cách lọc.

### Vấn đề 2 — Thầy biết thêm, nhưng thứ thầy biết thêm không nằm trong ảnh

**Là gì:** KD chỉ có tác dụng khi thầy biết điều mà trò **có thể tự nhìn ra từ ảnh nếu được chỉ**. Ở đây thầy giỏi hơn nhờ đọc chữ.

**Ví dụ:** thầy đoán đúng "sai khớp cắn" vì hồ sơ ghi "đang chỉnh nha". Trò nhìn ảnh không thấy dòng chữ đó, nên bảo trò "hãy tự tin như thầy ở ca này" không giúp trò học được dấu hiệu nào trên ảnh.

**Bằng chứng:** 6 cách dạy cho 61,7–62,7 điểm, trò tự học 61,9.

**Ý nghĩa:** đây không phải lỗi code mà là **giới hạn của chính ý tưởng** khi thông tin đặc quyền không quan sát được từ ảnh. Giải thích được điều này bằng số liệu **chính là một đóng góp** của khóa luận.

**Sửa thế nào:** không sửa bằng cách thêm biến thể KD. Chỉ có ý nghĩa thử lại KD sau khi Vấn đề 1 đã được xử lý và thầy (với hồ sơ sạch) vẫn giỏi hơn thầy chỉ nhìn ảnh.

### Vấn đề 3 — Cách dạy "có chọn lọc" bỏ đúng những ca cần học

**Là gì:** công thức đề xuất chỉ dạy ca mà thầy đoán đúng, chắc chắn, và ảnh có dấu hiệu. Nhưng thầy đoán sai nhiều nhất chính ở bệnh hiếm, khó.

**Bằng chứng:**
- Run 4: bỏ 41% ca sâu răng, 52,5% ca viêm tủy.
- Run 7 (X-quang): thầy chỉ đoán đúng 23–30% ca Tooth Structure Loss → trò được dạy theo và **bỏ hẳn bệnh này** (0 điểm).

**Sửa thế nào:** nếu sau này thử lại KD, cần giữ tín hiệu học cho bệnh hiếm: cân bằng theo lớp, không gạt hẳn ca thầy sai mà giảm trọng số mềm, hoặc chỉ dùng KD cho bệnh mà thầy đủ tin cậy.

### Vấn đề 4 — Dùng đi dùng lại một tập validation để chọn hướng *(nghiêm trọng)*

**Là gì:** từ Run 5 đến Run 10, mỗi run chọn hướng tiếp theo dựa trên **cùng 429 ca validation**, trong khi **chưa so sánh nào khác 0 một cách chắc chắn** (khoảng tin cậy đều cắt qua 0).

**Ví dụ dễ hiểu:** tung 10 đồng xu, mỗi lần chọn đồng ra mặt ngửa nhiều nhất rồi nói "đồng này tốt hơn". Thử đủ nhiều lần thì kiểu gì cũng tìm được một đồng "tốt hơn" — do may mắn.

**Vì sao nguy hiểm:** kết quả trên validation sẽ ngày càng lạc quan hơn thực tế; khi mở test có thể bị tụt mạnh, và khi đó không còn tập nào sạch để kiểm tra lại.

**Sửa thế nào:**
1. Dừng thêm biến thể.
2. Viết trước danh sách 3–4 so sánh chính sẽ báo cáo.
3. Đánh giá bằng **chia fold nhiều lần** (repeated grouped CV) trên train + validation thay vì một tập cố định; tăng lên 5–10 seed.
4. Mở test **một lần duy nhất** ở cuối.

### Vấn đề 5 — Nhóm X-quang nhỏ và lệch

**Là gì:** chỉ giữ lượt khám có X-quang thì nhóm bệnh nhân thay đổi hẳn:

| Bệnh | Có X-quang (validation) | Ghi chú |
|---|---:|---|
| Malocclusion | 284 / 429 (66%) | Bệnh nhân chỉnh nha thường được chụp phim |
| Gingivitis | 63 | |
| Caries | 42 | |
| Pulpitis | **14** | |
| Tooth Loss | **14** | |
| Tooth Structure Loss | **12** (test chỉ **4**) | 92% ca bệnh này không có X-quang |

**Vì sao nguy hiểm:**
- Với 12 ca, đoán đúng thêm 1 ca làm điểm bệnh đó đổi ~8 điểm → Macro-F1 nhảy lung tung.
- Kết luận chỉ đúng cho "bệnh nhân có chụp phim", phần lớn là chỉnh nha — không phải bệnh nhân nói chung.
- Không so được với Run 1–4.

**Sửa thế nào:** coi X-quang là **phân tích bổ sung**; nếu làm tiếp thì báo cáo theo từng bệnh (Tooth Loss là chính), dùng chia fold nhiều lần, và không kết luận về bệnh có dưới ~20 ca.

### Vấn đề 6 — Chênh lệch cần đo nhỏ hơn độ nhiễu

**Là gì:** khi chỉ đổi seed (số ngẫu nhiên), điểm đã dao động 0,3–1,4 điểm. Khoảng tin cậy cho một mô hình rộng khoảng ±5 điểm. Trong khi các chênh lệch giữa cách dạy chỉ 0,2–1 điểm.

**Sửa thế nào:** nhiều seed hơn, chia fold nhiều lần, và luôn báo cáo kèm khoảng tin cậy; chỉ gọi là "tốt hơn" khi khoảng tin cậy không chứa 0.

### Vấn đề 7 — Lệch khỏi câu hỏi nghiên cứu

**Là gì:** đề tài là "chuyển tri thức lâm sàng sang trò chỉ nhìn ảnh". Nhánh X-quang đang trả lời câu khác: "thêm một loại ảnh có giúp không". Run 7 lại dùng thầy có hồ sơ → lặp lại đúng Vấn đề 1.

**Sửa thế nào:** quyết định rõ khóa luận trả lời câu nào. Khuyến nghị: giữ câu hỏi gốc làm chính, X-quang làm phụ lục.

### Vấn đề 8 — Các việc dở dang về kỹ thuật/quản lý *(nhẹ)*

| Việc | Ảnh hưởng |
|---|---|
| Chưa chạy bước đánh giá (notebook 03) cho Run 2–4 | Thiếu khoảng tin cậy và điểm theo bệnh cho các so sánh KD chính |
| Run 1 chạy 120 epoch, Run 2–4 chạy 30 epoch; tên notebook "120epochs" sai với nội dung | Dễ nhầm khi trích số; thực tế 30 epoch là đủ (mô hình tốt nhất luôn trước epoch 23) |
| 6 PR xếp chồng chưa merge, `main` chưa có code Run 5–10 | Khó trích dẫn đúng phiên bản code |
| 3 notebook trống, 2 bản Run 8 trên Kaggle | Lộn xộn |
| Token Kaggle đã chia sẻ trong hội thoại | **Cần thu hồi** |

---

## 5. Chấm điểm tổng quan (nhận định của người đánh giá)

| Mặt | Đánh giá | Ghi chú |
|---|---|---|
| Kỹ thuật, code, tái lập | ★★★★★ | Tái lập tuyệt đối, kiểm tra checksum, chống rò rỉ giữa các tập, test khóa |
| Xử lý dữ liệu, chia tập | ★★★★☆ | Chia theo nhóm bệnh nhân + ảnh trùng rất tốt; còn chờ chuyên gia rà nhãn và ảnh gần trùng |
| Thiết kế đối chứng | ★★★★☆ | Đối chứng hồ sơ (chỉ hồ sơ, xáo trộn, che) rất tốt — chính nhờ chúng mà phát hiện được Vấn đề 1 |
| Định nghĩa thông tin lâm sàng | ★★☆☆☆ | Hồ sơ chưa được xác nhận là có trước chẩn đoán; thực tế gần như lộ đáp án |
| Thống kê, cách đánh giá | ★★☆☆☆ | Một validation cố định, 3 seed, dùng lại nhiều lần; nhiều khoảng tin cậy cắt 0 |
| Định hướng nghiên cứu | ★★★☆☆ | Câu hỏi gốc đã có câu trả lời; nhánh X-quang đang tản mát |
| Kết quả cho khóa luận | ★★★☆☆ | Đã đủ cho một kết luận âm tính có giải thích; cần thêm bước kiểm tra hồ sơ sạch và test |

**Tóm lại:** phần "làm cho đúng" (engineering) rất mạnh; phần "hỏi cho đúng và đo cho chắc" (research design) cần chỉnh.

---

## 6. Cải thiện ra sao — lộ trình theo thứ tự

```text
 BƯỚC 1 ─ Hoàn thiện số liệu đã có (1–2 ngày)
    │      chạy notebook 03 cho Run 4; đo shortcut "số ảnh"; lập bảng đăng ký các run
    ▼
 BƯỚC 2 ─ Kiểm tra lại với hồ sơ đã lọc "đáp án" (3–5 ngày)
    │      lọc ngữ cảnh điều trị / chỉ lượt khám đầu → chạy lại phần Teacher (~6 phút)
    │
    ├── Thầy (hồ sơ sạch) ≈ thầy chỉ nhìn ảnh ──► Lợi ích cũ hoàn toàn do lộ đề
    │                                             → bỏ qua KD, sang BƯỚC 3
    │
    └── Thầy (hồ sơ sạch) vẫn > thầy chỉ nhìn ảnh ──► Có thông tin hữu ích thật
                                                     → chạy lại KD (45 fits) với hồ sơ sạch
    ▼
 BƯỚC 3 ─ Đánh giá chặt (2–3 ngày)
    │      chốt 3–4 so sánh chính; chia fold nhiều lần; 5–10 seed
    ▼
 BƯỚC 4 ─ Mở test MỘT LẦN cho các mô hình đã chốt (nhóm ảnh chụp, 910 ca)
    ▼
 BƯỚC 5 ─ Viết khóa luận
    │
    └── (nếu còn thời gian) Cải thiện trò chỉ nhìn ảnh:
         cân bằng lớp → ảnh chụp 448 px → LoRA trên DINOv3-B
```

| Bước | Làm gì | Vì sao | Chi phí | Đầu ra |
|---|---|---|---|---|
| 1 | Chạy notebook 03 cho `code_controls_v6` | Có khoảng tin cậy và điểm theo bệnh cho mọi so sánh KD | Vài phút GPU | Bảng kết quả chính cho khóa luận |
| 1 | Baseline "chỉ số ảnh" | Biết mô hình có đang dựa vào số ảnh không | Chạy trên máy | 1 dòng trong bảng |
| 2 | Hồ sơ đã lọc + chạy lại phần Teacher | Trả lời đúng RQ1 | ~6 phút GPU + công lọc | Quyết định có thử lại KD không |
| 3 | Chia fold nhiều lần, nhiều seed | Đủ chắc để kết luận | Vài giờ GPU | Khoảng tin cậy đáng tin |
| 4 | Test một lần | Con số cuối cùng, không bị lạc quan | Vài phút | Kết quả báo cáo chính |
| + | Cân bằng lớp, 448 px, LoRA | Nâng điểm các bệnh yếu | 1–2 tuần | Phần mở rộng |

---

## 7. Những việc nên dừng

- Thêm biến thể KD hoặc công thức trọng số mới trên dữ liệu hiện tại.
- Chạy Run 10 và các biến thể X-quang tiếp theo trước khi có cách đánh giá chặt hơn.
- Dùng thầy có hồ sơ chưa lọc cho bất kỳ thí nghiệm KD mới nào.
- Mở test để "xem thử" — chỉ mở khi đã chốt mọi thứ.

---

## 8. Câu chuyện khóa luận nên kể

> Thông tin lâm sàng làm mô hình thầy mạnh hơn rất nhiều (63 → 82 điểm). Nhưng các thí nghiệm đối chứng cho thấy gần như toàn bộ lợi ích đến từ câu chữ hồ sơ — chỉ đọc hồ sơ đã đạt 81 điểm — và hồ sơ chứa dấu vết của chẩn đoán/điều trị. Vì tri thức này không nằm trong ảnh, sáu cách chuyển tri thức sang mô hình trò chỉ nhìn ảnh đều không cải thiện, và cách dạy có chọn lọc còn bỏ sót bệnh hiếm. [Kết quả với hồ sơ đã lọc: …]. Khóa luận đề xuất một quy trình đối chứng để phát hiện loại rò rỉ này trước khi áp dụng chưng cất tri thức đặc quyền.

Kết quả âm tính **có giải thích bằng số liệu** vẫn là đóng góp: nó cho thấy khi nào phương pháp không dùng được và vì sao.

---

## 9. Thuật ngữ dùng trong file

| Thuật ngữ | Nghĩa |
|---|---|
| Teacher / Student | Mô hình thầy (có thêm thông tin) / mô hình trò (chỉ nhìn ảnh) |
| KD (Knowledge Distillation) | Thầy dạy trò bằng cách cho trò bắt chước xác suất dự đoán của thầy |
| Macro-F1 | Trung bình điểm F1 của 6 bệnh, mỗi bệnh trọng số như nhau |
| Validation / Test | Tập để chọn mô hình / tập để báo cáo cuối, chỉ được dùng một lần |
| Seed | Số khởi tạo ngẫu nhiên; chạy nhiều seed để thấy độ dao động |
| Khoảng tin cậy (CI) 95% | Khoảng mà chênh lệch thật có khả năng nằm trong; chứa 0 nghĩa là chưa chắc có khác biệt |
| Rò rỉ (leakage) / "lộ đề" | Thông tin đáp án lọt vào đầu vào, làm điểm cao giả |
| Cohort | Nhóm lượt khám được dùng trong một thí nghiệm |
| Chia fold nhiều lần (repeated CV) | Chia dữ liệu nhiều cách khác nhau rồi lấy trung bình, đáng tin hơn một lần chia |
| OOF (out-of-fold) | Dự đoán của thầy trên ca mà thầy chưa từng học — dùng để dạy trò |
