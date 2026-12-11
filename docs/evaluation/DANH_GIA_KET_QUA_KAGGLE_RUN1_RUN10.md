# Đánh giá kết quả chạy trên Kaggle — Run 1 đến Run 10

**Ngày đánh giá:** 11/12/2026
**Nguồn dữ liệu đánh giá:**
- Output đã lưu của 12 notebook trên tài khoản Kaggle `messi1231`, chạy từ 19/11 đến 11/12/2026. Chỉ tải các file tổng hợp (csv/json kết quả, log); không tải checkpoint, cache feature hay file dự đoán theo từng ca.
- Code trên nhánh `feat/clindistill-run10-extra-photo-data` (6 PR đang mở: #8, #10, #12, #14, #16, #18).
- Prepared release `Data/COde_processed/code_v1` trên máy, để đối chiếu phân bố lớp.

**Phạm vi:** chỉ validation. **Tập test chưa được mở ở bất kỳ run nào** (Run 4 locked test đã được chuẩn bị nhưng chưa chạy).

---

## 1. Kết luận ngắn

1. **Giả thuyết chính của ClinDistill (KD từ Teacher có lâm sàng giúp Student chỉ ảnh) hiện không được ủng hộ.**
   - Teacher chỉ dùng text lâm sàng, không ảnh, đạt macro-F1 **0,810**; Teacher ảnh + lâm sàng đạt **0,821**; Teacher chỉ ảnh đạt **0,629**. Gần như toàn bộ lợi thế của Teacher đa phương thức đến từ text chief complaint, và text này chứa thông tin gần với đáp án.
   - Tất cả 6 biến thể KD trên cohort ảnh chụp cho Student trong khoảng **0,617–0,627**, ngang `student_no_kd` (0,619). Chênh lệch nằm trong dao động giữa các seed.
   - Trên cohort có X-quang (Run 7), KD còn **làm giảm** Student từ 0,573 xuống 0,542, và F1 của Tooth Structure Loss về **0**.
2. **Mô hình chỉ ảnh tốt nhất là `student_mean`** (DINOv3-B, trung bình các ảnh): macro-F1 0,628–0,639 trên 917 ca validation. Attention MIL không tốt hơn trung bình đơn giản.
3. **Hướng X-quang (Run 5–9) có tín hiệu nhưng chưa đủ bằng chứng.** Thêm X-quang tăng rõ F1 lớp Tooth Loss (0,15–0,18 → 0,54–0,56). Nhưng mọi khoảng tin cậy của macro-F1 đều cắt qua 0, và cohort X-quang lệch nặng (66% Malocclusion, chỉ 12 ca Tooth Structure Loss ở validation).
4. **Kỹ thuật chạy rất tốt:** kết quả tái lập chính xác giữa các study và giữa hai loại GPU (L4 và RTX PRO 6000), không có lỗi trong các bản chạy đã lưu, test vẫn khóa, dữ liệu và notebook đều Private.
5. **Rủi ro lớn nhất hiện nay là phương pháp luận:** 9 run liên tiếp cùng chọn thiết kế trên một tập validation nhỏ, đặc biệt nhánh X-quang chỉ có 429 ca. Cần dừng thử thêm biến thể và chuyển sang chốt kết luận (xem file [DANH_GIA_VA_HUONG_NANG_CAP.md](DANH_GIA_VA_HUONG_NANG_CAP.md)).

---

## 2. Bản đồ các lần chạy

| Run | Notebook Kaggle | Ngày | Cohort | Fits | Mục tiêu | Trạng thái |
|---|---|---|---|---:|---|---|
| Pilot | `notebook308b8c1b62` (bank v6) + bản thử 2 epoch | 19/11 | — | 4 | Tạo bank v6, chạy thử | ✅ |
| **1** | `notebook2-120epochs` | 19/11 | Ảnh chụp 4.225/917 | 12 | Visual: 1 ảnh / trung bình / attention, Teacher DINO-L | ✅ **120 epoch, patience 20** |
| 1-eval | `code-03-evaluate` | 20/11 | như trên | — | Đánh giá Run 1 trên validation | ✅ |
| **2** | `notebook2-120epochs-clinical` | 20/11 | Ảnh chụp | 18 | Teacher lâm sàng và các đối chứng | ✅ 30 epoch* |
| **3** | `notebook2-120epochs-transfer` | 20/11 | Ảnh chụp | 45 | KD: không KD / Visual KD / MM KD | ✅ 30 epoch* |
| **4** | `notebook2-120epochs-reliability-kd` | 20/11 | Ảnh chụp | 87 | Toàn bộ 19 hệ thống (`research_controls.json`) | ✅ 30 epoch* |
| 4-test | (chưa có notebook) | — | Ảnh chụp, test 910 | — | Locked test | ⏸ **chưa chạy** |
| **5** | `xray-validation` | 22/11 | Ảnh + X-quang 2.098/429 | 6 | Thêm X-quang (ghép sớm) | ✅ |
| **6** | `run-6-photo-and-radiograph-fusion` | 22/11 | Ảnh + X-quang | 9 | Ghép sớm vs hai nhánh riêng | ✅ |
| **7** | `run07-xray-kd-validation` | 22/11 | Ảnh + X-quang | 27 | KD từ Teacher ảnh + X-quang + lâm sàng | ✅ |
| **8** | `run-8-checkpoint-audit` | 11/12 | Ảnh + X-quang | 9 ckpt | Kiểm tra lại checkpoint Run 7, thử logit adjustment | ✅ (bản `run08-…` trước đó lỗi vì chạy CPU) |
| **9** | `run-9-224-vs-448-pixel-radiographs` | 11/12 | Ảnh + X-quang | 6 | X-quang 224 vs 448 px | ✅ |
| **10** | (chưa có notebook) | — | Ảnh + X-quang | 15 | Học trước bằng ảnh chụp thêm | ⏸ code xong (PR #18), **chưa chạy** |

\* Tên notebook có "120epochs" nhưng chỉ Run 1 dùng 120/20. Phép đổi epoch trong notebook chỉ áp dụng cho `research_visual.json`; Run 2–4 chạy đúng config gốc 30 epoch / patience 8 (đã xác nhận trong `study.json`).

Ba notebook `notebookd9cbb9159b`, `notebookd517149a45`, `notebook3f84c4bb59` là notebook trống mẫu của Kaggle, không có output — có thể xóa.

Thời gian chạy rất ngắn: mỗi notebook 3–15 phút trên L4 (feature đã trích sẵn).

---

## 3. Cohort ảnh chụp (Run 1–4)

Validation: 917 lượt khám — Caries 73, Gingivitis 260, Malocclusion 358, Pulpitis 48, Tooth Loss 35, Tooth Structure Loss 143.

### 3.1. Kết quả đầy đủ Run 4 (19 hệ thống × 3 seed, 30 epoch)

| Nhóm | Hệ thống | Macro-F1 (TB ± SD) | Accuracy |
|---|---|---:|---:|
| **Teacher có text** | `teacher_multimodal` (DINO-L + text + tuổi/giới) | **0,821** ± 0,002 | 0,905 |
| | `teacher_clinical` (**chỉ** text + tuổi/giới, không ảnh) | **0,810** ± 0,004 | 0,895 |
| **Teacher không có text thật** | `teacher_shuffled` (text xáo giữa bệnh nhân) | 0,641 ± 0,004 | 0,815 |
| | `teacher_visual_control` (cùng kiến trúc MM, che lâm sàng) | 0,640 ± 0,014 | 0,825 |
| | `teacher_demographics` (chỉ tuổi/giới) | 0,638 ± 0,004 | 0,813 |
| | `teacher_visual` (DINO-L chỉ ảnh) | 0,629 ± 0,010 | 0,821 |
| **Student DINO-B** | `student_mean` | **0,628** ± 0,007 | 0,803 |
| | `kd_correctness` | 0,627 ± 0,009 | 0,808 |
| | `kd_visual_support` | 0,625 ± 0,004 | 0,812 |
| | `kd_reliability` (đề xuất) | 0,623 ± 0,006 | 0,808 |
| | `kd_confidence` | 0,621 ± 0,012 | 0,804 |
| | `kd_multimodal` (vanilla) | 0,621 ± 0,009 | 0,807 |
| | `student_no_kd` (attention MIL) | 0,619 ± 0,009 | 0,802 |
| | `student_weighted_ce` | 0,618 ± 0,005 | 0,803 |
| | `kd_visual` | 0,617 ± 0,003 | 0,817 |
| | `student_label_smoothing` | 0,612 ± 0,008 | 0,799 |
| | `student_single` (1 ảnh) | 0,590 ± 0,003 | 0,792 |
| **Encoder khác** | `resnet50_mil` | 0,617 ± 0,005 | 0,787 |
| | `swin_b_mil` | 0,596 ± 0,010 | 0,796 |

Các giá trị dùng chung giữa Run 2, 3, 4 (ví dụ `teacher_multimodal` = 0,82121…) **trùng khớp đến từng chữ số** → pipeline tất định.

### 3.2. Đọc kết quả theo câu hỏi nghiên cứu

**RQ1 — Lâm sàng có giúp Teacher?** Có, rất mạnh (+0,19 macro-F1). Nhưng:
- `teacher_clinical` không nhìn ảnh vẫn đạt 0,810, chỉ kém Teacher đa phương thức 0,011. Ảnh gần như không đóng góp thêm khi đã có text.
- Khi xáo text giữa bệnh nhân (`teacher_shuffled`) hoặc chỉ dùng tuổi/giới, điểm rơi về mức Teacher chỉ ảnh. Lợi ích đến từ **nội dung text của chính lượt khám đó**.
- Khớp với kiểm tra độc lập trước đây (14/11): TF-IDF + logistic regression trên chief complaint đạt 0,796. Text chứa ngữ cảnh điều trị ("orthodontic treatment", "implant", "after root canal", "inlay"…), tức là thông tin sau chẩn đoán. Clinical policy vẫn ghi `screened_exploratory`, `temporal_verified: false`.

**RQ2 — KD từ Teacher đa phương thức giúp Student?** Không thấy tác dụng.
- `kd_multimodal` 0,621 vs `student_no_kd` 0,619 vs `kd_visual` 0,617: chênh lệch ≤ 0,004, nhỏ hơn SD giữa seed (0,003–0,012).
- Lý giải hợp lý: thứ Teacher biết thêm nằm trong text, không suy ra được từ ảnh, nên Student không thể học theo.

**RQ3 — Trọng số tin cậy có tốt hơn KD thường?** Không phân biệt được.
- Mọi biến thể trọng số (0,621–0,627) nằm cùng một dải.
- Trọng số `reliability` loại **41% ca Caries** và **52,5% ca Pulpitis** khỏi KD vì Teacher OOF đoán sai các ca đó — tức bỏ KD ở chính các lớp hiếm, khó.
- Phân nhóm Teacher OOF trên train: cả hai đúng 3.314; chỉ MM đúng 452 (10,7%); chỉ Visual đúng 115; cả hai sai 344.

**Lưu ý:** Run 2–4 **chưa được chạy notebook 03**, nên chưa có paired bootstrap CI, per-class F1 và `teacher_strata.json` cho các so sánh KD trên cohort ảnh chụp. Chỉ Run 1 có báo cáo đánh giá đầy đủ.

### 3.3. Run 1 — chi tiết mô hình chỉ ảnh (120 epoch / patience 20)

| Hệ thống | Macro-F1 | Caries | Gingivitis | Malocclusion | Pulpitis | Tooth Loss | Tooth Struct. Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| `student_mean` | **0,639** | 0,49 | 0,90 | 0,93 | 0,40 | 0,36 | 0,76 |
| `teacher_visual` (DINO-L) | 0,635 | 0,52 | 0,89 | 0,94 | 0,39 | 0,30 | 0,77 |
| `student_no_kd` (attention) | 0,612 | 0,46 | 0,86 | 0,94 | 0,43 | 0,30 | 0,68 |
| `student_single` | 0,583 | 0,27 | 0,86 | 0,90 | 0,43 | 0,32 | 0,72 |

- So sánh ghép cặp: attention − mean = **−0,027**, CI 95% [−0,055; +0,005]; attention − 1 ảnh = +0,029, CI [−0,011; +0,067].
- CI bootstrap theo cụm cho một seed: khoảng ±0,05 (ví dụ `student_mean` [0,575; 0,689]).
- **Ba lớp yếu:** Caries, Pulpitis, Tooth Loss (F1 0,30–0,52). Đây là nơi cần cải thiện, và cũng là nơi KD có thể có ý nghĩa nhất.
- DINO-L (Teacher) không tốt hơn DINO-B (Student) khi cùng đóng băng: Teacher "lớn hơn" không mang thêm tri thức thị giác.
- **Epoch:** epoch tốt nhất của mọi lượt chạy nằm trong khoảng 8–19, các lượt dừng ở 28–39 epoch. Giới hạn 120 không được dùng tới. Run 4 (30 epoch) có best epoch ≤ 23. **30 epoch là đủ**; chênh lệch nhỏ giữa Run 1 và Run 4 (ví dụ `student_mean` 0,639 vs 0,628) cho thấy biên độ nhiễu khi đổi lịch huấn luyện khoảng ±0,01.

---

## 4. Cohort ảnh chụp + X-quang (Run 5–10)

### 4.1. Cohort thay đổi bài toán

Chỉ giữ các lượt khám có cả ảnh chụp và X-quang:

| Lớp | Train ảnh chụp → có X-quang | Validation | Test |
|---|---:|---:|---:|
| Caries | 329 → 158 (48%) | 73 → 42 | 76 → 33 |
| Gingivitis | 1.283 → 386 (30%) | 260 → 63 | 274 → 78 |
| Malocclusion | 1.715 → **1.362 (79%)** | 358 → **284** | 364 → 296 |
| Pulpitis | 200 → 82 (41%) | 48 → **14** | 41 → 12 |
| Tooth Loss | 144 → 67 (47%) | 35 → **14** | 34 → 10 |
| Tooth Structure Loss | 554 → **43 (8%)** | 143 → **12** | 121 → **4** |
| **Tổng** | 4.225 → 2.098 | 917 → 429 (260 nhóm) | 910 → 433 |

Hệ quả:
- Cohort X-quang **66% là Malocclusion** — chủ yếu bệnh nhân chỉnh nha. Kết quả không so được với cohort ảnh chụp (Run 1–4).
- Macro-F1 bị chi phối bởi 3 lớp chỉ có 12–14 ca: đoán đúng thêm 1 ca Tooth Structure Loss làm recall lớp đó đổi 8 điểm phần trăm.
- Tập test của cohort này chỉ có **4 ca Tooth Structure Loss** — không đủ để báo cáo lớp này.
- Việc có X-quang hay không **tự nó đã liên quan mạnh tới nhãn** (79% ca Malocclusion có X-quang, so với 8% ca Tooth Structure Loss). Trong cohort ghép thì mọi ca đều có X-quang nên không thành shortcut, nhưng phạm vi kết luận bị thu hẹp tương ứng.

### 4.2. Kết quả Run 5–9 (validation 429 ca, 3 seed)

| Run | So sánh | Kết quả (macro-F1) | Chênh lệch, CI 95% ghép cặp theo nhóm |
|---|---|---|---|
| 5 | Ảnh chụp (Mean MIL) vs + X-quang ghép sớm | 0,496 → 0,557 | **+0,062** [−0,032; +0,142] |
| 6 | Ghép sớm vs hai nhánh riêng | 0,557 → **0,573** | +0,016 [−0,016; +0,047] |
| 6 | Hai nhánh: che X-quang vs có X-quang | 0,499 → 0,573 | +0,074 [−0,027; +0,164] |
| 7 | CE vs KD vanilla | 0,573 → 0,542 | **−0,031** [−0,074; +0,012] |
| 7 | CE vs KD correctness | 0,573 → 0,543 | −0,030 [−0,073; +0,010] |
| 8 | Logit adjustment τ=0,5 (CE / vanilla / correctness) | — | −0,008 / −0,006 / −0,006, mọi CI cắt 0 |
| 9 | X-quang 224 vs 448 px | 0,573 → 0,563 | −0,010 [−0,048; +0,017] |
| 10 | Học trước bằng toàn bộ ảnh chụp | — | **chưa chạy** |

F1 theo lớp (trung bình 3 seed):

| Hệ thống | Caries | Gingivitis | Malocclusion | Pulpitis | Tooth Loss | Tooth Struct. Loss |
|---|---:|---:|---:|---:|---:|---:|
| Run 5 ảnh chụp | 0,46 | 0,71 | 0,93 | 0,55 | **0,15** | 0,18 |
| Run 5 + X-quang | 0,42 | 0,79 | 0,93 | 0,57 | **0,56** | 0,08 |
| Run 6 hai nhánh (= Run 7 CE = Run 9 224) | 0,42 | 0,77 | 0,93 | 0,59 | 0,54 | 0,18 |
| Run 7 Teacher (ảnh + X-quang + text) | 0,79 | 0,97 | 0,99 | 0,68 | 0,85 | 0,46 |
| Run 7 KD vanilla | 0,41 | 0,78 | 0,93 | 0,63 | 0,49 | **0,00** |
| Run 7 KD correctness | 0,40 | 0,78 | 0,93 | 0,65 | 0,49 | **0,00** |

### 4.3. Đọc kết quả

- **X-quang giúp đúng lớp Tooth Loss** (0,15 → 0,56): hợp lý về lâm sàng, vì răng mất thấy rõ trên phim. Đây là phát hiện có ý nghĩa nhất của nhánh X-quang, nhưng dựa trên **14 ca** validation.
- **KD làm hại lớp hiếm:** Teacher OOF chỉ đoán đúng **23–30%** ca Tooth Structure Loss trên train (43 ca). Student học theo Teacher và bỏ hẳn lớp này (F1 = 0). Correctness gate không cứu được vì gần như không còn ca nào để học.
- Teacher Run 7 dùng **DINO-B** (cùng encoder với Student), không phải DINO-L, nên không có lợi thế thị giác. Toàn bộ lợi thế (0,790 vs 0,573) lại đến từ text lâm sàng — lặp lại đúng vấn đề của Run 2–4.
- Run 8 tái tạo chính xác confusion matrix của Run 7 trên GPU khác (L4 → RTX PRO 6000): **khả năng tái lập rất tốt**.
- Ảnh chụp đơn thuần trên cohort này đạt best epoch 3–5 (quá khớp nhanh); X-quang 448 px không giúp — có thể vì phim toàn cảnh rất dài bị ép vuông rồi thu nhỏ, và DINOv3 không được huấn luyện trên ảnh X-quang.

---

## 5. Đánh giá phương pháp luận

### 5.1. Điểm tốt

| Mặt | Bằng chứng |
|---|---|
| Tái lập | Giá trị trùng tuyệt đối giữa Run 2/3/4; Run 8 tái tạo confusion matrix trên GPU khác; Run 9 nhánh 224 = Run 7 CE |
| Chống rò rỉ | Split theo nhóm bệnh nhân + ảnh trùng; kiểm tra byte X-quang không trùng giữa train/validation; OOF theo nhóm |
| Kỷ luật test | Test chưa mở ở run nào; tài liệu Run 4 ghi rõ nếu dùng test để đổi thiết kế thì cần holdout mới |
| Đối chứng | Có đủ `teacher_clinical`, `teacher_shuffled`, `teacher_visual_control`, `student_weighted_ce` — chính các đối chứng này giúp kết luận được RQ1 rõ ràng |
| Báo cáo trung thực | Mọi tài liệu RUN ghi "exploratory", CI có điều kiện, pending review |
| An toàn dữ liệu | 8 dataset và 15 notebook trên Kaggle đều Private (đã kiểm tra truy cập ẩn danh: 404/403) |

### 5.2. Vấn đề cần xử lý

| # | Vấn đề | Mức độ | Chi tiết |
|---|---|---|---|
| 1 | **Text lâm sàng gần như là đáp án** | Nghiêm trọng | `teacher_clinical` 0,810 không cần ảnh. Mọi KD từ Teacher có text đều đang chưng cất "đáp án qua text" — Student không thể học. Chưa có phiên bản text đã lọc ngữ cảnh điều trị |
| 2 | **Dùng lại validation để chọn thiết kế liên tục** | Nghiêm trọng | Run 5 → 6 → 7 → 8 → 9 → 10 lần lượt chọn hướng dựa trên cùng 429 ca. Không so sánh nào có CI loại trừ 0. Xác suất "tìm thấy" một cải thiện ngẫu nhiên tăng theo số lần thử |
| 3 | **Cohort X-quang lệch và nhỏ** | Cao | 12–14 ca/lớp cho 3 lớp ở validation, 4 ca Tooth Structure Loss ở test. Macro-F1 dao động mạnh theo vài ca |
| 4 | Chưa chạy notebook 03 cho Run 2–4 | Trung bình | Thiếu CI ghép cặp và per-class F1 cho các so sánh KD chính trên cohort ảnh chụp (917 ca, cohort mạnh hơn) |
| 5 | Chỉ 3 seed, một validation cố định | Trung bình | SD giữa seed 0,003–0,014 cùng cỡ với các chênh lệch cần đo |
| 6 | Cấu hình epoch không đồng nhất | Thấp | Run 1 dùng 120/20, Run 2–4 dùng 30/8; tên notebook "120epochs" gây hiểu nhầm |
| 7 | Teacher Run 7 dùng DINO-B | Thấp | Không phải Teacher "mạnh hơn" về thị giác như thiết kế ban đầu |
| 8 | X-quang xử lý như ảnh thường | Thấp–TB | Resize-pad vuông 224, tối đa 2 phim theo tên file, không phân biệt loại phim; encoder chưa từng thấy X-quang |
| 9 | Quản lý mã nguồn | Thấp | 6 PR xếp chồng (#8 → #18) chưa merge; `main` vẫn ở 0.6.0; Kaggle có 3 notebook trống và 2 bản Run 8 |

---

## 6. Trả lời: "Hiện tại đã như thế nào rồi?"

| Câu hỏi | Trạng thái | Kết luận có thể viết hôm nay |
|---|---|---|
| Ảnh chụp một mình phân loại được đến đâu? | ✅ Đủ dữ liệu | Macro-F1 ~0,63 (validation, exploratory); mean pooling ≥ attention; lớp yếu: Caries, Pulpitis, Tooth Loss |
| Lâm sàng có giúp Teacher? | ✅ Rõ ràng | Có, nhưng do text gần như chứa đáp án (text một mình 0,81) |
| KD từ Teacher lâm sàng có giúp Student? | ✅ Rõ ràng (âm tính) | Không; mọi biến thể ngang không KD trên ảnh chụp, và gây hại trên cohort X-quang |
| Trọng số tin cậy có tốt hơn KD thường? | ✅ Không phân biệt được | Không có khác biệt đo được |
| X-quang có giúp? | ⚠️ Có tín hiệu | Giúp Tooth Loss rõ; macro-F1 tăng nhưng CI cắt 0; cohort nhỏ và lệch |
| Kết quả trên test? | ❌ Chưa có | Test còn khóa |

---

## 7. Phụ lục — cách lấy lại dữ liệu đánh giá

Các file tổng hợp dùng cho báo cáo được lưu tại [`docs/progress-report/data/`](../progress-report/data/) (chỉ số liệu tổng hợp, không có ID ca bệnh).

Lấy lại bằng Kaggle CLI (chỉ file tổng hợp, không tải checkpoint/cache):

```bash
kaggle kernels output messi1231/<tên-notebook> -p <thư-mục> \
  --file-pattern '(\.log$|(mean_std|per_seed|validation_summary|validation_results|paired_comparisons|completed|metrics|per_class|comparisons|teacher_oof_by_class|weight_diagnostics|study)\.(csv|json)$)'
```

Không tải và không chia sẻ `targets.npz`, `oof_diagnostics.csv`, `predictions.csv`, `case_analysis.csv`, checkpoint hay cache feature: các file này chứa ID lượt khám/bệnh nhân hoặc dữ liệu suy ra từ hồ sơ.
