# Giải thích toàn bộ dự án ClinDistill trên CODe

> **Lưu ý (11/12/2026):** mục 13–14 viết ngày 19/11, trước khi chạy Run 1–9. Trạng thái và hướng phát triển mới nhất ở [TONG_QUAN_DANH_GIA.md](TONG_QUAN_DANH_GIA.md) và [DANH_GIA_VA_HUONG_NANG_CAP.md](DANH_GIA_VA_HUONG_NANG_CAP.md).

> Tài liệu này giải thích dự án từ đầu đến cuối: dữ liệu là gì, được xử lý ra sao, mô hình học thế nào, đánh giá bằng gì, đang ở đâu và đi tiếp hướng nào.
> Dựa trên code repo `Dungkdl/Seminar-HCMUS` (commit `2db21b6`, package 0.5.1) và prepared release `Data/COde_processed/code_v1` trên máy.
> Phần nhận xét chi tiết và số liệu kiểm tra nằm ở [DANH_GIA_VA_HUONG_NANG_CAP.md](DANH_GIA_VA_HUONG_NANG_CAP.md).

---

## 0. Toàn cảnh trong một trang

**Câu hỏi nghiên cứu:** khi huấn luyện có thêm thông tin lâm sàng (tuổi, giới, lời than phiền của bệnh nhân) nhưng lúc sử dụng thực tế chỉ có **ảnh chụp trong miệng**, liệu có cách nào "chuyển" lợi ích của thông tin lâm sàng sang một mô hình chỉ nhìn ảnh không?

**Cách làm:** huấn luyện một **Teacher** được nhìn cả ảnh lẫn lâm sàng, rồi dùng **Knowledge Distillation (KD)** dạy lại cho một **Student** chỉ nhìn ảnh. Điểm đề xuất: không bắt Student học theo Teacher ở mọi ca, mà **đánh trọng số theo độ tin cậy** — chỉ học mạnh ở những ca Teacher đúng, chắc chắn, và có bằng chứng nhìn thấy được trên ảnh.

```text
                 ┌────────────── HUẤN LUYỆN ──────────────┐      ┌─ SỬ DỤNG ─┐
 CODe gốc        │                                         │      │           │
 (CSV + ảnh) ──► Audit, làm sạch, chia tập theo bệnh nhân   │      │           │
                 │        │                                │      │           │
                 │        ▼                                │      │           │
                 │  Trích feature bằng encoder đóng băng    │      │           │
                 │  (DINOv3 cho ảnh, BGE-M3 cho text)       │      │           │
                 │        │                                │      │           │
                 │        ├──► Visual Teacher  (ảnh)        │      │           │
                 │        ├──► MM Teacher (ảnh + lâm sàng)  │      │           │
                 │        │         │ logits out-of-fold    │      │           │
                 │        │         ▼                       │      │           │
                 │        └──► Student (CHỈ ảnh) ◄── KD có  │      │ Ảnh ──►   │
                 │                         trọng số tin cậy │      │ Student ──► chẩn đoán
                 └─────────────────────────────────────────┘      └───────────┘
```

**Đầu ra mong muốn của khóa luận:**
1. Bảng so sánh có kiểm soát: Student không KD / KD thường / KD có trọng số, cùng các đối chứng.
2. Câu trả lời trung thực cho 3 giả thuyết (mục 1), kể cả khi kết quả âm tính.
3. Một Student chỉ dùng ảnh, xuất ra được để suy luận.

---

## 1. Mục đích và giả thuyết

### 1.1. Vì sao bài toán này có ý nghĩa

- Trong thực tế (khám tầm soát, tư vấn từ xa, ứng dụng điện thoại), thường **chỉ có ảnh**, không có hồ sơ bệnh án đầy đủ.
- Nhưng trong dữ liệu huấn luyện lại **có** hồ sơ. Bỏ phí nó thì tiếc; đưa nó vào mô hình triển khai thì không được vì lúc dùng không có.
- Đây là khung **LUPI — Learning Using Privileged Information** (học với thông tin đặc quyền): thông tin chỉ có lúc train, không có lúc test.

### 1.2. Ba câu hỏi nghiên cứu

| Mã | Câu hỏi | Giả thuyết | So sánh trả lời |
|---|---|---|---|
| **RQ1** | Thông tin lâm sàng có giúp Teacher tốt hơn không? | MM Teacher > Visual Teacher | `teacher_multimodal` vs `teacher_visual` |
| **RQ2** | Student chỉ ảnh có hưởng lợi khi học từ Teacher đa phương thức không? | KD(MM) > KD(Visual) > không KD | `kd_multimodal` vs `kd_visual` vs `student_no_kd` |
| **RQ3** | Đánh trọng số theo độ tin cậy có tốt hơn KD thường không? | KD reliability > KD vanilla / KD confidence | `kd_reliability` vs `kd_multimodal`, `kd_confidence` |

Dự án được viết theo tinh thần **"kết quả nào cũng báo cáo trung thực"**: nếu H2/H3 sai thì phân tích vì sao (ví dụ thông tin lâm sàng là thứ ảnh không thể suy ra), không ép số liệu.

### 1.3. Những gì dự án KHÔNG nhằm tới

- Không phải công cụ chẩn đoán lâm sàng. Mô hình chưa được thẩm định.
- Không dùng X-quang, CBCT (chỉ ảnh chụp trong miệng — photo).
- Không làm MeMoSA hay kiểm định ngoài (external validation) ở giai đoạn này.
- Chưa fine-tune encoder (chỉ Stage 1 — encoder đóng băng, xem mục 5).

---

## 2. Dữ liệu: CODe

### 2.1. Nguồn

CODe (Casangels Oro-dental Dataset), bài *A benchmark multimodal oro-dental dataset for large vision-language models*, Scientific Data 2026. Dữ liệu trên Hugging Face `zirak-ai/COde`, cần ký Data Usage Agreement (bản PDF nằm trong `Baseline/Seminar/COde_HF/`).

Trên máy: `Data/COde-Dataset (1)/complete_dataset.csv` + thư mục `Images/` (gồm `Photographs/` và `Radiographs/`).

### 2.2. Quy mô

| Thành phần | Số lượng |
|---|---:|
| Bệnh nhân | 4.800 |
| Lượt khám (checkup) | 8.775 |
| Ảnh được tham chiếu (photo + X-ray) | 57.994 (đã giải mã và băm, 0 ảnh hỏng) |

### 2.3. Một dòng CSV = một lượt khám

Các cột chính của `complete_dataset.csv`:

| Nhóm | Cột | Dùng trong dự án? |
|---|---|---|
| Định danh | `id`, `checkup_id`, `patient_id`, `checkup_time`, `split` | Chỉ để nối dữ liệu và chia tập, **không** làm đặc trưng |
| Ảnh | `photographs`, `radiographs` (danh sách tên file) | Chỉ `photographs` |
| Nhân khẩu | `age`, `gender` | **Có** — đưa vào Teacher |
| Bệnh sử | `chief_complaint` (lý do đến khám) | **Có** — đưa vào Teacher (sau sàng lọc) |
| | `present_illness`, `past_medical_record` | Chỉ khi đã xác nhận có trước chẩn đoán → hiện **tắt** |
| Khám/kết luận | `examination`, `radiographs_examination`, `diagnosis`, `treatment_plan`, `management`, `remarks`… | **Cấm** — chứa trực tiếp hoặc gián tiếp đáp án |
| Nhãn | `anomalies_en` | Nguồn nhãn |
| Bản tiếng Trung | các cột `*_cn` | Không dùng (protocol chính chỉ tiếng Anh) |

Một lượt khám có **nhiều ảnh** (từ 1 đến hơn 8), nên mỗi mẫu là một **túi ảnh** (bag), không phải một ảnh.

### 2.4. Nhãn: 6 lớp

Nhãn gốc được ánh xạ về 6 lớp (`label_policy.json`):

| Nhãn gốc | → Lớp |
|---|---|
| Dental Caries | Caries (sâu răng) |
| Gingivitis | Gingivitis (viêm nướu) |
| Malocclusion, Class I/II/III Malocclusion | Malocclusion (sai khớp cắn) |
| Pulpitis | Pulpitis (viêm tủy) |
| Tooth Loss | Tooth Loss (mất răng) |
| Tooth Structure Loss | Tooth Structure Loss (mất cấu trúc răng) |

Hai quyết định quan trọng:
- **Không có lớp "khỏe mạnh".** Mọi mẫu đều có một bệnh.
- **Bài toán single-target:** chỉ giữ lượt khám có **đúng một** nhãn trong 6 lớp. Khoảng 9% lượt khám có 2–4 nhãn bị loại khỏi protocol chính. "Một nhãn" nghĩa là *chỉ ghi nhận một*, không chứng minh bệnh nhân chỉ có một bệnh. Nhãn vắng **không** được coi là âm tính.

---

## 3. Bước 1 — Audit và chuẩn bị dữ liệu (notebook 01)

File: `Khóa luận/COde_01_Data_Audit_and_Preparation.ipynb`. Đầu ra là một **prepared release** bất biến: `Data/COde_processed/code_v1/`.

### 3.1. Kiểm tra dữ liệu

- Đọc toàn bộ CSV, kiểm tra cột, giá trị thiếu, ID bất thường.
- Mở và băm SHA-256 **từng ảnh** → phát hiện 0 ảnh thiếu/hỏng, nhưng **11.506 nhóm file trùng nội dung** (cùng ảnh xuất hiện ở nhiều lượt khám / nhiều bệnh nhân).
- Tìm ảnh gần trùng (perceptual hash): 5.257 cặp ứng viên qua các split, 35 bucket quá lớn chưa xét — **đang chờ người rà soát**.

### 3.2. Vì sao không dùng split gốc của CODe

Split train/test gốc có **245 bệnh nhân xuất hiện ở cả hai**. Nếu dùng, mô hình có thể "nhớ" bệnh nhân thay vì học bệnh → điểm test bị thổi phồng. (Baseline Qwen cũng gặp vấn đề này, xem mục 9.)

### 3.3. Chia tập theo `split_group`

- Không chỉ gom theo `patient_id`. Dự án nối các bệnh nhân **dùng chung ảnh trùng** thành một thành phần liên thông gọi là `split_group` (3.753 nhóm).
- Chia nhóm thành train / validation / test (~70/15/15), có phân tầng theo lớp, seed 2026.
- Kết quả: **0** bệnh nhân giao nhau, **0** ảnh trùng byte/pixel giữa các split.

| Split | Lượt khám | Bệnh nhân | Nhóm | Ca single-target dùng được |
|---|---:|---:|---:|---:|
| train | 6.128 | 3.372 | 2.627 | **4.225** |
| validation | 1.285 | 716 | 563 | **917** |
| test | 1.362 | 712 | 563 | **910** (khóa) |

Phân bố lớp ở tập train (lệch mạnh, tỉ lệ ~12:1):

| Caries | Gingivitis | Malocclusion | Pulpitis | Tooth Loss | Tooth Structure Loss |
|---:|---:|---:|---:|---:|---:|
| 329 | 1.283 | 1.715 | 200 | 145 | 554 |

### 3.4. Các file trong prepared release

| File | Nội dung |
|---|---|
| `release.json` | ID release, checksum mọi file, 4 mục review còn treo |
| `student_single_{split}.jsonl` | Mỗi dòng 1 lượt khám: ID, đường dẫn ảnh, nhãn — **không có text lâm sàng** |
| `teacher_context_{split}.jsonl` | Text lâm sàng đã lọc theo whitelist, tuổi, giới — chỉ Teacher đọc |
| `student_multilabel_candidate_*.jsonl` | Dữ liệu cho bài toán đa nhãn sau này (chưa duyệt) |
| `split_assignments.csv`, `split_lock.json` | Bằng chứng chia tập, có fingerprint |
| `label_policy.json` | Ánh xạ nhãn ở mục 2.4 |

Tách file Student và Teacher là có chủ ý: Student **về mặt vật lý** không đọc được thông tin lâm sàng.

### 3.5. Bốn mục còn chờ chuyên gia xác nhận

1. Rà soát ảnh gần trùng qua split.
2. Ánh xạ nhãn và định nghĩa cohort single-target.
3. Độ đầy đủ của nhãn (cho bài toán đa nhãn) — `NOT_APPROVED`.
4. Nội dung và thời điểm ghi nhận thông tin lâm sàng.

Code không bao giờ tự đánh dấu các mục này là đạt; chúng được mang theo vào mọi báo cáo.

---

## 4. Thông tin lâm sàng: dùng gì, chặn gì

Đây là phần dễ sai nhất về mặt khoa học, vì nếu Teacher được nhìn thấy kết luận của bác sĩ thì nó "chép đáp án".

**Đầu vào lâm sàng mặc định** (`clinical_fields: age, gender, chief_complaint`):
- **Tuổi:** hợp lệ 0–120, chia cho 120, kèm cờ "có/không có".
- **Giới:** one-hot nam / nữ / không rõ.
- → 5 số gọi là `demographics`.
- **Chief complaint:** câu tiếng Anh, mã hóa bằng BGE-M3 thành vector 1.024 chiều.
- Cờ `clinical_present` cho biết ca đó có thông tin lâm sàng hay không; nếu không, nhánh text bị tắt.

**Sàng lọc:** một regex chặn **cả trường** nếu chứa chữ như *diagnosis, treatment plan, caries, gingivitis, pulpitis…*. Kết quả được ghi vào `clinical_leakage_audit.csv`.

**Trạng thái:** `clinical_temporal_verified = false` → nhãn `screened_exploratory`. Nghĩa là: đã sàng lọc tự động, **chưa** có ai xác nhận text này được ghi trước khi chẩn đoán.

> ⚠️ Kiểm tra trong file đánh giá cho thấy chief complaint một mình dự đoán được nhãn với macro-F1 ≈ 0,80, vì nó chứa ngữ cảnh điều trị (*"orthodontic treatment", "implant", "after root canal"…*). Regex chỉ chặn 0,5% bản ghi. Đây là vấn đề lớn nhất cần xử lý trước khi kết luận RQ1 (xem mục 11).

---

## 5. Bước 2 — Trích đặc trưng bằng encoder đóng băng (notebook 01, mục 15)

### 5.1. Ý tưởng "Stage 1: frozen features"

Thay vì huấn luyện cả mạng lớn (rất tốn GPU), dự án:
1. Chạy **một lần** các mô hình nền đã huấn luyện sẵn trên mọi ảnh/text → lưu vector đặc trưng.
2. Sau đó chỉ huấn luyện các **lớp nhỏ phía trên** (MIL, fusion, head) trên vector đã lưu.

Ưu điểm: rẻ, nhanh (66 lần huấn luyện có thể chạy trong vài chục phút), dễ lặp. Nhược điểm: mô hình không học được đặc trưng riêng cho răng miệng.

### 5.2. Các encoder

| Vai trò | Mô hình | Đặc trưng mỗi ảnh/text |
|---|---|---|
| Student | DINOv3 ViT-B/16 | 1.536 chiều (CLS 768 ⊕ trung bình patch 768) |
| Teacher (cả 2) | DINOv3 ViT-L/16 | 2.048 chiều (CLS 1.024 ⊕ trung bình patch 1.024) |
| Baseline CNN | ResNet-50 (ImageNet) | 2.048 chiều |
| Baseline Transformer | Swin-B (ImageNet) | 1.024 chiều |
| Text lâm sàng | BGE-M3 | 1.024 chiều (CLS) |

Teacher dùng encoder **lớn hơn** Student (L vs B) — đúng tinh thần KD: thầy mạnh, trò nhẹ.

### 5.3. Tiền xử lý ảnh

- Xoay theo EXIF → RGB → thu nhỏ giữ tỉ lệ, đệm viền đen thành **224×224** → chuẩn hóa.
- Không lật/cắt ngẫu nhiên (tránh mất hoặc đảo vị trí tổn thương). Không augmentation.
- Mỗi lượt khám lấy **tối đa 8 ảnh**, chọn cách đều theo thứ tự tên file — cố định cho mọi mô hình.
- Vector được chuẩn hóa L2, lưu float16 trong `train.npz`, `validation.npz`.

### 5.4. Kết quả đã có

Theo log Kaggle ngày 04/11/2026 (RTX PRO 6000, ~63 phút): đã trích đủ 28.667 ảnh của train + validation, 4.225 + 917 lượt khám, không có text bị cắt. Test **chưa** được trích (đang khóa).

---

## 6. Bước 3 — Kiến trúc mô hình

Tất cả mô hình dùng chung một khung, file `clindistill/research/models.py`.

### 6.1. Gated Attention MIL — gộp nhiều ảnh thành một

Một lượt khám có N ảnh, cần một vector đại diện. MIL (Multiple Instance Learning) học **trọng số chú ý** cho từng ảnh:

```text
ảnh_1 ─► h_1 ─┐
ảnh_2 ─► h_2 ─┼─► điểm a_i = softmax( w · [tanh(V h_i) ⊙ sigmoid(U h_i)] )
  ...         │
ảnh_N ─► h_N ─┘    z = Σ a_i · h_i   (vector của cả lượt khám)
```

- `h_i` = Linear → LayerNorm → GELU của đặc trưng ảnh (rộng 256).
- Ảnh đệm (padding) bị che trước softmax.
- Ảnh nào chứa dấu hiệu bệnh sẽ được kỳ vọng nhận trọng số cao — nhưng **không** được coi là định vị tổn thương.

Hai biến thể đối chứng: `mean` (trung bình đều) và `single` (chỉ ảnh đầu tiên).

### 6.2. Ba loại mô hình

```text
Visual Teacher :  DINO-L ảnh ─► MIL ─► z ─────────────────────────► head ─► 6 logits

MM Teacher     :  DINO-L ảnh ─► MIL ─► z ─┐
                  BGE text ⊕ 5 demo ─► t ─┤ g = sigmoid(W[z,t]) × có_lâm_sàng
                                          └► LayerNorm(z + g·t) ──► head ─► 6 logits

Student        :  DINO-B ảnh ─► MIL ─► z ─────────────────────────► head ─► 6 logits
                  (forward TỪ CHỐI mọi đầu vào lâm sàng)
```

- **Gated fusion**: cổng `g` quyết định mỗi chiều nên lấy bao nhiêu thông tin từ text. Thiếu lâm sàng → `g = 0` → MM Teacher hoạt động như Visual Teacher.
- Student có kiểm tra cứng trong code: truyền `clinical=` vào là báo lỗi.

---

## 7. Bước 4 — Huấn luyện Teacher và tạo nhãn mềm out-of-fold (notebook 02)

### 7.1. Vì sao cần out-of-fold (OOF)

Nếu Teacher dự đoán trên chính các ca nó đã học, nó sẽ đúng gần 100% và quá tự tin → nhãn mềm vô dụng cho Student. Vì vậy:

```text
Train (4.225 ca) chia 5 fold theo split_group (StratifiedGroupKFold)

Fold 1: Teacher học fold 2–5 ─► dự đoán fold 1
Fold 2: Teacher học fold 1,3–5 ─► dự đoán fold 2
...
Fold 5: Teacher học fold 1–4 ─► dự đoán fold 5
           ⇒ mỗi ca train có đúng 1 dự đoán từ một Teacher chưa từng thấy nó
```

Làm cho cả Visual Teacher và MM Teacher → 2 × 5 = 10 lần huấn luyện mỗi seed.

### 7.2. Chọn số epoch

1. Huấn luyện Teacher trên **toàn bộ train**, chọn epoch tốt nhất theo macro-F1 trên **validation**.
2. Các Teacher OOF dùng **cố định số epoch đó**, không nhìn vào fold giữ lại để chọn.

Kết quả lưu ở `_oof/seed_*/targets.npz`: logits Visual, logits MM, các loại trọng số, kèm ID từng ca và checksum.

---

## 8. Bước 5 — Knowledge Distillation và trọng số tin cậy

### 8.1. Loss của Student

```text
L = CE(nhãn thật, Student)  +  λ · w · T² · KL( softmax(Teacher/T) ‖ softmax(Student/T) )
```

- `CE`: học từ nhãn cứng.
- `KL`: học "phân phối niềm tin" của Teacher (ví dụ Teacher nghĩ 70% Caries, 20% Pulpitis — Student học được rằng hai bệnh này giống nhau).
- `T = 4` làm mềm phân phối; `λ = 1`.
- `w`: trọng số từng ca — **đây là chỗ khác nhau giữa các phương pháp**.

### 8.2. Các cách chọn `w`

| Method | Teacher | `w` |
|---|---|---|
| `kd_visual` | Visual | 1 |
| `kd_multimodal` | MM | 1 |
| `kd_confidence` | MM | độ chắc chắn `c = 1 − entropy(p_m)/log 6` |
| `kd_correctness` | MM | 1 nếu MM đoán đúng, 0 nếu sai |
| `kd_visual_support` | MM | `ε + (1−ε)·p_v(y)` |
| **`kd_reliability`** (đề xuất) | MM | **đúng × chắc chắn × có bằng chứng ảnh** |

Công thức đề xuất:

```text
w = 1[MM đoán đúng] × (1 − H(p_m)/log K) × [ε + (1−ε) · p_v(y)]      với ε = 0,1
```

Sau đó `w` được chia cho **trung bình w trên toàn bộ OOF train** (không phải trung bình trong batch), để tổng độ lớn KD tương đương giữa các phương pháp.

### 8.3. Ví dụ bằng số

Giả sử nhãn thật là Caries:

| Ca | MM Teacher | Độ chắc `c` | Visual Teacher `p_v(Caries)` | Hỗ trợ ảnh | `w` thô |
|---|---|---:|---:|---:|---:|
| A | đúng, 80% Caries, còn lại chia đều | 0,54 | 0,9 | 0,91 | **0,49** |
| B | đúng, 80% Caries | 0,54 | 0,3 | 0,37 | **0,20** |
| C | sai | — | — | — | **0** |

Ý nghĩa: ca A (ảnh cũng thấy rõ) học mạnh; ca B (Teacher đúng nhờ text, ảnh thấy mờ) học nhẹ — vì ép Student bắt chước điều nó không thể thấy có thể gây hại; ca C bỏ qua.

> Lưu ý: chính cơ chế này cũng có rủi ro — nó giảm học ở đúng những ca mà thông tin lâm sàng có ích nhất. Vì thế mới cần các đối chứng `kd_correctness`, `kd_visual_support` để tách từng thành phần.

---

## 9. Danh sách thí nghiệm

### 9.1. Profile chính `research.json` — 66 lần huấn luyện

3 seeds (2026, 2027, 2028) × 12 hệ thống = 36, cộng 3 × 10 Teacher OOF = 30.

| Hệ thống | Trả lời câu hỏi gì |
|---|---|
| `teacher_visual` | Mốc: Teacher chỉ ảnh |
| `teacher_multimodal` | RQ1: lâm sàng có giúp không |
| `resnet50_mil`, `swin_b_mil` | Encoder cũ (CNN / Transformer ImageNet) so với DINOv3 |
| `student_no_kd` | Mốc của Student |
| `student_label_smoothing` | KD có hơn "làm mềm nhãn" thông thường không |
| `kd_visual` | KD thường từ thầy chỉ ảnh |
| `kd_multimodal` | RQ2: KD từ thầy đa phương thức |
| `kd_confidence`, `kd_correctness`, `kd_visual_support` | Tách từng thành phần của trọng số |
| `kd_reliability` | RQ3: phương pháp đề xuất |

### 9.2. Profile đối chứng `research_controls.json` — 81 lần

Thêm:
- `student_single`, `student_mean`: MIL chú ý có hơn 1 ảnh / trung bình không.
- `teacher_demographics`: chỉ tuổi + giới.
- `teacher_shuffled`: xáo text lâm sàng giữa các bệnh nhân trong train → nếu vẫn tốt thì lợi ích không đến từ nội dung text.
- `teacher_visual_control`: cùng kiến trúc MM nhưng che hết lâm sàng → tách tác động kiến trúc khỏi tác động dữ liệu.

### 9.3. Siêu tham số chung

AdamW, LR 1e-3, weight decay 1e-4, cosine; batch 32; tối đa 30 epoch, dừng sớm sau 8 epoch không cải thiện; dropout 0,2; clip gradient 5. Không cân bằng lớp. Chọn checkpoint theo macro-F1 validation.

---

## 10. Bước 6 — Đánh giá và xuất mô hình (notebook 03)

### 10.1. Chỉ số

- **Chính:** Macro-F1 ở mức lượt khám (mỗi lớp quan trọng như nhau, phù hợp dữ liệu lệch).
- **Phụ:** Accuracy, F1/precision/recall từng lớp, AUROC, confusion matrix.
- **Hiệu chỉnh xác suất:** Brier, ECE 10 bin.
- **Dự đoán có chọn lọc:** đường risk–coverage, AURC (nếu mô hình được phép "không trả lời" khi không chắc).
- **Theo nhóm:** 1 ảnh / nhiều ảnh, có / không có lâm sàng, và 4 nhóm theo Teacher (cả hai đúng, chỉ MM đúng, chỉ Visual đúng, cả hai sai).

### 10.2. Thống kê

- Trung bình ± độ lệch chuẩn qua 3 seeds.
- **Bootstrap theo cụm `split_group`**: lấy mẫu lại cả nhóm bệnh nhân, không lấy từng ca, để khoảng tin cậy 95% không quá hẹp.
- So sánh cặp (paired bootstrap) cho 5 so sánh chính và 8 so sánh ablation. Chưa hiệu chỉnh đa so sánh → chỉ mang tính mô tả.

### 10.3. Khóa test

```text
Train xong toàn bộ ─► freeze_test_protocol()  ghi hash của source, config, mọi checkpoint
                    ─► mới được trích feature test
                    ─► evaluate_study(split='test')  — chỉ một lần
```

Nếu sau khi khóa mà sửa bất cứ gì, code từ chối chạy.

### 10.4. Xuất Student

`export_student` chọn seed tốt nhất **theo validation** của method đăng ký, đóng gói `student_head.pt` + encoder DINOv3-B + manifest. `predict_student(ảnh)` nhận đường dẫn ảnh, trả về lớp và xác suất — không có tham số lâm sàng.

---

## 11. Hạ tầng chạy trên Kaggle (notebook 00)

Kaggle GPU thường chặn Internet, nên:

1. **Trên máy:** `package_kaggle.py` tạo source ZIP + wheel `clindistill_code-0.5.1`.
2. **Notebook 00 (có Internet):** tải wheel thư viện cho Linux, tải weights DINOv3-B/L (cần quyền trên Hugging Face), BGE-M3, ResNet, Swin; ghi checksum → "bank".
3. **Notebook 01 (GPU, offline):** từ bank + dữ liệu gốc → prepared release + feature cache.
4. **Notebook 02:** train. Có thể resume khi hết phiên.
5. **Notebook 03:** đánh giá.

Mọi bước đều có **fingerprint**: đổi source, config hay weights là phải tạo thư mục mới, không trộn lẫn kết quả cũ. Hướng dẫn chi tiết: `Khóa luận/_support/KAGGLE_RUNBOOK.md`.

---

## 12. Baseline Qwen2.5-VL — vai trò trong dự án

Thư mục `Baseline/Qwen2.5-VL/` là phần **tái lập bài báo CODe gốc**: dùng mô hình thị giác–ngôn ngữ lớn Qwen2.5-VL 3B/7B, zero-shot và fine-tune LoRA, trên split gốc.

Nó **tách biệt** với ClinDistill và hiện có 4 hạn chế đã ghi (Issue #1):
1. Bộ chấm chỉ nhận đáp án tiếng Anh, trong khi một nửa test là tiếng Trung → điểm chưa đúng.
2. Validation chia theo dòng, 650/735 dòng có ảnh trùng với train.
3. 1.793 dòng test thực ra là biến thể của 600 lượt khám.
4. Zero-shot 7B bị cảnh báo right-padding.

→ Hiện chỉ là bằng chứng "đã chạy lại được", **chưa** dùng để so với ClinDistill.

---

## 13. Dự án đang ở đâu (19/11/2026)

| Giai đoạn | Trạng thái |
|---|---|
| G0 — Audit dữ liệu, chia tập theo bệnh nhân | ✅ Xong (review chuyên gia còn treo) |
| Trích feature frozen trên Kaggle | ✅ Xong cho train + validation (theo log) |
| Hạ tầng, test phần mềm | ✅ 65 tests qua |
| G1–G4 — Train Teacher, KD, đối chứng | ❌ **Chưa chạy** |
| G5 — Đánh giá validation, test | ❌ Chưa có |
| Review nhãn / ảnh gần trùng / thời điểm lâm sàng | ⏳ Chưa có kế hoạch |
| Baseline Qwen cùng protocol | ❌ Chưa làm |

**Tóm lại:** phần "đường ống" đã hoàn chỉnh, phần "khoa học" (con số) chưa bắt đầu.

---

## 14. Hướng phát triển

### 14.1. Ba rủi ro cần biết trước khi đọc kết quả

1. **Chief complaint lộ đáp án** (macro-F1 ≈ 0,80 chỉ từ text). MM Teacher sẽ thắng vì đọc text, không phải vì kết hợp tốt.
2. **Số ảnh là shortcut** (accuracy ≈ 0,70 chỉ từ số ảnh). Malocclusion trung bình 8,3 ảnh, Pulpitis 2,5.
3. **Frozen feature + validation nhỏ + 3 seeds** → khác biệt giữa các kiểu KD dễ nằm trong nhiễu.

### 14.2. Lộ trình đề xuất

```text
Giai đoạn A (1–2 ngày)   Chạy notebook 02 + 03 trên validation ──► có số liệu đầu tiên
        │
Giai đoạn B (2–4 ngày)   Thêm đối chứng: Teacher chỉ text, baseline số ảnh;
        │                repeated group k-fold; 5–10 seeds; báo cáo theo số ảnh
        │
Giai đoạn C (3–5 ngày)   Sửa định nghĩa lâm sàng "trước chẩn đoán":
        │                chỉ lượt khám đầu / lọc ngữ cảnh điều trị / 3 mức clinical
        │
        ├── nếu KD có tín hiệu ─► tăng seeds, khóa protocol, mở test, viết bài
        │
        └── nếu KD ≈ không KD ─► Giai đoạn D (1–2 tuần):
                                 feature 448 px, fine-tune Student (LoRA / vài block cuối)
                                 rồi lặp lại so sánh
```

Bảng quyết định sau lần chạy đầu:

| Nếu thấy | Thì |
|---|---|
| MM Teacher ≈ Teacher chỉ text ≫ Visual Teacher | Teacher chủ yếu đọc text → làm Giai đoạn C trước |
| KD các loại ≈ không KD | Frozen chưa đủ → Giai đoạn D |
| `kd_reliability` > `kd_multimodal` ổn định | Có tín hiệu → củng cố, mở test |
| Mô hình ảnh ≈ baseline số ảnh | Phân tích theo nhóm số ảnh, nêu giới hạn |

### 14.3. Điểm có thể tạo đóng góp mới cho bài báo

- Công thức trọng số hiện tại ghép ba thành phần đã có tiền lệ (confidence, correctness, visual support). Novelty nhiều khả năng đến từ: **phân tích có kiểm soát về rò rỉ lâm sàng trong KD đặc quyền**, hoặc biến thể mới (trộn `p_v` và `p_m`, chỉ truyền thứ hạng lớp), hoặc KD khi Student được fine-tune.
- Một kết quả âm tính được phân tích kỹ ("thông tin lâm sàng trong CODe chủ yếu là ngữ cảnh điều trị nên không chuyển được sang ảnh") vẫn là đóng góp có giá trị.

### 14.4. Việc nên dừng

Thêm hạ tầng đóng gói/checksum mới; thêm biến thể KD trước khi có số; mở rộng MeMoSA / X-quang trước khi protocol chính cho kết quả.

---

## 15. Bản đồ file

```text
Seminar/
├── Data/                                  (ngoài Git)
│   ├── COde-Dataset (1)/                  CSV gốc + Images/
│   └── COde_processed/code_v1/            prepared release (mục 3.4)
├── Paper/                                 bài báo tham khảo, báo cáo seminar
├── CODe_Research_Implementation_Plan.md   kế hoạch nghiên cứu gốc
├── DANH_GIA_VA_HUONG_NANG_CAP.md          đánh giá chi tiết + số liệu kiểm tra
├── GIAI_THICH_DU_AN.md                    (file này)
└── Khóa luận/_support/github-publish/     ← bản clone Git (repo chính)
    ├── Baseline/Qwen2.5-VL/               tái lập Qwen (mục 12)
    └── Khóa luận/
        ├── COde_00_Kaggle_Offline_Setup.ipynb   chuẩn bị bank (mục 11)
        ├── COde_01_Data_Audit_and_Preparation   audit, split, feature (mục 3, 5)
        ├── COde_01_Features_Only.ipynb          chỉ trích feature
        ├── COde_02_Train_Baselines.ipynb        Teacher, OOF, KD (mục 7–9)
        ├── COde_03_Evaluate.ipynb               đánh giá, khóa test (mục 10)
        ├── configs/code/research*.json          cấu hình thí nghiệm
        ├── clindistill/research/
        │   ├── data.py       whitelist lâm sàng, trích feature, FeatureStore
        │   ├── models.py     Gated MIL, fusion, Teacher/Student
        │   ├── losses.py     KL, trọng số tin cậy
        │   ├── training.py   fit, OOF, run_study
        │   ├── reporting.py  đánh giá, khóa test, export Student
        │   └── analysis.py   phân nhóm theo Teacher
        ├── clindistill/*.py  mã pipeline cũ v1–v3 (phần lớn không còn dùng)
        └── _support/         runbook, technical guide, verification, tests
```

---

## 16. Thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| **Teacher / Student** | Mô hình thầy (mạnh, có thêm thông tin) dạy mô hình trò (nhẹ, ít thông tin) |
| **Knowledge Distillation (KD)** | Student học theo phân phối xác suất của Teacher, không chỉ nhãn cứng |
| **LUPI / privileged information** | Thông tin chỉ có lúc huấn luyện |
| **MIL** | Học từ túi nhiều ảnh với một nhãn chung |
| **Frozen features** | Đặc trưng từ encoder không được cập nhật trọng số |
| **OOF (out-of-fold)** | Dự đoán của mô hình trên phần dữ liệu nó chưa được học |
| **split_group** | Nhóm bệnh nhân liên thông qua ảnh trùng; đơn vị chia tập và bootstrap |
| **Leakage (rò rỉ)** | Thông tin đáp án lọt vào đầu vào, làm điểm số ảo |
| **Shortcut** | Mô hình học một dấu hiệu phụ (ví dụ số ảnh) thay vì bệnh |
| **Macro-F1** | Trung bình F1 của 6 lớp, mỗi lớp trọng số như nhau |
| **ECE / Brier** | Đo xác suất dự đoán có khớp tần suất đúng thực tế không |
| **Cluster bootstrap** | Lấy mẫu lại theo nhóm bệnh nhân để ước lượng khoảng tin cậy |

---

## 17. Các mô hình được sử dụng: cấu tạo, lý do chọn, phần nào được huấn luyện

### 17.1. Làm rõ trước: hiện tại KHÔNG fine-tune các mô hình lớn

Dự án có hai tầng mô hình:

```text
┌──────────────────────────────────────────────────────────┐
│ TẦNG 1 — Mô hình nền (foundation / backbone)              │
│   DINOv3-B, DINOv3-L, ResNet-50, Swin-B, BGE-M3           │
│   86 triệu – 568 triệu tham số mỗi mô hình                 │
│   ► ĐÓNG BĂNG: chạy 1 lần để rút vector, không cập nhật    │
└──────────────────────────────────────────────────────────┘
                          │ vector đặc trưng lưu vào .npz
                          ▼
┌──────────────────────────────────────────────────────────┐
│ TẦNG 2 — Phần đầu (head) do dự án tự định nghĩa           │
│   Gated MIL + (fusion) + lớp phân loại                    │
│   0,4 – 1,2 triệu tham số                                 │
│   ► ĐƯỢC HUẤN LUYỆN từ đầu (khởi tạo ngẫu nhiên)           │
└──────────────────────────────────────────────────────────┘
```

Trong code, encoder được nạp bằng `model.eval().requires_grad_(False)` và chạy trong `torch.inference_mode()` ([research/data.py](../../Khóa%20luận/clindistill/research/data.py)); config ghi `"encoder_training": "frozen_features"`. Vì vậy cách gọi chính xác là **linear/MIL probing trên đặc trưng đóng băng**, chưa phải fine-tuning. Fine-tuning thật (Stage 2/3) là hướng phát triển ở mục 17.8.

Lý do làm như vậy trước:
- **Rẻ:** trích đặc trưng mất ~63 phút một lần; sau đó mỗi lần huấn luyện head chỉ vài chục giây đến vài phút, nên chạy được 66–81 lần.
- **Công bằng:** mọi phương pháp KD dùng chung đúng một bộ đặc trưng → khác biệt chỉ đến từ cách học, không đến từ ngẫu nhiên của việc fine-tune encoder.
- **Không rò rỉ trong OOF:** nếu fine-tune encoder trên toàn bộ train rồi dùng cho Teacher OOF, encoder đã "thấy" fold giữ lại. Đóng băng tránh được vấn đề này.

---

### 17.2. DINOv3 ViT-B/16 và ViT-L/16 — encoder ảnh chính

**Nguồn:** Meta AI, 2025 (arXiv 2508.10104). Checkpoint `facebook/dinov3-vitb16-pretrain-lvd1689m` (Student) và `facebook/dinov3-vitl16-pretrain-lvd1689m` (Teacher).

#### Được huấn luyện thế nào (bởi Meta)

- **Tự giám sát (self-supervised):** không dùng nhãn. Mô hình học bằng cách cho hai phiên bản biến đổi của cùng một ảnh có biểu diễn giống nhau (mục tiêu DINO, kiểu học sinh–giáo viên với EMA) và khôi phục các patch bị che (mục tiêu iBOT).
- **Dữ liệu:** `lvd1689m` = LVD-1689M, khoảng 1,7 tỉ ảnh web đã lọc.
- **Chưng cất:** Meta huấn luyện một ViT-7B khổng lồ, rồi chưng cất xuống các bản nhỏ B, L. Bản thân DINOv3 cũng là sản phẩm của Knowledge Distillation.
- **Gram anchoring:** kỹ thuật mới của DINOv3 giữ cho đặc trưng từng patch không bị suy giảm khi huấn luyện lâu → đặc trưng mức patch (cục bộ) tốt hơn DINOv2.

#### Cấu tạo

| | ViT-B/16 (Student) | ViT-L/16 (Teacher) |
|---|---:|---:|
| Số tầng Transformer | 12 | 24 |
| Chiều ẩn (hidden) | 768 | 1.024 |
| Số đầu attention | 12 | 16 |
| Kích thước patch | 16×16 | 16×16 |
| Register tokens | 4 | 4 |
| Tham số | ~86 triệu | ~300 triệu |

Luồng xử lý một ảnh 224×224:

```text
Ảnh 224×224 ─► cắt thành 14×14 = 196 patch 16×16 ─► chiếu tuyến tính mỗi patch thành vector
         ─► thêm 1 token [CLS] + 4 register token  ─► 201 token
         ─► 12 (hoặc 24) khối Transformer:
               LayerNorm → Multi-Head Self-Attention (vị trí mã hóa bằng RoPE) → cộng dư
               LayerNorm → MLP                                                → cộng dư
         ─► last_hidden_state: 201 × 768  (hoặc 201 × 1024)
```

Dự án lấy ra **một vector cho mỗi ảnh**:

```text
descriptor = L2_normalize( concat( CLS , mean(196 patch token) ) )
             └ bỏ 4 register token (chúng chứa thông tin "rác" toàn cục, không phải nội dung ảnh)
→ Student: 768 + 768  = 1.536 chiều
→ Teacher: 1024 + 1024 = 2.048 chiều
```

- `CLS` tóm tắt toàn ảnh; trung bình patch giữ thêm thông tin cục bộ (vùng tổn thương nhỏ).
- Chạy ở BF16 trên GPU, lưu float16.

#### Vì sao chọn DINOv3

1. **Đặc trưng tổng quát mạnh nhất hiện có khi đóng băng.** DINOv3 được thiết kế để dùng nguyên, không fine-tune, mà vẫn tốt trên nhiều tác vụ — đúng với Stage 1.
2. **Không bị thiên lệch theo nhãn ImageNet.** Học tự giám sát nên không "chỉ biết" 1.000 lớp đồ vật; phù hợp hơn với ảnh y khoa vốn rất khác ảnh tự nhiên.
3. **Đặc trưng patch tốt** → hợp với tổn thương răng nhỏ, cục bộ.
4. **Có sẵn cặp B và L cùng họ, cùng dữ liệu huấn luyện.** Teacher lớn hơn Student nhưng cùng "ngôn ngữ biểu diễn" → so sánh KD sạch, không lẫn yếu tố khác họ mô hình.

#### Vì sao cần quyền trên Hugging Face

DINOv3 phát hành theo **DINOv3 License** của Meta, không phải giấy phép mở hoàn toàn. Trên Hugging Face, repo được đặt chế độ *gated*: phải đăng nhập, đồng ý điều khoản, được duyệt, rồi dùng **HF token** để tải. Notebook 00 đọc token từ Kaggle Secret `HF_TOKEN`. Hệ quả:
- Không được đưa weights lên GitHub hay chia sẻ tùy ý; Student xuất ra cũng chứa encoder DINOv3 nên chịu cùng điều khoản.
- Bank ghi lại `revision` (mã commit) của checkpoint để tái lập chính xác.

---

### 17.3. BGE-M3 — encoder văn bản lâm sàng

**Nguồn:** BAAI (Viện Trí tuệ Nhân tạo Bắc Kinh), 2024. Checkpoint `BAAI/bge-m3`, giấy phép MIT (không cần xin quyền).

#### Cấu tạo

- Xây trên **XLM-RoBERTa-large**: 24 tầng Transformer encoder, chiều ẩn 1.024, 16 đầu attention, ~568 triệu tham số.
- Tokenizer SentencePiece đa ngôn ngữ, hơn 100 ngôn ngữ (gồm tiếng Anh, Trung, Việt).
- Huấn luyện tiếp bởi BAAI bằng **học tương phản (contrastive learning)** trên rất nhiều cặp câu hỏi–đoạn văn, để câu cùng nghĩa có vector gần nhau.
- "M3" = **M**ulti-lingual, **M**ulti-granularity (đến 8.192 token), **M**ulti-functionality (3 kiểu biểu diễn: dense, sparse, multi-vector).

#### Dự án dùng như thế nào

```text
"chief complaint: Patient reports bleeding gums when brushing..."
      ─► tokenizer (tối đa 256 token)
      ─► 24 tầng XLM-R
      ─► lấy token [CLS] ─► L2 normalize ─► vector 1.024 chiều  (biểu diễn "dense" của BGE-M3)
```

Ca không có text → vector toàn 0 và cờ `clinical_present = 0`.

#### Vì sao chọn BGE-M3

1. **Được huấn luyện để tạo vector câu** (embedding), khác BERT thường chỉ học đoán từ bị che → vector có ý nghĩa ngay khi đóng băng.
2. **Đa ngôn ngữ**: CODe có bản tiếng Anh và tiếng Trung. Hiện dùng tiếng Anh, nhưng có thể làm ablation ngôn ngữ sau mà không đổi encoder.
3. **Thay thế BiomedBERT** của phiên bản cũ (v1–v3): BiomedBERT học từ văn bản y sinh học thuật, không học tạo embedding câu, và chỉ tiếng Anh. Câu than phiền của bệnh nhân là ngôn ngữ đời thường hơn là văn bản nghiên cứu.
4. Giấy phép MIT, không có rào cản tải.

---

### 17.4. ResNet-50 — baseline CNN

**Nguồn:** He et al., 2015. Weights torchvision `resnet50-11ad3fa6.pth` = **IMAGENET1K_V2** (học có giám sát trên ImageNet-1K, 1,28 triệu ảnh, 1.000 lớp; top-1 ~80,9%).

#### Cấu tạo (~25,6 triệu tham số)

```text
Ảnh 224×224
 ─► Stem: Conv 7×7 stride 2 (64 kênh) → BatchNorm → ReLU → MaxPool    → 56×56
 ─► Stage 1: 3 khối bottleneck   (256 kênh)                           → 56×56
 ─► Stage 2: 4 khối bottleneck   (512 kênh)                           → 28×28
 ─► Stage 3: 6 khối bottleneck   (1.024 kênh)                         → 14×14
 ─► Stage 4: 3 khối bottleneck   (2.048 kênh)                         →  7×7
 ─► Global Average Pooling                                            → 2.048
 ─► [fc 1.000 lớp ImageNet]  ◄── dự án THAY bằng Identity (bỏ đi)

Khối bottleneck: Conv1×1 (giảm kênh) → Conv3×3 → Conv1×1 (tăng kênh), mỗi conv kèm BN+ReLU,
                 cộng với đường tắt (residual): y = F(x) + x
```

Vector 2.048 chiều → L2 normalize. Chuẩn hóa ảnh theo mean/std ImageNet.

#### Vì sao có trong dự án

- **Mốc so sánh kinh điển.** Hội đồng/reviewer luôn hỏi "so với CNN thông thường thì sao?".
- Kiểm tra liệu DINOv3 có thật sự cần thiết: nếu ResNet-50 + MIL ≈ DINOv3-B + MIL thì lựa chọn encoder lớn không có lý do.

---

### 17.5. Swin-B — baseline Transformer

**Nguồn:** Liu et al., 2021 (Swin Transformer). Weights torchvision `swin_b-68c6b09e.pth` = **IMAGENET1K_V1** (có giám sát trên ImageNet-1K; top-1 ~83,6%).

#### Cấu tạo (~87,8 triệu tham số)

```text
Ảnh 224×224
 ─► Patch partition 4×4 + chiếu tuyến tính (128 kênh)            → 56×56
 ─► Stage 1:  2 khối Swin  (128 kênh,  4 đầu)                    → 56×56
 ─► Patch merging (gộp 2×2, gấp đôi kênh)
 ─► Stage 2:  2 khối Swin  (256 kênh,  8 đầu)                    → 28×28
 ─► Patch merging
 ─► Stage 3: 18 khối Swin  (512 kênh, 16 đầu)                    → 14×14
 ─► Patch merging
 ─► Stage 4:  2 khối Swin  (1.024 kênh, 32 đầu)                  →  7×7
 ─► LayerNorm → Global Average Pooling                           → 1.024
 ─► [head 1.000 lớp]  ◄── THAY bằng Identity

Khối Swin: self-attention chỉ trong cửa sổ 7×7 (W-MSA), khối kế tiếp dịch cửa sổ (SW-MSA)
           để các cửa sổ trao đổi thông tin → chi phí tuyến tính theo kích thước ảnh.
```

Vector 1.024 chiều → L2 normalize.

#### Vì sao có trong dự án

- Đại diện cho **Transformer học có giám sát trên ImageNet**, có cấu trúc phân tầng giống CNN.
- Cùng với ResNet và DINOv3 tạo thành ba điểm so sánh: CNN có giám sát / Transformer có giám sát / Transformer tự giám sát.
- **Lưu ý khi diễn giải:** ba encoder khác nhau cả kiến trúc lẫn dữ liệu và cách huấn luyện, nên so sánh này cho biết "bộ đặc trưng nào tốt hơn", không tách được riêng tác động của kiến trúc.

---

### 17.6. Bảng tổng hợp mô hình nền

| Mô hình | Vai trò trong dự án | Kiểu học trước | Dữ liệu học trước | Tham số | Vector ra | Giấy phép / truy cập |
|---|---|---|---|---:|---:|---|
| DINOv3 ViT-B/16 | Encoder của **Student** | Tự giám sát + chưng cất | LVD-1689M (~1,7 tỉ ảnh) | ~86 tr | 1.536 | DINOv3 License, gated HF |
| DINOv3 ViT-L/16 | Encoder của **2 Teacher** | Tự giám sát + chưng cất | LVD-1689M | ~300 tr | 2.048 | DINOv3 License, gated HF |
| BGE-M3 | Encoder text của **MM Teacher** | Tương phản, đa ngôn ngữ | Corpus văn bản đa ngôn ngữ | ~568 tr | 1.024 | MIT |
| ResNet-50 | Baseline CNN | Có giám sát | ImageNet-1K | 25,6 tr | 2.048 | BSD (torchvision) |
| Swin-B | Baseline Transformer | Có giám sát | ImageNet-1K | 87,8 tr | 1.024 | BSD (torchvision) |

Tất cả đều **đóng băng** trong protocol hiện tại.

---

### 17.7. Phần được huấn luyện thật: head của từng mô hình

Đây là toàn bộ tham số mà optimizer cập nhật (số liệu đếm trực tiếp từ `VisitClassifier` trong code).

#### Các lớp

```text
Đầu vào: túi tối đa 8 vector ảnh, mỗi vector D chiều (D = 1.536 / 2.048 / 1.024 tùy encoder)

[GatedMIL]
  project : Linear(D → 256) → LayerNorm(256) → GELU             mỗi ảnh → h_i (256)
  value   : Linear(256 → 256)  → tanh                           ┐
  gate    : Linear(256 → 256)  → sigmoid                        ├─ điểm a_i, softmax trên các ảnh
  score   : Linear(256 → 1)                                     ┘  (ảnh đệm bị che)
  z = Σ a_i · h_i  → Dropout(0,2)                               vector lượt khám (256)

[Chỉ MM Teacher — fusion]
  text        : Linear(1.024 + 5 → 256) → LayerNorm → GELU      t (256), × cờ có lâm sàng
  fusion_gate : Linear(512 → 256) → sigmoid                     g = sigmoid(W[z,t]) × cờ
  fusion_norm : LayerNorm(z + g ⊙ t)                            vector đã trộn (256)

[Head]
  Dropout(0,2) → Linear(256 → 6)                                6 logits
```

#### Số tham số được huấn luyện

| Mô hình | Encoder (đóng băng) | MIL | Fusion | Head | **Tổng huấn luyện** |
|---|---|---:|---:|---:|---:|
| Student / các `kd_*` | DINOv3-B (1.536) | 525.825 | — | 1.542 | **527.367** |
| Visual Teacher | DINOv3-L (2.048) | 656.897 | — | 1.542 | **658.439** |
| MM Teacher | DINOv3-L + BGE-M3 | 656.897 | 396.032* | 1.542 | **1.185.799** |
| `resnet50_mil` | ResNet-50 (2.048) | 656.897 | — | 1.542 | **658.439** |
| `swin_b_mil` | Swin-B (1.024) | 394.753 | — | 1.542 | **396.295** |

\* Gồm `text` 264.192 + `fusion_gate` 131.328 + `fusion_norm` 512, và lớp `concat` 131.328 chỉ dùng khi chọn `fusion: "concat"` (mặc định `gated` nên lớp này có tham số nhưng không được dùng).

So sánh: phần huấn luyện chỉ chiếm **~0,6% số tham số** của DINOv3-B và **~0,2%** của DINOv3-L.

#### Huấn luyện ra sao

| Thành phần | Thiết lập |
|---|---|
| Khởi tạo | Ngẫu nhiên (mặc định PyTorch), theo seed 2026/2027/2028 |
| Optimizer | AdamW, LR 1e-3, weight decay 1e-4 |
| Lịch LR | Cosine annealing qua số epoch |
| Batch | 32 lượt khám, không tích lũy gradient |
| Epoch | Tối đa 30; dừng sớm nếu 8 epoch liền macro-F1 validation không tăng |
| Chống bùng gradient | Clip norm 5; báo lỗi nếu gradient NaN/Inf |
| Độ chính xác số | Head tính FP32 (đặc trưng lưu FP16 được đổi sang FP32) |
| Loss Teacher / `student_no_kd` | Cross-entropy |
| Loss `student_label_smoothing` | Cross-entropy với label smoothing 0,1 |
| Loss `kd_*` | CE + λ·w·T²·KL (mục 8), λ=1, T=4 |
| Chọn checkpoint | Epoch có macro-F1 validation cao nhất (`best.pt`) |
| Teacher OOF | Huấn luyện lại từ đầu trên 4/5 train, số epoch cố định = epoch tốt nhất của Teacher toàn phần |
| Augmentation | Không có (đặc trưng đã cố định) |
| Dữ liệu trên GPU | Toàn bộ đặc trưng train/validation được nạp sẵn vào VRAM (`resident_features`) |

Vì phần huấn luyện nhỏ và dữ liệu nằm sẵn trên GPU, mỗi lần fit rất nhanh — đó là lý do có thể chạy hàng chục cấu hình.

---

### 17.8. Khi nào và fine-tune như thế nào (hướng phát triển)

Kế hoạch ban đầu chia 4 giai đoạn; dự án mới làm giai đoạn 1.

| Giai đoạn | Làm gì | Tham số huấn luyện | Trạng thái |
|---|---|---|---|
| **Stage 1** | Đóng băng encoder, huấn luyện MIL/fusion/head | ~0,5–1,2 triệu | ✅ Đã cài đặt |
| **Stage 2** | Fine-tune một phần encoder ảnh | vài triệu – vài chục triệu | ❌ Chưa làm |
| **Stage 3** | Fine-tune toàn bộ Teacher, ảnh lớn hơn | ~300 triệu | ❌ Chưa làm |
| **Stage 4** | Đóng băng Teacher, cache logits, huấn luyện Student | — | Đang dùng ở dạng OOF |

Các lựa chọn cho Stage 2, xếp theo chi phí tăng dần:

1. **Tăng độ phân giải, vẫn đóng băng** — trích lại đặc trưng ở 448 px (DINOv3 hỗ trợ ảnh lớn nhờ RoPE). Không thêm tham số; chỉ tốn thời gian trích (~4 lần). Nên làm đầu tiên.
2. **LoRA trên DINOv3-B (Student)** — chèn ma trận hạng thấp (rank 8–16) vào các lớp Q/V của attention; chỉ huấn luyện ~0,3–1 triệu tham số thêm. Ít tốn VRAM, ít nguy cơ overfit với 4.225 ca.
3. **Mở khóa vài khối cuối** (ví dụ 2–4 khối cuối của 12) với **layer-wise LR decay**: LR backbone 1e-5–3e-5, head 1e-4–1e-3, warmup 5%, BF16.
4. **Fine-tune toàn bộ** — chỉ khi 1–3 cho thấy lợi ích rõ; cần GPU ≥ 48 GB với nhiều ảnh mỗi lượt khám.

Nguyên tắc để kết quả vẫn hợp lệ khi chuyển sang fine-tune:
- **Chỉ fine-tune Student**, giữ Teacher đóng băng → logits OOF và trọng số tin cậy không đổi, so sánh KD vẫn công bằng.
- Nếu muốn fine-tune cả Teacher, phải fine-tune **riêng cho từng fold OOF** (5 lần × 2 Teacher × số seed), không được dùng một encoder đã thấy toàn bộ train.
- Khi fine-tune được, thêm augmentation nhẹ (độ sáng/tương phản, crop nhẹ giữ trường nhìn), không lật ngang.
- Đây cũng là nơi KD dễ thể hiện tác dụng nhất, vì Student lúc đó học được đặc trưng mới, không chỉ học cách gộp đặc trưng có sẵn.
