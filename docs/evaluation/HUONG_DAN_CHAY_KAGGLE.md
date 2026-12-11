# Hướng dẫn chạy ClinDistill 0.6.0 trên Kaggle — từng bước

> Áp dụng cho `main` sau khi merge PR #6 (commit `a6df396`).
> Đường chạy này **dùng lại cache feature đã trích** (4.225 train / 917 validation), **bỏ qua notebook 01**.
> Hướng dẫn gốc đầy đủ: `Khóa luận/_support/KAGGLE_RUNBOOK.md` trong repo.
> Bộ chạy trên máy đã gom về [Khóa luận/README.md](Khóa%20luận/README.md). Bắt đầu bằng hướng dẫn đó để chạy pilot trước, rồi dùng file này nếu cần chạy các profile đầy đủ.

---

## Tổng quan các phiên

| Phiên | Notebook | Accelerator | Internet | Gắn input (Add Input) | Thời gian ước lượng |
|---|---|---|---|---|---|
| A | 00 — `inspect` | **GPU** | Tắt | Source 0.6.0 | vài phút |
| B | 00 — `prepare` | **None (CPU)** | **Bật** | Source 0.6.0 + output bank cũ | 10–30 phút |
| C | 02 — visual | GPU | Tắt | Bank v6 + cache feature cũ | ngắn (12 lần huấn luyện head) |
| D | 03 — visual | GPU | Tắt | Bank v6 + cache + output C | ngắn |
| E | 02 — clinical | GPU | Tắt | Bank v6 + cache | ngắn (18 lần) |
| F | 03 — clinical | GPU | Tắt | Bank v6 + cache + output E | ngắn |
| ⏸ | **Dừng, đọc kết quả** | | | | |
| G | 02 — transfer | GPU | Tắt | Bank v6 + cache | dài hơn (45 lần, có OOF) |
| H | 03 — transfer | GPU | Tắt | Bank v6 + cache + output G | ngắn |

Thời gian là ước lượng, chưa đo thực tế trên phiên bản này.

**Quy tắc chung cho mọi phiên:**
- Sửa cell đầu → **Restart kernel → Run All**.
- Chạy xong → **Save Version** (chọn *Save & Run All* hoặc *Quick Save* có output) → mở tab **Output** kiểm tra file đã được lưu **trước khi tắt phiên**.
- Phiên sau dùng **Add Input → Notebook Output** để gắn kết quả phiên trước. Không cần tải về rồi upload lại.
- Đường dẫn `/kaggle/input/...` trong file này là **ví dụ**. Dùng nút **Copy Path** trên Kaggle để lấy đường dẫn thật.

---

## Bước 0 — Trên máy (đã làm sẵn)

Gói upload và notebook đã được gom tại:

```text
D:\HCMUS\Năm 4\Seminar\Khóa luận\
├── README.md
├── clindistill-code-source.zip                ← upload lên Kaggle
└── notebooks\COde_00 … COde_03 .ipynb         ← import vào Kaggle
```

Việc của bạn:

1. Kaggle → **Datasets → New Dataset** → upload `clindistill-code-source.zip` (Kaggle tự giải nén). Đặt tên dễ nhận, ví dụ `clindistill-source-060`. Để **Private**.
2. Import 4 notebook cần dùng (`COde_00`, `COde_02`, `COde_03`; `COde_01_Features_Only` chỉ khi phải trích lại feature) bằng **File → Import Notebook**, hoặc mở notebook cũ trên Kaggle và thay nội dung.

Nếu sau này code thay đổi, tạo lại gói bằng:

```powershell
cd "D:\HCMUS\Năm 4\Seminar\Khóa luận\_support\github-publish"
git pull
py -3.13 "Khóa luận/_support/research-notes/package_kaggle.py"
```

---

## Phiên A — Notebook 00, chế độ `inspect` (GPU)

Mục đích: ghi lại môi trường GPU đích (phiên bản Python, Torch, CUDA…) để phiên B chuẩn bị thư viện khớp với nó.

1. Tạo notebook từ `COde_00_Kaggle_Offline_Setup.ipynb`.
2. **Settings:** Accelerator = GPU (chọn đúng loại GPU sẽ dùng để train, ví dụ RTX PRO 6000), Internet = Off.
3. **Add Input:** dataset source 0.6.0.
4. Sửa cell đầu:

   ```python
   MODE = 'prepare'                       # ← đổi thành:
   MODE = 'inspect'
   PROJECT_ROOT_OVERRIDE = Path('/kaggle/input/clindistill-source-060')   # Copy Path thư mục có pyproject.toml
   ```

5. Run All.
6. **Copy toàn bộ khối JSON inventory** in ra (phần đầu output). Lưu vào một file text trên máy. Phiên B cần nó.

Không cần Save Version phiên này.

---

## Phiên B — Notebook 00, chế độ `prepare` (CPU + Internet) → tạo bank v6

Mục đích: tạo **bank v6** gồm source 0.6.0, wheel thư viện, và weights DINOv3-B/L, BGE-M3, ResNet, Swin.

**Chuẩn bị một lần (nếu chưa có):**
- Đăng nhập Hugging Face, vào trang [DINOv3-B](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) và [DINOv3-L](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m), bấm đồng ý điều khoản, chờ được duyệt.
- Tạo token đọc tại Hugging Face → Settings → Access Tokens.
- Kaggle notebook → **Add-ons → Secrets** → thêm `HF_TOKEN` = token, bật quyền cho notebook này.

Nếu dùng lại weights từ bank cũ (khuyến nghị) thì token gần như không phải tải gì, nhưng vẫn nên có sẵn.

**Các bước:**

1. Mở cùng notebook 00 (hoặc bản copy).
2. **Settings:** Accelerator = **None**, Internet = **On**.
3. **Add Input:** source 0.6.0 + **Notebook Output của notebook 00 cũ** (bank 0.5.1, thư mục thường tên `clindistill_research_v3`).
4. Sửa cell đầu:

   ```python
   TARGET_ENVIRONMENT = { ...dán nguyên JSON inventory từ phiên A... }
   MODE = 'prepare'
   PROJECT_ROOT_OVERRIDE = Path('/kaggle/input/clindistill-source-060')
   BANK_ROOT = Path('/kaggle/working/clindistill_research_v6')
   REUSE_MODELS_FROM = Path('/kaggle/input/TEN-OUTPUT-00-CU/clindistill_research_v3')
   RUN_MINI_REHEARSAL = False
   ```

   - `PROJECT_ROOT_OVERRIDE` **bắt buộc** đặt, vì output bank cũ cũng chứa source 0.5.1 và notebook sẽ không biết chọn cái nào.
   - `REUSE_MODELS_FROM` trỏ đúng thư mục bank cũ có `research_bank_manifest.json`. Không có bank cũ thì để `None`.

5. Run All → **Save Version**.
6. Kiểm tra Output có `clindistill_research_v6/` gồm `research_bank_manifest.json`, `models/`, `wheels/`, `source/`.

**Nếu lỗi:**
- *"dependency closure is incompatible"* → môi trường CPU khác môi trường GPU. Kiểm tra lại JSON inventory dán đúng phiên A, và hai phiên dùng cùng Kaggle Docker image (Settings → Environment → *Pin to original environment* nếu có).
- *Lỗi 401/403 khi tải DINOv3* → chưa được duyệt điều khoản hoặc Secret `HF_TOKEN` chưa bật cho notebook.

---

## Phiên C — Notebook 02, giai đoạn **visual** (12 lần huấn luyện)

Câu hỏi: ảnh một mình phân loại được đến đâu? Gộp nhiều ảnh bằng attention có hơn 1 ảnh / trung bình đều không?

1. Tạo notebook từ `COde_02_Train_Baselines.ipynb`.
2. **Settings:** GPU, Internet Off.
3. **Add Input:** output phiên B (bank v6) + **output notebook 01 cũ chứa feature** (`research_features_v3`).
4. Sửa cell đầu:

   ```python
   RESEARCH_BANK_OVERRIDE  = Path('/kaggle/input/TEN-OUTPUT-PHIEN-B/clindistill_research_v6')
   FEATURE_ROOT_OVERRIDE   = Path('/kaggle/input/TEN-OUTPUT-FEATURES/data/COde_processed/research_features_v3')
   PREVIOUS_STUDY_OVERRIDE = None
   CONFIG_FILE = 'research_visual.json'
   RUN_NAME = None            # tự dùng code_visual_v6
   RUN_TRAIN = True
   ```

   Thư mục feature đúng là thư mục có `feature_manifest.json`, `train.npz`, `validation.npz`.

5. Run All. Log sẽ in dòng `Exploratory evidence only: ...` — **bình thường**, vì review chuyên gia chưa xong.
6. **Save Version**. Kiểm tra Output:
   - `runs/code_visual_v6/completed.json`
   - `runs/code_visual_v6/validation_summary.csv`
   - `runs/code_visual_v6/cohort_summary.json`, `research_readiness.json`
   - `student_export/code_visual_v6/`

**Nếu lỗi:**
- *"Feature/bank pretrained assets differ"* → bank v6 không chứa đúng weights đã dùng để trích feature. Kiểm tra `REUSE_MODELS_FROM` ở phiên B trỏ đúng bank cũ đã tạo cache.
- *Phiên hết giờ giữa chừng* → Save Version phần đã chạy, mở phiên mới, gắn output đó và đặt `PREVIOUS_STUDY_OVERRIDE = Path('/kaggle/input/.../runs/code_visual_v6')`. Không đổi config.

---

## Phiên D — Notebook 03, đánh giá **visual**

1. Tạo notebook từ `COde_03_Evaluate.ipynb`. GPU, Internet Off.
2. **Add Input:** bank v6 + cache feature + **output phiên C**.
3. Sửa cell đầu:

   ```python
   RESEARCH_BANK_OVERRIDE = Path('/kaggle/input/TEN-OUTPUT-PHIEN-B/clindistill_research_v6')
   FEATURE_ROOT_OVERRIDE  = Path('/kaggle/input/TEN-OUTPUT-FEATURES/data/COde_processed/research_features_v3')
   STUDY_ROOT_OVERRIDE    = Path('/kaggle/input/TEN-OUTPUT-PHIEN-C/runs/code_visual_v6')
   CONFIG_FILE = 'research_visual.json'
   SPLIT = 'validation'
   LOCK_TEST_PROTOCOL = False
   TEST_REVIEW_RECORD = None
   ```

4. Run All → Save Version.
5. Tải về các file report: `per_seed.csv`, `mean_std.csv`, `paired_comparisons.json`, `status.json`.

---

## Phiên E — Notebook 02, giai đoạn **clinical** (18 lần)

Câu hỏi: thông tin lâm sàng có giúp Teacher không, và lợi ích đến từ đâu?

Giống phiên C, chỉ đổi:

```python
CONFIG_FILE = 'research_clinical.json'      # run_name tự là code_clinical_v6
PREVIOUS_STUDY_OVERRIDE = None
```

Gắn cùng bank v6 và cùng cache feature. **Không** gắn output phiên C vào làm `PREVIOUS_STUDY_OVERRIDE` — đây là study mới, không phải resume.

Giai đoạn này không xuất Student (chỉ huấn luyện Teacher và đối chứng).

## Phiên F — Notebook 03, đánh giá **clinical**

Giống phiên D, đổi:

```python
STUDY_ROOT_OVERRIDE = Path('/kaggle/input/TEN-OUTPUT-PHIEN-E/runs/code_clinical_v6')
CONFIG_FILE = 'research_clinical.json'
```

Tải về `mean_std.csv`, `paired_comparisons.json`, `teacher_strata.json`.

---

## ⏸ Điểm dừng — đọc kết quả trước khi chạy transfer

So macro-F1 trung bình (cột `macro_f1` / `mean` trong `mean_std.csv`) của các Teacher:

| Nếu thấy | Ý nghĩa | Làm gì |
|---|---|---|
| `teacher_clinical` ≈ `teacher_multimodal` ≫ `teacher_visual` | Teacher đa phương thức chủ yếu **đọc đáp án từ text** | Chưa chạy transfer. Sửa cách chọn text lâm sàng trước (lọc ngữ cảnh điều trị / chỉ lượt khám đầu) |
| `teacher_multimodal` > cả `teacher_visual` lẫn `teacher_clinical` rõ ràng | Ảnh và lâm sàng **bổ sung cho nhau** | Chạy tiếp phiên G |
| `teacher_multimodal` ≈ `teacher_visual` | Lâm sàng không giúp | KD từ Teacher đa phương thức khó có lợi; xem lại hướng |
| `teacher_shuffled` ≈ `teacher_multimodal` | Lợi ích không đến từ nội dung text | Kiểm tra lại pipeline lâm sàng |

Gửi các file ở phiên D và F để được hỗ trợ đọc kết quả.

---

## Phiên G — Notebook 02, giai đoạn **transfer** (45 lần: 15 + 30 OOF)

Câu hỏi: Student chỉ ảnh có hưởng lợi khi học từ Teacher đa phương thức không?

Giống phiên C, đổi:

```python
CONFIG_FILE = 'research_transfer.json'      # run_name tự là code_transfer_v6
PREVIOUS_STUDY_OVERRIDE = None
```

Output thêm `_oof/seed_*/targets.json`, `weight_diagnostics.json`, và `student_export/code_transfer_v6/` (Student `kd_multimodal`).

## Phiên H — Notebook 03, đánh giá **transfer**

Giống phiên D, đổi `STUDY_ROOT_OVERRIDE` tới `.../runs/code_transfer_v6` và `CONFIG_FILE = 'research_transfer.json'`.

So sánh chính: `kd_multimodal` vs `kd_visual` vs `student_no_kd` trong `paired_comparisons.json`.

---

## Sau đó (chưa làm ngay)

- **Chỉ khi transfer có tín hiệu:** chạy `research_controls.json` (87 lần) để kiểm tra `kd_reliability` và từng thành phần trọng số.
- **Thay thế cho C + E + G:** `research.json` gộp cả ba (63 lần thay vì 75). Chỉ chọn một trong hai cách, không chạy cả hai.
- **Test:** chỉ mở khi đã chốt phương pháp trên validation. Quy trình 3 bước `LOCK_TEST_PROTOCOL=True` → notebook 01 trích feature test → notebook 03 `SPLIT='test'`, xem mục 5 của `KAGGLE_RUNBOOK.md`. **Chỉ chạy test một lần.**

---

## Những điều không được làm

- Không sửa file config rồi resume vào study cũ → code sẽ từ chối; đổi config thì đổi `RUN_NAME`.
- Không dùng output huấn luyện của bản 0.5.1 (`code_research_v3`) với bản 0.6.0.
- Không chọn phương pháp, seed hay siêu tham số dựa trên kết quả test.
- Không đưa feature, prediction, checkpoint, clinical text lên GitHub hoặc để dataset Kaggle ở chế độ Public.
