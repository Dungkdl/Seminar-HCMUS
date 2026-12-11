# Run 9 — Độ phân giải X-quang 224 so với 448

Import `Khóa luận/_support/dist/run9/Run09_Xray_Resolution_Validation.ipynb`. Tạo lại bằng `python "Khóa luận/_support/research-notes/package_run9.py"` từ thư mục gốc repo.

Chọn GPU CUDA, ưu tiên RTX PRO 6000 nếu tài khoản có quyền sử dụng cho notebook này. Đặt **Internet Off**. Gắn năm input cùng phiên bản với Run 8.

| Loại | Input | Biến cell đầu |
|---|---|---|
| Notebook Output | `notebook308b8c1b62`, chứa bank offline `clindistill_research_v6` | `RESEARCH_BANK_OVERRIDE` |
| Notebook Output | `code-01-features-only-v051`, chứa `research_features_v3` | `FEATURE_ROOT` |
| Dataset | `code-v1`, chứa `release.json` | `PREPARED_ROOT` |
| Dataset | `radiograph-images`, chứa `Images/Radiographs` | `IMAGE_ROOT` |
| Notebook Output | Run 7 đã hoàn tất, thư mục `runs/code_run7_xray_kd_v1` | `RUN7_ROOT` |

Chạy cell đầu để xác nhận `Run 7 output:`. Dùng **Copy Path** nếu Kaggle mount khác. Notebook đọc protocol và cohort từ Run 7. Sau đó chọn **Save Version → Save & Run All**.

Student dùng ảnh chụp từ cache 224, cùng các phim X-quang, cùng DINOv3-B đóng băng, cùng pooling và CE. Hai nhánh X-quang `224×224` và `448×448` được fit lại trên cùng GPU với ba seed, tổng cộng sáu lượt fit. Tập test vẫn đóng. Batch mặc định 8 dùng chung cho hai lần trích đặc trưng. Kết quả chính là chênh lệch giữa hai nhánh trong Run 9.

Output tại `runs/code_run9_xray_resolution_v1/`. Xem `completed.json` để kiểm tra đủ sáu lượt fit, `mean_std.csv` để đọc Macro-F1, `paired_comparisons.json` để đọc chênh lệch `448 − 224` và khoảng tin cậy bootstrap ghép cặp theo nhóm. `metrics.json` có AP, F1, precision và recall từng lớp. Xem riêng `Tooth Structure Loss`, `Tooth Loss` và `Caries`. Có thể tải về bốn tệp tổng hợp trên cùng `per_seed.csv`. Giữ checkpoint và cache riêng tư.
