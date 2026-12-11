# Run 10 — Thêm ca chỉ có ảnh chụp vào bước học trước

Import `Khóa luận/_support/dist/run10/Run10_Extra_Photo_Data_Validation.ipynb`. Tạo lại bằng `python "Khóa luận/_support/research-notes/package_run10.py"` từ thư mục gốc repo.

Chọn GPU CUDA, ưu tiên RTX PRO 6000 nếu khả dụng cho notebook này. Đặt **Internet Off**. Gắn năm input đúng phiên bản đã dùng trong Run 9.

| Loại | Input | Biến cell đầu |
|---|---|---|
| Notebook Output | `notebook308b8c1b62`, chứa `clindistill_research_v6` | `RESEARCH_BANK_OVERRIDE` |
| Notebook Output | `code-01-features-only-v051`, chứa cache đầy đủ `research_features_v3` | `FEATURE_ROOT` |
| Dataset | `code-v1`, chứa `release.json` | `PREPARED_ROOT` |
| Dataset | `radiograph-images`, chứa `Images/Radiographs` | `IMAGE_ROOT` |
| Notebook Output | Run 7 đã hoàn tất, thư mục `runs/code_run7_xray_kd_v1` | `RUN7_ROOT` |

Chạy cell đầu để xác nhận `Run 7 output:`. Dùng **Copy Path** nếu Kaggle mount khác. Chọn **Save Version → Save & Run All**. Notebook xác nhận split, lượt khám, ảnh trong cache và cohort ghép của Run 7. Output Run 9 có thể để nguyên trên Kaggle.

## Ba nhánh

| Nhánh | Học trước nhánh ảnh chụp | Fine-tune |
|---|---|---|
| `scratch` | Khởi tạo ngẫu nhiên | Student ảnh chụp + X-quang 224, CE |
| `paired_photo_init` | Chỉ ảnh chụp từ train có cả X-quang | Cùng cohort ghép và cấu hình CE |
| `all_photo_init` | Toàn bộ ảnh chụp train, gồm ca thiếu X-quang | Cùng cohort ghép và cấu hình CE |

Hai nhánh học trước có cùng số cập nhật và cùng batch đầy, tương đương 10 lượt qua phần chia batch đầy của cohort ghép. Cả hai chỉ chuyển trọng số bộ chiếu của nhánh ảnh chụp. Nhánh X-quang và đầu phân loại được khởi tạo lại giống nhau theo seed. DINOv3-B đóng băng, các mô hình dùng cache ảnh chụp và cùng bộ phim X-quang 224. Fine-tune có cùng giới hạn epoch, lịch giảm learning rate và tiêu chí early stopping theo validation. Tổng cộng 6 lượt học trước và 9 lượt fine-tune. Tập test vẫn đóng. Rà soát nhãn và khả năng nhìn thấy dấu hiệu trên ảnh vẫn cần đánh giá chuyên gia.

Output tại `runs/code_run10_extra_photo_data_v1/`. Tải `completed.json`, `photo_pretrain_cohorts.json`, `mean_std.csv`, `per_seed.csv`, `metrics.json` và `paired_comparisons.json`. Phép so chính `all_photo_init_minus_paired_photo_init` đo ảnh hưởng của việc thêm dữ liệu với cùng ngân sách học trước. Xem khoảng tin cậy ghép cặp cùng AP, F1, precision và recall của `Tooth Structure Loss`. Giữ checkpoint và cache riêng tư.
