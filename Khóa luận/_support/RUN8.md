# Run 8 — Kiểm tra checkpoint Run 7 trên validation

Import `Khóa luận/_support/dist/run8/Run08_Run7_Checkpoint_Audit.ipynb`. Tạo lại từ thư mục gốc repo bằng `python "Khóa luận/_support/research-notes/package_run8_audit.py"`.

1. Mở notebook mới trên Kaggle, chọn **GPU L4** và **Internet Off**.
2. Trong **Add Input**, gắn bốn input đúng phiên bản của Run 7 và thêm output phiên bản Run 7 đã chạy xong.

| Loại input | Tên trên Kaggle | Biến ở cell đầu |
|---|---|---|
| Notebook Output | `notebook308b8c1b62`, chứa `clindistill_research_v6` | `RESEARCH_BANK_OVERRIDE` |
| Notebook Output | `code-01-features-only-v051`, chứa `research_features_v3` | `FEATURE_ROOT` |
| Dataset | `code-v1`, thư mục có `release.json` | `PREPARED_ROOT` |
| Dataset | `radiograph-images`, thư mục cha của `Images/Radiographs` | `IMAGE_ROOT` |
| Notebook Output | Run 7 đã hoàn tất, thường là `run07-xray-kd-validation` | `RUN7_ROOT` |

3. Cell đầu tự tìm output Run 7 nếu chỉ thấy một thư mục phù hợp. Nếu cần sửa tay, dùng **Copy Path** để đặt `RUN7_ROOT` đúng thư mục `runs/code_run7_xray_kd_v1`. Thư mục đó có `run7_protocol.json`, `completed.json`, `metrics.json`, ba nhánh `ce`, `kd_vanilla`, `kd_correctness` với `seed_*/best.pt` và `result.json`, cùng `_oof/seed_*/targets.json`. Nếu Kaggle không hiện hoặc không gắn được output phiên bản đã lưu, dùng bản tải về của đúng output Run 7 như input riêng tư, giữ nguyên cấu trúc thư mục.
4. Chạy cell đầu để xác nhận đường dẫn, rồi chọn **Save Version → Save & Run All**. Notebook trích lại đặc trưng X-quang và chạy inference trên 9 checkpoint. Tập test vẫn đóng. Notebook kiểm tra dấu vân tay input, checkpoint và tái tạo confusion matrix Run 7 trước khi báo cáo phép so. Nếu lỗi tái tạo sau khi xác nhận input, kiểm tra GPU và runtime gốc trong `run7_protocol.json`.

## Đọc kết quả

Thư mục `runs/code_run8_checkpoint_audit_v1/` có các tệp sau.

- `completed.json` xác nhận số checkpoint, release và thông tin runtime.
- `per_seed.csv` có Macro-F1 và Accuracy của mỗi seed trước và sau chỉnh logit.
- `per_class.csv` có AP, precision, recall, F1, số ca được dự đoán, số ca đúng và trung vị chênh điểm của từng lớp so với lớp cạnh tranh cao nhất.
- `teacher_oof_by_class.csv` có tỷ lệ Teacher OOF dự đoán đúng theo lớp trên train.
- `comparisons.json` có chênh lệch Macro-F1 `adjusted − original` và khoảng tin cậy bootstrap ghép cặp theo nhóm, có điều kiện trên các checkpoint đã fit.

Điểm điều chỉnh là `logit - 0.5 * log(tần_suất_lớp_train)` cho cả ba nhánh. `0.5` được cố định trước khi xem kết quả validation. Đây là phép thử độ nhạy với cách chọn nhãn, dựa trên [logit adjustment của Menon và cộng sự](https://arxiv.org/abs/2007.07314). Khi đọc `Tooth Structure Loss`, xem recall cùng precision và Macro-F1 để biết số ca bắt thêm có đi kèm quá nhiều dương tính giả hay không. Có thể gửi lại năm tệp tổng hợp trên để phân tích. Giữ checkpoint và output Run 7 riêng tư.
