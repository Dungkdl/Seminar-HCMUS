# Run 13 — Balanced clinical distillation

Run 13 tiếp tục từ Student hai nhánh ảnh chụp và X-quang của Run 12, sử dụng checkpoint thích ứng ảnh chụp riêng của từng seed. Teacher visual dùng hai nhánh ảnh. Teacher multimodal bổ sung clinical qua gated residual của Run 7. Teacher chỉ sử dụng đặc trưng đóng băng, để mỗi dự đoán out-of-fold được tạo ra bởi Teacher học trên các nhóm bệnh nhân khác. Đối chiếu lại checksum, nhóm bệnh nhân, cohort ghép và các nguồn ảnh của Run 7/12.

## Cơ sở nghiên cứu

- [Balanced Knowledge Distillation for Long-tailed Learning, Zhang et al.](https://arxiv.org/abs/2104.10510) — công thức effective number ở Eq. (2), phân phối mục tiêu KD có trọng số lớp ở Eq. (8). Với số mẫu train của lớp c là n_c, w_c = (1-β)/(1-β^n_c), β=0.9999. Cho q = softmax(z_T/T), phân phối mục tiêu đã cân bằng là q'_c = w_c q_c / sum_j(w_j q_j). Tương đương softmax(z_T/T + log(w)). Dùng T=2 cho tất cả nhánh KD, hạng KL nhân T² và hệ số KD bằng 1.
- [Balanced Softmax for Long-Tailed Visual Recognition, NeurIPS 2020](https://papers.neurips.cc/paper_files/paper/2020/file/2ba61cc3a8f44143e1f2f13b2b729ab3-Paper.pdf) — kiểm tra tác động của Teacher được học CE trên logits cộng log tần suất lớp của tập học ở từng fold. Sử dụng logits gốc khi dự đoán.

Công thức reliability của ClinDistill được giữ nguyên, gồm tính đúng của Teacher, confidence và mức hỗ trợ từ visual Teacher. Trọng số được chuẩn hóa theo khối lượng trên tập train. Kết hợp reliability với BKD là một nhánh thực nghiệm ClinDistill riêng.

## Các cấu hình Student

| Cấu hình | Loss và Teacher |
|---|---|
| ce | CE |
| visual_kd | CE + KD visual |
| multimodal_kd | CE + KD multimodal |
| reliability_kd | CE + KD multimodal có reliability |
| balanced_kd | CE + KD multimodal với mục tiêu điều chỉnh theo lớp |
| reliability_balanced_kd | CE + KD mục tiêu điều chỉnh theo lớp có reliability |
| balanced_teacher_kd | CE + KD từ multimodal Teacher học Balanced Softmax |

Có 21 Student fit, 54 Teacher fit (ba seed, ba Teacher, mỗi Teacher một full train và năm fold). Cùng lịch optimizer, tiêu chí early stopping, cohort train/validation và seed như Run 12. Teacher OOF được học lại trong cùng runtime. Full Teacher chọn số epoch bằng validation và truyền số epoch cố định vào các fold theo protocol Run 7. So sánh CE với số liệu Run 12 để kiểm tra khả năng tái lập; GPU/precision khác nhau có thể tạo chênh lệch.

## Kaggle và output

Tạo notebook bằng lệnh python "Khóa luận/_support/research-notes/package_run13.py". Notebook tạo ở Khóa luận/_support/dist/run13/Run13_Balanced_Clinical_KD.ipynb. Dùng toàn bộ bảy input của Run 12 và output notebook messi1231/run-12-photo-encoder-adaptation. Yêu cầu CUDA, Internet Off.

Output runs/code_run13_balanced_clinical_kd_v1/ chứa mean_std.csv, per_seed.csv, metrics.json (bao gồm average precision theo lớp), paired_comparisons.json, teacher_oof_by_class.csv, ce_reproduction.json và completed.json có thông tin GPU thực tế. Paired bootstrap theo nhóm bệnh nhân. Checkpoint và dữ liệu cá nhân lưu ngoài Git. Test set vẫn đóng; kiểm thử dữ liệu giả lập chỉ xác nhận phần mềm, các review lâm sàng và nhãn vẫn còn mở.
