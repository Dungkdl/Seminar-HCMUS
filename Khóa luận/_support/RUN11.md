# Run 11 — Học đồng thời trên hai nguồn ảnh và Balanced Softmax

Nghiên cứu kiểm tra ảnh hưởng của nguồn dữ liệu học phụ và cách cân bằng lớp trong cùng một thiết kế thí nghiệm. Mô hình dùng hai nhánh của Run 9 với X-quang 224 và giữ encoder DINOv3-B đóng băng. Học chính luôn sử dụng các ca ghép. Với nhánh `aux_*`, đầu phân loại phụ chỉ dùng nhánh ảnh chụp. Nó chia sẻ bộ chiếu ảnh chụp với Student và dùng loss phụ có trọng số cố định 0,5. Khi đánh giá, Student sử dụng đầu phân loại hai nhánh.

| Dữ liệu của loss phụ | Cross-entropy | Balanced Softmax |
|---|---|---|
| Không có loss phụ | `paired_ce` | `paired_balanced` |
| Ảnh chụp trong cohort ghép | `aux_paired_ce` | `aux_paired_balanced` |
| Toàn bộ ảnh chụp train | `aux_all_ce` | `aux_all_balanced` |

Balanced Softmax cộng log tần suất lớp của train vào logits khi tính CE, dùng cấu hình riêng cho tập chính và tập phụ. Khi inference sử dụng logits gốc. Phép thử sử dụng thành phần Balanced Softmax của [Ren et al., NeurIPS 2020](https://papers.neurips.cc/paper/2020/hash/2ba61cc3a8f44143e1f2f13b2b729ab3-Abstract.html). Học phụ theo phương thức lấy ý tưởng từ [Ma et al., CVPR 2022](https://arxiv.org/abs/2204.05454) và [Kim & Kim, ECCV 2024](https://arxiv.org/abs/2407.12616). Đây là cách triển khai thích ứng với COde, có head phụ chung bộ chiếu ảnh chụp.

Ba seed và sáu cấu hình tạo 18 lượt fit. Ngân sách tối đa, scheduler và tiêu chí dừng sớm theo validation lấy từ Run 7. Hai nhóm có loss phụ đều nhận cùng kích thước batch phụ trên mỗi bước train chính. Tập test vẫn đóng và yêu cầu review nhãn vẫn còn.

Notebook `Khóa luận/_support/dist/run11/Run11_Joint_Photo_Balanced_Validation.ipynb` dùng năm input của Run 10. Tạo lại với `python "Khóa luận/_support/research-notes/package_run11.py"`.

Kết quả tại `runs/code_run11_joint_photo_balanced_v1/`. Đọc `mean_std.csv`, `metrics.json`, `paired_comparisons.json`, `per_seed.csv`, `completed.json`. Hai phép so nguồn dữ liệu chính là `aux_all_ce_minus_aux_paired_ce` và `aux_all_balanced_minus_aux_paired_balanced`. Các phép so Balanced Softmax tương ứng giữ cùng nguồn dữ liệu. Đọc AP/F1 theo lớp và khoảng tin cậy bootstrap ghép cặp theo nhóm bệnh nhân.
