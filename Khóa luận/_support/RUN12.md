# Run 12 — Fine-tune DINOv3-B trên ảnh nha khoa

Run 12 so hai cách học nhánh ảnh chụp với cùng tập train, hai epoch, batch bốn lượt khám và ba seed. Nhánh `frozen_photo` học projection ảnh trên DINOv3-B đóng băng. Nhánh `adapted_photo` đồng thời cập nhật hai Transformer block cuối và LayerNorm đầu ra của DINOv3-B với learning rate `1e-5`. Cả hai dùng CE và nhãn cấp lượt khám. Tập học trước gồm 4.225 ca có ảnh chụp, tối đa tám ảnh mỗi ca theo cache Run 7. Không sử dụng validation trong bước học trước.

Sau đó trích lại đặc trưng ảnh chụp của cohort ghép, nạp projection đã học vào Student hai nhánh và fit cùng CE trên 2.098 ca train ghép. Đánh giá trên 429 ca validation. Nhánh X-quang sử dụng DINOv3-B gốc ở 224×224; ảnh chụp cũng ở 224×224. Có sáu lượt học trước và sáu lượt paired fit. Phép so `adapted_photo_minus_frozen_photo` kiểm tra ảnh hưởng của việc cập nhật encoder ảnh chụp. Tập test vẫn đóng. Đọc thêm [nghiên cứu fine-tune DINOv3 trên X-quang](https://www.nature.com/articles/s43856-026-01897-9). Đây là thí nghiệm thích ứng sang dữ liệu nha khoa.

## Kaggle

Notebook `Khóa luận/_support/dist/run12/Run12_Photo_Encoder_Adaptation.ipynb`. Tạo lại bằng `python "Khóa luận/_support/research-notes/package_run12.py"`. GPU CUDA, Internet Off. Gắn năm input Run 10–11 và hai dataset chứa ảnh chụp gốc.

| Input | Nội dung |
|---|---|
| `messi1231/notebook308b8c1b62` | Bank offline và model DINOv3-B |
| `messi1231/code-01-features-only-v051` | Cache, thông tin thứ tự và định danh ảnh |
| `messi1231/code-v1` | Prepared release và image index |
| `messi1231/radiograph-images` | Phim X-quang |
| `messi1231/run07-xray-kd-validation` | Protocol và cohort ghép |
| `ngoanhkhoa143/code-full-offline-assets-2` | Ảnh chụp gốc đã dùng tạo cache |
| `messi1231/clindistill-cohort-images-v1` | Ảnh chụp bổ sung cho cùng release |

Notebook đối chiếu SHA256 của ảnh train/validation với image index và cache gốc. Output `runs/code_run12_photo_adaptation_v1/` chứa `mean_std.csv`, `per_seed.csv`, `metrics.json`, `paired_comparisons.json`, `completed.json`. Trong từng `photo_pretrain/completed.json` có số ca, số optimizer updates và số tham số encoder được cập nhật. Giữ model và checkpoint riêng tư ngoài Git. Lượt thử với dữ liệu thật cần GPU và các review nhãn vẫn còn mở.
