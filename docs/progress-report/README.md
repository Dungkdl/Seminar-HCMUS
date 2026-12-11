# Báo cáo tiến độ ClinDistill (LaTeX)

- `main.tex` — báo cáo; `main.pdf` — bản đã biên dịch.
- `figures/` — hình (PDF) sinh từ `scripts/gen_figures.py`.
- `data/` — số liệu tổng hợp tải từ output Kaggle (Run 1–9). Không chứa ID ca bệnh hay bệnh nhân.

## Biên dịch

```powershell
cd BaoCao_TienDo
py scripts/gen_figures.py      # chỉ cần khi đổi số liệu
xelatex main.tex
xelatex main.tex               # lần 2 để cập nhật mục lục và tham chiếu
```

Cần XeLaTeX (MiKTeX/TeX Live) và font Times New Roman, Consolas.
Bản MiKTeX trên máy này thiếu `caption`, `float`, `hyperref`… nên báo cáo không dùng các gói đó;
bảng/hình được cố định vị trí bằng môi trường tự định nghĩa `Htable`/`Hfigure`.

## Cần điền trước khi nộp

- Trang bìa: họ tên và MSSV thành viên 2 (đang là chữ cam `[Họ tên thành viên 2 -- MSSV]`).
