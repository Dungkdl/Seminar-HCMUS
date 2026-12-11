"""Vẽ các hình cho báo cáo tiến độ từ số liệu tổng hợp trong ../data (không chứa ID ca bệnh).

Chạy:  python scripts/gen_figures.py   (từ thư mục BaoCao_TienDo)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / 'data', ROOT / 'figures'
OUT.mkdir(exist_ok=True)

# Bảng màu phân loại (thứ tự cố định) đã kiểm tra khả năng phân biệt, kể cả mù màu.
C = ['#257de0', '#f47230', '#00b894', '#f2a600']
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
CLASSES = ['Caries', 'Gingivitis', 'Malocclusion', 'Pulpitis', 'Tooth Loss', 'Tooth Structure Loss']
SHORT = ['Caries', 'Gingivitis', 'Malocclusion', 'Pulpitis', 'Tooth\nLoss', 'Tooth Struct.\nLoss']

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlecolor': INK, 'axes.titlesize': 10,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'figure.dpi': 150, 'savefig.bbox': 'tight', 'pdf.fonttype': 42,
})


def grid(ax, axis='y'):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def mean_per_class(entries):
    return np.array([[np.mean([e['per_class_f1'][c] for e in entries])] for c in CLASSES]).ravel()


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf')
    plt.close(fig)


# 1. Run 4: macro-F1 của 19 hệ thống ------------------------------------------------------
summary = pd.read_csv(DATA / 'run4_validation_summary.csv')
groups = {
    'Teacher có text lâm sàng': ['teacher_multimodal', 'teacher_clinical'],
    'Teacher không có text thật': ['teacher_shuffled', 'teacher_visual_control', 'teacher_demographics', 'teacher_visual'],
    'Student DINOv3-B (chỉ ảnh)': ['student_mean', 'kd_correctness', 'kd_visual_support', 'kd_reliability',
                                   'kd_confidence', 'kd_multimodal', 'student_no_kd', 'student_weighted_ce',
                                   'kd_visual', 'student_label_smoothing', 'student_single'],
    'Encoder khác (chỉ ảnh)': ['resnet50_mil', 'swin_b_mil'],
}
order = [m for g in groups.values() for m in g][::-1]
s = summary.set_index('method').loc[order]
colour = {m: C[i] for i, g in enumerate(groups.values()) for m in g}
fig, ax = plt.subplots(figsize=(6.4, 5.2))
ax.barh(range(len(order)), s.macro_f1_mean, height=0.6, color=[colour[m] for m in order],
        xerr=s.macro_f1_std, error_kw={'ecolor': INK2, 'elinewidth': 0.8, 'capsize': 2})
ax.set_yticks(range(len(order)), [m.replace('_', '\\_') if False else m for m in order], fontsize=8)
label = {'teacher_multimodal', 'teacher_clinical', 'teacher_visual', 'student_mean', 'student_no_kd', 'kd_reliability'}
for i, m in enumerate(order):
    if m in label:
        ax.text(s.macro_f1_mean[m] + s.macro_f1_std[m] + 0.006, i, f'{s.macro_f1_mean[m]:.3f}',
                va='center', fontsize=7.5, color=INK)
ax.set_xlim(0.5, 0.88)
ax.set_xlabel('Macro-F1 validation (trung bình ± SD, 3 seed)')
ax.set_title('Run 4: macro-F1 của 19 hệ thống trên 917 lượt khám validation', loc='left')
grid(ax, 'x')
handles = [plt.Rectangle((0, 0), 1, 1, color=C[i]) for i in range(4)]
ax.legend(handles, list(groups), loc='lower right', fontsize=7.5)
save(fig, 'run4_macro_f1')

# 2. Run 1: F1 theo lớp ------------------------------------------------------------------
systems = [('student_mean', 'Student trung bình'), ('teacher_visual', 'Teacher DINOv3-L'),
           ('student_no_kd', 'Student attention'), ('student_single', 'Student 1 ảnh')]
fig, ax = plt.subplots(figsize=(6.4, 2.8))
w = 0.19
for k, (m, name) in enumerate(systems):
    entries = [json.load(open(DATA / 'run1_metrics' / f'{m}_{sd}.json', encoding='utf-8'))['metrics']
               for sd in (2026, 2027, 2028)]
    ax.bar(np.arange(6) + (k - 1.5) * w, mean_per_class(entries), width=w - 0.02, color=C[k], label=name)
ax.set_xticks(range(6), SHORT, fontsize=8)
ax.set_ylim(0, 1)
ax.set_ylabel('F1 (trung bình 3 seed)')
ax.set_title('Run 1: F1 theo lớp của các mô hình chỉ ảnh (validation 917 ca)', loc='left')
ax.legend(ncol=4, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.2))
grid(ax)
save(fig, 'run1_perclass')

# 3. Run 1: đường học ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 2.6))
for k, (m, name) in enumerate(systems):
    curves = [pd.read_csv(DATA / 'run1_history' / f'{m}_{sd}.csv') for sd in (2026, 2027, 2028)]
    n = min(len(c) for c in curves)
    y = np.mean([c.validation_macro_f1.values[:n] for c in curves], axis=0)
    ax.plot(np.arange(1, n + 1), y, color=C[k], linewidth=1.6, label=name)
ax.set_xlabel('Epoch')
ax.set_ylabel('Macro-F1 validation')
ax.set_title('Run 1: macro-F1 validation theo epoch (trung bình 3 seed, đến khi dừng sớm)', loc='left')
ax.legend(ncol=2, fontsize=7.5, loc='lower right')
grid(ax)
save(fig, 'run1_curves')

# 4. Phân bố lớp: cohort ảnh chụp vs cohort có X-quang (validation) ----------------------
photo_val = [73, 260, 358, 48, 35, 143]
xray_val = [42, 63, 284, 14, 14, 12]
fig, ax = plt.subplots(figsize=(6.4, 2.6))
x = np.arange(6)
ax.bar(x - 0.2, np.array(photo_val) / sum(photo_val) * 100, width=0.38, color=C[0], label='Ảnh chụp (917 ca)')
ax.bar(x + 0.2, np.array(xray_val) / sum(xray_val) * 100, width=0.38, color=C[1], label='Ảnh chụp + X-quang (429 ca)')
for i in range(6):
    ax.text(x[i] + 0.2, xray_val[i] / sum(xray_val) * 100 + 1.2, str(xray_val[i]), ha='center', fontsize=7, color=INK)
ax.set_xticks(x, SHORT, fontsize=8)
ax.set_ylabel('% số lượt khám')
ax.set_title('Phân bố lớp trên validation của hai cohort (số trên cột: số ca có X-quang)', loc='left')
ax.legend(fontsize=7.5)
grid(ax)
save(fig, 'cohort_shift')

# 5. Nhánh X-quang: F1 theo lớp ----------------------------------------------------------
def arm(path, prefix):
    d = json.load(open(DATA / path, encoding='utf-8'))
    return mean_per_class([v for k, v in d.items() if k.split('/')[0] == prefix])

xr = [('Ảnh chụp (Run 5)', arm('run5_metrics.json', 'photo_mean')),
      ('Ảnh + X-quang, hai nhánh (Run 6)', arm('run6_metrics.json', 'two_branch_photo_xray')),
      ('Ảnh + X-quang + KD vanilla (Run 7)', arm('run7_metrics.json', 'kd_vanilla')),
      ('Teacher ảnh + X-quang + text (Run 7)', arm('run7_metrics.json', 'teacher_multimodal'))]
fig, ax = plt.subplots(figsize=(6.4, 2.8))
for k, (name, y) in enumerate(xr):
    ax.bar(np.arange(6) + (k - 1.5) * w, y, width=w - 0.02, color=C[k], label=name)
ax.set_xticks(range(6), SHORT, fontsize=8)
ax.set_ylim(0, 1.05)
ax.set_ylabel('F1 (trung bình 3 seed)')
ax.set_title('Cohort X-quang: F1 theo lớp (validation 429 ca; 12–14 ca ở 3 lớp hiếm)', loc='left')
ax.legend(ncol=2, fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.2))
grid(ax)
save(fig, 'xray_perclass')

# 6. Biểu đồ khoảng tin cậy các so sánh ghép cặp ----------------------------------------
def pc(path, key):
    d = json.load(open(DATA / path, encoding='utf-8'))
    d = d.get('comparisons', d)[key]
    return d['delta_macro_f1_b_minus_a'], d['paired_group_bootstrap_95_ci']

rows = [('Run 1: attention − trung bình', pc('run1_paired_comparisons.json', 'student_no_kd_minus_student_mean')),
        ('Run 1: attention − 1 ảnh', pc('run1_paired_comparisons.json', 'student_no_kd_minus_student_single')),
        ('Run 5: + X-quang − ảnh chụp', pc('run5_paired.json', 'photo_xray_minus_photo')),
        ('Run 6: hai nhánh − ghép sớm', pc('run6_paired.json', 'two_branch_photo_xray_minus_run5_early_fusion')),
        ('Run 6: có X-quang − che X-quang', pc('run6_paired.json', 'two_branch_photo_xray_minus_two_branch_xray_masked')),
        ('Run 7: KD vanilla − CE', pc('run7_paired.json', 'kd_vanilla_minus_ce')),
        ('Run 7: KD correctness − KD vanilla', pc('run7_paired.json', 'kd_correctness_minus_kd_vanilla')),
        ('Run 8: logit adj. − gốc (CE)', pc('run8_comparisons.json', 'ce')),
        ('Run 9: X-quang 448 − 224 px', pc('run9_paired.json', 'xray_448_minus_xray_224'))][::-1]
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for i, (name, (d, (lo, hi))) in enumerate(rows):
    ax.plot([lo, hi], [i, i], color=C[0], linewidth=2)
    ax.plot(d, i, 'o', color=C[0], markersize=6, markeredgecolor='white', markeredgewidth=1)
    ax.text(0.19, i, f'{d:+.3f}  [{lo:+.3f}; {hi:+.3f}]', va='center', fontsize=7, color=INK2)
ax.axvline(0, color=INK2, linewidth=0.8, linestyle='--')
ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
ax.set_xlim(-0.12, 0.34)
ax.set_xlabel('Chênh lệch macro-F1 và khoảng tin cậy 95% (bootstrap ghép cặp theo nhóm)')
ax.set_title('Các so sánh ghép cặp trên validation (nét đứt: chênh lệch bằng 0)', loc='left')
grid(ax, 'x')
save(fig, 'paired_forest')

# 7. Trọng số tin cậy: tỷ lệ ca bị loại khỏi KD theo lớp ---------------------------------
wd = json.load(open(DATA / 'run4_weight_diagnostics_seed2026.json', encoding='utf-8'))['weights']['reliability']['by_class']
zero = [wd[c]['zero_fraction'] * 100 for c in CLASSES]
fig, ax = plt.subplots(figsize=(6.4, 2.3))
ax.bar(range(6), zero, width=0.55, color=C[0])
for i, z in enumerate(zero):
    ax.text(i, z + 1.5, f'{z:.0f}%', ha='center', fontsize=7.5, color=INK)
ax.set_xticks(range(6), SHORT, fontsize=8)
ax.set_ylim(0, 62)
ax.set_ylabel('% ca train có w = 0')
ax.set_title('Run 4 (seed 2026): tỷ lệ ca bị trọng số tin cậy loại khỏi KD, theo lớp', loc='left')
grid(ax)
save(fig, 'reliability_zero')

print('Đã ghi', sorted(p.name for p in OUT.glob('*.pdf')))
