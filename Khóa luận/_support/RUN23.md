# Run 23 - Group-aware multi-target modality specialists

Run 21 within-class patient/duplicate-group weighting produced 65.99% paired validation Macro-F1. Run 22 set-valued observed-target loss improved full-photo validation Macro-F1 to 64.68% and paired Macro-F1 to 65.43%. Test their combination and the effect of availability-aware modality specialization on the same data.

## Data and model

Use all 4,225 single-target and 436 recovered multi-target train visits (4,661 total), with the existing verified 2,422-image train-only add-on. Reconstruct per-seed adapted photo features and frozen X-ray features; use Max Pooling, no new encoder fit. The original paired OOF clinical targets remain available exclusively on paired single-target train visits. Group weighting for the mixed cohort allocates each visit's unit mass equally among its recorded targets, makes each patient/duplicate-linked group contribute equally within each corresponding class, then sums those fractional masses as the visit weight. The intermediate class masses are preserved; the set loss remains an exploratory weak single-target objective.

[What Makes Training Multi-Modal Classification Networks Hard?, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_What_Makes_Training_Multi-Modal_Classification_Networks_Hard_CVPR_2020_paper.pdf) studies modality-specific supervision and differences in optimization/generalization. [MICCAI 2025 modality-availability learning](https://papers.miccai.org/miccai-2025/0483-Paper2038.html) motivates supporting missing modalities directly. Our specialist architecture is a controlled task-specific adaptation. Both variants retain the original projections and Max Pooling. The routed model has distinct photo-only and fused classifiers. The residual model starts with photo logits and adds a learned correction only when an X-ray is present; initialize the correction to zero. Both supervise photo logits on paired visits with an auxiliary coefficient of 0.5, normalized by paired training mass. On photo-only visits, the ordinary primary loss supervises the photo head. BKD remains applied to the primary logits on eligible paired single-target cases only.

| Mode | Data / architecture |
|---|---|
| group_single | Run 21 group-weighted single-target control |
| multi_set | Run 22 unweighted mixed-target set-loss control |
| group_multi | Combined fractional group weighting and set loss with shared max head |
| routed_group_multi | Combined data with separate photo-only and paired heads |
| residual_group_multi | Combined data with photo logits and X-ray-dependent correction |

Cross all five modes with CE and BKD, three seeds. These ten arms retain the 2,098 draws/epoch and original optimizer schedule. Two additional CE arms use all 4,661 visits per epoch for the shared and residual mixed models. These are higher-training-budget experiments, separate from the matched comparisons. Total 36 fits. Select checkpoints on the fixed paired validation and evaluate all-photo and real photo-only validation. In addition, mask X-rays in the paired validation to measure the same cases under photo-only inference; this is an evaluation diagnostic, never used for checkpoint selection. Report ordinary and duplicate-weighted metrics, exact same-case clustered bootstrap comparisons, and fractional class mass.

No annotation changes, validation resplitting, test access or expert-review promotion. Generate with python "Khóa luận/_support/research-notes/package_run23.py". Attach the existing Run 12, 13, 21 and 22 outputs and the private multi-target train image bundle. Output runs/code_run23_specialists_v1. Keep images and checkpoints outside Git.
