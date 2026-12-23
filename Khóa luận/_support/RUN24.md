# Run 24 — Partial-positive supervision and disease-specific image evidence

Run 23 attained 66.25% paired, 66.14% all-photo and 62.70% photo-only validation Macro-F1. Caries, Tooth Structure Loss and Tooth Loss remained difficult. Run 18 had already investigated balanced softmax, balanced contrastive learning and classifier retraining with limited benefit. Run 22 investigated set, uniform and tail-weighted target objectives. The next study addresses the interaction between multiple recorded diseases and visit-level image aggregation.

## Research rationale

- [Cole et al., Multi-Label Learning From Single Positive Labels, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Cole_Multi-Label_Learning_From_Single_Positive_Labels_CVPR_2021_paper.html) motivates weak assume-negative (WAN) supervision when annotated positives are available and negative labels are uncertain. The existing set objective can reward a visit for predicting a single recorded disease. Independent logistic terms reward every recorded disease.
- [Ben-Baruch et al., Multi-Label Classification With Partial Annotations Using Class-Aware Selective Loss, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Ben-Baruch_Multi-Label_Classification_With_Partial_Annotations_Using_Class-Aware_Selective_Loss_CVPR_2022_paper.html) motivates caution with treating unrecorded diseases as negatives. We use a fixed weak-negative weighting and keep original annotations.
- [Lu et al., Data-efficient and weakly supervised computational pathology on whole-slide images, Nature Biomedical Engineering 2021](https://www.nature.com/articles/s41551-020-00682-w) motivates class-specific aggregation of weakly labelled image bags. Our adaptation adds disease-specific attention over whole photo and X-ray descriptors to the existing max-pooled classifier, with a zero-initialized correction. This is a visit-level evidence mechanism, without verified spatial localization.

## Design

Use the same 4,661 train visits, 2,098 draws per epoch, three seeds, verified encoder checkpoints, fractional group weights, optimizer schedule and validation splits as Run 23. Clinical BKD showed lower Macro-F1 on the previous mixed cohort and is excluded from this focused ablation. Existing clinical teacher outputs and previous experiments are preserved.

For recorded-positive set S and logits z, define a modified WAN objective: average softplus(-z) over S plus 0.5 times average softplus(z) over its complement. When the complement is empty the second term is zero. Unrecorded labels remain uncertain. The hybrid loss adds 0.5 times WAN to the original set loss. Coefficients are fixed before training.

| Arm | Model | Supervision |
|---|---|---|
| group_multi_ce | Shared max | Original set loss (Run 23 control) |
| group_multi_wan | Shared max | Modified WAN |
| group_multi_set_wan | Shared max | Set + 0.5 WAN |
| class_attention_ce | Max + class-specific correction | Set |
| class_attention_set_wan | Max + class-specific correction | Set + 0.5 WAN |

15 fits. Preserve the single recorded disease benchmark by selecting checkpoints on paired validation Macro-F1 and evaluating the same four cohorts as Run 23, including the X-ray masking diagnostic. The WAN logits are used for single-label argmax and softmax-based benchmark metrics; they are not calibrated multilabel prevalence estimates. Compare per-class and aggregate performance with group-clustered paired bootstrap intervals. Expert annotation review and temporal alignment remain unresolved. No held-out test is opened.

Generate using `python "Khóa luận/_support/research-notes/package_run24.py"`. Attach the Run 7, 12, 13 and 23 outputs, prepared release, frozen feature bank, research bank and private photo, X-ray and multi-target image datasets. The notebook output is `runs/code_run24_partial_positive_v1`.
