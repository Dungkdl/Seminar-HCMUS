# Run 14 - Class-aware reliability and decoupled distillation

Run 13 PRO 6000 obtained 62.14% Macro-F1 using Balanced KD vs 60.36% CE. Its original reliability allocated only 0.116% of total KD weight to Tooth Structure Loss (43/2098 train visits) and 76.05% to Malocclusion. Run 14 checks whether class-aware reliability corrects this suppression and whether decoupled distillation better transfers dark knowledge.

## Study design

Use the same 2,098 train and 429 validation visits, patient-group folds, adapted Run 12 photo encoder and projection per seed, frozen X-ray encoder, two-branch Student, optimizer schedule and three seeds. Reuse Run 13 PRO 6000 OOF visual and multimodal targets after verifying their checksums, ID order, fold plan and correctness. Teachers remain independent of each held-out patient group. Test remains closed.

All trained arms use hard-label CE plus the specified KD loss (CE only for the control). Temperature 2 and KD coefficient 1 match Run 13.

| Arm | KD objective |
|---|---|
| ce | None |
| balanced_kd | Run 13 effective-number adjusted teacher distribution |
| reliability_balanced_kd | Run 13 reliability-weighted BKD |
| class_normalized_bkd | BKD with r_i / mean(r within true class) |
| class_uniform_bkd | BKD with weight n/(C * sum(r within true class)) * r_i |
| dkd | Target-vs-rest and non-target conditional KL, equal coefficients |
| group_balanced_kd | Frequency-group cross KL and within-group KL |
| class_normalized_group_kd | Group KD with class-normalized reliability |

Both proposed class normalizers preserve the relative sample weights and zeros within each class. The first distributes total weight according to class sample count. The second assigns equal total weight to each class. The experiment fails if any class lacks positive reliable OOF mass. Report mass and maximum normalized per-visit weight to expose amplified rare-class targets.

[Decoupled KD, Zhao et al., CVPR 2022](https://arxiv.org/abs/2203.08679) separates the target-vs-rest KL and conditional non-target KL. Use the equal-coefficient ablation setup with common Run 13 temperature and training schedule. [Distilling Balanced Knowledge from a Biased Teacher, Kim, CVPR 2026](https://arxiv.org/html/2506.18496v2), Eq. 9-14: group classes by descending train count into three equal-size rank groups, rebalance teacher cross-group probabilities by inverse batch group mass and normalize per visit, and sum conditional KL within groups. Use T=2, alpha=beta=1 as a controlled task adaptation, including T-squared scaling. The six-class rank partition and these hyperparameters are Run 14 choices. Class-normalized group KD is a proposed extension to that loss.

[Long-tail learning via logit adjustment, Menon et al., ICLR 2021](https://arxiv.org/abs/2007.07314) provides post-hoc logit correction z_c - tau log(train prior_c). Evaluate fixed tau=0.25, 0.5, 1.0 for the CE and BKD checkpoints as exploratory diagnosis; these six settings require no retraining and do not select any parameters on test.

## Execution and artifacts

24 Student fits and 42 method/seed evaluations; no new Teacher fit. Generate notebook with python "Khóa luận/_support/research-notes/package_run14.py". Use inputs of Run 13 PRO 6000 plus its completed notebook output. Attach all previous datasets and outputs. Output runs/code_run14_class_aware_kd_v1 contains mean_std.csv, per_seed.csv, metrics.json, paired_comparisons.json, reliability_mass.csv, input_proof.json, run13_reproduction.json and completed.json. Report Macro-F1, accuracy, per-class AP and calibration and paired patient-group bootstrap comparisons. Multiple comparisons are exploratory and intervals are conditional on the fitted models. Clinical and annotation reviews remain pending. Keep cohort records, raw predictions and checkpoints outside Git.
