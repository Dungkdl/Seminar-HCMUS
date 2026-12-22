# Run 20 - Full photo-available training and optional X-ray

The data audit of the same code_v1 release found 4,225 photo-available train visits, but only 2,098 paired visits. Tooth Structure Loss falls from 554 to 43 cases when requiring radiographs. The paired validation cohort has 429 visits; all photo-available validation has 917. Identical full and selected image bags can have differing recorded targets. Pending annotation, duplicate and temporal reviews remain open.

## Design

Reuse the adapted Run 12 photo encoder and frozen Run 15 X-ray encoder, with the original two-branch Max Pooling Student. The X-ray feature branch outputs a zero vector when no real radiograph is available. Preserve original image selection, verified input hashes and patient/duplicate groups. The photo encoder is re-applied to all train and validation photos, using the per-seed Run 12 checkpoint. Each full-cohort experiment draws exactly 2,098 visits per epoch, the same number and optimizer steps as the paired control. Independently shuffled permutations are traversed cyclically, so all 4,225 visits are accessible across the first three epochs without oversampling a particular class. Record actual visit coverage and per-class support.

Each configuration uses CE and BKD, with three seeds (30 fits total).

| Training mode | Description |
|---|---|
| paired | Original paired Max Pooling control |
| full | All photo-available visits, optional X-ray |
| full_bag | Full cohort with inverse multiplicity of the recorded full pixel-bag signature |
| full_dropout | Full cohort with 25% random X-ray dropout on paired training visits |
| full_bag_dropout | Both changes |

The exact-bag weighting retains every recorded label and makes the total mass of each full image set equal. This is a duplicate sensitivity experiment, not an annotation correction. Where identical bags have conflicting labels, the weighted objective retains both targets. Weights are normalized once on the training population. [ModDrop](https://arxiv.org/abs/1501.00102) and [MICCAI 2025 multimodal dropout](https://papers.miccai.org/miccai-2025/0483-Paper2038.html) motivate the missing-modality training augmentation. The 25% probability is a fixed CODe experiment setting.

Only paired training visits have verified Run 13 OOF multimodal logits. BKD uses those targets on aligned visits, with global training-mass normalization to keep its expected scale comparable. Photo-only visits contribute CE and are excluded from KD. No clinical input to the Student.

Select checkpoints using the original 429 paired validation cases. Evaluate the selected models on the same paired validation, all 917 photo-available validation visits, and the natural photo-only subgroup. Report class F1/AP, aggregate metrics and grouped paired interval comparisons. Report duplicate-bag-weighted F1 as sensitivity on paired and full validation. No test selection or validation relabeling, and clinical/near-duplicate reviews remain pending.

## Execution

Generate notebook using python "Khóa luận/_support/research-notes/package_run20.py". Use the same four datasets and five notebook outputs as Run 14; Run 12 and Run 13 PRO 6000 are required. Output runs/code_run20_full_cohort_v1 has cohort_summary.json, mean_std.csv, per_seed.csv, metrics.json, paired_comparisons.json, input_proof.json, completed.json and individual fit records. The local expert priority queues are ignored and contain no adjudicated decisions. Private data, records and checkpoints remain outside Git.
