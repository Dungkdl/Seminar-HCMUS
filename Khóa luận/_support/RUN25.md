# Run 25 — External tooth-level supervision

Run 23 recorded 66.25% paired and 66.14% all-photo validation Macro-F1. Run 24 reproduced the control exactly. Independent sigmoid supervision and class-specific whole-image attention did not improve the overall result. The next study brings in actual tooth-level annotated examples from an external dental dataset to increase the available lesion-specific supervision.

## Research rationale

- [DENTEX, MICCAI 2023](https://arxiv.org/abs/2305.19112) provides annotated tooth boxes and pathological categories in panoramic radiographs from three institutions.
- [CariesXrays, AAAI 2024](https://ojs.aaai.org/index.php/AAAI/article/view/30196) and [OralXrays-9, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Chen_OralXrays-9_Towards_Hospital-Scale_Panoramic_X-ray_Anomaly_Detection_via_Personalized_Multi-Object_CVPR_2025_paper.html) demonstrate the importance of local, multi-scale anomaly features and dense annotation for dental radiographs. Their full detection systems are different from the proposed visit-level transfer.
- [DINOv3](https://arxiv.org/abs/2508.10104) provides dense spatial representations. [DinoDental](https://arxiv.org/abs/2603.28297) investigates DINOv3 across dental modalities, model scales and input resolutions. Our study tests whether external tooth-level supervision can improve an established CODe visit classifier.

## External data

Use only the diagnosis train parquet of the pinned [DENTEX training repack](https://huggingface.co/datasets/tirandazdylan/dentex-panoramic/tree/c1a6e6e488e79abb6be4b2d0c662f021db6dbbd5), SHA256 be89066026604e4c70df1781768db9c333cdc641fe14e29e620a3d0534870247. The repack uses the original challenge training tier and film-grouped splits. It supplies 565 training films and 2,879 annotated tooth regions (492 impacted, 1,786 caries, 132 periapical lesion, 469 deep caries). CODe originates from a different clinical collection. DENTEX source provenance differs, while neither data source provides a cross-dataset patient identifier for direct linkage. Independent source validation and test partitions are unused. Prepare images at 448 pixels, preserving aspect ratio and projecting the bounding box coordinates exactly. Verify the pinned parquet hash, film counts, annotation counts and each prepared image checksum. Include upstream attribution and CC BY-NC-SA 4.0 terms for the private academic copy.

## Method

Use frozen DINOv3-B at 448 pixels to obtain dense 28×28 patch tokens. For each DENTEX tooth box, pool tokens by their geometric intersection with the box, then normalize the descriptor. Fit a four-class logistic probe (class-balanced, C=10) and class prototype means from these annotated regions. Evaluate probe Macro-F1 via five film-grouped folds within the source training partition, then fit on all external training regions.

For every selected CODe train/validation X-ray, extract 448-pixel descriptors and normalized dense features over valid 1×1, 3×3 and 5×3 patch windows. Compute four-class probe probabilities and cosine similarities to the four lesion prototypes, each summarized by a maximum and top-five mean (16 features per film). Standardize each score using unique CODe training radiographs only, flooring scale at 0.01 and clipping to five standard deviations. These are relative appearance evidence scores, with no background class or calibrated disease-presence interpretation. CODe can contain radiograph views different from the panoramic source. No source diagnoses are mapped directly onto CODe categories, and no new clinical localization labels or diagnoses are assigned.

Add an X-ray-only linear correction to the existing two-branch max classifier, initialized to zero. Pool the 16 evidence features across available X-rays. If none are present the correction is zero. The original photo projection is reused. Factorially compare native 224-pixel X-ray descriptors, 448-pixel descriptors, external tooth evidence with 224 descriptors and external evidence with 448 descriptors.

| Arm | X-ray input |
|---|---|
| group_multi_ce | Run 23 224 descriptors and set loss |
| highres_ce | 448 descriptors |
| dentex_ce | 224 descriptors and external evidence |
| highres_dentex_ce | 448 descriptors and external evidence |

All models use the same 4,661 mixed training visits, fractional group weights, 2,098 draws per epoch, paired selection, existing optimizer and three seeds (12 fits). Report per-class and cohort metrics, grouped bootstrap contrasts and external probe OOF performance. The CODe test remains sealed; clinical and temporal-alignment reviews remain unresolved.

## Execution

The external data preprocessing script expects the pinned train parquet at `_support/dist/run25-external/diagnosis-train.parquet` and produces an ignored private upload bundle. Generate the notebook with `python "Khóa luận/_support/research-notes/package_run25.py"`. Attach the same inputs as Run 24 plus `messi1231/clindistill-dentex-train-tooth-evidence-v1`. Output `runs/code_run25_tooth_evidence_v1`. Archive images, records, features, predictions and checkpoints stay outside Git.
