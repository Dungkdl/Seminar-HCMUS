# Run 17 - Global-local visual evidence

Run 15 Max Pooling + CE achieved 64.67% validation macro-F1 (4.31 points over mean CE). The existing image extractor reduces each selected photograph or radiograph to a single 1,536-dimensional descriptor after resizing to 224 pixels, and the student pools at visit level. This comparison motivates preserving regional detail.

## Research basis

The COde benchmark contains intraoral photographs, radiographs and visit-level clinical text ([dataset paper](https://www.nature.com/articles/s41597-026-07342-9)). The study continues the established image-only Student protocol and uses existing independently grouped multimodal Teacher logits for BKD.

[DINOv3](https://arxiv.org/abs/2508.10104) learns both global and spatially detailed visual representations. [GMIC, Shen et al., Medical Image Analysis 2021](https://arxiv.org/abs/2002.07613) combines whole-image context and local regions under weak supervision in mammography. [Multi-scale MIL, MICCAI 2025](https://papers.miccai.org/miccai-2025/0612-Paper1992.html) reports results on different lesion scales, with reviewer concerns about resolution confounding. [Dental caries detection in panoramic radiographs, Scientific Reports 2025](https://www.nature.com/articles/s41598-025-16591-4) uses tooth-level localization as part of a supervised detector. These works motivate local image evidence; their reported results apply to their own datasets and tasks.

## Experimental design

Maintain Run 15's paired visit cohort, three seeds, original selected images, adapted Run 12 photo checkpoint, frozen X-ray DINOv3-B, optimizer, early stopping, CE and BKD objectives. Verify Run 13 OOF target checksums and group assignment and Run 15 source/protocol hashes. Add four overlapping crops per source image, each 60% of the oriented original width and height, covering every pixel. Crop before resizing to 224. Use the existing encoder and descriptor normalization for both crops and whole images. This is a controlled global-local MIL adaptation with deterministic regions and weak visit supervision. Region labels and localization claims require separate annotation.

| Architecture | Visual evidence |
|---|---|
| mean | Global image descriptors, mean pooling (Run 13 replication) |
| max | Global image descriptors, max pooling (Run 15 replication) |
| local_photo | Whole images and four photo regions, max pooling |
| local_xray | Whole images and four X-ray regions, max pooling |
| local_both | Whole images and both sets of regions, max pooling |
| local_fused | Whole and regional max pools separately for each modality, learned scalar mixture |

For local_fused the global and local pools share projections. For each modality, h = (1-g) h_global + g h_local, g = sigmoid(W[h_global; h_local]+b). Initialize gate bias -2, preserving a predominantly global initialization. Other local arms add region descriptors as instances and use the same parameter count as max pooling. The comparisons isolate photo regions, X-ray regions, their combination, and separately pooled evidence fusion. Cross all six architectures with CE and BKD (36 Student fits). No additional Teacher or encoder training. X-ray regional features extracted once and photo features per adapted seed. Region extraction uses batches of up to 32 crops with OOM retry.

The primary controls are global max CE and global max BKD. Report per-seed and mean macro-F1, accuracy, per-class F1/AP, AUROC, calibration, patient-group paired bootstrap contrasts, and Run 13/15 reproduction. Test remains sealed. All comparisons are exploratory; pending clinical and temporal review statuses remain open.

## Kaggle

Generate notebook using python "Khóa luận/_support/research-notes/package_run17.py". Attach the same nine inputs as Run 15 plus the completed Run 15 notebook. Uses both Kaggle flat and namespaced mount layouts. Output runs/code_run17_global_local_v1 includes metrics.json, mean_std.csv, per_seed.csv, paired_comparisons.json, bag_subgroups.csv, input_proof.json, run13_reproduction.json, run15_reproduction.json, completed.json. Raw images, patient records, private outputs and checkpoints remain outside Git.
