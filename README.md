# AIC380 Lab 3: Plant Disease Baselines (PlantVillage, 38 classes)

Literature-backed baseline deep learning models, weight archiving and multi-metric benchmarking.
Task: classify a leaf image (`224x224x3`) into 38 crop-disease classes (softmax, cross-entropy loss).

| Baseline | Model | Type |
|---|---|---|
| 1 | Custom CNN (4 conv blocks, BatchNorm, GAP) | trained from scratch |
| 2 | MobileNetV2 | ImageNet transfer learning |
| 3 | ResNet-50 | ImageNet transfer learning |
| 4 | EfficientNet-B0 | ImageNet transfer learning |

Reference code (cited, not copied): `zaidmasudshaikh/plant-disease-detection`.
Background paper: Mohanty et al. (2016), doi:10.3389/fpls.2016.01419. The 2024-2026 papers are in `docs/literature_table.md`.
## Quick start: reload the trained weights (demo)

Weights are attached to the GitHub Release `v1.0-lab3` as `baselines_weights.zip` (too large for Git).

```bash
git clone https://github.com/DanishJamshed11/Plant-Disease---lab3.git
cd Plant-Disease---lab3
pip install -r requirements.txt
# download baselines_weights.zip from the Releases page, then:
unzip baselines_weights.zip      # creates saved_models/baselines/*.keras
python load_check.py             # reloads all 4 baselines and predicts a sample image
```

Results (locked test set, 8,212 images): see `experiments/lab3_baselines_table.md`.
## Run everything on Google Colab (GPU runtime)

```bash
!git clone <YOUR_REPO_URL> && cd plant-disease
!pip install -r requirements.txt
!python tests/test_logic.py                       # 5 s sanity check, no GPU needed

!python -m src.data_pipeline export               # downloads PlantVillage (~0.8 GB) into data/
!python -m src.data_pipeline split                # builds + LOCKS the split, writes saved_models/preprocessors/
!python -m src.data_pipeline verify

!python -m src.baselines.train_baselines --smoke  # 2-minute end-to-end check (outputs go to *_smoke/)
!python -m src.baselines.train_baselines          # the real run, all 4 models
!python -m src.metrics                            # test-set table, plots, gap-analysis inputs
!python load_check.py                             # the live in-lab verification
```

If `export` fails because the dataset columns differ, the script prints the feature names. Set
`image_col`, `label_col`, `leaf_col` in `configs/config.yaml` and rerun. If the dataset has no leaf ids,
you can use a class-per-folder copy (`python -m src.data_pipeline folder --src <dir>`); the split then falls back
to plain stratified and `split_report.json` records `grouped_by_leaf: false`, which you must state in the report.

Training tip: Colab sessions disconnect. Copy `saved_models/` and `experiments/` to Drive after each model
(`--models resnet50` trains a single model and merges it into the manifest).

## What maps to which rubric line

| Rubric | Where |
|---|---|
| Literature (15%) | `docs/literature_table.md` |
| Data pipeline and integrity (20%) | `src/data_pipeline.py`, `saved_models/preprocessors/` (`class_map.json`, `split_indices.json`, `splits.csv`, `preprocessing.json`), `experiments/split_report.csv` |
| 4 baselines and weights (35%) | `src/baselines/`, `saved_models/baselines/`, `saved_models/weights_manifest.json` |
| Metrics and gap analysis (30%) | `src/metrics.py`, `experiments/lab3_baselines_table.csv`, plots, `experiments/gap_analysis_inputs.json` |

## Leakage controls

* Original PlantVillage colour images only (not the pre-augmented Kaggle copy). Augmentation is on the fly, training split only.
* Split = class-stratified and grouped by physical leaf (`StratifiedGroupKFold`, 20 folds -> 14/3/3 = 70/15/15), fixed seed 42.
* `split_indices.json` is locked: the script refuses to overwrite it. Lab 4 must load the same file to get the identical test set.
* No scaler is fitted on any split. Normalisation is a fixed per-model function (`preprocessing.json`).

## Report outline (3-4 pages, PDF)

1. Literature table + problem definition (input shape, 38-class softmax, cross-entropy).
2. Split verification: paste `experiments/split_report.csv` and state leaf-grouping and the 70/15/15 ratios.
3. 4-baseline comparison: paste `experiments/lab3_baselines_table.md`, add learning curves and confusion matrices.
4. Gap analysis: write it from `experiments/gap_analysis_inputs.json` (most-confused class pairs, lowest-F1 classes)
   plus the params/size/latency columns. Only claim failure modes that your own numbers show.

## Group roles (each member commits their own files)

| Member | Files |
|---|---|
| A | `docs/`, report |
| B | `configs/`, `src/data_pipeline.py`, `tests/` |
| C | `src/baselines/`, `load_check.py` |
| D | `src/metrics.py`, `experiments/`, manifest check |

## Submission

```bash
git lfs install                       # ResNet-50 weights are over 50 MB
git add . && git commit -m "Lab 3 final"
git tag v1.0-lab3 && git push --tags
```

Rules respected: real local training (no LLM API wrappers), modular `.py` files, per-member commits.

---

# Lab 4: Proposed model and ablation study (tag `v2.0-lab4`)

Multi-scale residual CNN trained from scratch (4.16 M parameters) with label smoothing.

```bash
pip install -r requirements.txt
python src/inference.py --image leaf.jpg --gradcam overlay.png   # loads saved weights only
```

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| Custom CNN | 85.53 | 79.83 |
| MobileNetV2 | 94.73 | 92.63 |
| EfficientNet-B0 | 95.92 | 94.74 |
| ResNet-50 | 96.75 | 96.30 |
| **Proposed** | **99.00** | **98.76** |

The proposed model was trained for more epochs than the baselines.

| What | Where |
|---|---|
| Report | `Lab4_Technical_Report.pdf` |
| Model / training / ablation / evaluation | `src/proposed_model.py`, `src/train_proposed.py`, `src/ablation_study.py`, `src/evaluate_proposed.py` |
| Inference (`ModelPredictor`, Grad-CAM) | `src/inference.py` |
| Weights | `saved_models/proposed/`, `saved_models/ablations/` |
| Results | `experiments/lab4_ablation_table.csv`, `experiments/lab4/` |
| Kaggle notebooks used for the training runs | `notebooks/` |
