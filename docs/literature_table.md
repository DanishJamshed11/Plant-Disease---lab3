# Task 1: 2024-2026 literature table

Rubric: at least 4 peer-reviewed 2024-2026 journal papers, mapped to the chosen baselines.
Entries below were found by web search. Open each DOI/link yourself, confirm journal, year and authors,
and fill every `TODO` from the paper before submitting. Do not cite anything you have not opened.

| # | Paper (journal, year) | Link | Baseline it supports | Dataset | Architecture | Metrics / result | TODO |
|---|---|---|---|---|---|---|---|
| 1 | *Explainable Transfer Learning for Multi-Crop Plant Disease Identification Under Real-Field Conditions*, MDPI Automation 7(4):118, 2026 | https://doi.org/10.3390/automation7040118 | Baseline 1 (custom CNN) | multi-crop + field data from Iraq | custom CNN vs DenseNet-121 transfer model | accuracy, loss, precision, recall, F1; DenseNet-121 beat the custom CNN, 86-99% accuracy | authors, exact dataset list |
| 2 | *A lightweight and explainable CNN model for empowering plant disease diagnosis* (Mob-Res), Scientific Reports 15:30720, 2025 | https://www.nature.com/articles/s41598-025-94083-1 | Baseline 2 (MobileNetV2) | PlantVillage + Plant Disease Expert | MobileNetV2 + residual blocks | 99.47% accuracy on PlantVillage, 97.73% on the other set | authors, other metrics |
| 3 | *A hybrid deep learning model for robust and efficient plant leaf disease detection using ResNet50, PCA, and SVM*, Scientific Reports, 2026 | https://www.nature.com/articles/s41598-026-46085-w | Baseline 3 (ResNet-50) | PlantVillage, 38 classes | pretrained ResNet50 features + PCA + SVM | TODO | authors, volume, result |
| 4 | *Assessing the performance of domain-specific models for plant leaf disease classification: a comprehensive benchmark of transfer-learning on open datasets*, Scientific Reports 15:18973, 2025 | https://www.nature.com/articles/s41598-025-03235-w | Baseline 4 (EfficientNet-B0) and the general benchmark protocol | PlantVillage and other open datasets | many CNN/ViT backbones compared with transfer learning and fine-tuning | on PlantVillage all models exceed 94% after transfer learning, above 98.7% after fine-tuning | authors, EfficientNet-B0 row |
| 5 (backup) | *Comparative and edge-hybrid modeling of EfficientNetV2 and MobileNetV2 for multi-class crop disease classification with statistical validation*, Journal of Edge Computing 4(2):234-262, 2025 | https://doi.org/10.55056/jec.905 | Baselines 2 and 4 (accuracy vs latency/size) | PlantVillage + field images | EfficientNetV2, MobileNetV2, hybrid with ViT | MobileNetV2: 99.0% accuracy, 30.38 MB, 0.0938 s/image | check the journal is peer-reviewed enough for your instructor |
| 6 (backup) | *TomaNet-6H: towards transparent plant disease detection using a modified CNN with Grad-CAM for tomato leaves*, Frontiers in Plant Science, 2026 | https://www.ncbi.nlm.nih.gov/pmc/articles/PMC13739522/ (doi:10.3389/fpls.2026.1970111) | Baseline 1 (custom CNN) and Lab 4 Grad-CAM | PlantVillage tomato subset (10 classes) | XceptionNet, DenseNet121, 5-/6-layer CNNs, TomaNet-6H | TODO | authors, results |

Background (not counted in the 4): Mohanty, Hughes, Salathe (2016), *Using Deep Learning for Image-Based Plant Disease Detection*,
Frontiers in Plant Science 7:1419, https://doi.org/10.3389/fpls.2016.01419. Dataset: Hughes and Salathe (2015), arXiv:1511.08060.

Not usable as one of the 4: arXiv preprints and Scribd uploads (not peer-reviewed journals).
