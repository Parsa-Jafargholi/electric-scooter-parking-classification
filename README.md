# Electric Scooter Parking Classification

**Status:** Work in progress — data exploration and image preprocessing.

A student deep-learning project to classify whether an electric scooter is parked **suitably** or **unsuitably** from photographs. I collected the images myself in **Liverpool and Salford**, reviewed their labels, and am building a reproducible image-classification workflow.

## Dataset (self-collected)

- **508 photographs** of **52 recorded scooters** across **five collection sessions**.
- **228 suitable** and **280 unsuitable** parking images.
- Unsuitable examples have additional tags: **fallen (85)**, **leaning (104)** and **improper placement (91)**.
- The initial prediction task is **binary classification**; reason tags are retained for later analysis.
- The project uses scooter- and scene-aware groups to reduce leakage between training and evaluation images.

The photos and label CSV are **not included in this repository**. The notebook currently expects `scooter_labels_Final2_1.csv` and `Dataset_Images_Final.zip` in `/content/` (Google Colab).

## Work completed so far

1. Collected and individually reviewed images and parking labels.
2. Explored class distributions, parking reasons, collection sessions, and image properties.
3. Checked the correspondence between image files and labels; reviewed missing values, file readability, and exact duplicates.
4. Reviewed potentially overlapping scooter scenes and merged two related groups for splitting.
5. Assigned a fixed, group-aware baseline split: **292 training**, **100 validation**, **116 test** images.
6. Started image preprocessing for a **MobileNetV2 baseline** with resizing to 224×224 and ImageNet normalization.

## Current limitations and next steps

- **Training and evaluation results are not yet available.** The notebook currently stops at image preparation.
- A shared location can still appear across different groups; the split does not establish generalization to unseen locations.
- Labels were reviewed by the original labeller, not by an independent annotator.
- Validation contains only one merged group, so its coverage is limited.
- Next: create PyTorch datasets/loaders, train a baseline, assess performance on the fixed partitions, inspect errors, and compare limited augmentation or model variants.

## Notebook

[`notebooks/scooter_parking_eda_and_preprocessing.ipynb`](notebooks/scooter_parking_eda_and_preprocessing.ipynb)

The GitHub-friendly notebook keeps the original code and markdown, but saved cell outputs were cleared to reduce file size. It will require the original private dataset files to run.

## Tools

Python, pandas, matplotlib, Pillow, PyTorch, torchvision, Google Colab.

## Note on privacy

The source images were captured in public settings and may contain incidental people or identifying details. Review and redact images as necessary before sharing the dataset publicly.