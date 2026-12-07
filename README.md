# Electric Scooter Parking Classification

An applied computer vision project investigating whether photographs can distinguish suitable from unsuitable e-scooter parking and identify specific parking problems. The project compares ImageNet-pretrained CNNs, image augmentation, and additional real versus AI-generated training images.

[View the complete experimental notebook](notebooks/scooter_parking_classification.ipynb) · [Dataset and setup notes](data/README.md)

## Project objective

Improper e-scooter parking can obstruct pavements and create accessibility issues. This project explores image-based classification as a potential screening tool, rather than an automated enforcement system. It investigates two questions: which transfer-learning baseline performs better, and whether additional real or synthetic images improve recognition of specific parking conditions.

![Scooter parking classification workflow from 508 labelled photos to binary and four-class test results](assets/scooter-parking-classification-overview.webp)

## Key results

| Task | Best observed configuration | Test accuracy | Macro-F1 |
|---|---|---:|---:|
| Binary classification | InceptionV3, baseline | 76.7% | 0.756 |
| Four-class classification | InceptionV3, additional real images, 30 epochs | 61.7% | 0.610 |

These are exploratory results on two different real-image test sets, not directly comparable across tasks or independently validated deployment estimates.

## Dataset

I collected and manually labelled 508 photographs of 52 recorded scooters across five sessions in Liverpool and Salford. I reviewed the labels myself using a small review app built with ChatGPT.

| Parking condition | Original images |
|---|---:|
| Suitable | 228 |
| Fallen | 85 |
| Leaning | 104 |
| Improper placement | 91 |
| **Total** | **508** |

Only image pixels were supplied to the models. Scooter IDs, session IDs and scene information were retained for grouping and analysis.

The original split contained 292 training, 100 validation and 116 test images. Related scooter and scene groups were kept together, including a merge after visual inspection. File matching, image readability and exact duplicate checks were performed. These checks reduce leakage risk but do not guarantee independence across locations.

## Methodology

- Exploratory data analysis, label review and group-aware partitioning.
- Transfer learning using MobileNetV2 and InceptionV3, with ImageNet preprocessing.
- Binary experiments with and without random image augmentation.
- Four-class InceptionV3 experiments with original real data, targeted synthetic images, synthetic images for all classes, and additional real photographs.
- Checkpoint selection using validation macro-F1; evaluation using accuracy, macro-F1, per-class precision/recall/F1 and confusion matrices.

## Binary classification

Original held-out set: 116 real photographs.

| Model | Training setup | Accuracy | Macro-F1 |
|---|---|---:|---:|
| InceptionV3 | Baseline | **76.7%** | **0.756** |
| InceptionV3 | Augmentation | 75.9% | 0.748 |
| MobileNetV2 | Baseline | 63.8% | 0.589 |
| MobileNetV2 | Augmentation | 65.5% | 0.618 |

The strongest binary configuration correctly identified 57 of 61 unsuitable photographs and 32 of 55 suitable photographs. It missed four unsuitable cases and produced 23 false alerts.

## Four-class classification

The following experiments share an extended test set of 128 real photographs, including 12 additional improper-placement images. The validation set remained unchanged.

| Training condition | Training images | Epoch limit | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| Original real data | 292 | 8 | 55.5% | 0.465 |
| Targeted AI additions | 324 | 8 | 53.9% | 0.490 |
| All-class AI additions | 414 | 8 | 60.2% | 0.587 |
| All-class real additions | 412 | 8 | 59.4% | 0.573 |
| All-class AI additions | 414 | 30 | 57.0% | 0.562 |
| All-class real additions | 412 | 30 | **61.7%** | **0.610** |

The best observed four-class configuration used 120 additional real training images (30 per class).

| Class | Precision | Recall | F1 | Test support |
|---|---:|---:|---:|---:|
| Suitable | 0.776 | 0.691 | 0.731 | 55 |
| Fallen | 0.909 | 0.588 | 0.714 | 17 |
| Leaning | 0.487 | 0.792 | 0.603 | 24 |
| Improper placement | 0.414 | 0.375 | 0.393 | 32 |

## Findings

- InceptionV3 outperformed MobileNetV2 on this binary test set; augmentation did not improve the best binary result.
- Targeted synthetic additions improved improper-placement F1 from 0.200 to 0.351 at eight epochs, despite reduced overall accuracy.
- All-class synthetic additions performed slightly better than real additions at eight epochs, but the ranking reversed at a 30-epoch limit (macro-F1 0.562 versus 0.610).
- Leaning and improper placement remain difficult to distinguish from a single photograph. These results support collecting more varied real scenes rather than assuming stronger augmentation will help.

## Limitations and next steps

- Small, geographically concentrated dataset and one seed per configuration.
- Validation contains one reviewed group and only four improper-placement examples.
- Labels were reviewed by the original annotator, not independently.
- Similar locations may occur across partitions; earlier test results informed later experiments. A new location-disjoint test set should be reserved before further model selection.
- Predictions are intended as a prompt for human review, not proof that parking is authorised or safe.

## Repository structure

```text
electric-scooter-parking-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── assets/
│   └── scooter-parking-classification-overview.webp
├── data/
│   └── README.md
└── notebooks/
    └── scooter_parking_classification.ipynb
```

## Running the project

Clone the repository (GitHub access is required while it is private), install dependencies, and open the notebook:

```bash
git clone https://github.com/Parsa-Jafargholi/electric-scooter-parking-classification.git
cd electric-scooter-parking-classification
pip install -r requirements.txt
jupyter notebook notebooks/scooter_parking_classification.ipynb
```

The notebook can be inspected without retraining. To rerun all experiments, follow the dataset setup notes and configure the paths for your environment.

The full experimental notebook requires the original private data and either the extracted local dataset layout or the Google Colab archive layout. The dataset, label CSV, and model checkpoints are not distributed here. Saved results are reported from the original Colab experiments; they have not been independently rerun for this repository update.

## Complete notebook

- [Full deep learning experiments notebook](notebooks/scooter_parking_classification.ipynb) — complete code and saved experimental outputs. GitHub may not render this large notebook; download it and open it locally in Jupyter if needed.

See [dataset setup notes](data/README.md) for the expected inputs.

## Technology stack

Python, pandas, matplotlib, Pillow, PyTorch, torchvision, scikit-learn and Google Colab.

## Privacy

The source photographs were captured in public settings and may include identifiable people or vehicle plates. Review and redact images before any public sharing. The raw dataset is not included in this repository.
