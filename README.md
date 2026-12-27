# Amazon deforestation detection

**Jonathan Guo · Computer vision · PyTorch**

Which signs of human activity can a model recognize in Amazon satellite imagery? This project compares four ResNet18 configurations on 40,479 labeled images from the [Planet Amazon dataset](https://www.kaggle.com/competitions/planet-understanding-the-amazon-from-space/data). Each image can carry several of 17 labels, including agriculture, roads, mining and selective logging. The model assigns tags to individual images. Measuring forest loss over time would require additional observations.

## Results

The full-data pretrained run achieved **19.3% higher macro F1** than the baseline (0.4921 → 0.5868) and **2.75× the baseline macro F1 across six rare classes** (0.1176 → 0.3233).

![Validation macro, micro and rare-class F1 for four ResNet18 configurations](results/overall.svg)

Macro F1 gives each label equal weight. Micro F1 pools predictions across labels, so common labels have more influence. Augmentation improved macro F1 by 5.9% relative to baseline, while micro F1 fell from 0.8305 to 0.8257.

These are **historical validation results** reconstructed from 68 confusion matrices. The full-data run used 8,109 validation images versus 8,127 for the other runs. Training volume, initialization and batch size also varied. The comparison cannot isolate the effect of pretraining.

### Rare classes

Six labels occur in fewer than 1% of all images each. For selective logging, the baseline detected 4 of 67 positive images and the full-data model detected 33 of 69. Both missed every slash-and-burn example.

![Per-label F1 for the baseline and full-data pretrained run across all six rare classes](results/rare.svg)

**Correction to the original report.** The reported 0.801 F1 belongs to agriculture. Primary forest scored 0.979, compared with 0.961 for predicting primary forest on every validation image. [Calculation and source figures](docs/RESEARCH_AUDIT.md)

## Method

- **Model** — ResNet18 with 17 sigmoid outputs, binary cross-entropy loss and Adam. The transfer learning configurations fine-tune ImageNet weights.
- **Experiments** — The baseline, augmentation and pretrained subset configurations use one third of the training pool. The fourth uses the full pool. Augmentation applies flips, rotations, affine transforms and color changes to training images.
- **Decision thresholds** — The notebooks search 100 cutoffs per label to optimize sample-averaged F2, which prioritizes recall. The archived evidence cannot establish a separate gain from tuning.

## Reproduce the results

Run from the repository root with Python 3.11+ and the standard library. No images, model weights or training are needed.

```bash
python3 scripts/recompute_metrics.py
python3 -m unittest discover -s tests -p 'test_metrics.py'
```

The script reads [transcribed confusion counts](data/confusion_counts.csv) and [dataset labels](data/train_v2.csv), then rebuilds the [summary](results/summary.csv), [per-class metrics](results/per_class.csv) and both charts. The [research audit](docs/RESEARCH_AUDIT.md) documents the calculations, original figures and limitations.

The [training notebooks](notebooks/) use a new shared validation split for future experiments. See [setup and validation](docs/VALIDATION.md) for instructions and [the archive](archive/) for the original paper, presentation, workbook and notebooks.

The project adapts teaching materials by Indu Panigrahi and Carlos Jimenez, which credit [Vincent Maladière’s ResNet18 notebook](https://www.kaggle.com/code/vincentmaladiere/pytorch-resnet18-0-93). Imagery and labels are credited to Planet and the competition contributors.
