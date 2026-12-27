# Amazon Deforestation Detection

Multi-label classification of Amazon satellite imagery using PyTorch and ResNet18. This project investigates how transfer learning, training dataset size, and data augmentation affect the identification of land cover and human activity in the Amazon rainforest.

The [Planet Amazon dataset](https://www.kaggle.com/competitions/planet-understanding-the-amazon-from-space/data) contains 40,479 satellite images annotated across 17 categories, including agriculture, mining, selective logging, and primary forest. Class frequencies vary by as much as 375:1, making the detection of underrepresented categories a central challenge.

## Results

The best-performing configuration achieved a **19.3% improvement in macro F1** over the baseline and **2.75× baseline macro F1 across six rare classes**.

| Model Configuration | Macro F1 | Micro F1 |
|---|---:|---:|
| Baseline ResNet18 | 0.4921 | 0.8305 |
| Data Augmentation | 0.5209 | 0.8257 |
| Transfer Learning — Partial Dataset | 0.5226 | 0.8343 |
| **Transfer Learning — Full Dataset** | **0.5868** | **0.8552** |

![Model performance comparison](results/overall.svg)

Macro F1 weights each class equally, providing a more representative measure of performance on imbalanced datasets. Data augmentation improved macro F1 by 5.9%, despite a slight decline in micro F1.

### Rare-Class Performance

Six categories individually account for less than 1% of the dataset. The full-data pretrained model improved their combined macro F1 from 0.1176 to 0.3233, with particularly notable gains in selective logging, artisanal mining, and conventional mining detection.

![Rare-class performance comparison](results/rare.svg)

Selective logging recall increased from 6.0% to 47.8%. Slash-and-burn activity remained undetected by both configurations, illustrating the difficulty of learning from extremely limited training examples.

## Methodology

Four ResNet18 configurations were evaluated to investigate the effects of weight initialization, training dataset size, and image augmentation.

- **Architecture:** ResNet18 with 17 sigmoid outputs, binary cross-entropy loss, and the Adam optimizer.
- **Transfer learning:** Fine-tuning models initialized with pretrained ImageNet weights.
- **Data augmentation:** Random flips, rotations, affine transformations, and color adjustments.
- **Threshold optimization:** Independent classification thresholds selected by evaluating 100 candidates per label against sample-averaged F2.

Model performance was evaluated using precision, recall, F1, and per-class confusion matrices.

## Reproducing the Results

The reported metrics can be reproduced with Python 3.11 or later using only the standard library. Model training, checkpoints, and satellite imagery are not required.

```bash
python3 scripts/recompute_metrics.py
python3 -m unittest discover -s tests -p 'test_metrics.py'
```

The analysis reconstructs performance metrics from 68 archived confusion matrices and generates the summary tables, per-class results, and visualizations.

- [Summary metrics](results/summary.csv)
- [Per-class metrics](results/per_class.csv)
- [Training notebooks](notebooks/)
- [Training and validation instructions](docs/VALIDATION.md)
- [Original research materials](archive/)

## Experimental Limitations

The results are reconstructed from historical validation data. The full-data experiment used a different validation split, and training configurations varied in dataset size, initialization, and batch size. Consequently, the observed performance gains cannot be attributed to any single technique.

The revised training notebooks use a consistent validation split for future experiments. The [research audit](docs/RESEARCH_AUDIT.md) documents the reconstruction methodology, corrections to the original reported metrics, and experimental limitations.

The models classify features within individual satellite images rather than measuring changes in forest coverage over time.