# Reconstructing the validation results

The [original presentation](../archive/reports/Jonathan%20Data%20Science%20Distinction%20Presentation.pptx) contains one confusion matrix per label per experiment. Slide 23 identifies the labels. Slides 24–25 identify the four runs. The [input CSV](../data/confusion_counts.csv) preserves the figures’ row order and the printed TP, FP, FN and TN counts. Each source image is available inside the presentation under `ppt/media/`.

| Run | Slide label | Source image | Validation images | Batch size in code |
|---|---|---|---:|---:|
| Baseline | Barebones | image21.png | 8,127 | 128 |
| Augmentation | Data Augmentation | image26.png | 8,127 | 128 |
| Pretrained subset | Pretrained - Fraction | image27.png | 8,127 | 64 |
| Pretrained full | Pretrained - All | image20.png | 8,109 | 64 |

## Calculations

[Recompute metrics](../scripts/recompute_metrics.py) checks that each run has exactly one matrix for every dataset label and that each matrix sums to the expected validation size. The [per-class output](../results/per_class.csv) includes positive support, precision, recall, F1, F2 and an always-positive comparison. Blank precision means the model made no positive predictions.

- Per-label F1 = `2TP / (2TP + FP + FN)`. Macro F1 averages the 17 scores, including zeros. Micro F1 uses the same formula after summing counts across labels.
- Rare macro F1 averages the six labels with prevalence below 1% in the [full label table](../data/train_v2.csv). They are selective logging (340), artisanal mining (339), blooming (332), slash and burn (209), blowdown (101) and conventional mining (100). The CSV retains the dataset spelling `artisinal_mine`.
- The [summary](../results/summary.csv) uses unrounded scores. Relative macro improvement is `100 × (full / baseline − 1)` = 19.26%, equivalent to 9.48 F1 percentage points. The rare-class ratio is `full / baseline` = 2.7494×. Both comparisons use the randomly initialized subset baseline.

## Corrections

The [paper](../archive/reports/Jonathan%20Data%20Science%20Distinction%20Paper.docx) and [workbook](../archive/Data%20Science%20Distinction%20Sets.xlsx) assign the top-left matrix to primary forest. Slide 23 places agriculture there and primary forest fourth in the top row. The full-data counts give the following comparisons.

| Label | TP | FP | FN | TN | F1 | Always-positive F1 |
|---|---:|---:|---:|---:|---:|---:|
| Agriculture | 2,332 | 1,012 | 144 | 4,621 | 0.801 | 0.468 |
| Primary forest | 7,477 | 291 | 26 | 315 | 0.979 | 0.961 |

Always-positive F1 is `2P / (N + P)`, where P is the number of actual positives and N is the validation size. For augmentation, workbook cell Data!C5 lists 2,332 agriculture true positives. The figure shows 2,322, which yields the correct total of 8,127 and F1 of 0.777.

## Limits of the evidence

- The archive contains no original checkpoints, prediction arrays, split manifests or training outputs in the four training notebooks. Configuration names come from the slides. The reconstruction verifies arithmetic and cannot authenticate the weights or recover image identities.
- The full-data validation set differs in size. Matching class counts for the three subset runs do not prove identical image IDs. Batch size also varies. No repeated seeds or independent test results are available.
- Rare-class estimates are sensitive to a few predictions. For example, conventional mining has only 13–16 validation positives. The six-class average is a retrospective analysis.
- The notebooks search thresholds sequentially from 0.00 to 0.99, starting at 0.20, using sample-averaged validation F2. The workbook calculates F1 separately. The matrices cannot recover per-image F2 or the improvement over fixed thresholds. Tuning and scoring on the same data can overstate performance.
