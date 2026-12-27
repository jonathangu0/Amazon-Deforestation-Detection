# Running new experiments

The [historical analysis](RESEARCH_AUDIT.md) uses only the Python standard library. The steps below apply to the four PyTorch notebooks.

1. Use Python 3.11+ with a compatible PyTorch and torchvision pair. Install the notebook dependencies with `python3 -m pip install -r requirements.txt`.
2. Obtain the [Planet training JPGs](https://www.kaggle.com/competitions/planet-understanding-the-amazon-from-space/data) under the competition terms. Place them in `data/train-jpg/` or set `AMAZON_IMAGE_DIR`.
3. Run `python3 scripts/prepare_splits.py` once from the root. Seed 101 creates a shared 20% random validation holdout and two training manifests. The smaller training set is a third of the larger one. The script refuses to overwrite an existing split directory.
4. Open a [notebook](../notebooks/) in Jupyter and run its cells in order. Pretrained configurations need access to ImageNet weights. Each run writes its configuration, best checkpoint, matching validation predictions and metrics under `runs/`.

These splits differ from the original study. The notebooks check for overlapping image IDs and save predictions with the corresponding lowest-loss checkpoint. Use a separate test set to assess thresholds selected on validation data.

## Checks

- `python3 -m unittest discover -s tests -p 'test_metrics.py'` verifies historical calculations and generated files without ML dependencies.
- `python3 -m unittest discover -s tests` also runs the synthetic notebook checks, including a small CPU training step. These checks require the notebook dependencies and do not measure satellite-image performance.
