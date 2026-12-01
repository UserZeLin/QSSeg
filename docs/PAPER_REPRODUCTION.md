# Running and evaluation

Run commands from the repository root using Python 3.12. Installation and sample commands are in the [README](../README.md).

## Bundled ROI2 reference check

```bash
python scripts/reproduce_roi2_paper.py --profile proposed --backend cpu --workers 1
```

The command runs frozen-model inference from the parent RGB, native-grid AlphaEarth data and graph-group metadata in `data/ROI2_paper/`. It writes the parent prediction, extracts the fixed evaluation regions and computes their scores. Reference identity is checked against the bundled result metadata.

Outputs are in `outputs/proposed_roi2/`: `parent_prediction.tif`, `parent_superpixels.tif`, region predictions, `metrics.json` and `reproduction_check.json`. A reference mismatch raises an error.

This command checks the packaged configuration and scene. The manuscript's experiments have their own model and evaluation scopes.

## Evaluate generated predictions

```bash
python data/ROI2_paper/evaluation/evaluate.py --prediction-root outputs/proposed_roi2
```

The prediction directory must contain `region_1/prediction.tif` and `region_2/prediction.tif` on the original grids. The smaller evaluation crops supply labels and masks; use the parent imagery for inference.

Score target classes 1/2/3/4/5/6/8 within the fixed masks. Ignore GT0/7/9 and nodata. Rejected or unknown predictions on target GT count as errors. Sum region confusion matrices before calculating the metrics. See [evaluation data](../data/ROI2_paper/evaluation/README.md).

Saved `prediction.tif` files are paired with their own `reference_metrics.json`. The optional `--check-reference` verifies that saved reference; it does not generate predictions. Fresh runs use their generated outputs and selected-profile reference metadata.

## Settings

```bash
python scripts/print_parameters.py --profile proposed
python scripts/verify_bundle.py
```

Profiles, scene metadata and spatial settings are in `config/`. Region-specific checkpoints are in `weights/`. Select `proposed` for the bundled ROI2 reference, or `coarsened` for ROI1/ROI3 examples. [Region class codes](MODEL_CARDS.md) · [CPU/CUDA setup](GPU_BACKEND.md) · [Source information](../NOTICE.md).
