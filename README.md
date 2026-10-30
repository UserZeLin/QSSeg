# QSSeg

QGSLIC superpixels, GCN filtering and AlphaEarth classification.

[中文](README.zh-CN.md) · [Notebook](notebooks/01_end_to_end_demo_en.ipynb) · [Files](DIRECTORY.md)

![Workflow](assets/framework6.png)

## Run

Python 3.12, from the repository root:

```bash
python -m pip install -r requirements-notebook.txt
jupyter lab notebooks/01_end_to_end_demo_en.ipynb
```

Set `FIGURE_PATH` and run all cells. For external images, supply a georeferenced 2048 × 2048 RGB image, `MODEL_REGION` and matching `ALPHAEARTH_PATH`.

```bash
python scripts/run_demo.py --profile coarsened
python scripts/run_demo.py --profile coarsened --backend cuda
python scripts/run_demo.py --profile coarsened --backend cuda --workers 3
python scripts/predict_image.py --rgb RGB.tif --alphaearth AE64.tif --model-region USA
python scripts/predict_fullscene.py --rgb RGB.tif --alphaearth AE64.tif --model-region USA --backend cuda --workers 6 --output outputs/fullscene.tif
```

Profiles: `coarsened` (default; selected `local_sensitive_edge050` settings), `local16`. Settings are in [config/profiles.json](config/profiles.json). Generated files are written to `demo_outputs/`, `outputs/` and `cache/`.

Print effective parameters with `python scripts/print_parameters.py`.

The default `auto` backend uses CUDA window features when available and compiled CPU cleanup. Connected region growth stays on the CPU; `--workers 3` runs the independent example crops concurrently. Select `--backend cpu` to run without CUDA. See [backend notes](docs/GPU_BACKEND.md).

## Example

Columns, left to right: ROI2 and USA_A. All stages show the same central 768 × 768 crops.

Quadtree grids and block centers

![Quadtree grids and block centers](assets/quadtree_centers.png)

Initial seed points

![Initial seed points](assets/initial_seeds.png)

Superpixel results

![Superpixel results](assets/superpixels.png)

Prediction fill

![Prediction fill](assets/prediction_fill.png)

Recreate these figures with `python scripts/render_readme_figures.py --update-readme-assets`.

## Additional commands

```bash
python -m pip install -r requirements-training.txt
python scripts/train_gcn.py --profile all
python scripts/calibrate_gcn.py --profile all
python scripts/compare_labels.py --profile coarsened
python evaluation/run_evaluation.py --profile coarsened
```

[Data and model notes](docs/MODEL_CARDS.md) · [Evaluation](evaluation/README.md) · [Changes](docs/CHANGES_20261020.md) · [Source information](NOTICE.md)
