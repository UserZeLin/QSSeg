# Structural QGSLIC → GCN → AlphaEarth classification

[English notebook](notebooks/01_end_to_end_demo_en.ipynb) · [中文 Notebook](notebooks/01_end_to_end_demo.ipynb) · [中文说明](README.zh-CN.md) · [Directory guide](DIRECTORY.md)

This is a **clean deployment release**: notebook outputs are cleared, and no generated predictions, partitions, metrics or run reports are included. Results are created only after you run the code. The images in `assets/` are static README illustrations.

## Workflow

![Object-level inference workflow](assets/framework6.jpg)

## USA_A: seeds, superpixels and reference-label fill

One native **2048×2048 USA_A** image is shown through three stages: **481 initial seeds**, **Structural QGSLIC superpixels**, and **reference labels filled into those same superpixels**.

![USA_A seeds, superpixels and reference-label majority fill](assets/usa_a_reference_demo.png)

The last panel assigns each superpixel the majority of its valid ground-truth labels and fills its original object ID. Corn=0 and others=1 remain valid reference classes; only reference NoData is excluded. **This panel is a GT-assisted illustration, not a model prediction or an accuracy result.**

Recreate the figure and export its label raster:

```bash
python scripts/render_usa_a_reference_demo.py
```

Running the command first segments the RGB image, then creates `provenance.json`, `reference_majority_fill.tif`, seed coordinates, per-object labels and figures under `demo_outputs/USA_A_reference_demo/`. These files are not shipped. The static README image is replaced only when `--update-readme-image` is explicitly supplied.

## Run the notebook

Use Python 3.12 from the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-notebook.txt
jupyter lab notebooks/01_end_to_end_demo_en.ipynb
```

Edit the notebook input cell and run all cells:

```python
FIGURE_PATH = ROOT / 'data/USA_A/rgb.tif'
MODEL_REGION = 'auto'
ALPHAEARTH_PATH = None
RESEGMENT = True
```

The notebook starts with empty cells and executes the full **single-image inference** workflow, including GCN/MLP predictions and intermediate figures. It recomputes superpixels from RGB without requiring saved partitions. English outputs are generated under `demo_outputs/single_image_en/`; Chinese outputs under `demo_outputs/single_image/`. These inference outputs are separate from the reference-filled illustration above.

For a new image, provide a fully valid georeferenced 2048×2048 uint8 RGB GeoTIFF, set `MODEL_REGION='USA'` or `'ROI2'`, and supply the matching 64-band `ALPHAEARTH_PATH` with the same CRS and complete coverage. Packaged examples automatically select their inputs and checkpoints.

## Repository code

| File or directory | Responsibility |
|---|---|
| [structural.py](src/qgslic_demo/structural.py) | Budgeted GPV+MTD quadtree and ISLAND64 refinement. |
| [dispersion.py](src/qgslic_demo/dispersion.py) | Structural descriptors used to prioritize tree splits. |
| [vendor/](src/qgslic_demo/vendor/) | Optimized variable-scale SLIC implementation. |
| [features.py](src/qgslic_demo/features.py) | Object-core statistics, AlphaEarth aggregation and adjacency features. |
| [models.py](src/qgslic_demo/models.py) | GCN and MLP network definitions and forward computation. |
| [pipeline.py](src/qgslic_demo/pipeline.py) | Input loading, segmentation, graph filtering, classification, centers, raster filling and export. |
| [visualize.py](src/qgslic_demo/visualize.py) | Workflow diagrams and stage visualizations. |
| [run_demo.py](scripts/run_demo.py) | Run the packaged inference examples. |
| [execute_notebook.py](scripts/execute_notebook.py) | Execute and save either language notebook. |
| [render_usa_a_reference_demo.py](scripts/render_usa_a_reference_demo.py) | Generate the USA_A seed/superpixel/reference-fill figure shown above. |

`config/` records settings; `data/` supplies RGB, AlphaEarth, reference labels and split inputs; `weights/` contains frozen checkpoints. `demo_outputs/` and `cache/` are created at runtime and ignored by Git. Network definitions and inference code are included; standalone training loops are not. See [DIRECTORY.md](DIRECTORY.md) for the layout and [model cards](docs/MODEL_CARDS.md) for checkpoint details. Optional fresh scoring is documented in [evaluation/README.md](evaluation/README.md).

## Verify and package

```bash
python scripts/build_release.py --zip
python scripts/verify_bundle.py
```

The build command clears notebook outputs and excludes all runtime output folders from the package. The default verifier checks the clean release, inputs and weights. After running inference, use `python scripts/verify_bundle.py --outputs` to validate newly generated exports. `manifest.json` records release-file SHA256 hashes. Source and licensing information is in [NOTICE.md](NOTICE.md).
