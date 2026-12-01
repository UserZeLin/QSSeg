# QSSeg

[中文文档](README.zh-CN.md) · [Running and evaluation](docs/PAPER_REPRODUCTION.md)

Adaptive superpixel segmentation and object-level remote-sensing classification.

Related manuscript: **Cross-Granularity Fusion via Scale-Adaptive Superpixels for Crop Classification and Agricultural Parcel Delineation**.

## Framework overview

![Framework illustration from the related manuscript](assets/paper_framework.jpg)

*Conceptual framework from the related manuscript.*

## Segmentation examples

Three stages on the same local crops: **ROI2 on the left, ROI1 on the right** in each image. These bundled illustrations use the `coarsened` profile; click an image to enlarge.

| 1. Quadtree partition | 2. Seed initialization | 3. Adaptive superpixels |
|:---:|:---:|:---:|
| [![Quadtree blocks and block centers in ROI2 and ROI1](assets/quadtree_centers.png)](assets/quadtree_centers.png) | [![Initialized superpixel seeds in ROI2 and ROI1](assets/initial_seeds.png)](assets/initial_seeds.png) | [![Adaptive superpixel boundaries in ROI2 and ROI1](assets/superpixels.png)](assets/superpixels.png) |
| Yellow lines mark quadtree blocks; red dots mark their centers. | Red dots show the gradient-adjusted initial seeds. | Red lines show the superpixel boundaries after clustering. |

[Classification example](assets/prediction_fill.png)

## Repository structure

```text
QSSeg/
├── assets/
├── config/
├── data/
│   ├── ROI1/
│   ├── ROI2/
│   ├── ROI3/
│   └── ROI2_paper/         # Parent imagery
│       └── evaluation/    # Evaluation materials
├── weights/
├── src/qgslic_demo/       # Segmentation, features and classification
├── scripts/              # Entry points
├── notebooks/
├── docs/
└── requirements.txt
```

## Installation

Use **Python 3.12** in a dedicated environment. CPU is supported; GPU acceleration is optional.

```bash
git clone https://github.com/UserZeLin/QSSeg.git
cd QSSeg
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in Windows PowerShell, or `source .venv/bin/activate` on Linux/macOS. Run subsequent commands from the repository root:

```bash
python -m pip install -r requirements.txt
python scripts/verify_bundle.py
```

## Usage

### 1. Run the bundled example

```bash
python scripts/run_demo.py --scene ROI2 --profile proposed --backend cpu --workers 1
```

For an interactive walkthrough:

```bash
python -m pip install -r requirements-notebook.txt
python -m jupyter lab
```

Open the [English notebook](notebooks/01_end_to_end_demo_en.ipynb) or [Chinese notebook](notebooks/01_end_to_end_demo.ipynb).

### 2. Check the bundled ROI2 reference

```bash
python scripts/reproduce_roi2_paper.py --profile proposed --backend cpu --workers 1
```

Input: `data/ROI2_paper/`; output: `outputs/proposed_roi2/`.

### 3. Predict your own georeferenced image

```bash
python scripts/predict_fullscene.py --rgb RGB.tif --alphaearth AE64.tif --model-region ROI2 --profile proposed --backend cpu --workers 1 --output outputs/new_roi2.tif --superpixels outputs/new_roi2_superpixels.tif
```

| Input | Requirements |
|---|---|
| `--rgb` | North-up georeferenced RGB `uint8` GeoTIFF; both dimensions ≥2048; valid pixels throughout |
| `--alphaearth` | ≥64 bands; matching CRS and full RGB coverage; retain the native satellite grid |
| `--model-region` | `ROI1`, `ROI2` or `ROI3`; select the corresponding regional profile |
| `--split` (optional) | Non-semantic graph groups 0/1/2/255 on the RGB grid; omit for a new scene |

To process one 2048×2048 crop, specify zero-based pixel offsets:

```bash
python scripts/predict_image.py --rgb RGB.tif --alphaearth AE64.tif --model-region ROI2 --profile proposed --backend cpu --row 0 --col 0 --output outputs/single_crop
```

[Class codes](docs/MODEL_CARDS.md) · [Evaluation rules](data/ROI2_paper/evaluation/README.md)

### 4. Inspect parameters and verify files

```bash
python scripts/print_parameters.py --profile proposed
python scripts/verify_bundle.py
```

[Usage guide](docs/PAPER_REPRODUCTION.md) · [CUDA setup](docs/GPU_BACKEND.md)

## Other examples

```bash
python scripts/run_demo.py --scene all --profile coarsened --backend cpu --workers 1
```

ROI1/ROI3 examples use `coarsened`.

[Source and licensing context](NOTICE.md).
