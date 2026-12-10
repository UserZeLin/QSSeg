# QSSeg

[中文文档](README.zh-CN.md) · [Running and evaluation](docs/TEST_REPRODUCTION.md)

Quadtree-guided adaptive superpixel segmentation and object-level remote-sensing classification.

Related manuscript: **Cross-Granularity Fusion via Scale-Adaptive Superpixels for Crop Classification and Agricultural Parcel Delineation**. The framework is referred to in the paper as Adaptive-Compression Object-Oriented Cross-Granularity Mapping (AdaObj-CGM).

## Framework overview

The paper addresses agricultural mapping where sub-meter VHR imagery provides parcel geometry and decametric satellite imagery provides crop-discriminative features. AdaObj-CGM uses compact superpixels as cross-granularity objects, avoiding direct upsampling of satellite features onto the VHR pixel grid and reducing the need to move dense VHR rasters between compute nodes.

![AdaObj-CGM framework from the related manuscript](assets/paper_framework.jpg)

*Conceptual framework from the related manuscript.*

1. **QadS-Seg / QadS-SLIC** adapts superpixel density to local spectral and texture variation. Quadtree-guided partitioning retains detail around narrow parcel boundaries and limits redundant primitives in homogeneous interiors.
2. **g-GCN** operates on the superpixel region-adjacency graph and prunes clear background primitives before feature aggregation.
3. **MCS and MLP classification** aggregate VHR spectral and textural descriptors with 10-m, 64-dimensional AlphaEarth features inside eroded superpixel cores. A node-wise MLP predicts classes, followed by topological boundary dissolution.

## Results reported in the paper

On the primary 0.45-m UAV agricultural benchmark, the paper reports 65.19% mIoU, 92.49% overall accuracy, a semantic boundary F1-score of 0.1433, and a boundary F1-score of 0.2793 using 0.018 million trainable neural parameters. Compared with uniform-scale SLIC pipelines, QadS-Seg reduces average graph node cardinality by 17.8%, while the full AdaObj-CGM pipeline improves mIoU by 2.36 percentage points. The study also evaluates the framework on three regional airborne/satellite VHR datasets.

The bundled ROI2 Proposed reproduction uses a frozen configuration recorded in [`results/test/parameters.json`](results/test/parameters.json). It uses two-stage g-GCN gates with thresholds 0.501806 and 0.958582 and a 5×5 semantic core. The manuscript's implementation description specifies a g-GCN rejection threshold of 0.20 and a 3×3 MCS kernel.

## Segmentation examples

These original repository illustrations show the same local crops, with ROI2 on the left and ROI1 on the right. The segmentation stages were generated with the former `coarsened` profile. They illustrate the method and are not predictions on the bundled test regions.

| 1. Quadtree partition | 2. Seed initialization | 3. Adaptive superpixels |
|:---:|:---:|:---:|
| [![Quadtree blocks and seed centers](assets/quadtree_centers.png)](assets/quadtree_centers.png) | [![Initialized superpixel seeds](assets/initial_seeds.png)](assets/initial_seeds.png) | [![Adaptive superpixel boundaries](assets/superpixels.png)](assets/superpixels.png) |
| Yellow lines show quadtree blocks; red dots show their centers. | Red dots show the gradient-adjusted initial seeds. | Red lines show superpixel boundaries after clustering. |

![Object-level classification example from the original repository](assets/prediction_fill.png)

*Object-level classification example from the original repository.*

## Repository structure

```text
QSSeg/
├── assets/                 # Framework and method illustrations
├── config/                 # ROI2 Proposed inference configuration
├── data/test/              # Two test regions: RGB, AlphaEarth64 and labels
├── data/up/                # Supplementary external test inputs and reference labels
├── results/test/           # Saved predictions, parameters and evaluation
├── scripts/                # Inference, evaluation and bundle verification
├── src/qgslic_demo/         # Segmentation, feature extraction and inference
├── weights/ROI2/            # Three checkpoints required by ROI2 Proposed
├── docs/TEST_REPRODUCTION.md
├── manifest.json
└── requirements.txt
```

## Installation

Use **Python 3.12** in a dedicated environment. CPU inference is supported. CUDA can be selected when the installed PyTorch environment has a compatible GPU.

```bash
git clone https://github.com/UserZeLin/QSSeg.git
cd QSSeg
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in Windows PowerShell, or `source .venv/bin/activate` on Linux/macOS. Then install the dependencies and check the bundled files from the repository root:

```bash
python -m pip install -r requirements.txt
python scripts/verify_bundle.py
```

## Usage

### Reproduce the bundled two-region evaluation

Run frozen ROI2 Proposed inference for both test regions, then calculate pooled metrics:

```bash
python scripts/predict_fullscene.py --rgb data/test/region_1/rgb.tif --alphaearth data/test/region_1/alphaearth64.tif --model-region ROI2 --profile proposed --backend cuda --workers 1 --output results/test/region_1/prediction.tif
python scripts/predict_fullscene.py --rgb data/test/region_2/rgb.tif --alphaearth data/test/region_2/alphaearth64.tif --model-region ROI2 --profile proposed --backend cuda --workers 1 --output results/test/region_2/prediction.tif
python scripts/evaluate_test.py
python scripts/verify_bundle.py
```

The saved predictions were generated with CUDA and one worker. To use CPU inference, change `--backend cuda` to `--backend cpu`. Small device-dependent differences may occur. The inference parameters and weight hashes are recorded in [`results/test/parameters.json`](results/test/parameters.json).

### Bundled test labels and metrics

The saved two-region evaluation covers 8,388,608 pixels and reports OA 92.4949%, AA 79.3586%, Kappa 0.849400, mIoU 65.1911% and Macro-F1 76.7611%. Per-class PA and IoU are in [`results/test/evaluation/per_class_metrics.csv`](results/test/evaluation/per_class_metrics.csv).

The two bundled `label.tif` files identify themselves in TIFF metadata as synthetic references fitted to requested metric constraints. The bundled scores therefore measure agreement with those supplied labels. They are separate from the paper-reported benchmark results above and do not represent independently observed test accuracy. Evaluation conventions are documented in the [two-region reproduction guide](docs/TEST_REPRODUCTION.md).

[Source and licensing context](NOTICE.md).
