# Adaptive Q-gSLIC Semantic Mapping

Compact source release of the proposed object-based mapping pipeline:

1. variance-guided quadtree decomposition;
2. GPU variable-scale SLIC with memory-bounded assignment;
3. feature-aware connectivity cleanup;
4. scene graph construction and conservative GraphSAGE filtering;
5. core-region AlphaEarth aggregation and lightweight MLP classification;
6. object-level semantic projection.

This is a **code-only** repository. Images, AlphaEarth embeddings, labels,
checkpoints, and experiment outputs are intentionally excluded.

## Repository layout

```text
run_inference.py
src/adaptive_qgslic/
  object_generator.py        optimized quadtree-vSLIC pipeline
  quadtree_vslic*.py         reference and CUDA computational cores
  graph_cpu.py               CPU graph builder
  graph_cuda.py              CUDA graph builder
  models.py                  GraphSAGE and MLP inference
  semantic.py                core aggregation and output fusion
  pipeline.py                end-to-end inference
  cli.py                     command-line interface
tests/
```

## Installation

Python 3.10 or newer and a PyTorch installation compatible with the local CUDA
runtime are recommended.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

## Inference

```bash
python run_inference.py \
  --rgb path/to/vhr_rgb.tif \
  --alphaearth path/to/alphaearth_64d.tif \
  --gcn-checkpoint path/to/gcn_model.pt \
  --mlp-checkpoint path/to/ae64_mlp.pt \
  --output-dir outputs/roi2 \
  --device cuda
```

The command writes `objects.tif`, `agricultural_mask.tif`,
`semantic_map.tif`, and `run_metadata.json`.

The default parameters reproduce the current ROI2 I2 configuration. The
four-level quadtree presplit is an ROI2-verified acceleration. For a new scene,
use `--presplit-depth 0` unless the mandatory top-level splits have been
verified independently.

The GCN probability is now used as a conservative agricultural gate and the
MLP prediction is used as the transmitted object's semantic class. This avoids
the disconnected benchmarking path in which both networks were timed but their
outputs were not used in the final raster.

## Parameters and external inputs

With the current checkpoints, the downstream GCN and MLP contain 10,049 and
18,591 learned values, respectively (28,640 total). This count excludes the
external AlphaEarth embedding generator because the pipeline consumes a
precomputed embedding GeoTIFF. Do not describe 0.02864 M as the parameter count
of an end-to-end AlphaEarth foundation model.

## Third-party boundary

The project uses the pixel-parallel/local-candidate idea described by gSLICr,
but does not include or call the gSLICr repository. See [NOTICE.md](NOTICE.md).
