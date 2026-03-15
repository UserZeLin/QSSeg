# ROI2 Map Pipeline

This folder is a publication-ready subset of the code used in the paper workflow. It reorganizes the core scripts into a single place, removes machine-specific hardcoded paths, and exposes each stage as a command-line script.

## Included scripts

- `quadtree_vslic.py`: quadtree-initialized variable-scale SLIC superpixel segmentation for RGB GeoTIFFs.
- `GCN_superpixel_04.py`: GraphSAGE training for road vs. non-road superpixel classification.
- `GCN_inference.py`: GraphSAGE inference that exports road masks from superpixel graphs.
- `train_ae64_rf.py`: Random Forest training on 64-dimensional AlphaEarth embeddings.
- `train_ae64_classifier.py`: MLP baseline on the same AE64 embeddings.
- `fill_GDAL.py`: fills each superpixel with the class sampled from a predicted raster and writes GeoTIFF output.
- `gcn_common.py`: shared feature extraction and graph construction utilities for the GCN stage.

## Mapping from the original project

- Original `Codes/quadtree_vslic.py` -> `paper_release/quadtree_vslic.py`
- Original `GCN/Code/GCN_superpixel_04.py` -> `paper_release/GCN_superpixel_04.py`
- Original `GCN/Code/GCN_inference.py` -> `paper_release/GCN_inference.py`
- Original `FR_AlphaEarth_classify/train_ae64_rf.py` -> `paper_release/train_ae64_rf.py`
- Original `FR_AlphaEarth_classify/train_ae64_classifier.py` -> `paper_release/train_ae64_classifier.py`
- Original `Codes/fill_GDAL.py` -> `paper_release/fill_GDAL.py`

## Workflow

1. Run `quadtree_vslic.py` on RGB imagery to produce superpixel labels.
2. Train the road/non-road GCN with `GCN_superpixel_04.py`.
3. Run `GCN_inference.py` to predict road masks on new image tiles.
4. Train the species classifier on AE64 embeddings with `train_ae64_rf.py`.
5. Use `fill_GDAL.py` to transfer predicted class values back to the superpixel polygons and export the final GeoTIFF.

## Data conventions

- Image tiles are GeoTIFF files.
- For the GCN training script, the first 3 bands are RGB and one extra band stores pixel labels.
- Superpixel rasters are named `<stem>_slic.tif`.
- AE64 training tables are CSV files with 64 feature columns named `A00` to `A63` and one `label` column.

## Example commands

### 1. Superpixel segmentation

```bash
python quadtree_vslic.py ^
  --input data/tiles/tile_001.tif ^
  --output_labels outputs/quadtree/tile_001_slic.tif ^
  --output_vis outputs/quadtree/tile_001_vis.tif
```

### 2. Train the road GCN

```bash
python GCN_superpixel_04.py ^
  --img_dir data/gcn/train_tiles ^
  --sp_dir data/gcn/superpixels ^
  --model_path outputs/gcn/gcn_model.pt ^
  --pred_dir outputs/gcn/train_predictions
```

### 3. GCN inference

```bash
python GCN_inference.py ^
  --img_dir data/gcn/infer_tiles ^
  --sp_dir data/gcn/superpixels ^
  --model_path outputs/gcn/gcn_model.pt ^
  --out_dir outputs/gcn/infer_predictions
```

### 4. Train the AE64 Random Forest

```bash
python train_ae64_rf.py ^
  --csv data/ae64/train.csv ^
  --out_dir outputs/ae64_rf
```

### 5. Fill superpixels with predicted classes

```bash
python fill_GDAL.py ^
  --labels_dir data/gcn/superpixels ^
  --class_map outputs/ae64_rf/predicted_map.tif ^
  --out_dir outputs/final_map ^
  --mask_map outputs/gcn/infer_predictions/mosaic.tif ^
  --preserve_value 255
```

## Notes for GitHub release

- Add a project-level `.gitignore` so large rasters, checkpoints, and temporary outputs are not committed.
- Replace local dataset names in the examples with the public dataset paths you want to document.
- If you publish trained weights, document the exact training split and preprocessing settings.
