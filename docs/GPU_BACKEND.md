# CPU and CUDA backends

`--backend cpu` uses the CPU implementation. `--backend cuda` requires CUDA-enabled PyTorch and NVIDIA's runtime compiler (NVRTC). `--backend auto` selects CUDA when available, otherwise CPU. The first run can include compiler and device initialization.

CUDA accelerates gradient/FFT window preparation. Connected assignment, cleanup and guarded merging retain the same algorithm. Small floating-point differences can occur across devices and library versions.

`scripts/predict_image.py` accepts a georeferenced uint8 RGB raster, covering 64-band AlphaEarth data in the same CRS, and `--model-region ROI1|ROI2|ROI3`. A larger RGB requires an explicit 2048-square crop using `--row` and `--col`.

`scripts/predict_fullscene.py` processes images with both dimensions at least 2048 using independent native 2048-square tiles and deterministic row-major first-owner mosaics. `--workers` controls parallel tiles; `--superpixels` optionally writes an object-ID mosaic. ROI1 and ROI3 full scenes use their corresponding scene configurations and shared regional weights.

An optional `--split` raster contains graph-partition codes 0/1/2/255 on the RGB grid. Without it, inference builds one graph per tile. Coordinates retain the original parent frame when the CRS matches; different-CRS inputs use the new image frame.

AlphaEarth coverage can fall short of the RGB edge by at most one native AlphaEarth cell. Larger gaps are rejected. Existing aggregation and centroid fallback rules apply without resampling RGB.
