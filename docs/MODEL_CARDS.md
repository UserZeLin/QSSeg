# Model inputs and outputs

- Both model families use 85 object features: 21 RGB/geometry features and 64 AlphaEarth features, standardized by the packaged model tensors.
- The binary GCN assigns an others probability. `config/profiles.json` supplies the rejection threshold; the MLP classifies retained objects. Others includes more than roads.
- ROI2 uses others code 9 and semantic classes 1, 2, 3, 4, 5, 6, 8. USA uses others code 1 and semantic classes 0, 4, 5, 24, 61, 121, 176, 236; USA code 0 is corn. Rejected output pixels are 65535.
- Checkpoints are region-specific. Coordinates use the parent-scene frame in `config/scenes.json`. Applying these weights to another region does not establish equivalent accuracy.
- `spatial_split.tif` contains graph-partition metadata, not semantic labels. It preserves the examples' edge construction; new-image inference does not borrow these partitions.
- Runtime segmentation parameters are in `config/profiles.json`, structural parameters in `config/structural.json`. Training, calibration and benchmark results are not part of this inference package.
