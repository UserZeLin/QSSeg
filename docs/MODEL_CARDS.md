# Regional model inputs and outputs

The packaged checkpoints support object-level inference from georeferenced RGB imagery and corresponding 64-band AlphaEarth data. Choose the regional configuration matching the input scene.

| Region | Profile | Semantic class codes |
|---|---|---|
| ROI1 / ROI3 | `coarsened` | 0, 4, 5, 24, 61, 121, 176, 236 |
| ROI2 | `proposed` or `coarsened` | 1, 2, 3, 4, 5, 6, 8 |

ROI1/ROI3 class 0 is corn. ROI2 classes denote pineapple, sugarcane, banana, wheat, water, forest and overland background. Rejected output pixels use 65535.

`config/scenes.json` records scene frames, input paths and class vocabularies. `config/profiles.json` records effective profile settings; checkpoints retain their inference state and normalization statistics. Inspect them with `scripts/print_parameters.py`.

`spatial_split.tif` contains graph groups, not class labels. The bundled-reference command supplies the appropriate metadata automatically. New-image commands accept georeferenced inputs and an optional matching group raster.

[Running and evaluation](PAPER_REPRODUCTION.md).
