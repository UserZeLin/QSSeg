# QSSeg repository guide

This is a clean deployment repository. Inputs, code and frozen model weights are included. Notebook outputs are empty. Generated predictions, superpixel partitions, metrics and execution reports are not versioned.

```text
QSSeg/
├── README.md / README.zh-CN.md       Workflow and USA_A static illustrations
├── notebooks/                       English/Chinese sources, outputs cleared
├── src/qgslic_demo/
│   ├── structural.py                GPV+MTD budget tree and ISLAND64
│   ├── dispersion.py                Structural descriptors
│   ├── vendor/                      Variable-scale SLIC implementation
│   ├── features.py                  VHR21+AE64 object features and graph
│   ├── models.py                    GCN and MLP forward definitions
│   ├── pipeline.py                  Fresh segmentation through ID filling
│   └── visualize.py                 Runtime plots
├── scripts/
│   ├── run_demo.py                  Recompute packaged inference examples
│   ├── execute_notebook.py          Run either notebook locally
│   ├── render_usa_a_reference_demo.py Fresh GT-assisted USA_A illustration
│   ├── verify_bundle.py             Clean release / generated-output checks
│   └── build_release.py             Clear notebooks and build source release
├── data/                            RGB, AE64, original GT and split inputs
├── weights/                         Four frozen regional GCN/MLP checkpoints
├── config/                          Segmentation and checkpoint settings
├── evaluation/                      Input-only scoring data and fresh runner
├── assets/                          Only two static README PNGs
├── docs/                            Model identities, origins and dependencies
└── manifest.json                    SHA256 inventory of release inputs/code
```

Created only after running and ignored by Git:

```text
cache/                              Intermediate trees, seeds and partitions
demo_outputs/                       Inference rasters, plots and centers
demo_outputs/USA_A_reference_demo/   GT-assisted label-fill illustration
demo_outputs/evaluation/            Fresh evaluation metrics and maps
```

`models.py` defines the networks; `pipeline.py` loads their weights and performs inference. Standalone training loops are not part of this repository. Source and weight origins are recorded in `docs/source_provenance.json`. Run `python scripts/verify_bundle.py` before deployment; after generating inference exports use `--outputs`. Before publication, `python scripts/build_release.py --zip` clears embedded notebook outputs and excludes runtime folders.
