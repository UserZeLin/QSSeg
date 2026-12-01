# ROI2 parent inputs and reference check

From the repository root:

```bash
python scripts/reproduce_roi2_paper.py --profile proposed --backend cpu --workers 1
```

The command generates a parent-scene prediction, extracts the fixed evaluation regions and checks the packaged reference. Outputs are written to `outputs/proposed_roi2/`.

| Path | Role |
|---|---|
| rgb.tif | 5459×3453 RGB parent input, 0.45 m |
| alphaearth64.tif | Native 10-m, 64-band satellite features |
| spatial_split.tif | Non-semantic graph groups |
| dataset.json | Input checksums and runtime identity |
| proposed_reference.json | Selected-profile result identity |
| evaluation/ | Fixed scoring regions, labels, masks and evaluator |

Use the parent inputs for inference. The smaller crops in `evaluation/` supply scoring support and are not standalone inputs to the current 2048-window commands.

本目录提供完整父图输入和随包场景参考核对。先运行父图推理，再对固定区域评分；小裁片只作为评分材料。参数以配置和权重为准，评分以相应参考记录为准。

[Evaluation instructions](evaluation/README.md) · [Running guide](../../docs/PAPER_REPRODUCTION.md).
