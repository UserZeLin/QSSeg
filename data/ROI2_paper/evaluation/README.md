# ROI2 evaluation regions / ROI2 评分区域

This directory supplies fixed evaluation regions, labels and masks. Use the [parent inputs](../README.md) for inference; these crops are smaller than the 2048-window input size.

本目录提供评分区域、标签和掩膜。推理请使用上一级父图输入，不能直接将这些小裁片送入2048窗口推理命令。

## Generate predictions and evaluate

```bash
python scripts/reproduce_roi2_paper.py --profile proposed --backend cpu --workers 1
```

Run from the repository root. Predictions and scores are written to `outputs/proposed_roi2/`. To score generated predictions separately:

```bash
python data/ROI2_paper/evaluation/evaluate.py --prediction-root outputs/proposed_roi2
```

| Region | Width × height | Parent row, col | Scored pixels |
|---|---:|---:|---:|
| region_1 | 866 × 819 | 0, 0 | 519,742 |
| region_2 | 821 × 819 | 2634, 2774 | 530,626 |

Each region contains RGB/AE crop companions, `reference.tif` and `test_mask.tif`. Saved `prediction.tif` files correspond to `reference_metrics.json`; use `--check-reference` only to check that saved reference. Fresh profile runs generate their own predictions and use the corresponding profile metadata.

Score GT classes 1/2/3/4/5/6/8 within the masks; ignore GT0/7/9/nodata. Rejected or unknown target predictions count as errors. Add the two confusion matrices before calculating scores. Preserve the original prediction dimensions, CRS and transforms.

保存预测与reference_metrics成对使用，不能代替新推理输出。只在固定掩膜内计分，两个区域先累加混淆矩阵再计算指标。

`dataset.json` records grids, class definitions and source identity. `checksums.json` records distributed file hashes. [Running and evaluation](../../../docs/PAPER_REPRODUCTION.md).
