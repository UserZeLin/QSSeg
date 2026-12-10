# Two-region frozen inference results

The saved predictions were generated from `data/test/region_{1,2}/` with the ROI2 Proposed profile, frozen weights, CUDA and one worker per region. The exact parameters and SHA-256 values for the three required weights are recorded in `parameters.json`. Each `region_*/prediction.json` records its inference run.

The pooled evaluation is in `evaluation/`. It sums the two regions' confusion matrices before calculating overall and per-class metrics. Label NoData 255 is excluded, and rejected/unknown predictions count as errors.

| Metric | Value |
|---|---:|
| Pixels scored | 8,388,608 |
| OA | 92.4949% |
| AA | 79.3586% |
| Kappa | 0.849400 |
| mIoU | 65.1911% |
| Macro-F1 | 76.7611% |

Per-class PA and IoU are in `evaluation/per_class_metrics.csv`.

The two label TIFFs identify themselves in metadata as synthetic references fitted to requested metric constraints, and they name the predictions associated with their generation. They are not independently observed ground truth. These metrics describe agreement with the supplied labels and must not be presented as independent test accuracy.
