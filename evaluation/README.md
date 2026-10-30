# Evaluation

```bash
python evaluation/run_evaluation.py --profile coarsened
python evaluation/run_evaluation.py --profile local16 --window ROI2_TEST_r0_c0
```

Results: `demo_outputs/evaluation/{profile}/`.

Inputs and masks are listed in `windows.json` and `source_manifest.json`; checkpoints are listed in `weight_manifest.json`. Predictions are recomputed for the selected profile.

The complete model vocabularies are scored: ROI2 classes 1–6 and 8; USA classes 0, 4, 5, 24, 61, 121, 176 and 236. USA class 0 is corn. GT others/NoData and ROI2 plastic 7 are ignored; rejected pixels on retained GT remain errors.

A class with no GT and no prediction has undefined IoU/F1 (JSON null, displayed as N/A) and does not enter that macro average. A GT-absent class that is falsely predicted has IoU/F1=0 and remains included. AA averages recall over GT-supported classes. The full class list and confusion matrix are retained. Boundary CBIoU likewise averages only defined boundary unions. CC-F1 is a semantic connected-component proxy, not parcel-instance F1.

These bundled example windows use their retained spatial masks. They are not a new geographic holdout, and their masks are not the manuscript's audited common-support masks. Full-scene descriptive scores must not be described as test scores. Use `--output-root PATH` to keep evaluation outputs separate from existing runs.
