# Fresh evaluation after deployment

This directory supplies evaluation **inputs and code**, not previous predictions or expected scores. RGB, native AE64, original GT, spatial splits and fixed scoring masks are retained. Partitions and predictions are recomputed from RGB with the frozen regional weights.

```bash
python evaluation/run_evaluation.py
# Or check a single window first:
python evaluation/run_evaluation.py --window ROI2_TEST_r0_c0
```

Running creates `demo_outputs/evaluation/` with per-window predictions, confusion matrices, pooled gate-on/off metrics, core-sampling sensitivity, boundary diagnostics and the current run record. The output folder is ignored by Git and excluded from release archives. There are no assertions against undistributed local result files, and archived U-Net/DeepLabv3 predictions are not required.

The retained scoring protocol uses eight non-others classes in each region: ROI2 codes1--8; USA codes0,4,5,24,61,121,176,236. ROI2 plastic7 remains scored although the archived MLP has no output for it. USA0 is valid corn. Valid GT pixels rejected by the GCN remain errors. Unsupported classes receive zero in the fixed-class macro averages. The five predefined windows cover the archived spatial test support; these old regional checkpoints do not establish independent geographic transfer. This protocol is distinct from later shared-AE64 full-scene fitting experiments.

Inputs and masks are listed in `windows.json`; weight identities are in `weight_manifest.json`. No predictions, saved superpixel partitions, metrics tables or previous verification reports are distributed. Any statistics users report must come from their own run and its saved configuration.
