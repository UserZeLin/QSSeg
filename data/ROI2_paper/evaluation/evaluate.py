"""Score the two ROI2 test extracts using their fixed ground truth and masks."""
import argparse
import json
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parent
CLASSES = [1, 2, 3, 4, 5, 6, 8]
NAMES = ["pineapple", "sugarcane", "banana", "wheat", "water", "forest", "overland background"]
REGIONS = ["region_1", "region_2"]


def summarize(cm):
    support = cm.sum(axis=1)
    predicted = cm[:, :7].sum(axis=0)
    tp = np.diag(cm[:, :7])
    total = int(cm.sum())
    if not total:
        raise ValueError("No valid test pixels")
    recall = np.divide(tp, support, out=np.zeros(7, dtype=float), where=support > 0)
    union = support + predicted - tp
    iou = np.divide(tp, union, out=np.zeros(7, dtype=float), where=union > 0)
    denom = support + predicted
    f1 = np.divide(2 * tp, denom, out=np.zeros(7, dtype=float), where=denom > 0)
    oa = float(tp.sum() / total)
    chance = float(np.dot(support.astype(float), predicted.astype(float)) / total**2)
    return {
        "valid_test_pixels": total,
        "OA_percent": oa * 100,
        "AA_percent": float(recall[support > 0].mean() * 100),
        "Kappa": (oa - chance) / (1 - chance) if chance < 1 else None,
        "mIoU_percent": float(iou[union > 0].mean() * 100),
        "Macro_F1": float(f1[denom > 0].mean()),
        "confusion_matrix": cm.tolist(),
        "per_class": [
            {"code": code, "name": NAMES[j], "GT_pixels": int(support[j]),
             "IoU_percent": float(iou[j] * 100) if union[j] else None,
             "PA_percent": float(recall[j] * 100) if support[j] else None,
             "F1": float(f1[j]) if denom[j] else None}
            for j, code in enumerate(CLASSES)
        ],
    }


def region_matrix(name, prediction_root):
    folder = ROOT / name
    with rasterio.open(folder / "reference.tif") as gt, \
         rasterio.open(folder / "test_mask.tif") as mask, \
         rasterio.open(prediction_root / name / "prediction.tif") as pred:
        if any(ds.count != 1 for ds in (gt, mask, pred)):
            raise ValueError(f"{name}: reference, mask and prediction must each have one band")
        if not (gt.shape == mask.shape == pred.shape):
            raise ValueError(f"{name}: prediction must have the original crop dimensions")
        if not (gt.crs == mask.crs == pred.crs):
            raise ValueError(f"{name}: CRS mismatch")
        if not all(np.allclose(tuple(ds.transform), tuple(gt.transform), atol=1e-9, rtol=0)
                   for ds in (mask, pred)):
            raise ValueError(f"{name}: grid mismatch; resampling is not performed")
        y, p = gt.read(1), pred.read(1)
        valid = (mask.read(1) > 0) & np.isin(y, CLASSES)
        y, p = y[valid], p[valid]
        if not np.issubdtype(p.dtype, np.integer):
            raise ValueError(f"{name}: prediction must contain integer class IDs")
        yi = np.searchsorted(CLASSES, y)
        pi = np.searchsorted(CLASSES, p)
        pi[~np.isin(p, CLASSES)] = 7
        return np.bincount(yi * 8 + pi, minlength=56).reshape(7, 8)


def evaluate(prediction_root=None):
    prediction_root = ROOT if prediction_root is None else Path(prediction_root)
    matrices = {name: region_matrix(name, prediction_root) for name in REGIONS}
    pooled = sum(matrices.values(), np.zeros((7, 8), dtype=np.int64))
    return {
        "class_order": CLASSES,
        "confusion_matrix_columns": CLASSES + ["rejected_or_unknown"],
        "aggregation": "Sum both confusion matrices, then calculate metrics; no averaging of region scores",
        "regions": {name: summarize(cm) for name, cm in matrices.items()},
        "pooled": summarize(pooled),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root", type=Path,
                        help="Folder with region_1/prediction.tif and region_2/prediction.tif from parent-scene inference")
    parser.add_argument("--check-reference", action="store_true",
                        help="Score bundled legacy predictions and check their exact reference confusion matrix")
    args = parser.parse_args()
    if args.prediction_root is None and not args.check_reference:
        parser.error('Specify --prediction-root for generated predictions. For fresh inference run: '
                     'python scripts/reproduce_roi2_paper.py --profile proposed. '
                     '--check-reference only checks bundled legacy predictions.')
    result = evaluate(args.prediction_root)
    if args.check_reference:
        reference = json.loads((ROOT / "reference_metrics.json").read_text(encoding="utf-8"))
        if result["pooled"]["confusion_matrix"] != reference["pooled"]["confusion_matrix"]:
            raise ValueError("Prediction does not match the reference confusion matrix")
        result["reference_check"] = "PASS"
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
