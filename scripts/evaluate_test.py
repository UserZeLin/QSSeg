from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio


CLASSES = [1, 2, 3, 4, 5, 6, 8]
CLASS_NAMES = {
    1: "菠萝",
    2: "甘蔗",
    3: "香蕉",
    4: "小麦",
    5: "水体",
    6: "林地",
    8: "其他背景",
}
PREDICTION_COLUMNS = [*CLASSES, "unknown_or_rejected"]
REGIONS = ["region_1", "region_2"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_and_score_region(
    region: str,
    labels_root: Path,
    predictions_root: Path,
) -> tuple[np.ndarray, dict]:
    label_path = labels_root / region / "label.tif"
    prediction_path = predictions_root / region / "prediction.tif"

    with rasterio.open(label_path) as label_dataset, rasterio.open(prediction_path) as prediction_dataset:
        if label_dataset.count != 1 or prediction_dataset.count != 1:
            raise ValueError(f"Expected one-band rasters for {region}")
        if (
            label_dataset.shape != prediction_dataset.shape
            or label_dataset.crs != prediction_dataset.crs
            or label_dataset.transform != prediction_dataset.transform
        ):
            raise ValueError(f"Label and prediction grids do not match for {region}")

        label = label_dataset.read(1)
        prediction = prediction_dataset.read(1)
        label_nodata = label_dataset.nodata
        prediction_nodata = prediction_dataset.nodata
        tags = label_dataset.tags()
        grid = {
            "shape": list(label_dataset.shape),
            "crs": str(label_dataset.crs),
            "transform": list(label_dataset.transform),
            "label_nodata": label_nodata,
            "prediction_nodata": prediction_nodata,
        }

    nodata_mask = np.zeros(label.shape, dtype=bool)
    if label_nodata is not None:
        nodata_mask = label == label_nodata
    valid = ~nodata_mask

    unexpected = valid & ~np.isin(label, CLASSES)
    if unexpected.any():
        values = np.unique(label[unexpected]).tolist()
        raise ValueError(f"Unexpected label values for {region}: {values}")

    label_index = np.full(label.shape, -1, dtype=np.int16)
    prediction_index = np.full(prediction.shape, len(CLASSES), dtype=np.int16)
    for index, code in enumerate(CLASSES):
        label_index[label == code] = index
        prediction_index[prediction == code] = index

    flat_labels = label_index[valid]
    flat_predictions = prediction_index[valid]
    matrix = np.bincount(
        flat_labels * len(PREDICTION_COLUMNS) + flat_predictions,
        minlength=len(CLASSES) * len(PREDICTION_COLUMNS),
    ).reshape(len(CLASSES), len(PREDICTION_COLUMNS))

    unknown_values, unknown_counts = np.unique(
        prediction[valid & ~np.isin(prediction, CLASSES)], return_counts=True
    )
    details = {
        "label_file": f"{region}/label.tif",
        "label_sha256": sha256(label_path),
        "prediction_file": f"{region}/prediction.tif",
        "prediction_sha256": sha256(prediction_path),
        "valid_pixels": int(valid.sum()),
        "nodata_label_pixels": int(nodata_mask.sum()),
        "unknown_or_rejected_predictions": {
            str(int(value)): int(count) for value, count in zip(unknown_values, unknown_counts)
        },
        "grid": grid,
        "label_tags": tags,
        "confusion_matrix": matrix.tolist(),
    }
    return matrix, details


def metrics_from_matrix(matrix: np.ndarray) -> tuple[dict, list[dict]]:
    total = int(matrix.sum())
    true_support = matrix.sum(axis=1).astype(np.int64)
    predicted_support = matrix.sum(axis=0).astype(np.int64)
    true_positive = np.diag(matrix[:, : len(CLASSES)]).astype(np.int64)
    union = true_support + predicted_support[: len(CLASSES)] - true_positive
    f1_denominator = true_support + predicted_support[: len(CLASSES)]

    pa = np.divide(
        true_positive,
        true_support,
        out=np.full(len(CLASSES), np.nan, dtype=np.float64),
        where=true_support > 0,
    )
    precision = np.divide(
        true_positive,
        predicted_support[: len(CLASSES)],
        out=np.full(len(CLASSES), np.nan, dtype=np.float64),
        where=predicted_support[: len(CLASSES)] > 0,
    )
    iou = np.divide(
        true_positive,
        union,
        out=np.full(len(CLASSES), np.nan, dtype=np.float64),
        where=union > 0,
    )
    f1 = np.divide(
        2 * true_positive,
        f1_denominator,
        out=np.full(len(CLASSES), np.nan, dtype=np.float64),
        where=f1_denominator > 0,
    )

    observed_agreement = float(true_positive.sum() / total)
    true_margins_with_unknown = np.append(true_support, 0)
    expected_agreement = float(
        np.dot(true_margins_with_unknown, predicted_support) / (total * total)
    )
    kappa = (
        (observed_agreement - expected_agreement) / (1 - expected_agreement)
        if expected_agreement != 1
        else None
    )

    overall = {
        "pixels_scored": total,
        "OA_percent": observed_agreement * 100,
        "AA_percent": float(np.nanmean(pa) * 100),
        "Kappa": kappa,
        "mIoU_percent": float(np.nanmean(iou) * 100),
        "Macro_F1_percent": float(np.nanmean(f1) * 100),
        "unknown_or_rejected_pixels": int(matrix[:, -1].sum()),
    }

    per_class = []
    for index, code in enumerate(CLASSES):
        per_class.append(
            {
                "class_code": code,
                "class_name": CLASS_NAMES[code],
                "label_pixels": int(true_support[index]),
                "predicted_pixels": int(predicted_support[index]),
                "true_positive": int(true_positive[index]),
                "PA_percent": float(pa[index] * 100) if np.isfinite(pa[index]) else None,
                "precision_percent": float(precision[index] * 100)
                if np.isfinite(precision[index])
                else None,
                "IoU_percent": float(iou[index] * 100) if np.isfinite(iou[index]) else None,
                "F1_percent": float(f1[index] * 100) if np.isfinite(f1[index]) else None,
            }
        )
    return overall, per_class


def write_confusion_matrix(path: Path, matrix: np.ndarray) -> None:
    headers = [str(code) for code in CLASSES] + ["unknown_or_rejected", "row_total"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["reference_code", "reference_class", *headers])
        for index, code in enumerate(CLASSES):
            row = matrix[index]
            writer.writerow(
                [code, CLASS_NAMES[code], *[int(value) for value in row], int(row.sum())]
            )
        column_totals = matrix.sum(axis=0)
        writer.writerow(
            ["TOTAL", "全部", *[int(value) for value in column_totals], int(matrix.sum())]
        )


def main() -> None:
    package_root = Path(__file__).resolve().parents[1]
    result_directory = package_root / "results" / "test" / "evaluation"
    default_predictions = package_root / "results" / "test"
    default_labels = package_root / "data" / "test"

    parser = argparse.ArgumentParser(
        description="Evaluate saved QSSeg predictions against the two supplied label.tif rasters."
    )
    parser.add_argument("--labels-root", type=Path, default=default_labels)
    parser.add_argument("--predictions-root", type=Path, default=default_predictions)
    parser.add_argument("--output-dir", type=Path, default=result_directory)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    region_matrices = {}
    region_details = {}
    for region in REGIONS:
        matrix, details = read_and_score_region(
            region,
            args.labels_root,
            args.predictions_root,
        )
        region_matrices[region] = matrix
        region_details[region] = details

    pooled_matrix = sum(region_matrices.values())
    overall, per_class = metrics_from_matrix(pooled_matrix)
    label_statuses = {
        details["label_tags"].get("label_status") for details in region_details.values()
    }
    label_purposes = {
        details["label_tags"].get("purpose") for details in region_details.values()
    }

    document = {
        "evaluation": {
            "scope": "pooled two-region evaluation",
            "class_codes": CLASSES,
            "label_nodata_excluded": 255,
            "unknown_or_rejected_predictions_count_as_errors": True,
            "aggregate_rule": "sum region confusion matrices before calculating metrics",
            "label_status_values": sorted(value for value in label_statuses if value),
            "label_purpose_values": sorted(value for value in label_purposes if value),
            "independent_ground_truth_verified": False,
            "overall": overall,
            "per_class": per_class,
            "pooled_confusion_matrix_rows_reference_cols_prediction": {
                str(code): {
                    str(predicted_code): int(pooled_matrix[row, column])
                    for column, predicted_code in enumerate(PREDICTION_COLUMNS)
                }
                for row, code in enumerate(CLASSES)
            },
            "region_contributions": region_details,
        }
    }

    (args.output_dir / "metrics.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with (args.output_dir / "per_class_metrics.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        fieldnames = list(per_class[0])
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_class)
    write_confusion_matrix(args.output_dir / "confusion_matrix.csv", pooled_matrix)

    print(json.dumps(overall, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
