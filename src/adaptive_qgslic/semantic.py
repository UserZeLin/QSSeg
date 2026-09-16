"""Cross-resolution AlphaEarth aggregation and object-level fusion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from scipy import ndimage


def validate_object_labels(labels: np.ndarray) -> int:
    if labels.ndim != 2 or labels.size == 0:
        raise ValueError("Object labels must be a nonempty 2-D array")
    if not np.issubdtype(labels.dtype, np.integer) or int(labels.min()) != 0:
        raise ValueError("Object labels must be nonnegative integers starting at zero")
    node_count = int(labels.max()) + 1
    counts = np.bincount(labels.ravel(), minlength=node_count)
    if np.any(counts == 0):
        raise ValueError("Object labels must be consecutive")
    return node_count


def object_centroids(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    node_count = validate_object_labels(labels)
    counts = np.bincount(labels.ravel(), minlength=node_count).astype(np.float64)
    rows, cols = np.indices(labels.shape, dtype=np.float64)
    centroid_row = np.bincount(
        labels.ravel(), weights=rows.ravel(), minlength=node_count
    ) / counts
    centroid_col = np.bincount(
        labels.ravel(), weights=cols.ravel(), minlength=node_count
    ) / counts
    return centroid_row, centroid_col


def build_core_mask(labels: np.ndarray, radius_px: int) -> np.ndarray:
    """Return pixels at least ``radius_px`` from an object boundary."""
    node_count = validate_object_labels(labels)
    if radius_px < 0:
        raise ValueError("radius_px must be nonnegative")
    if radius_px == 0:
        return np.ones(labels.shape, dtype=bool)
    size = 2 * radius_px + 1
    minimum = ndimage.minimum_filter(labels, size=size, mode="constant", cval=-1)
    maximum = ndimage.maximum_filter(
        labels, size=size, mode="constant", cval=node_count
    )
    return (minimum == labels) & (maximum == labels)


def _centroid_samples(
    embeddings: np.ndarray,
    ae_transform: Any,
    object_transform: Any,
    centroid_row: np.ndarray,
    centroid_col: np.ndarray,
) -> np.ndarray:
    x = (
        object_transform.c
        + (centroid_col + 0.5) * object_transform.a
        + (centroid_row + 0.5) * object_transform.b
    )
    y = (
        object_transform.f
        + (centroid_col + 0.5) * object_transform.d
        + (centroid_row + 0.5) * object_transform.e
    )
    inverse = ~ae_transform
    ae_col_float, ae_row_float = inverse * (x, y)
    ae_col = np.clip(
        np.floor(ae_col_float).astype(np.int64), 0, embeddings.shape[2] - 1
    )
    ae_row = np.clip(
        np.floor(ae_row_float).astype(np.int64), 0, embeddings.shape[1] - 1
    )
    return embeddings[:, ae_row, ae_col].T.astype(np.float32, copy=False)


def aggregate_alphaearth_core(
    ae_path: Path,
    labels: np.ndarray,
    core_mask: np.ndarray,
    object_transform: Any,
    object_crs: Any,
    expected_bands: int,
) -> tuple[np.ndarray, dict[str, int]]:
    """Average coarse embeddings whose centers fall inside each object core."""
    node_count = validate_object_labels(labels)
    centroid_row, centroid_col = object_centroids(labels)
    with rasterio.open(ae_path) as source:
        if source.count < expected_bands:
            raise ValueError(
                f"AlphaEarth raster has {source.count} bands; {expected_bands} required"
            )
        if source.crs != object_crs:
            raise ValueError("RGB and AlphaEarth rasters must use the same CRS")
        embeddings = source.read(list(range(1, expected_bands + 1))).astype(
            np.float32
        )
        valid_grid = source.dataset_mask() > 0
        ae_transform = source.transform

    ae_rows, ae_cols = np.indices(embeddings.shape[1:], dtype=np.float64)
    x, y = rasterio.transform.xy(
        ae_transform, ae_rows.ravel(), ae_cols.ravel(), offset="center"
    )
    inverse = ~object_transform
    object_col_float, object_row_float = inverse * (
        np.asarray(x),
        np.asarray(y),
    )
    object_col = np.floor(object_col_float).astype(np.int64)
    object_row = np.floor(object_row_float).astype(np.int64)
    valid = (
        (object_row >= 0)
        & (object_row < labels.shape[0])
        & (object_col >= 0)
        & (object_col < labels.shape[1])
        & valid_grid.ravel()
    )
    if not np.any(valid):
        raise ValueError("No valid AlphaEarth cell centers overlap the RGB scene")

    object_row = object_row[valid]
    object_col = object_col[valid]
    sample_nodes = labels[object_row, object_col]
    sample_is_core = core_mask[object_row, object_col]
    sample_features = embeddings.reshape(expected_bands, -1)[:, valid].T

    full_count = np.bincount(sample_nodes, minlength=node_count)
    core_count = np.bincount(sample_nodes[sample_is_core], minlength=node_count)
    full = np.zeros((node_count, expected_bands), dtype=np.float32)
    core = np.zeros_like(full)
    for band in range(expected_bands):
        full[:, band] = np.bincount(
            sample_nodes,
            weights=sample_features[:, band],
            minlength=node_count,
        ) / np.maximum(full_count, 1)
        core[:, band] = np.bincount(
            sample_nodes[sample_is_core],
            weights=sample_features[sample_is_core, band],
            minlength=node_count,
        ) / np.maximum(core_count, 1)

    centroid_values = _centroid_samples(
        embeddings,
        ae_transform,
        object_transform,
        centroid_row,
        centroid_col,
    )
    missing_full = full_count == 0
    full[missing_full] = centroid_values[missing_full]
    missing_core = core_count == 0
    core[missing_core] = full[missing_core]
    return core, {
        "nodes": node_count,
        "nodes_with_full_samples": int(np.count_nonzero(full_count)),
        "nodes_using_centroid_fallback": int(np.count_nonzero(missing_full)),
        "nodes_with_core_samples": int(np.count_nonzero(core_count)),
        "nodes_using_full_object_fallback": int(np.count_nonzero(missing_core)),
    }


def fuse_node_predictions(
    agricultural_probability: np.ndarray,
    crop_labels: np.ndarray,
    threshold: float,
    background_label: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if agricultural_probability.shape != crop_labels.shape:
        raise ValueError("GCN probabilities and MLP labels must have equal length")
    transmitted = agricultural_probability > threshold
    fused = np.full(crop_labels.shape, background_label, dtype=np.int32)
    fused[transmitted] = crop_labels[transmitted]
    return fused, transmitted


def write_raster(path: Path, values: np.ndarray, profile: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output_profile = profile.copy()
    output_profile.update(
        driver="GTiff", count=1, dtype=np.dtype(values.dtype).name, compress="lzw"
    )
    with rasterio.open(path, "w", **output_profile) as destination:
        destination.write(values, 1)
