"""Exact feature functions extracted from the verified object-classification experiment."""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import rasterio
from scipy import ndimage as ndi

def aggregate_mean_variance(
    values: np.ndarray,
    object_ids: np.ndarray,
    num_objects: int,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if mask is None:
        ids = object_ids.ravel()
        samples = values.ravel().astype(np.float64, copy=False)
    else:
        ids = object_ids[mask]
        samples = values[mask].astype(np.float64, copy=False)
    count = np.bincount(ids, minlength=num_objects).astype(np.float64)
    total = np.bincount(ids, weights=samples, minlength=num_objects)
    total2 = np.bincount(ids, weights=samples * samples, minlength=num_objects)
    denominator = np.maximum(count, 1.0)
    mean = total / denominator
    variance = np.maximum(total2 / denominator - mean * mean, 0.0)
    return mean.astype(np.float32), variance.astype(np.float32), count

def compute_centroids(
    object_ids: np.ndarray,
    area: np.ndarray,
    chunk_rows: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    num_objects = len(area)
    y_sum = np.zeros(num_objects, dtype=np.float64)
    x_sum = np.zeros(num_objects, dtype=np.float64)
    x_coordinates = np.arange(object_ids.shape[1], dtype=np.float64)[None, :]
    for y0 in range(0, object_ids.shape[0], chunk_rows):
        block = object_ids[y0 : y0 + chunk_rows]
        y_coordinates = np.arange(y0, y0 + block.shape[0], dtype=np.float64)[:, None]
        ids = block.ravel()
        y_sum += np.bincount(
            ids,
            weights=np.broadcast_to(y_coordinates, block.shape).ravel(),
            minlength=num_objects,
        )
        x_sum += np.bincount(
            ids,
            weights=np.broadcast_to(x_coordinates, block.shape).ravel(),
            minlength=num_objects,
        )
    denominator = np.maximum(area, 1)
    return y_sum / denominator, x_sum / denominator

def compute_geometry(
    object_ids: np.ndarray,
    area: np.ndarray,
    centroid_y: np.ndarray,
    centroid_x: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    num_objects = len(area)
    slices = ndi.find_objects(object_ids + 1, max_label=num_objects)
    box_height = np.asarray(
        [region[0].stop - region[0].start for region in slices],
        dtype=np.float64,
    )
    box_width = np.asarray(
        [region[1].stop - region[1].start for region in slices],
        dtype=np.float64,
    )

    perimeter = np.zeros(num_objects, dtype=np.float64)
    different = object_ids[:, :-1] != object_ids[:, 1:]
    if np.any(different):
        touched = np.concatenate(
            [object_ids[:, :-1][different], object_ids[:, 1:][different]]
        )
        perimeter += np.bincount(touched, minlength=num_objects)
    different = object_ids[:-1, :] != object_ids[1:, :]
    if np.any(different):
        touched = np.concatenate(
            [object_ids[:-1, :][different], object_ids[1:, :][different]]
        )
        perimeter += np.bincount(touched, minlength=num_objects)
    perimeter += np.bincount(object_ids[0], minlength=num_objects)
    perimeter += np.bincount(object_ids[-1], minlength=num_objects)
    perimeter += np.bincount(object_ids[:, 0], minlength=num_objects)
    perimeter += np.bincount(object_ids[:, -1], minlength=num_objects)

    area_float = area.astype(np.float64)
    compactness = 4.0 * np.pi * area_float / np.maximum(perimeter * perimeter, 1.0)
    extent = area_float / np.maximum(box_height * box_width, 1.0)
    features = np.column_stack(
        [
            np.log1p(area_float),
            np.log(np.maximum(box_height / np.maximum(box_width, 1.0), 1e-6)),
            compactness,
            extent,
            perimeter / np.sqrt(np.maximum(area_float, 1.0)),
            centroid_x / object_ids.shape[1],
            centroid_y / object_ids.shape[0],
        ]
    ).astype(np.float32)
    names = [
        "log_area_px",
        "log_aspect_ratio",
        "compactness",
        "extent",
        "perimeter_over_sqrt_area",
        "centroid_x_normalized",
        "centroid_y_normalized",
    ]
    return features, names

def compute_uav_features(
    rgb: np.ndarray,
    object_ids: np.ndarray,
    core_mask: np.ndarray,
    geometry: np.ndarray,
    geometry_names: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int]]:
    num_objects = int(object_ids.max()) + 1
    full_columns: list[np.ndarray] = []
    core_columns: list[np.ndarray] = []
    names: list[str] = []
    core_count: np.ndarray | None = None

    fields: list[tuple[str, np.ndarray]] = []
    for band, band_name in enumerate(("red", "green", "blue")):
        fields.append((band_name, rgb[:, :, band].astype(np.float32) / 255.0))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gradient_x, gradient_y)
    laplacian_abs = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    local_mean = cv2.boxFilter(gray, cv2.CV_32F, (5, 5), normalize=True)
    local_mean2 = cv2.boxFilter(gray * gray, cv2.CV_32F, (5, 5), normalize=True)
    local_std = np.sqrt(np.maximum(local_mean2 - local_mean * local_mean, 0.0))
    fields.extend(
        [
            ("gray", gray),
            ("gradient", gradient),
            ("laplacian_abs", laplacian_abs),
            ("local_std", local_std),
        ]
    )

    for name, values in fields:
        full_mean, full_var, _ = aggregate_mean_variance(
            values,
            object_ids,
            num_objects,
        )
        core_mean, core_var, current_core_count = aggregate_mean_variance(
            values,
            object_ids,
            num_objects,
            mask=core_mask,
        )
        missing = current_core_count == 0
        core_mean[missing] = full_mean[missing]
        core_var[missing] = full_var[missing]
        full_columns.extend([full_mean, full_var])
        core_columns.extend([core_mean, core_var])
        names.extend([f"{name}_mean", f"{name}_variance"])
        core_count = current_core_count

    full = np.column_stack(full_columns + [geometry[:, index] for index in range(geometry.shape[1])])
    core = np.column_stack(core_columns + [geometry[:, index] for index in range(geometry.shape[1])])
    names.extend(geometry_names)
    return (
        full.astype(np.float32),
        core.astype(np.float32),
        names,
        {
            "objects_with_core_pixels": int(np.count_nonzero(core_count)),
            "objects_without_core_pixels": int(np.count_nonzero(core_count == 0)),
        },
    )

def sample_ae_at_object_centroids(
    embeddings: np.ndarray,
    ae_transform,
    object_transform,
    centroid_y: np.ndarray,
    centroid_x: np.ndarray,
) -> np.ndarray:
    x = (
        object_transform.c
        + (centroid_x + 0.5) * object_transform.a
        + (centroid_y + 0.5) * object_transform.b
    )
    y = (
        object_transform.f
        + (centroid_x + 0.5) * object_transform.d
        + (centroid_y + 0.5) * object_transform.e
    )
    inverse = ~ae_transform
    ae_col_float, ae_row_float = inverse * (x, y)
    ae_col = np.clip(np.floor(ae_col_float).astype(np.int64), 0, embeddings.shape[2] - 1)
    ae_row = np.clip(np.floor(ae_row_float).astype(np.int64), 0, embeddings.shape[1] - 1)
    return embeddings[:, ae_row, ae_col].T.astype(np.float32)

def aggregate_alphaearth(
    ae64_path: Path,
    object_ids: np.ndarray,
    core_mask: np.ndarray,
    object_transform,
    object_crs,
    centroid_y: np.ndarray,
    centroid_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int]]:
    with rasterio.open(ae64_path) as src:
        if src.count < 64:
            raise ValueError(f"AlphaEarth raster has {src.count} bands, expected at least 64.")
        if src.crs != object_crs:
            raise ValueError("AlphaEarth and object rasters must use the same CRS.")
        embeddings = src.read(list(range(1, 65))).astype(np.float32)
        ae_transform = src.transform

    rows, cols = np.indices(embeddings.shape[1:], dtype=np.float64)
    x, y = rasterio.transform.xy(
        ae_transform,
        rows.ravel(),
        cols.ravel(),
        offset="center",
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
        & (object_row < object_ids.shape[0])
        & (object_col >= 0)
        & (object_col < object_ids.shape[1])
    )
    object_row = object_row[valid]
    object_col = object_col[valid]
    sample_object_ids = object_ids[object_row, object_col]
    sample_core = core_mask[object_row, object_col]
    sample_features = embeddings.reshape(64, -1)[:, valid].T
    num_objects = int(object_ids.max()) + 1

    full_count = np.bincount(sample_object_ids, minlength=num_objects)
    core_count = np.bincount(
        sample_object_ids[sample_core],
        minlength=num_objects,
    )
    full = np.zeros((num_objects, 64), dtype=np.float32)
    core = np.zeros((num_objects, 64), dtype=np.float32)
    for band in range(64):
        full[:, band] = (
            np.bincount(
                sample_object_ids,
                weights=sample_features[:, band],
                minlength=num_objects,
            )
            / np.maximum(full_count, 1)
        )
        core[:, band] = (
            np.bincount(
                sample_object_ids[sample_core],
                weights=sample_features[sample_core, band],
                minlength=num_objects,
            )
            / np.maximum(core_count, 1)
        )

    centroid_samples = sample_ae_at_object_centroids(
        embeddings,
        ae_transform,
        object_transform,
        centroid_y,
        centroid_x,
    )
    missing_full = full_count == 0
    full[missing_full] = centroid_samples[missing_full]
    missing_core = core_count == 0
    core[missing_core] = full[missing_core]
    return (
        full,
        core,
        [f"AE{band:02d}" for band in range(64)],
        {
            "objects_with_ae_centers": int(np.count_nonzero(full_count)),
            "objects_using_centroid_ae_fallback": int(np.count_nonzero(missing_full)),
            "objects_with_core_ae_centers": int(np.count_nonzero(core_count)),
            "objects_using_full_ae_for_core": int(np.count_nonzero(missing_core)),
        },
    )

def build_edges(object_ids: np.ndarray, connectivity: int = 8) -> np.ndarray:
    num_objects = int(object_ids.max()) + 1
    codes: list[np.ndarray] = []

    def add_pairs(first: np.ndarray, second: np.ndarray) -> None:
        different = first != second
        low = np.minimum(first[different], second[different]).astype(np.int64)
        high = np.maximum(first[different], second[different]).astype(np.int64)
        codes.append(low * num_objects + high)

    add_pairs(object_ids[:, :-1], object_ids[:, 1:])
    add_pairs(object_ids[:-1, :], object_ids[1:, :])
    if connectivity == 8:
        add_pairs(object_ids[:-1, :-1], object_ids[1:, 1:])
        add_pairs(object_ids[1:, :-1], object_ids[:-1, 1:])
    unique_codes = np.unique(np.concatenate(codes))
    first = unique_codes // num_objects
    second = unique_codes % num_objects
    return np.vstack(
        [
            np.concatenate([first, second]),
            np.concatenate([second, first]),
        ]
    ).astype(np.int64)
