"""Memory-efficient graph construction for full-scene superpixel rasters."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from scipy import ndimage


def reindex_labels_fast(labels: np.ndarray) -> tuple[np.ndarray, int, bool]:
    """Reuse labels that are already consecutive instead of sorting all pixels."""
    if labels.ndim != 2 or labels.size == 0:
        raise ValueError("labels must be a nonempty 2-D array")
    if np.issubdtype(labels.dtype, np.integer):
        minimum = int(labels.min())
        maximum = int(labels.max())
        if minimum == 0:
            counts = np.bincount(labels.ravel(), minlength=maximum + 1)
            if counts.size == maximum + 1 and np.all(counts > 0):
                return labels, maximum + 1, True

    _, inverse = np.unique(labels, return_inverse=True)
    reindexed = inverse.reshape(labels.shape).astype(np.int64, copy=False)
    return reindexed, int(inverse.max() + 1), False


def edge_index_from_labels_fast(
    labels: np.ndarray,
    num_nodes: int,
    connectivity: int = 8,
) -> torch.Tensor:
    """Build the same directed edge set using compact scalar pair codes."""
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    if num_nodes <= 0:
        return torch.empty((2, 0), dtype=torch.int64)

    pair_codes: list[np.ndarray] = []

    def collect(first: np.ndarray, second: np.ndarray) -> None:
        first_flat = first.ravel()
        second_flat = second.ravel()
        different = first_flat != second_flat
        if not np.any(different):
            return
        first_values = first_flat[different].astype(np.int64, copy=False)
        second_values = second_flat[different].astype(np.int64, copy=False)
        lower = np.minimum(first_values, second_values)
        upper = np.maximum(first_values, second_values)
        pair_codes.append(lower * np.int64(num_nodes) + upper)

    collect(labels[:, :-1], labels[:, 1:])
    collect(labels[:-1, :], labels[1:, :])
    if connectivity == 8:
        collect(labels[:-1, :-1], labels[1:, 1:])
        collect(labels[1:, :-1], labels[:-1, 1:])

    if not pair_codes:
        return torch.empty((2, 0), dtype=torch.int64)

    undirected_codes = np.unique(np.concatenate(pair_codes))
    first = undirected_codes // np.int64(num_nodes)
    second = undirected_codes % np.int64(num_nodes)
    directed_codes = np.unique(
        np.concatenate(
            [
                first * np.int64(num_nodes) + second,
                second * np.int64(num_nodes) + first,
            ]
        )
    )
    sources = directed_codes // np.int64(num_nodes)
    targets = directed_codes % np.int64(num_nodes)
    return torch.from_numpy(np.vstack([sources, targets]))


def superpixel_features_fast(
    rgb: np.ndarray,
    labels: np.ndarray,
    num_nodes: int,
    *,
    coordinate_chunk_rows: int = 256,
) -> torch.Tensor:
    """Compute the original 13 node features without full coordinate grids."""
    height, width, channels = rgb.shape
    if channels != 3:
        raise ValueError("rgb must have three channels")
    flat_labels = labels.ravel()
    pixels = rgb.reshape(-1, 3)

    area = np.bincount(flat_labels, minlength=num_nodes).astype(np.float64)
    if np.any(area <= 0):
        raise RuntimeError("Every reindexed graph node must contain pixels")

    channel_sum = np.empty((num_nodes, 3), dtype=np.float64)
    channel_sum2 = np.empty((num_nodes, 3), dtype=np.float64)
    for band in range(3):
        values = pixels[:, band].astype(np.float64, copy=False)
        channel_sum[:, band] = np.bincount(
            flat_labels, weights=values, minlength=num_nodes
        )
        channel_sum2[:, band] = np.bincount(
            flat_labels, weights=values * values, minlength=num_nodes
        )
    mean_rgb = channel_sum / area[:, None]
    std_rgb = np.sqrt(
        np.maximum(channel_sum2 / area[:, None] - mean_rgb * mean_rgb, 0.0)
    )

    y_sum = np.zeros(num_nodes, dtype=np.float64)
    x_sum = np.zeros(num_nodes, dtype=np.float64)
    x_row = np.arange(width, dtype=np.float64)
    for row_start in range(0, height, coordinate_chunk_rows):
        row_stop = min(height, row_start + coordinate_chunk_rows)
        chunk_labels = labels[row_start:row_stop].ravel()
        row_count = row_stop - row_start
        y_values = np.broadcast_to(
            np.arange(row_start, row_stop, dtype=np.float64)[:, None],
            (row_count, width),
        ).ravel()
        x_values = np.broadcast_to(x_row, (row_count, width)).ravel()
        y_sum += np.bincount(
            chunk_labels, weights=y_values, minlength=num_nodes
        )
        x_sum += np.bincount(
            chunk_labels, weights=x_values, minlength=num_nodes
        )
    cy = y_sum / area / height
    cx = x_sum / area / width

    object_slices = ndimage.find_objects(labels + 1, max_label=num_nodes)
    aspect = np.empty(num_nodes, dtype=np.float64)
    for node, slices in enumerate(object_slices):
        if slices is None:
            raise RuntimeError(f"Missing bounding box for node {node}")
        y_slice, x_slice = slices
        object_height = y_slice.stop - y_slice.start
        object_width = x_slice.stop - x_slice.start
        aspect[node] = object_height / (object_width + 1.0e-6)

    perimeter = np.zeros(num_nodes, dtype=np.float64)
    different = labels[:, :-1] != labels[:, 1:]
    if np.any(different):
        ids = np.concatenate(
            [labels[:, :-1][different], labels[:, 1:][different]]
        )
        perimeter += np.bincount(ids, minlength=num_nodes)
    different = labels[:-1, :] != labels[1:, :]
    if np.any(different):
        ids = np.concatenate(
            [labels[:-1, :][different], labels[1:, :][different]]
        )
        perimeter += np.bincount(ids, minlength=num_nodes)
    compactness = 4.0 * np.pi * area / (perimeter * perimeter + 1.0e-6)

    gray = (
        pixels[:, 0].astype(np.float64, copy=False)
        + pixels[:, 1].astype(np.float64, copy=False)
        + pixels[:, 2].astype(np.float64, copy=False)
    ) / 3.0
    gray_sum = np.bincount(flat_labels, weights=gray, minlength=num_nodes)
    gray_sum2 = np.bincount(
        flat_labels, weights=gray * gray, minlength=num_nodes
    )
    gray_mean = gray_sum / area
    gray_std = np.sqrt(
        np.maximum(gray_sum2 / area - gray_mean * gray_mean, 0.0)
    )

    features = np.column_stack(
        [
            mean_rgb,
            std_rgb,
            area,
            aspect,
            compactness,
            gray_mean,
            gray_std,
            cy,
            cx,
        ]
    ).astype(np.float32)
    features = (features - features.mean(axis=0, keepdims=True)) / (
        features.std(axis=0, keepdims=True) + 1.0e-6
    )
    return torch.from_numpy(features).float()


def construct_graph_fast(
    rgb: np.ndarray,
    raw_labels: np.ndarray,
    *,
    connectivity: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    total_start = time.perf_counter()

    stage_start = time.perf_counter()
    labels, nodes, reused_labels = reindex_labels_fast(raw_labels)
    reindex_time = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    features = superpixel_features_fast(
        rgb.astype(np.float32) / 255.0, labels, nodes
    )
    feature_time = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    edge_index = edge_index_from_labels_fast(labels, nodes, connectivity)
    edge_time = time.perf_counter() - stage_start

    diagnostics = {
        "backend": "encoded_pairs_chunked_features_v1",
        "reused_consecutive_labels": bool(reused_labels),
        "nodes": int(nodes),
        "edges": int(edge_index.size(1)),
        "reindex_time_s": float(reindex_time),
        "feature_time_s": float(feature_time),
        "edge_time_s": float(edge_time),
        "graph_construction_time_s": float(time.perf_counter() - total_start),
    }
    return features, edge_index, diagnostics
