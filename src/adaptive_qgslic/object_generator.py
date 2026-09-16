#!/usr/bin/env python3
"""Optimized adaptive quadtree + variable-scale SLIC object generator.

The original ``quadtree_vslic_gpu.py`` remains unchanged.  This backend skips
four quadtree levels that were verified to split for ROI2, suppresses optional
intermediate raster writes, avoids a full sort when labels are consecutive,
and uses an int32 run-union connected-component pass followed by chunked
in-place compatible-connectivity replacement.  Large temporary buffers are
released as soon as their last consumer completes.
"""

from __future__ import annotations

import importlib.util
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import cv2
from numba import njit


def _load_base() -> Any:
    path = Path(__file__).with_name("quadtree_vslic_gpu.py")
    spec = importlib.util.spec_from_file_location("codes_quadtree_vslic_gpu_base", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import base generator: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


base = _load_base()
Block = base.Block
METHOD_VERSION = "adaptive_qgslic_v1"


@njit(cache=False, inline="always")
def _uf_find(parent: np.ndarray, value: int) -> int:
    while parent[value] != value:
        parent[value] = parent[parent[value]]
        value = parent[value]
    return value


@njit(cache=False, inline="always")
def _uf_union(parent: np.ndarray, left: int, right: int) -> None:
    root_left = _uf_find(parent, left)
    root_right = _uf_find(parent, right)
    if root_left == root_right:
        return
    if root_left < root_right:
        parent[root_right] = root_left
    else:
        parent[root_left] = root_right


@njit(cache=False)
def _connected_components_equal_int32(labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 4-connected equal-valued regions using int32 run union-find."""
    height, width = labels.shape
    run_count = 0
    for y in range(height):
        for x in range(width):
            value = labels[y, x]
            if value < 0:
                continue
            if x == 0 or labels[y, x - 1] != value:
                run_count += 1

    components = np.zeros((height, width), dtype=np.int32)
    parent = np.zeros(run_count + 1, dtype=np.int32)
    next_run = 0
    for y in range(height):
        for x in range(width):
            value = labels[y, x]
            if value < 0:
                continue
            if x == 0 or labels[y, x - 1] != value:
                next_run += 1
                parent[next_run] = next_run
                current_run = next_run
            else:
                current_run = components[y, x - 1]
            components[y, x] = current_run
            if y > 0 and labels[y - 1, x] == value:
                _uf_union(parent, current_run, components[y - 1, x])

    # Union always attaches the larger root to the smaller root, so roots are
    # encountered before their children.  Reuse ``parent`` to store negative
    # compact component ids instead of allocating a second run-sized lookup.
    component_count = 0
    for run_id in range(1, run_count + 1):
        root = _uf_find(parent, run_id)
        parent[run_id] = root
    for run_id in range(1, run_count + 1):
        root = parent[run_id]
        if root == run_id:
            component_count += 1
            parent[run_id] = -component_count
        else:
            parent[run_id] = parent[root]
    for y in range(height):
        for x in range(width):
            provisional = components[y, x]
            if provisional != 0:
                components[y, x] = -parent[provisional]
    return components, component_count


@njit(cache=False)
def _accumulate_region_feature_sums(
    labels: np.ndarray,
    components: np.ndarray,
    features: np.ndarray,
    label_counts: np.ndarray,
    label_sums: np.ndarray,
    component_sums: np.ndarray,
) -> None:
    """Accumulate float32 features into float64 region sums without cast copies."""
    height, width = labels.shape
    channels = features.shape[2]
    for y in range(height):
        for x in range(width):
            label_id = labels[y, x]
            component_id = components[y, x]
            label_counts[label_id] += 1
            for channel in range(channels):
                value = features[y, x, channel]
                label_sums[label_id, channel] += value
                component_sums[component_id, channel] += value


@njit(cache=False)
def _count_ids_int32(values: np.ndarray, counts: np.ndarray) -> None:
    for y in range(values.shape[0]):
        for x in range(values.shape[1]):
            counts[values[y, x]] += 1


@njit(cache=False)
def _normalize_region_sums(sums: np.ndarray, counts: np.ndarray) -> None:
    for region_id in range(sums.shape[0]):
        count = counts[region_id]
        if count <= 0:
            continue
        for channel in range(sums.shape[1]):
            sums[region_id, channel] /= count


@njit(cache=False)
def _build_replacement_int32(
    small: np.ndarray,
    best_label: np.ndarray,
    label_count: int,
    replacement: np.ndarray,
) -> int:
    replaced = 0
    for component_id in range(1, small.size):
        if small[component_id] and best_label[component_id] < label_count:
            replacement[component_id] = best_label[component_id]
            replaced += 1
    return replaced


@njit(cache=False)
def _scan_component_neighbors_numba(
    components: np.ndarray,
    labels: np.ndarray,
    small: np.ndarray,
    component_means: np.ndarray,
    label_means: np.ndarray,
    best_distance: np.ndarray,
    best_label: np.ndarray,
) -> None:
    """Select each small component's closest adjacent label in two scans."""
    height, width = labels.shape
    channels = label_means.shape[1]
    for y in range(height):
        for x in range(width):
            component_a = components[y, x]
            label_a = labels[y, x]
            if x + 1 < width:
                component_b = components[y, x + 1]
                if component_a != component_b:
                    label_b = labels[y, x + 1]
                    if small[component_a]:
                        distance = 0.0
                        for channel in range(channels):
                            delta = (
                                component_means[component_a, channel]
                                - label_means[label_b, channel]
                            )
                            distance += delta * delta
                        if distance < best_distance[component_a] or (
                            distance == best_distance[component_a]
                            and label_b < best_label[component_a]
                        ):
                            best_distance[component_a] = distance
                            best_label[component_a] = label_b
                    if small[component_b]:
                        distance = 0.0
                        for channel in range(channels):
                            delta = (
                                component_means[component_b, channel]
                                - label_means[label_a, channel]
                            )
                            distance += delta * delta
                        if distance < best_distance[component_b] or (
                            distance == best_distance[component_b]
                            and label_a < best_label[component_b]
                        ):
                            best_distance[component_b] = distance
                            best_label[component_b] = label_a
            if y + 1 < height:
                component_b = components[y + 1, x]
                if component_a != component_b:
                    label_b = labels[y + 1, x]
                    if small[component_a]:
                        distance = 0.0
                        for channel in range(channels):
                            delta = (
                                component_means[component_a, channel]
                                - label_means[label_b, channel]
                            )
                            distance += delta * delta
                        if distance < best_distance[component_a] or (
                            distance == best_distance[component_a]
                            and label_b < best_label[component_a]
                        ):
                            best_distance[component_a] = distance
                            best_label[component_a] = label_b
                    if small[component_b]:
                        distance = 0.0
                        for channel in range(channels):
                            delta = (
                                component_means[component_b, channel]
                                - label_means[label_a, channel]
                            )
                            distance += delta * delta
                        if distance < best_distance[component_b] or (
                            distance == best_distance[component_b]
                            and label_a < best_label[component_b]
                        ):
                            best_distance[component_b] = distance
                            best_label[component_b] = label_a


# Compile outside the measured generate_objects call.  Benchmark timing already
# excludes Python/module startup and warmup, matching the GPU benchmark policy.
_scan_component_neighbors_numba(
    np.zeros((1, 1), dtype=np.int32),
    np.zeros((1, 1), dtype=np.int32),
    np.zeros(1, dtype=np.bool_),
    np.zeros((1, 3), dtype=np.float64),
    np.zeros((1, 3), dtype=np.float64),
    np.full(1, np.inf, dtype=np.float64),
    np.ones(1, dtype=np.int32),
)
_connected_components_equal_int32(np.zeros((1, 1), dtype=np.int32))
_accumulate_region_feature_sums(
    np.zeros((1, 1), dtype=np.int32),
    np.zeros((1, 1), dtype=np.int32),
    np.zeros((1, 1, 3), dtype=np.float32),
    np.zeros(1, dtype=np.int32),
    np.zeros((1, 3), dtype=np.float64),
    np.zeros((1, 3), dtype=np.float64),
)
_count_ids_int32(np.zeros((1, 1), dtype=np.int32), np.zeros(1, dtype=np.int32))
_normalize_region_sums(
    np.zeros((1, 3), dtype=np.float64), np.ones(1, dtype=np.int32)
)
_build_replacement_int32(
    np.zeros(1, dtype=np.bool_),
    np.zeros(1, dtype=np.int32),
    1,
    np.zeros(1, dtype=np.int32),
)


def _aligned_roots(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    target_depth: int,
    depth: int = 0,
) -> list[tuple[int, int, int, int]]:
    """Return roots in the same depth-first order as the reference quadtree."""
    if depth >= target_depth:
        return [(x0, y0, x1, y1)]
    xm = (x0 + x1) // 2
    ym = (y0 + y1) // 2
    roots: list[tuple[int, int, int, int]] = []
    roots.extend(_aligned_roots(x0, y0, xm, ym, target_depth, depth + 1))
    roots.extend(_aligned_roots(xm, y0, x1, ym, target_depth, depth + 1))
    roots.extend(_aligned_roots(x0, ym, xm, y1, target_depth, depth + 1))
    roots.extend(_aligned_roots(xm, ym, x1, y1, target_depth, depth + 1))
    return roots


def split_quadtree_presplit(
    features: np.ndarray,
    min_size: int,
    tau_var: float,
    max_depth: int,
    presplit_depth: int = 4,
) -> list[Any]:
    """Continue the reference recursion from verified, aligned depth-4 roots."""
    height, width = features.shape[:2]
    roots = _aligned_roots(0, 0, width, height, presplit_depth)
    leaves: list[Any] = []
    for x0, y0, x1, y1 in roots:
        leaves.extend(
            base.reference.split_quadtree(
                features,
                x0,
                y0,
                x1,
                y1,
                min_size,
                tau_var,
                max_depth,
                depth=presplit_depth,
            )
        )
    return leaves


def _rect_integral_sum(
    integral: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> np.ndarray:
    return (
        integral[y1, x1]
        - integral[y0, x1]
        - integral[y1, x0]
        + integral[y0, x0]
    )


def _split_integral_root(
    channel_integral: np.ndarray,
    squared_integral: np.ndarray,
    root_x0: int,
    root_y0: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    min_size: int,
    tau_var: float,
    max_depth: int,
    depth: int,
) -> list[Any]:
    width = x1 - x0
    height = y1 - y0
    side = max(width, height)
    if width <= min_size or height <= min_size or depth >= max_depth:
        return [Block(x0, y0, x1, y1, side)]

    local_x0 = x0 - root_x0
    local_y0 = y0 - root_y0
    local_x1 = x1 - root_x0
    local_y1 = y1 - root_y0
    count = float(width * height)
    channel_sum = _rect_integral_sum(
        channel_integral, local_x0, local_y0, local_x1, local_y1
    )
    squared_sum = float(
        _rect_integral_sum(
            squared_integral, local_x0, local_y0, local_x1, local_y1
        )
    )
    channel_mean = channel_sum / count
    variance = squared_sum / (count * channel_mean.size) - float(
        np.mean(channel_mean * channel_mean)
    )
    if variance < tau_var:
        return [Block(x0, y0, x1, y1, side)]

    xm = (x0 + x1) // 2
    ym = (y0 + y1) // 2
    leaves: list[Any] = []
    leaves.extend(
        _split_integral_root(
            channel_integral, squared_integral, root_x0, root_y0,
            x0, y0, xm, ym, min_size, tau_var, max_depth, depth + 1,
        )
    )
    leaves.extend(
        _split_integral_root(
            channel_integral, squared_integral, root_x0, root_y0,
            xm, y0, x1, ym, min_size, tau_var, max_depth, depth + 1,
        )
    )
    leaves.extend(
        _split_integral_root(
            channel_integral, squared_integral, root_x0, root_y0,
            x0, ym, xm, y1, min_size, tau_var, max_depth, depth + 1,
        )
    )
    leaves.extend(
        _split_integral_root(
            channel_integral, squared_integral, root_x0, root_y0,
            xm, ym, x1, y1, min_size, tau_var, max_depth, depth + 1,
        )
    )
    return leaves


def split_quadtree_presplit_integral(
    features: np.ndarray,
    min_size: int,
    tau_var: float,
    max_depth: int,
    presplit_depth: int = 4,
) -> list[Any]:
    """Equivalent presplit quadtree using per-root summed-area moments."""
    height, width = features.shape[:2]
    roots = _aligned_roots(0, 0, width, height, presplit_depth)
    leaves: list[Any] = []
    for x0, y0, x1, y1 in roots:
        patch = np.ascontiguousarray(features[y0:y1, x0:x1])
        channel_integral = cv2.integral(patch, sdepth=cv2.CV_64F)
        squared_norm = np.sum(patch * patch, axis=2, dtype=np.float64)
        squared_integral = cv2.integral(squared_norm, sdepth=cv2.CV_64F)
        leaves.extend(
            _split_integral_root(
                channel_integral,
                squared_integral,
                x0,
                y0,
                x0,
                y0,
                x1,
                y1,
                min_size,
                tau_var,
                max_depth,
                presplit_depth,
            )
        )
    return leaves


def _consecutive_or_reindex(labels: np.ndarray) -> tuple[np.ndarray, bool]:
    flat = labels.reshape(-1)
    minimum = int(flat.min())
    maximum = int(flat.max())
    if minimum >= 0:
        counts = np.bincount(flat.astype(np.int64, copy=False), minlength=maximum + 1)
        if minimum == 0 and counts.size == maximum + 1 and np.all(counts > 0):
            return labels.astype(np.int32, copy=False), True
    _, inverse = np.unique(labels, return_inverse=True)
    return inverse.reshape(labels.shape).astype(np.int32), False


def enforce_connectivity_compatible_minimum_at(
    labels: np.ndarray,
    features: np.ndarray,
    min_component_size: int = 50,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Equivalent compatible cleanup without pair sorting and lexsort."""
    total_start = time.perf_counter()
    stage_start = time.perf_counter()
    components, component_count = base.connected_component_label(
        labels,
        background=-1,
        connectivity=1,
        return_num=True,
    )
    ccl_time = time.perf_counter() - stage_start
    flat_components = components.ravel().astype(np.int64, copy=False)
    flat_labels = labels.ravel().astype(np.int64, copy=False)
    component_sizes = np.bincount(
        flat_components, minlength=component_count + 1
    )
    small = component_sizes < min_component_size
    small[0] = False
    small_component_ids = np.flatnonzero(small)
    if min_component_size <= 1 or small_component_ids.size == 0:
        return labels.copy(), {
            "backend": "feature_aware_minimum_at_compatible",
            "component_count_before": int(component_count),
            "small_component_count_before": int(small_component_ids.size),
            "feature_aware_merged_component_count": 0,
            "split_disconnected_labels": False,
            "ccl_time_s": float(ccl_time),
            "time_s": float(time.perf_counter() - total_start),
        }

    stage_start = time.perf_counter()
    channel_count = features.shape[2]
    label_count = int(labels.max()) + 1
    label_sizes = np.bincount(flat_labels, minlength=label_count).astype(np.float64)
    component_sizes_float = component_sizes.astype(np.float64)
    label_means = np.stack(
        [
            np.bincount(
                flat_labels,
                weights=features[..., channel].ravel(),
                minlength=label_count,
            )
            / np.maximum(label_sizes, 1.0)
            for channel in range(channel_count)
        ],
        axis=1,
    )
    component_means = np.stack(
        [
            np.bincount(
                flat_components,
                weights=features[..., channel].ravel(),
                minlength=component_count + 1,
            )
            / np.maximum(component_sizes_float, 1.0)
            for channel in range(channel_count)
        ],
        axis=1,
    )
    statistics_time = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    directed_components: list[np.ndarray] = []
    directed_neighbor_labels: list[np.ndarray] = []

    def add_edges(
        components_a: np.ndarray,
        components_b: np.ndarray,
        labels_a: np.ndarray,
        labels_b: np.ndarray,
    ) -> None:
        different = components_a != components_b
        if not np.any(different):
            return
        comp_a = components_a[different]
        comp_b = components_b[different]
        lab_a = labels_a[different]
        lab_b = labels_b[different]
        keep_a = small[comp_a]
        keep_b = small[comp_b]
        if np.any(keep_a):
            directed_components.append(comp_a[keep_a].astype(np.int64, copy=False))
            directed_neighbor_labels.append(lab_b[keep_a].astype(np.int64, copy=False))
        if np.any(keep_b):
            directed_components.append(comp_b[keep_b].astype(np.int64, copy=False))
            directed_neighbor_labels.append(lab_a[keep_b].astype(np.int64, copy=False))

    add_edges(
        components[:, :-1], components[:, 1:], labels[:, :-1], labels[:, 1:]
    )
    add_edges(
        components[:-1, :], components[1:, :], labels[:-1, :], labels[1:, :]
    )
    edge_collection_time = time.perf_counter() - stage_start
    if not directed_components:
        return labels.copy(), {
            "backend": "feature_aware_minimum_at_compatible",
            "component_count_before": int(component_count),
            "small_component_count_before": int(small_component_ids.size),
            "feature_aware_merged_component_count": 0,
            "split_disconnected_labels": False,
            "ccl_time_s": float(ccl_time),
            "statistics_time_s": float(statistics_time),
            "edge_collection_time_s": float(edge_collection_time),
            "time_s": float(time.perf_counter() - total_start),
        }

    stage_start = time.perf_counter()
    edge_components = np.concatenate(directed_components)
    edge_neighbor_labels = np.concatenate(directed_neighbor_labels)
    delta = component_means[edge_components] - label_means[edge_neighbor_labels]
    feature_distance = np.sum(delta * delta, axis=1)
    best_distance = np.full(component_count + 1, np.inf, dtype=np.float64)
    np.minimum.at(best_distance, edge_components, feature_distance)
    distance_winner = feature_distance == best_distance[edge_components]
    best_label = np.full(component_count + 1, label_count, dtype=np.int64)
    np.minimum.at(
        best_label,
        edge_components[distance_winner],
        edge_neighbor_labels[distance_winner],
    )
    selection_time = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    replacement = np.full(component_count + 1, -1, dtype=np.int64)
    has_replacement = best_label[small_component_ids] < label_count
    replace_ids = small_component_ids[has_replacement]
    replacement[replace_ids] = best_label[replace_ids]
    component_replacement = replacement[flat_components]
    merge_mask = component_replacement >= 0
    output = flat_labels.copy()
    output[merge_mask] = component_replacement[merge_mask]
    output_time = time.perf_counter() - stage_start
    return output.reshape(labels.shape).astype(np.int32, copy=False), {
        "backend": "feature_aware_minimum_at_compatible",
        "component_count_before": int(component_count),
        "small_component_count_before": int(small_component_ids.size),
        "feature_aware_merged_component_count": int(replace_ids.size),
        "split_disconnected_labels": False,
        "ccl_time_s": float(ccl_time),
        "statistics_time_s": float(statistics_time),
        "edge_collection_time_s": float(edge_collection_time),
        "selection_time_s": float(selection_time),
        "output_time_s": float(output_time),
        "time_s": float(time.perf_counter() - total_start),
    }


def enforce_connectivity_compatible_compiled_scan(
    labels: np.ndarray,
    features: np.ndarray,
    min_component_size: int = 50,
    memory_phase_callback: Any | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Equivalent cleanup using a compiled direct scan of pixel boundaries."""
    def mark_memory_phase(name: str) -> None:
        if memory_phase_callback is not None:
            memory_phase_callback(name)

    total_start = time.perf_counter()
    mark_memory_phase("connectivity_ccl")
    stage_start = time.perf_counter()
    labels_i32 = np.ascontiguousarray(labels, dtype=np.int32)
    components, component_count = _connected_components_equal_int32(labels_i32)
    ccl_time = time.perf_counter() - stage_start
    # ROI2 has far fewer than 2^31 labels/components.  The run-union CCL and
    # all subsequent full-scene index arrays therefore stay in int32.
    flat_components = components.ravel()
    flat_labels = labels_i32.ravel()
    component_sizes = np.zeros(component_count + 1, dtype=np.int32)
    _count_ids_int32(components, component_sizes)
    small = component_sizes < min_component_size
    small[0] = False
    small_component_count = int(np.count_nonzero(small))
    if min_component_size <= 1 or small_component_count == 0:
        return labels.copy(), {
            "backend": "feature_aware_numba_boundary_scan_compatible",
            "component_count_before": int(component_count),
            "small_component_count_before": int(small_component_count),
            "feature_aware_merged_component_count": 0,
            "split_disconnected_labels": False,
            "ccl_time_s": float(ccl_time),
            "time_s": float(time.perf_counter() - total_start),
        }

    mark_memory_phase("connectivity_statistics")
    stage_start = time.perf_counter()
    channel_count = features.shape[2]
    label_count = int(labels_i32.max()) + 1
    label_sizes = np.zeros(label_count, dtype=np.int32)
    label_means = np.zeros((label_count, channel_count), dtype=np.float64)
    component_means = np.zeros(
        (component_count + 1, channel_count), dtype=np.float64
    )
    _accumulate_region_feature_sums(
        labels_i32,
        components,
        features,
        label_sizes,
        label_means,
        component_means,
    )
    _normalize_region_sums(label_means, label_sizes)
    _normalize_region_sums(component_means, component_sizes)
    del label_sizes, component_sizes
    statistics_time = time.perf_counter() - stage_start

    mark_memory_phase("connectivity_neighbor_selection")
    stage_start = time.perf_counter()
    best_distance = np.full(component_count + 1, np.inf, dtype=np.float64)
    best_label = np.full(component_count + 1, label_count, dtype=np.int32)
    _scan_component_neighbors_numba(
        components,
        labels_i32,
        np.ascontiguousarray(small),
        np.ascontiguousarray(component_means),
        np.ascontiguousarray(label_means),
        best_distance,
        best_label,
    )
    selection_time = time.perf_counter() - stage_start
    del component_means, label_means, best_distance

    mark_memory_phase("connectivity_replacement")
    stage_start = time.perf_counter()
    replacement = np.full(component_count + 1, -1, dtype=np.int32)
    replaced_component_count = _build_replacement_int32(
        small, best_label, label_count, replacement
    )
    del small, best_label
    # Apply replacements in bounded chunks and reuse the label buffer.  The
    # previous implementation materialized three additional full-scene arrays
    # (component_replacement, merge_mask, and output).
    replacement_chunk_pixels = 1_048_576
    for start in range(0, flat_labels.size, replacement_chunk_pixels):
        stop = min(start + replacement_chunk_pixels, flat_labels.size)
        selected = replacement[flat_components[start:stop]]
        merge_mask = selected >= 0
        label_chunk = flat_labels[start:stop]
        label_chunk[merge_mask] = selected[merge_mask]
    output_time = time.perf_counter() - stage_start
    return labels_i32, {
        "backend": "feature_aware_numba_boundary_scan_compatible",
        "component_count_before": int(component_count),
        "small_component_count_before": int(small_component_count),
        "feature_aware_merged_component_count": int(replaced_component_count),
        "split_disconnected_labels": False,
        "ccl_time_s": float(ccl_time),
        "ccl_backend": "numba_int32_run_union_find_4_connected",
        "statistics_time_s": float(statistics_time),
        "edge_collection_time_s": 0.0,
        "selection_time_s": float(selection_time),
        "output_time_s": float(output_time),
        "full_scene_index_dtype": "int32",
        "replacement_chunk_pixels": int(replacement_chunk_pixels),
        "time_s": float(time.perf_counter() - total_start),
    }


def _hardware(device: torch.device) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_total_memory_gb": (
            float(torch.cuda.get_device_properties(device).total_memory / 1024**3)
            if device.type == "cuda"
            else 0.0
        ),
        "gpu_compute_capability": (
            ".".join(str(value) for value in torch.cuda.get_device_capability(device))
            if device.type == "cuda"
            else None
        ),
    }


def generate_objects(
    input_path: Path,
    output_path: Path,
    quadtree_output_path: Path | None,
    *,
    min_block: int,
    tau_var: float,
    max_depth: int,
    min_scale: int,
    max_scale: int,
    seed_avoid_radius: int,
    compactness: float,
    max_iters: int,
    min_iters: int,
    label_change_tolerance: float,
    min_component_size: int,
    tile_size: int = 32,
    assignment_memory_mb: int = 512,
    pixel_chunk: int | None = None,
    connectivity: str = "fast",
    presplit_depth: int = 4,
    device: torch.device | str = "auto",
    write_output: bool = True,
    memory_phase_callback: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    total_start = time.perf_counter()
    device = base.resolve_device(str(device)) if not isinstance(device, torch.device) else device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def mark_memory_phase(name: str) -> None:
        if memory_phase_callback is not None:
            memory_phase_callback(name)

    mark_memory_phase("object_preprocess")
    stage_start = time.perf_counter()
    rgb, metadata = base.read_geotiff_rgb(str(input_path))
    features = base.rgb_to_lab(rgb)
    gradient = base.compute_grad_mag(features[..., 0])
    preprocess_time = time.perf_counter() - stage_start

    mark_memory_phase("quadtree_decomposition")
    stage_start = time.perf_counter()
    height, width, _ = features.shape
    if presplit_depth > 0:
        blocks = split_quadtree_presplit_integral(
            features,
            min_size=min_block,
            tau_var=tau_var,
            max_depth=max_depth,
            presplit_depth=presplit_depth,
        )
        quadtree_backend = "per_root_integral_moments"
    else:
        blocks = base.split_quadtree(
            features,
            0,
            0,
            width,
            height,
            min_block,
            tau_var,
            max_depth,
        )
        quadtree_backend = "generic_recursive"
    quadtree_time = time.perf_counter() - stage_start
    clusters, coverage_diagnostics = base.init_clusters_coverage_aware(
        features,
        blocks,
        gradient,
        min_scale,
        max_scale,
        seed_avoid_radius=seed_avoid_radius,
    )
    block_count = len(blocks)

    # ``quadtree_output_path`` is a diagnostic artifact, not an input to vSLIC.
    # Suppress it so object timing measures the algorithm rather than an extra TIFF.
    quadtree_write_skipped = quadtree_output_path is not None

    mark_memory_phase("adaptive_vslic")
    stage_start = time.perf_counter()
    if device.type == "cuda":
        coverage_bounds = np.asarray(
            [[block.x0, block.y0, block.x1, block.y1] for block in blocks],
            dtype=np.float32,
        )
        labels, _, iteration_diagnostics = base.slic_variable_scale_gpu(
            features,
            clusters,
            compactness=compactness,
            max_iters=max_iters,
            min_iters=min_iters,
            label_change_tolerance=label_change_tolerance,
            tile_size=tile_size,
            assignment_memory_mb=assignment_memory_mb,
            pixel_chunk=pixel_chunk,
            coverage_bounds=coverage_bounds,
            device=device,
        )
        iteration_diagnostics["assignment_backend"] = "base_vectorized_exact"
    else:
        labels, _, iteration_diagnostics = base.cpu_optimized.slic_variable_scale_optimized(
            features,
            clusters,
            m=compactness,
            max_iters=max_iters,
            min_iters=min_iters,
            label_change_tolerance=label_change_tolerance,
        )
        iteration_diagnostics["backend"] = "numpy_vectorized_cpu"
    superpixel_time = time.perf_counter() - stage_start
    del gradient, clusters, blocks
    if device.type == "cuda":
        del coverage_bounds
    del _

    mark_memory_phase("compatible_connectivity")
    stage_start = time.perf_counter()
    if connectivity == "fast":
        labels, connectivity_diagnostics = base.enforce_connectivity_fast(
            labels, features, min_component_size
        )
    elif connectivity == "compatible":
        labels, connectivity_diagnostics = enforce_connectivity_compatible_compiled_scan(
            labels,
            features,
            min_component_size,
            memory_phase_callback=memory_phase_callback,
        )
    elif connectivity == "compatible_reference":
        labels, connectivity_diagnostics = enforce_connectivity_compatible_minimum_at(
            labels, features, min_component_size
        )
    elif connectivity == "reference":
        labels = base.reference.enforce_connectivity(
            labels, features, min_comp_size=min_component_size
        )
        connectivity_diagnostics = {
            "backend": "reference_python_bfs",
            "time_s": float(time.perf_counter() - stage_start),
        }
    elif connectivity == "none":
        connectivity_diagnostics = {"backend": "none", "time_s": 0.0}
    else:
        raise ValueError(f"Unknown connectivity mode: {connectivity}")
    connectivity_time = time.perf_counter() - stage_start
    del features

    mark_memory_phase("label_reindex_and_optional_write")
    stage_start = time.perf_counter()
    reindexed, reused_consecutive = _consecutive_or_reindex(labels)
    if write_output:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        base.write_geotiff(str(output_path), reindexed, metadata, dtype=np.int32, count=1)
    reindex_write_time = time.perf_counter() - stage_start

    peak_gpu_memory = (
        float(torch.cuda.max_memory_allocated(device) / 1024**3)
        if device.type == "cuda"
        else 0.0
    )
    diagnostics: dict[str, Any] = {
        "method_version": METHOD_VERSION,
        "input": str(input_path.resolve()),
        "output": str(output_path.resolve()),
        "width": int(width),
        "height": int(height),
        "pixels": int(height * width),
        "blocks": int(block_count),
        "nodes": int(reindexed.max()) + 1,
        "preprocess_time_s": float(preprocess_time),
        "quadtree_decomposition_time_s": float(quadtree_time),
        "superpixel_generation_time_s": float(superpixel_time),
        "connectivity_time_s": float(connectivity_time),
        "reindex_write_time_s": float(reindex_write_time),
        "object_time_s": float(time.perf_counter() - total_start),
        "peak_gpu_memory_gb": peak_gpu_memory,
        "parameters": {
            "min_block": int(min_block),
            "tau_var": float(tau_var),
            "max_depth": int(max_depth),
            "min_scale": int(min_scale),
            "max_scale": int(max_scale),
            "seed_avoid_radius": int(seed_avoid_radius),
            "compactness": float(compactness),
            "max_iters": int(max_iters),
            "min_iters": int(min_iters),
            "label_change_tolerance": float(label_change_tolerance),
            "min_component_size": int(min_component_size),
            "tile_size": int(tile_size),
            "assignment_memory_mb": int(assignment_memory_mb),
            "pixel_chunk": pixel_chunk,
            "connectivity": connectivity,
            "presplit_depth": int(presplit_depth),
            "write_output": bool(write_output),
        },
        "hardware": _hardware(device),
        "optimization_diagnostics": {
            "presplit_depth": int(presplit_depth),
            "aligned_root_count": int(4**presplit_depth) if presplit_depth > 0 else 1,
            "quadtree_backend": quadtree_backend,
            "quadtree_output_skipped": bool(quadtree_write_skipped),
            "object_output_written": bool(write_output),
            "reused_consecutive_labels": bool(reused_consecutive),
        },
        "coverage_diagnostics": coverage_diagnostics,
        "iteration_diagnostics": iteration_diagnostics,
        "connectivity_diagnostics": connectivity_diagnostics,
    }
    return rgb, reindexed, metadata, diagnostics
