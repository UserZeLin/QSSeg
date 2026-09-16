#!/usr/bin/env python3
"""GPU-accelerated adaptive quadtree + variable-scale SLIC.

This module preserves the adaptive geometry of ``quadtree_vslic.py``:

1. variance-driven quadtree decomposition;
2. one low-gradient seed and one scale per terminal block;
3. the original variable-scale LabXY distance and rectangular ``2S`` search;
4. feature-aware merging of small disconnected components.

The expensive vSLIC assignment and center update are implemented with PyTorch
CUDA.  A compact tile-to-center lookup table avoids one CUDA kernel launch per
cluster: pixels in a tile evaluate only centers whose current ``2S`` search
window intersects that tile.  This follows the pixel-parallel/local-candidate
design used by gSLICr while retaining the nonuniform quadtree centers and scales
needed by this project.

References
----------
Ren et al., "gSLICr: SLIC superpixels at over 250Hz", arXiv:1509.04232.
https://github.com/rosalindfranklininstitute/cuda-slic
https://github.com/Algy/fast-slic

No source code is copied from those projects; this is a native PyTorch backend
for the existing ROI2 adaptive vSLIC implementation.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from skimage.measure import label as connected_component_label

try:
    from skimage.segmentation._slic import (  # type: ignore
        _enforce_label_connectivity_cython,
    )
except ImportError:  # pragma: no cover - version-specific compatibility path
    _enforce_label_connectivity_cython = None


def _load_sibling_module(module_name: str, filename: str) -> Any:
    """Load a sibling by path, avoiding collisions with same-named modules."""
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import sibling module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


reference = _load_sibling_module(
    "codes_gpu_vslic_reference", "quadtree_vslic.py"
)
cpu_optimized = _load_sibling_module(
    "codes_gpu_vslic_cpu_optimized", "quadtree_vslic_optimized.py"
)


Block = reference.Block
Cluster = reference.Cluster
read_geotiff_rgb = reference.read_geotiff_rgb
write_geotiff = reference.write_geotiff
rgb_to_lab = reference.rgb_to_lab
compute_grad_mag = reference.compute_grad_mag
split_quadtree = reference.split_quadtree
init_clusters = reference.init_clusters


METHOD_VERSION = "quadtree_vslic_gpu_v1"


def init_clusters_coverage_aware(
    features: np.ndarray,
    blocks: list[Any],
    gradient: np.ndarray,
    min_scale: int,
    max_scale: int,
    *,
    seed_avoid_radius: int,
) -> tuple[list[Any], dict[str, Any]]:
    """Initialize reference centers and guarantee coverage of each own block.

    The reference implementation clips ``S`` to ``max_scale`` even when a
    homogeneous terminal quadtree block is much larger.  Its assignment window
    is only ``2S``, so such a block can contain pixels that no center evaluates.
    We minimally enlarge only those effective scales for which the seed's own
    terminal block would otherwise be uncovered.  This fixes pre-existing
    ``-1`` assignments without subdividing homogeneous regions.
    """
    clusters = init_clusters(
        features,
        blocks,
        gradient,
        min_scale,
        max_scale,
        seed_avoid_r=seed_avoid_radius,
    )
    adjusted: list[Any] = []
    adjusted_count = 0
    maximum_original = 0.0
    maximum_effective = 0.0
    for cluster, block in zip(clusters, blocks, strict=True):
        maximum_original = max(maximum_original, float(cluster.S))
        # A center updated from assigned pixels may move within its originating
        # block.  Half the maximum block span is the smallest scale whose 2S
        # window covers the full block from any in-block center position.
        required_scale = 0.5 * max(
            float(block.x1 - block.x0),
            float(block.y1 - block.y0),
        ) + 1.0e-3
        effective_scale = max(float(cluster.S), required_scale)
        maximum_effective = max(maximum_effective, effective_scale)
        if effective_scale > float(cluster.S) + 1.0e-6:
            adjusted_count += 1
        adjusted.append(
            Cluster(
                fx=cluster.fx,
                x=float(cluster.x),
                y=float(cluster.y),
                S=float(effective_scale),
            )
        )
    return adjusted, {
        "coverage_scale_adjustments": int(adjusted_count),
        "maximum_original_scale": float(maximum_original),
        "maximum_effective_scale": float(maximum_effective),
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but torch.cuda.is_available() is False. "
            "Use --device cpu for the vectorized CPU fallback."
        )
    return device


def hardware_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "device": str(device),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(
            {
                "gpu": props.name,
                "gpu_total_memory_gb": float(props.total_memory / 1024**3),
                "gpu_compute_capability": f"{props.major}.{props.minor}",
            }
        )
    return info


def _cluster_arrays(clusters: Iterable[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cluster_list = list(clusters)
    feature_centers = np.stack([cluster.fx for cluster in cluster_list]).astype(
        np.float32, copy=False
    )
    center_xy = np.asarray(
        [[cluster.x, cluster.y] for cluster in cluster_list], dtype=np.float32
    )
    scales = np.asarray([cluster.S for cluster in cluster_list], dtype=np.float32)
    return feature_centers, center_xy, scales


def build_tile_candidate_table(
    center_xy: np.ndarray,
    scales: np.ndarray,
    height: int,
    width: int,
    tile_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build an exact conservative tile lookup for current vSLIC centers.

    A center is listed for every tile intersecting its rectangular ``2S``
    search window.  The assignment kernel subsequently applies the exact
    per-pixel window test, so the lookup changes performance, not the distance
    definition or eligible centers.
    """
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    tile_cols = math.ceil(width / tile_size)
    tile_rows = math.ceil(height / tile_size)
    candidate_lists: list[list[int]] = [
        [] for _ in range(tile_rows * tile_cols)
    ]

    for cluster_index in range(center_xy.shape[0]):
        center_x = float(center_xy[cluster_index, 0])
        center_y = float(center_xy[cluster_index, 1])
        radius = 2.0 * float(scales[cluster_index])
        x0 = max(0, int(center_x - radius))
        x1 = min(width - 1, int(center_x + radius))
        y0 = max(0, int(center_y - radius))
        y1 = min(height - 1, int(center_y + radius))
        tile_x0 = x0 // tile_size
        tile_x1 = x1 // tile_size
        tile_y0 = y0 // tile_size
        tile_y1 = y1 // tile_size
        for tile_y in range(tile_y0, tile_y1 + 1):
            row_start = tile_y * tile_cols
            for tile_x in range(tile_x0, tile_x1 + 1):
                candidate_lists[row_start + tile_x].append(cluster_index)

    counts = np.fromiter(
        (len(values) for values in candidate_lists),
        dtype=np.int32,
        count=len(candidate_lists),
    )
    if counts.size == 0 or int(counts.max(initial=0)) == 0:
        raise RuntimeError("The tile candidate table is empty.")
    if np.any(counts == 0):
        empty_count = int(np.count_nonzero(counts == 0))
        raise RuntimeError(
            f"Adaptive search windows do not cover {empty_count} image tiles. "
            "Check the quadtree seed initialization and scale limits."
        )

    max_candidates = int(counts.max())
    table = np.full(
        (tile_rows * tile_cols, max_candidates), -1, dtype=np.int32
    )
    for tile_index, values in enumerate(candidate_lists):
        table[tile_index, : len(values)] = values

    diagnostics = {
        "tile_size_px": int(tile_size),
        "tile_rows": int(tile_rows),
        "tile_cols": int(tile_cols),
        "candidate_slots": int(table.size),
        "candidate_associations": int(counts.sum()),
        "candidate_count_min": int(counts.min()),
        "candidate_count_mean": float(counts.mean()),
        "candidate_count_p95": float(np.percentile(counts, 95)),
        "candidate_count_max": int(max_candidates),
    }
    return table, diagnostics


def _auto_pixel_chunk(
    max_candidates: int,
    channels: int,
    assignment_memory_mb: int,
    pixel_count: int,
) -> int:
    # Conservative bound for gathered center features, feature deltas, distance,
    # candidate indices and masks.  It intentionally leaves room for the image,
    # labels, coordinates and PyTorch allocator fragmentation.
    bytes_per_candidate = 48 + channels * 8
    budget = max(64, assignment_memory_mb) * 1024**2
    estimate = budget // max(1, max_candidates * bytes_per_candidate)
    return int(min(pixel_count, max(4096, estimate)))


@torch.inference_mode()
def _assign_pixels_cuda(
    feature_flat: torch.Tensor,
    center_features: torch.Tensor,
    center_xy: torch.Tensor,
    scales: torch.Tensor,
    candidate_table: torch.Tensor,
    *,
    height: int,
    width: int,
    tile_size: int,
    compactness: float,
    pixel_chunk: int,
) -> torch.Tensor:
    device = feature_flat.device
    pixel_count = height * width
    tile_cols = math.ceil(width / tile_size)
    labels = torch.empty(pixel_count, dtype=torch.int64, device=device)
    compactness_squared = float(compactness) ** 2

    for start in range(0, pixel_count, pixel_chunk):
        stop = min(pixel_count, start + pixel_chunk)
        linear = torch.arange(start, stop, dtype=torch.int64, device=device)
        pixel_y_int = torch.div(linear, width, rounding_mode="floor")
        pixel_x_int = linear - pixel_y_int * width
        tile_ids = (
            torch.div(pixel_y_int, tile_size, rounding_mode="floor") * tile_cols
            + torch.div(pixel_x_int, tile_size, rounding_mode="floor")
        )

        candidates_i32 = candidate_table[tile_ids]
        valid = candidates_i32 >= 0
        candidates = candidates_i32.clamp_min(0).to(torch.int64)
        candidate_features = center_features[candidates]
        feature_delta = feature_flat[start:stop, None, :] - candidate_features
        distance = torch.sum(feature_delta * feature_delta, dim=2)

        candidate_xy = center_xy[candidates]
        candidate_scales = scales[candidates]
        pixel_x = pixel_x_int.to(torch.float32)[:, None]
        pixel_y = pixel_y_int.to(torch.float32)[:, None]
        delta_x = pixel_x - candidate_xy[..., 0]
        delta_y = pixel_y - candidate_xy[..., 1]
        radius = 2.0 * candidate_scales
        in_search_window = (torch.abs(delta_x) <= radius) & (
            torch.abs(delta_y) <= radius
        )
        spatial_squared = delta_x * delta_x + delta_y * delta_y
        distance.add_(
            spatial_squared
            * (compactness_squared / (candidate_scales * candidate_scales))
        )
        distance.masked_fill_(~(valid & in_search_window), float("inf"))

        minimum_distance, minimum_position = torch.min(distance, dim=1)
        if torch.isinf(minimum_distance).any().item():
            missing = int(torch.count_nonzero(torch.isinf(minimum_distance)).item())
            raise RuntimeError(
                f"vSLIC assignment left {missing} pixels without a candidate."
            )
        labels[start:stop] = torch.gather(
            candidates, 1, minimum_position[:, None]
        ).squeeze(1)
    return labels


@torch.inference_mode()
def _update_centers_cuda(
    feature_flat: torch.Tensor,
    labels: torch.Tensor,
    x_coordinates: torch.Tensor,
    y_coordinates: torch.Tensor,
    center_features: torch.Tensor,
    center_xy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cluster_count = center_features.shape[0]
    counts = torch.bincount(labels, minlength=cluster_count).to(torch.float32)
    feature_sums = torch.zeros_like(center_features)
    feature_sums.index_add_(0, labels, feature_flat)
    x_sums = torch.bincount(
        labels, weights=x_coordinates, minlength=cluster_count
    )
    y_sums = torch.bincount(
        labels, weights=y_coordinates, minlength=cluster_count
    )
    occupied = counts > 0
    updated_features = center_features.clone()
    updated_xy = center_xy.clone()
    updated_features[occupied] = feature_sums[occupied] / counts[occupied, None]
    updated_xy[occupied, 0] = x_sums[occupied] / counts[occupied]
    updated_xy[occupied, 1] = y_sums[occupied] / counts[occupied]
    return updated_features, updated_xy


@torch.inference_mode()
def slic_variable_scale_gpu(
    features: np.ndarray,
    clusters: list[Any],
    *,
    compactness: float = 10.0,
    max_iters: int = 5,
    min_iters: int = 2,
    label_change_tolerance: float = 0.0,
    tile_size: int = 32,
    assignment_memory_mb: int = 512,
    pixel_chunk: int | None = None,
    coverage_bounds: np.ndarray | None = None,
    device: torch.device | str = "cuda",
) -> tuple[np.ndarray, list[Any], dict[str, Any]]:
    """Run exact-candidate variable-scale SLIC on CUDA."""
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("slic_variable_scale_gpu requires a CUDA device")
    if max_iters <= 0:
        raise ValueError("max_iters must be positive")

    height, width, channels = features.shape
    pixel_count = height * width
    feature_centers_np, center_xy_np, scales_np = _cluster_arrays(clusters)
    feature_flat = torch.as_tensor(
        np.ascontiguousarray(features.reshape(-1, channels)),
        dtype=torch.float32,
        device=device,
    )
    center_features = torch.as_tensor(
        feature_centers_np, dtype=torch.float32, device=device
    )
    center_xy = torch.as_tensor(center_xy_np, dtype=torch.float32, device=device)
    scales = torch.as_tensor(scales_np, dtype=torch.float32, device=device)
    bounds: torch.Tensor | None = None
    if coverage_bounds is not None:
        if coverage_bounds.shape != (len(clusters), 4):
            raise ValueError(
                "coverage_bounds must have shape (number_of_clusters, 4)"
            )
        bounds = torch.as_tensor(
            np.ascontiguousarray(coverage_bounds),
            dtype=torch.float32,
            device=device,
        )
    linear_float = torch.arange(
        pixel_count, dtype=torch.float32, device=device
    )
    y_coordinates = torch.floor(linear_float / float(width))
    x_coordinates = linear_float - y_coordinates * float(width)

    previous_labels: torch.Tensor | None = None
    assignment_times: list[float] = []
    update_times: list[float] = []
    lookup_times: list[float] = []
    label_change_ratios: list[float] = []
    lookup_diagnostics: list[dict[str, Any]] = []
    coverage_scale_increases: list[int] = []
    executed_iters = 0
    effective_pixel_chunk: int | None = None

    _sync(device)
    for iteration in range(max_iters):
        lookup_start = time.perf_counter()
        center_xy_np = center_xy.detach().cpu().numpy()
        scales_np = scales.detach().cpu().numpy()
        candidate_table_np, table_diagnostics = build_tile_candidate_table(
            center_xy_np, scales_np, height, width, tile_size
        )
        candidate_table = torch.as_tensor(
            candidate_table_np, dtype=torch.int32, device=device
        )
        _sync(device)
        lookup_times.append(float(time.perf_counter() - lookup_start))
        lookup_diagnostics.append(table_diagnostics)

        if pixel_chunk is None:
            current_chunk = _auto_pixel_chunk(
                table_diagnostics["candidate_count_max"],
                channels,
                assignment_memory_mb,
                pixel_count,
            )
        else:
            current_chunk = int(pixel_chunk)
        effective_pixel_chunk = current_chunk

        _sync(device)
        assignment_start = time.perf_counter()
        labels = _assign_pixels_cuda(
            feature_flat,
            center_features,
            center_xy,
            scales,
            candidate_table,
            height=height,
            width=width,
            tile_size=tile_size,
            compactness=compactness,
            pixel_chunk=current_chunk,
        )
        _sync(device)
        assignment_times.append(float(time.perf_counter() - assignment_start))

        update_start = time.perf_counter()
        center_features, center_xy = _update_centers_cuda(
            feature_flat,
            labels,
            x_coordinates,
            y_coordinates,
            center_features,
            center_xy,
        )
        scale_increases = 0
        if bounds is not None:
            farthest_x = torch.maximum(
                center_xy[:, 0] - bounds[:, 0],
                (bounds[:, 2] - 1.0) - center_xy[:, 0],
            )
            farthest_y = torch.maximum(
                center_xy[:, 1] - bounds[:, 1],
                (bounds[:, 3] - 1.0) - center_xy[:, 1],
            )
            required_scales = 0.5 * torch.maximum(farthest_x, farthest_y) + 1.0e-3
            increased = required_scales > scales
            scale_increases = int(torch.count_nonzero(increased).item())
            scales = torch.maximum(scales, required_scales)
        coverage_scale_increases.append(scale_increases)
        _sync(device)
        update_times.append(float(time.perf_counter() - update_start))
        executed_iters = iteration + 1

        if previous_labels is None:
            label_change = 1.0
        else:
            label_change = float(
                torch.count_nonzero(labels != previous_labels).item() / pixel_count
            )
        label_change_ratios.append(label_change)
        print(
            f"[GPU vSLIC] iteration {executed_iters}/{max_iters}: "
            f"lookup={lookup_times[-1]:.3f}s, "
            f"assignment={assignment_times[-1]:.3f}s, "
            f"update={update_times[-1]:.3f}s, "
            f"changed={label_change:.6f}, "
            f"candidates(mean/max)="
            f"{table_diagnostics['candidate_count_mean']:.1f}/"
            f"{table_diagnostics['candidate_count_max']}",
            flush=True,
        )
        should_stop = (
            label_change_tolerance > 0.0
            and executed_iters >= min_iters
            and label_change <= label_change_tolerance
        )
        previous_labels = labels
        if should_stop:
            break

    labels_np = labels.reshape(height, width).detach().cpu().numpy().astype(
        np.int32, copy=False
    )
    center_features_np = center_features.detach().cpu().numpy()
    center_xy_np = center_xy.detach().cpu().numpy()
    scales_np = scales.detach().cpu().numpy()
    updated_clusters = [
        Cluster(
            fx=center_features_np[index].astype(np.float32, copy=False),
            x=float(center_xy_np[index, 0]),
            y=float(center_xy_np[index, 1]),
            S=float(scales_np[index]),
        )
        for index in range(len(clusters))
    ]
    diagnostics = {
        "backend": "pytorch_cuda",
        "max_iters": int(max_iters),
        "executed_iters": int(executed_iters),
        "min_iters": int(min_iters),
        "label_change_tolerance": float(label_change_tolerance),
        "tile_size_px": int(tile_size),
        "assignment_memory_mb": int(assignment_memory_mb),
        "effective_pixel_chunk": int(effective_pixel_chunk or pixel_count),
        "lookup_times_s": lookup_times,
        "assignment_times_s": assignment_times,
        "center_update_times_s": update_times,
        "label_change_ratios": label_change_ratios,
        "lookup_diagnostics": lookup_diagnostics,
        "coverage_scale_increases_per_iteration": coverage_scale_increases,
        "maximum_final_scale": float(scales_np.max()),
        "lookup_time_s": float(sum(lookup_times)),
        "assignment_time_s": float(sum(assignment_times)),
        "center_update_time_s": float(sum(update_times)),
    }
    return labels_np, updated_clusters, diagnostics


def _compiled_connectivity_cleanup(
    labels: np.ndarray,
    min_component_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run scikit-image's compiled SLIC connectivity kernel when available."""
    start = time.perf_counter()
    if _enforce_label_connectivity_cython is None:
        raise RuntimeError(
            "The installed scikit-image version does not expose its compiled "
            "SLIC connectivity kernel. Use --connectivity reference or install "
            "a compatible scikit-image build."
        )
    label_sizes = np.bincount(labels.ravel().astype(np.int64, copy=False))
    maximum_size = max(
        int(label_sizes.max(initial=0)) + 1,
        int(min_component_size) * 2,
    )
    cleaned = _enforce_label_connectivity_cython(
        labels[None, ...].astype(np.intp, copy=False),
        int(min_component_size),
        int(maximum_size),
        start_label=0,
    )[0]
    return cleaned.astype(np.int32, copy=False), {
        "available": True,
        "maximum_component_workspace": int(maximum_size),
        "final_labels": int(cleaned.max()) + 1,
        "time_s": float(time.perf_counter() - start),
    }


def enforce_connectivity_fast(
    labels: np.ndarray,
    features: np.ndarray,
    min_component_size: int = 50,
    *,
    split_disconnected_labels: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Feature-aware small-component merging without a Python pixel BFS.

    Equal-valued 4-connected components are found by scikit-image's compiled
    implementation.  Each small component is merged into its adjacent label
    whose global Lab mean is closest to the component mean.  The reference
    implementation uses a capped local neighbor sample; this vectorized variant
    retains the feature-aware criterion while making full-scene cleanup fast.
    """
    start = time.perf_counter()

    def finish(
        output_labels: np.ndarray,
        component_count_before: int,
        small_component_count: int,
        merged_component_count: int,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if not split_disconnected_labels:
            return output_labels.astype(np.int32, copy=False), {
                "backend": "feature_aware_vectorized_compatible",
                "component_count_before": int(component_count_before),
                "small_component_count_before": int(small_component_count),
                "feature_aware_merged_component_count": int(
                    merged_component_count
                ),
                "split_disconnected_labels": False,
                "time_s": float(time.perf_counter() - start),
            }
        cleaned, compiled_diagnostics = _compiled_connectivity_cleanup(
            output_labels, min_component_size
        )
        return cleaned, {
            "backend": "feature_aware_vectorized_plus_compiled_slic",
            "component_count_before": int(component_count_before),
            "small_component_count_before": int(small_component_count),
            "feature_aware_merged_component_count": int(merged_component_count),
            "split_disconnected_labels": True,
            "compiled_cleanup": compiled_diagnostics,
            "time_s": float(time.perf_counter() - start),
        }

    if min_component_size <= 1:
        return finish(labels.copy(), int(np.unique(labels).size), 0, 0)

    components, component_count = connected_component_label(
        labels,
        background=-1,
        connectivity=1,
        return_num=True,
    )
    flat_components = components.ravel().astype(np.int64, copy=False)
    flat_labels = labels.ravel().astype(np.int64, copy=False)
    component_sizes = np.bincount(
        flat_components, minlength=component_count + 1
    )
    small = (component_sizes < min_component_size)
    small[0] = False
    small_component_ids = np.flatnonzero(small)
    if small_component_ids.size == 0:
        return finish(labels.copy(), int(component_count), 0, 0)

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

    if not directed_components:
        return finish(
            labels.copy(),
            int(component_count),
            int(small_component_ids.size),
            0,
        )

    edge_components = np.concatenate(directed_components)
    edge_neighbor_labels = np.concatenate(directed_neighbor_labels)
    pair_key = edge_components * np.int64(label_count) + edge_neighbor_labels
    unique_key = np.unique(pair_key)
    pair_components = unique_key // np.int64(label_count)
    pair_neighbor_labels = unique_key % np.int64(label_count)
    delta = (
        component_means[pair_components]
        - label_means[pair_neighbor_labels]
    )
    feature_distance = np.sum(delta * delta, axis=1)
    order = np.lexsort((pair_neighbor_labels, feature_distance, pair_components))
    ordered_components = pair_components[order]
    first = np.r_[True, ordered_components[1:] != ordered_components[:-1]]
    selected = order[first]

    replacement = np.full(component_count + 1, -1, dtype=np.int64)
    replacement[pair_components[selected]] = pair_neighbor_labels[selected]
    component_replacement = replacement[flat_components]
    merge_mask = component_replacement >= 0
    output = flat_labels.copy()
    output[merge_mask] = component_replacement[merge_mask]
    merged_component_count = int(
        np.count_nonzero(replacement[small_component_ids] >= 0)
    )
    return finish(
        output.reshape(labels.shape).astype(np.int32, copy=False),
        int(component_count),
        int(small_component_ids.size),
        merged_component_count,
    )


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
    device: torch.device | str = "auto",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    total_start = time.perf_counter()
    device = resolve_device(str(device)) if not isinstance(device, torch.device) else device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    stage_start = time.perf_counter()
    rgb, metadata = read_geotiff_rgb(str(input_path))
    features = rgb_to_lab(rgb)
    gradient = compute_grad_mag(features[..., 0])
    preprocess_time = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    height, width, _ = features.shape
    blocks = split_quadtree(
        features, 0, 0, width, height, min_block, tau_var, max_depth
    )
    quadtree_time = time.perf_counter() - stage_start
    clusters, coverage_diagnostics = init_clusters_coverage_aware(
        features,
        blocks,
        gradient,
        min_scale,
        max_scale,
        seed_avoid_radius=seed_avoid_radius,
    )

    if quadtree_output_path is not None:
        quadtree_output_path.parent.mkdir(parents=True, exist_ok=True)
        block_ids = np.zeros((height, width), dtype=np.int32)
        for block_index, block in enumerate(blocks):
            block_ids[block.y0 : block.y1, block.x0 : block.x1] = block_index
        write_geotiff(
            str(quadtree_output_path),
            block_ids,
            metadata,
            dtype=np.int32,
            count=1,
        )

    stage_start = time.perf_counter()
    if device.type == "cuda":
        coverage_bounds = np.asarray(
            [[block.x0, block.y0, block.x1, block.y1] for block in blocks],
            dtype=np.float32,
        )
        labels, _, iteration_diagnostics = slic_variable_scale_gpu(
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
    else:
        labels, _, iteration_diagnostics = (
            cpu_optimized.slic_variable_scale_optimized(
                features,
                clusters,
                m=compactness,
                max_iters=max_iters,
                min_iters=min_iters,
                label_change_tolerance=label_change_tolerance,
            )
        )
        iteration_diagnostics["backend"] = "numpy_vectorized_cpu"
    superpixel_time = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    if connectivity == "fast":
        labels, connectivity_diagnostics = enforce_connectivity_fast(
            labels, features, min_component_size
        )
    elif connectivity == "compatible":
        labels, connectivity_diagnostics = enforce_connectivity_fast(
            labels,
            features,
            min_component_size,
            split_disconnected_labels=False,
        )
    elif connectivity == "reference":
        labels = reference.enforce_connectivity(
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

    stage_start = time.perf_counter()
    _, inverse = np.unique(labels, return_inverse=True)
    reindexed = inverse.reshape(labels.shape).astype(np.int32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_geotiff(
        str(output_path), reindexed, metadata, dtype=np.int32, count=1
    )
    reindex_write_time = time.perf_counter() - stage_start

    peak_gpu_memory = 0.0
    if device.type == "cuda":
        peak_gpu_memory = float(
            torch.cuda.max_memory_allocated(device) / 1024**3
        )
    diagnostics: dict[str, Any] = {
        "method_version": METHOD_VERSION,
        "input": str(input_path.resolve()),
        "output": str(output_path.resolve()),
        "width": int(width),
        "height": int(height),
        "pixels": int(height * width),
        "blocks": int(len(blocks)),
        "nodes": int(np.unique(reindexed).size),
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
        },
        "hardware": hardware_info(device),
        "coverage_diagnostics": coverage_diagnostics,
        "iteration_diagnostics": iteration_diagnostics,
        "connectivity_diagnostics": connectivity_diagnostics,
    }
    return rgb, reindexed, metadata, diagnostics


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Input RGB GeoTIFF")
    p.add_argument("--output", type=Path, required=True, help="Output int32 label GeoTIFF")
    p.add_argument("--quadtree-output", type=Path)
    p.add_argument("--metrics", type=Path, help="Timing/parameter JSON output")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--min-block", type=int, default=64)
    p.add_argument("--tau-var", type=float, default=50.0)
    p.add_argument("--max-depth", type=int, default=8)
    p.add_argument("--min-scale", type=int, default=16)
    p.add_argument("--max-scale", type=int, default=128)
    p.add_argument("--seed-avoid-radius", type=int, default=8)
    p.add_argument("--compactness", type=float, default=30.0)
    p.add_argument("--max-iters", type=int, default=5)
    p.add_argument("--min-iters", type=int, default=2)
    p.add_argument("--label-change-tolerance", type=float, default=0.0)
    p.add_argument("--min-component-size", type=int, default=200)
    p.add_argument("--tile-size", type=int, default=32)
    p.add_argument("--assignment-memory-mb", type=int, default=512)
    p.add_argument("--pixel-chunk", type=int)
    p.add_argument(
        "--connectivity",
        choices=("fast", "compatible", "reference", "none"),
        default="fast",
    )
    return p


def main() -> None:
    args = parser().parse_args()
    required = [args.input]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing inputs:\n" + "\n".join(missing))
    _, _, _, diagnostics = generate_objects(
        args.input,
        args.output,
        args.quadtree_output,
        min_block=args.min_block,
        tau_var=args.tau_var,
        max_depth=args.max_depth,
        min_scale=args.min_scale,
        max_scale=args.max_scale,
        seed_avoid_radius=args.seed_avoid_radius,
        compactness=args.compactness,
        max_iters=args.max_iters,
        min_iters=args.min_iters,
        label_change_tolerance=args.label_change_tolerance,
        min_component_size=args.min_component_size,
        tile_size=args.tile_size,
        assignment_memory_mb=args.assignment_memory_mb,
        pixel_chunk=args.pixel_chunk,
        connectivity=args.connectivity,
        device=args.device,
    )
    metrics_path = args.metrics or args.output.with_suffix(".json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(diagnostics, indent=2, ensure_ascii=False), flush=True)
    print(f"Wrote labels: {args.output}", flush=True)
    print(f"Wrote metrics: {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
