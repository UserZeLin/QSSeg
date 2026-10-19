#!/usr/bin/env python3
"""Computationally optimized implementation of Codes/quadtree_vslic.py.

The quadtree, seed initialization, variable-scale SLIC distance, and original
feature-aware connectivity rules are preserved. Cluster-center updates are
vectorized so each iteration scans the label raster a constant number of times
instead of once per cluster.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PATH = Path(__file__).with_name("quadtree_vslic.py")


def load_reference() -> Any:
    spec = importlib.util.spec_from_file_location("codes_quadtree_vslic_reference", REFERENCE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {REFERENCE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


REFERENCE = load_reference()
Block = REFERENCE.Block
Cluster = REFERENCE.Cluster
read_geotiff_rgb = REFERENCE.read_geotiff_rgb
write_geotiff = REFERENCE.write_geotiff
rgb_to_lab = REFERENCE.rgb_to_lab
compute_grad_mag = REFERENCE.compute_grad_mag
split_quadtree = REFERENCE.split_quadtree
init_clusters = REFERENCE.init_clusters
enforce_connectivity = REFERENCE.enforce_connectivity


def update_clusters_vectorized(
    feat: np.ndarray,
    labels: np.ndarray,
    clusters: list[Any],
    x_coordinates: np.ndarray,
    y_coordinates: np.ndarray,
) -> list[Any]:
    cluster_count = len(clusters)
    flat_labels = labels.ravel()
    if np.any(flat_labels < 0):
        raise RuntimeError("vSLIC assignment left unassigned pixels.")

    counts = np.bincount(flat_labels, minlength=cluster_count).astype(np.float64)
    x_sums = np.bincount(
        flat_labels,
        weights=x_coordinates.ravel(),
        minlength=cluster_count,
    )
    y_sums = np.bincount(
        flat_labels,
        weights=y_coordinates.ravel(),
        minlength=cluster_count,
    )
    feature_sums = np.stack(
        [
            np.bincount(
                flat_labels,
                weights=feat[..., channel].ravel(),
                minlength=cluster_count,
            )
            for channel in range(feat.shape[2])
        ],
        axis=1,
    )

    updated: list[Any] = []
    for cluster_index, cluster in enumerate(clusters):
        count = counts[cluster_index]
        if count <= 0:
            updated.append(cluster)
            continue
        updated.append(
            Cluster(
                fx=(feature_sums[cluster_index] / count).astype(np.float32),
                x=float(x_sums[cluster_index] / count),
                y=float(y_sums[cluster_index] / count),
                S=cluster.S,
            )
        )
    return updated


def slic_variable_scale_optimized(
    feat: np.ndarray,
    clusters: list[Any],
    *,
    m: float = 10.0,
    max_iters: int = 10,
    min_iters: int = 2,
    label_change_tolerance: float = 0.0,
) -> tuple[np.ndarray, list[Any], dict[str, Any]]:
    height, width, _ = feat.shape
    labels = np.full((height, width), -1, dtype=np.int32)
    squared_distances = np.full((height, width), np.inf, dtype=np.float32)
    x_coordinates = np.broadcast_to(
        np.arange(width, dtype=np.float32)[None, :], (height, width)
    ).copy()
    y_coordinates = np.broadcast_to(
        np.arange(height, dtype=np.float32)[:, None], (height, width)
    ).copy()

    assignment_times: list[float] = []
    update_times: list[float] = []
    label_change_ratios: list[float] = []
    unassigned_pixel_counts: list[int] = []
    executed_iters = 0

    for iteration in range(max_iters):
        previous_labels = labels.copy() if iteration > 0 else None
        labels.fill(-1)
        squared_distances.fill(np.inf)

        assignment_start = time.perf_counter()
        for cluster_index, cluster in enumerate(clusters):
            scale = float(cluster.S)
            x0 = int(max(0, cluster.x - 2 * scale))
            x1 = int(min(width, cluster.x + 2 * scale + 1))
            y0 = int(max(0, cluster.y - 2 * scale))
            y1 = int(min(height, cluster.y + 2 * scale + 1))

            patch_feature = feat[y0:y1, x0:x1, :]
            feature_delta = patch_feature - cluster.fx[None, None, :]
            feature_distance_squared = np.sum(
                feature_delta * feature_delta, axis=2
            )
            x_delta = x_coordinates[y0:y1, x0:x1] - np.float32(cluster.x)
            y_delta = y_coordinates[y0:y1, x0:x1] - np.float32(cluster.y)
            spatial_distance_squared = x_delta * x_delta + y_delta * y_delta
            distance_squared = (
                feature_distance_squared
                + (m * m / (scale * scale)) * spatial_distance_squared
            ).astype(np.float32, copy=False)

            patch_distances = squared_distances[y0:y1, x0:x1]
            update_mask = distance_squared < patch_distances
            patch_distances[update_mask] = distance_squared[update_mask]
            patch_labels = labels[y0:y1, x0:x1]
            patch_labels[update_mask] = cluster_index

        unassigned_mask = labels < 0
        unassigned_count = int(unassigned_mask.sum())
        if unassigned_count:
            nearest = distance_transform_edt(
                unassigned_mask,
                return_distances=False,
                return_indices=True,
            )
            labels[unassigned_mask] = labels[
                nearest[0, unassigned_mask], nearest[1, unassigned_mask]
            ]
        unassigned_pixel_counts.append(unassigned_count)

        assignment_times.append(float(time.perf_counter() - assignment_start))

        update_start = time.perf_counter()
        clusters = update_clusters_vectorized(
            feat,
            labels,
            clusters,
            x_coordinates,
            y_coordinates,
        )
        update_times.append(float(time.perf_counter() - update_start))
        executed_iters = iteration + 1

        if previous_labels is None:
            label_change = 1.0
        else:
            label_change = float(np.count_nonzero(labels != previous_labels) / labels.size)
        label_change_ratios.append(label_change)
        print(
            f"[optimized vSLIC] iteration {executed_iters}/{max_iters}: "
            f"assignment={assignment_times[-1]:.3f}s, "
            f"update={update_times[-1]:.3f}s, changed={label_change:.6f}",
            flush=True,
        )

        if (
            label_change_tolerance > 0.0
            and executed_iters >= min_iters
            and label_change <= label_change_tolerance
        ):
            break

    diagnostics = {
        "max_iters": int(max_iters),
        "executed_iters": int(executed_iters),
        "min_iters": int(min_iters),
        "label_change_tolerance": float(label_change_tolerance),
        "assignment_times_s": assignment_times,
        "center_update_times_s": update_times,
        "label_change_ratios": label_change_ratios,
        "unassigned_pixel_counts_before_fallback": unassigned_pixel_counts,
        "assignment_time_s": float(sum(assignment_times)),
        "center_update_time_s": float(sum(update_times)),
    }
    return labels, clusters, diagnostics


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
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    total_start = time.perf_counter()

    stage_start = time.perf_counter()
    rgb, metadata = read_geotiff_rgb(str(input_path))
    features = rgb_to_lab(rgb)
    gradient = compute_grad_mag(features[..., 0])
    preprocess_time = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    height, width, _ = features.shape
    blocks = split_quadtree(
        features,
        0,
        0,
        width,
        height,
        min_block,
        tau_var,
        max_depth,
    )
    quadtree_time = time.perf_counter() - stage_start

    if quadtree_output_path is not None:
        block_ids = np.zeros((height, width), dtype=np.int32)
        for block_index, block in enumerate(blocks):
            block_ids[block.y0 : block.y1, block.x0 : block.x1] = block_index
        write_geotiff(
            str(quadtree_output_path), block_ids, metadata, dtype=np.int32, count=1
        )

    stage_start = time.perf_counter()
    clusters = init_clusters(
        features,
        blocks,
        gradient,
        min_scale,
        max_scale,
        seed_avoid_r=seed_avoid_radius,
    )
    labels, _, iteration_diagnostics = slic_variable_scale_optimized(
        features,
        clusters,
        m=compactness,
        max_iters=max_iters,
        min_iters=min_iters,
        label_change_tolerance=label_change_tolerance,
    )
    superpixel_time = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    labels = enforce_connectivity(
        labels,
        features,
        min_comp_size=min_component_size,
    )
    connectivity_time = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    _, inverse = np.unique(labels, return_inverse=True)
    reindexed = inverse.reshape(labels.shape).astype(np.int32)
    write_geotiff(str(output_path), reindexed, metadata, dtype=np.int32, count=1)
    reindex_write_time = time.perf_counter() - stage_start

    diagnostics: dict[str, Any] = {
        "blocks": int(len(blocks)),
        "nodes": int(np.unique(reindexed).size),
        "preprocess_time_s": float(preprocess_time),
        "quadtree_decomposition_time_s": float(quadtree_time),
        "superpixel_generation_time_s": float(superpixel_time),
        "connectivity_time_s": float(connectivity_time),
        "reindex_write_time_s": float(reindex_write_time),
        "object_time_s": float(time.perf_counter() - total_start),
        "iteration_diagnostics": iteration_diagnostics,
    }
    return rgb, reindexed, metadata, diagnostics


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--quadtree-output", type=Path)
    p.add_argument("--metrics", type=Path)
    p.add_argument("--min-block", type=int, default=32)
    p.add_argument("--tau-var", type=float, default=25.0)
    p.add_argument("--max-depth", type=int, default=10)
    p.add_argument("--min-scale", type=int, default=8)
    p.add_argument("--max-scale", type=int, default=64)
    p.add_argument("--seed-avoid-radius", type=int, default=8)
    p.add_argument("--compactness", type=float, default=20.0)
    p.add_argument("--max-iters", type=int, default=10)
    p.add_argument("--min-iters", type=int, default=2)
    p.add_argument("--label-change-tolerance", type=float, default=0.0)
    p.add_argument("--min-component-size", type=int, default=50)
    return p


def main() -> None:
    args = parser().parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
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
    )
    metrics_path = args.metrics or args.output.with_suffix(".json")
    metrics_path.write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(diagnostics, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
