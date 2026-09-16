"""End-to-end object construction, graph filtering, and semantic inference."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .graph_cpu import construct_graph_fast
from .graph_cuda import construct_graph_cuda
from .models import (
    load_gcn,
    load_mlp,
    predict_gcn_probability,
    predict_mlp_labels,
)
from .object_generator import generate_objects
from .semantic import (
    aggregate_alphaearth_core,
    build_core_mask,
    fuse_node_predictions,
    write_raster,
)


@dataclass(frozen=True)
class PipelineConfig:
    min_block: int = 32
    tau_var: float = 25.0
    max_depth: int = 10
    min_scale: int = 8
    max_scale: int = 64
    seed_avoid_radius: int = 8
    compactness: float = 20.0
    iterations: int = 2
    min_component_size: int = 50
    tile_size: int = 32
    assignment_memory_mb: int = 128
    connectivity: str = "compatible"
    graph_connectivity: int = 8
    presplit_depth: int = 4
    core_radius_px: int = 3
    gcn_threshold: float | None = None
    background_label: int = 0
    mlp_batch_size: int = 262_144


def _device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected = torch.device(requested)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return selected


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot encode {type(value).__name__}")


def run_pipeline(
    rgb_path: Path,
    alphaearth_path: Path,
    gcn_checkpoint: Path,
    mlp_checkpoint: Path,
    output_dir: Path,
    *,
    config: PipelineConfig | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Run the complete pipeline and return reproducibility diagnostics."""
    config = config or PipelineConfig()
    selected_device = _device(device)
    output_dir.mkdir(parents=True, exist_ok=True)
    object_path = output_dir / "objects.tif"
    semantic_path = output_dir / "semantic_map.tif"
    agricultural_path = output_dir / "agricultural_mask.tif"

    total_start = time.perf_counter()
    rgb, objects, profile, object_diagnostics = generate_objects(
        rgb_path,
        object_path,
        None,
        min_block=config.min_block,
        tau_var=config.tau_var,
        max_depth=config.max_depth,
        min_scale=config.min_scale,
        max_scale=config.max_scale,
        seed_avoid_radius=config.seed_avoid_radius,
        compactness=config.compactness,
        max_iters=config.iterations,
        min_iters=config.iterations,
        label_change_tolerance=0.0,
        min_component_size=config.min_component_size,
        tile_size=config.tile_size,
        assignment_memory_mb=config.assignment_memory_mb,
        connectivity=config.connectivity,
        presplit_depth=config.presplit_depth,
        device=selected_device,
        write_output=True,
    )

    graph_start = time.perf_counter()
    if selected_device.type == "cuda":
        node_features, edge_index, graph_diagnostics = construct_graph_cuda(
            rgb,
            objects,
            connectivity=config.graph_connectivity,
            device=selected_device,
        )
    else:
        node_features, edge_index, graph_diagnostics = construct_graph_fast(
            rgb, objects, connectivity=config.graph_connectivity
        )
        node_features = node_features.to(selected_device)
        edge_index = edge_index.to(selected_device)
    graph_elapsed = time.perf_counter() - graph_start

    gcn, stored_threshold, gcn_parameters = load_gcn(
        gcn_checkpoint, selected_device
    )
    threshold = (
        stored_threshold if config.gcn_threshold is None else config.gcn_threshold
    )
    gcn_start = time.perf_counter()
    agricultural_probability = predict_gcn_probability(
        gcn, node_features, edge_index
    )
    gcn_elapsed = time.perf_counter() - gcn_start

    mlp, mean, std, label_mapping, mlp_parameters = load_mlp(
        mlp_checkpoint, selected_device
    )
    semantic_start = time.perf_counter()
    core_mask = build_core_mask(objects, config.core_radius_px)
    semantic_features, semantic_diagnostics = aggregate_alphaearth_core(
        alphaearth_path,
        objects,
        core_mask,
        profile["transform"],
        profile["crs"],
        expected_bands=mean.size,
    )
    crop_labels = predict_mlp_labels(
        mlp,
        semantic_features,
        mean,
        std,
        label_mapping,
        selected_device,
        batch_size=config.mlp_batch_size,
    )
    node_labels, transmitted = fuse_node_predictions(
        agricultural_probability,
        crop_labels,
        threshold,
        config.background_label,
    )
    semantic_map = node_labels[objects]
    agricultural_map = transmitted[objects].astype(np.uint8)
    semantic_elapsed = time.perf_counter() - semantic_start

    write_raster(semantic_path, semantic_map.astype(np.int32), profile)
    write_raster(agricultural_path, agricultural_map, profile)
    total_elapsed = time.perf_counter() - total_start

    diagnostics: dict[str, Any] = {
        "method": "adaptive quadtree-vSLIC + GraphSAGE + AlphaEarth MLP",
        "device": str(selected_device),
        "inputs": {
            "rgb": str(rgb_path.resolve()),
            "alphaearth": str(alphaearth_path.resolve()),
            "gcn_checkpoint": str(gcn_checkpoint.resolve()),
            "mlp_checkpoint": str(mlp_checkpoint.resolve()),
        },
        "outputs": {
            "objects": str(object_path.resolve()),
            "semantic_map": str(semantic_path.resolve()),
            "agricultural_mask": str(agricultural_path.resolve()),
        },
        "config": asdict(config),
        "nodes": int(node_labels.size),
        "edges": int(edge_index.size(1)),
        "transmitted_nodes": int(np.count_nonzero(transmitted)),
        "gcn_threshold": float(threshold),
        "parameter_count": {
            "gcn": int(gcn_parameters),
            "mlp": int(mlp_parameters),
            "total": int(gcn_parameters + mlp_parameters),
        },
        "timing_s": {
            "object_generation": float(object_diagnostics["object_time_s"]),
            "graph_construction": float(graph_elapsed),
            "gcn_inference": float(gcn_elapsed),
            "semantic_aggregation_and_mlp": float(semantic_elapsed),
            "total": float(total_elapsed),
        },
        "object_diagnostics": object_diagnostics,
        "graph_diagnostics": graph_diagnostics,
        "semantic_diagnostics": semantic_diagnostics,
    }
    with (output_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(diagnostics, handle, indent=2, ensure_ascii=False, default=_json_default)
    return diagnostics
