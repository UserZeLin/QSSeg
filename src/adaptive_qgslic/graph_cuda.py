"""CUDA graph construction for full-scene consecutive-label object rasters."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def construct_graph_cuda(
    rgb: np.ndarray,
    labels: np.ndarray,
    *,
    connectivity: int = 8,
    device: torch.device | str = "cuda",
    coordinate_chunk_pixels: int = 2_000_000,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Construct the 13 graph features and sorted directed edges on CUDA."""
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or labels.shape != rgb.shape[:2]:
        raise ValueError("Expected aligned HxWx3 RGB and HxW labels")
    if not np.issubdtype(labels.dtype, np.integer) or int(labels.min()) != 0:
        raise ValueError("CUDA graph construction requires labels starting at zero")

    device = torch.device(device)
    total_start = time.perf_counter()
    height, width = labels.shape
    nodes = int(labels.max()) + 1

    transfer_start = time.perf_counter()
    labels_2d = torch.as_tensor(labels, dtype=torch.int64, device=device)
    flat_labels = labels_2d.reshape(-1)
    pixels = torch.as_tensor(
        np.ascontiguousarray(rgb.reshape(-1, 3)), device=device
    ).to(torch.float32)
    pixels.mul_(1.0 / 255.0)
    _sync(device)
    transfer_time = time.perf_counter() - transfer_start

    feature_start = time.perf_counter()
    area = torch.bincount(flat_labels, minlength=nodes).to(torch.float64)
    if torch.any(area <= 0).item():
        raise RuntimeError("Every graph node must contain pixels")

    pixels64 = pixels.to(torch.float64)
    channel_sum = torch.zeros((nodes, 3), dtype=torch.float64, device=device)
    channel_sum.scatter_add_(0, flat_labels[:, None].expand(-1, 3), pixels64)
    channel_sum2 = torch.zeros_like(channel_sum)
    channel_sum2.scatter_add_(
        0, flat_labels[:, None].expand(-1, 3), pixels64.square()
    )
    mean_rgb = channel_sum / area[:, None]
    std_rgb = torch.sqrt(
        torch.clamp(channel_sum2 / area[:, None] - mean_rgb.square(), min=0.0)
    )

    y_sum = torch.zeros(nodes, dtype=torch.float64, device=device)
    x_sum = torch.zeros(nodes, dtype=torch.float64, device=device)
    min_y = torch.full((nodes,), height, dtype=torch.int64, device=device)
    max_y = torch.full((nodes,), -1, dtype=torch.int64, device=device)
    min_x = torch.full((nodes,), width, dtype=torch.int64, device=device)
    max_x = torch.full((nodes,), -1, dtype=torch.int64, device=device)
    pixel_count = flat_labels.numel()
    for start in range(0, pixel_count, coordinate_chunk_pixels):
        stop = min(pixel_count, start + coordinate_chunk_pixels)
        linear = torch.arange(start, stop, dtype=torch.int64, device=device)
        chunk_labels = flat_labels[start:stop]
        yy = torch.div(linear, width, rounding_mode="floor")
        xx = linear - yy * width
        y_sum.scatter_add_(0, chunk_labels, yy.to(torch.float64))
        x_sum.scatter_add_(0, chunk_labels, xx.to(torch.float64))
        min_y.scatter_reduce_(0, chunk_labels, yy, reduce="amin", include_self=True)
        max_y.scatter_reduce_(0, chunk_labels, yy, reduce="amax", include_self=True)
        min_x.scatter_reduce_(0, chunk_labels, xx, reduce="amin", include_self=True)
        max_x.scatter_reduce_(0, chunk_labels, xx, reduce="amax", include_self=True)

    cy = y_sum / area / float(height)
    cx = x_sum / area / float(width)
    object_height = (max_y - min_y + 1).to(torch.float64)
    object_width = (max_x - min_x + 1).to(torch.float64)
    aspect = object_height / (object_width + 1.0e-6)

    perimeter = torch.zeros(nodes, dtype=torch.float64, device=device)
    horizontal = labels_2d[:, :-1] != labels_2d[:, 1:]
    if torch.any(horizontal).item():
        ids = torch.cat(
            [labels_2d[:, :-1][horizontal], labels_2d[:, 1:][horizontal]]
        )
        perimeter.add_(torch.bincount(ids, minlength=nodes).to(torch.float64))
    vertical = labels_2d[:-1, :] != labels_2d[1:, :]
    if torch.any(vertical).item():
        ids = torch.cat(
            [labels_2d[:-1, :][vertical], labels_2d[1:, :][vertical]]
        )
        perimeter.add_(torch.bincount(ids, minlength=nodes).to(torch.float64))
    compactness = 4.0 * torch.pi * area / (perimeter.square() + 1.0e-6)

    gray = pixels64.mean(dim=1)
    gray_sum = torch.zeros(nodes, dtype=torch.float64, device=device)
    gray_sum.scatter_add_(0, flat_labels, gray)
    gray_sum2 = torch.zeros(nodes, dtype=torch.float64, device=device)
    gray_sum2.scatter_add_(0, flat_labels, gray.square())
    gray_mean = gray_sum / area
    gray_std = torch.sqrt(
        torch.clamp(gray_sum2 / area - gray_mean.square(), min=0.0)
    )
    features = torch.column_stack(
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
    ).to(torch.float32)
    features = (features - features.mean(dim=0, keepdim=True)) / (
        features.std(dim=0, correction=0, keepdim=True) + 1.0e-6
    )
    _sync(device)
    feature_time = time.perf_counter() - feature_start

    edge_start = time.perf_counter()
    codes: list[torch.Tensor] = []

    def collect(first: torch.Tensor, second: torch.Tensor) -> None:
        different = first != second
        if not torch.any(different).item():
            return
        a = first[different]
        b = second[different]
        lower = torch.minimum(a, b)
        upper = torch.maximum(a, b)
        codes.append(lower * nodes + upper)

    collect(labels_2d[:, :-1], labels_2d[:, 1:])
    collect(labels_2d[:-1, :], labels_2d[1:, :])
    if connectivity == 8:
        collect(labels_2d[:-1, :-1], labels_2d[1:, 1:])
        collect(labels_2d[1:, :-1], labels_2d[:-1, 1:])
    if codes:
        undirected = torch.unique(torch.cat(codes), sorted=True)
        first = torch.div(undirected, nodes, rounding_mode="floor")
        second = undirected - first * nodes
        directed = torch.sort(
            torch.cat([first * nodes + second, second * nodes + first])
        ).values
        sources = torch.div(directed, nodes, rounding_mode="floor")
        targets = directed - sources * nodes
        edge_index = torch.stack([sources, targets])
    else:
        edge_index = torch.empty((2, 0), dtype=torch.int64, device=device)
    _sync(device)
    edge_time = time.perf_counter() - edge_start

    diagnostics = {
        "backend": "torch_cuda_fused_stats_v1",
        "reused_consecutive_labels": True,
        "nodes": nodes,
        "edges": int(edge_index.size(1)),
        "transfer_time_s": float(transfer_time),
        "feature_time_s": float(feature_time),
        "edge_time_s": float(edge_time),
        "graph_construction_time_s": float(time.perf_counter() - total_start),
    }
    return features, edge_index, diagnostics
