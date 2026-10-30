"""Vectorized cluster updates used by the connected superpixel pipeline."""
from __future__ import annotations
import importlib.util
import sys
from pathlib import Path
from typing import Any
import numpy as np
from scipy.ndimage import distance_transform_edt

REFERENCE_PATH=Path(__file__).with_name("quadtree_vslic.py")

def load_reference() -> Any:
    spec = importlib.util.spec_from_file_location("codes_quadtree_vslic_reference", REFERENCE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {REFERENCE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

REFERENCE=load_reference()
Block=REFERENCE.Block
Cluster=REFERENCE.Cluster
rgb_to_lab=REFERENCE.rgb_to_lab
compute_grad_mag=REFERENCE.compute_grad_mag
init_clusters=REFERENCE.init_clusters
enforce_connectivity=REFERENCE.enforce_connectivity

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
