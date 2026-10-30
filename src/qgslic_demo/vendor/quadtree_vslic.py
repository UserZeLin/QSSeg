"""Variable-scale SLIC data structures and numerical helpers."""
from dataclasses import dataclass
from typing import List, Tuple, Dict
import numpy as np

@dataclass
class Block:
    x0: int
    y0: int
    x1: int
    y1: int
    side: int  # max(x1-x0, y1-y0)


@dataclass
class Cluster:
    fx: np.ndarray   # feature center (C,)
    x: float
    y: float
    S: float         # per-cluster scale


def rgb_to_lab(img_rgb: np.ndarray) -> np.ndarray:
    """
    Convert RGB to Lab using OpenCV.
    Input can be uint8/uint16; will be normalized.
    Output float32 Lab.
    """
    import cv2

    if img_rgb.dtype == np.uint8:
        img8 = img_rgb
    else:
        # scale to uint8 for Lab conversion (ok for segmentation features)
        maxv = float(np.iinfo(img_rgb.dtype).max)
        img8 = np.clip((img_rgb.astype(np.float32) / maxv) * 255.0, 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(img8, cv2.COLOR_RGB2LAB).astype(np.float32)
    return lab


def compute_grad_mag(L: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(L.astype(np.float32))
    return np.sqrt(gx * gx + gy * gy)


def block_variance(patch: np.ndarray) -> float:   # 定义块方差
    """
    patch: (h, w, C)
    """
    flat = patch.reshape(-1, patch.shape[-1])
    return float(np.mean(np.var(flat, axis=0)))


def pick_seed_in_block(grad: np.ndarray, blk: Block, r: int = 8) -> Tuple[int, int]:
    """
    Choose a seed near block center but avoid edges: pick min gradient in a window.
    """
    cx = (blk.x0 + blk.x1) // 2
    cy = (blk.y0 + blk.y1) // 2

    x0 = max(blk.x0, cx - r)
    x1 = min(blk.x1, cx + r + 1)
    y0 = max(blk.y0, cy - r)
    y1 = min(blk.y1, cy + r + 1)

    window = grad[y0:y1, x0:x1]
    idx = int(np.argmin(window))
    yy, xx = np.unravel_index(idx, window.shape)
    return (x0 + int(xx), y0 + int(yy))


def init_clusters(feat: np.ndarray, blocks: List[Block], grad: np.ndarray,
                  Smin: int, Smax: int, seed_avoid_r: int = 8) -> List[Cluster]:
    clusters = []
    for blk in blocks:
        sx, sy = pick_seed_in_block(grad, blk, r=seed_avoid_r)
        S = float(np.clip(blk.side, Smin, Smax))
        fx = feat[sy, sx, :].astype(np.float32)
        clusters.append(Cluster(fx=fx, x=float(sx), y=float(sy), S=S))
    return clusters


def enforce_connectivity(labels: np.ndarray, feat: np.ndarray,
                         min_comp_size: int = 50) -> np.ndarray:
    """
    Make each label region connected by merging small connected components.
    Strategy:
      - Find connected components in label map (4-neighborhood)
      - For each component smaller than min_comp_size:
          merge into neighboring label with smallest feature distance
          (mean feature of component vs mean feature of neighbor label region)
    This is robust and works well for multi-scale outputs.
    """
    H, W = labels.shape
    visited = np.zeros((H, W), dtype=np.uint8)

    # Precompute mean feature per label (updated lazily after merges would be expensive).
    # We instead compute component mean feature and compare to neighbor labels' local mean
    # estimated from neighbor pixels (fast, good enough).

    # Helper for BFS
    neigh4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    def bfs_component(sy: int, sx: int) -> Tuple[List[Tuple[int, int]], int]:
        lab = labels[sy, sx]
        q = [(sy, sx)]
        visited[sy, sx] = 1
        comp = [(sy, sx)]
        qi = 0
        while qi < len(q):
            y, x = q[qi]; qi += 1
            for dy, dx in neigh4:
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W and not visited[ny, nx] and labels[ny, nx] == lab:
                    visited[ny, nx] = 1
                    q.append((ny, nx))
                    comp.append((ny, nx))
        return comp, lab

    def component_mean_feature(comp_pixels: List[Tuple[int, int]]) -> np.ndarray:
        ys = np.array([p[0] for p in comp_pixels], dtype=np.int32)
        xs = np.array([p[1] for p in comp_pixels], dtype=np.int32)
        return feat[ys, xs, :].mean(axis=0)

    def choose_merge_label(comp_pixels: List[Tuple[int, int]], comp_lab: int, comp_mu: np.ndarray) -> int:
        # Collect neighboring labels and sample some neighbor pixels per label
        neighbor_samples: Dict[int, List[Tuple[int, int]]] = {}
        for (y, x) in comp_pixels:
            for dy, dx in neigh4:
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W:
                    nl = labels[ny, nx]
                    if nl != comp_lab:
                        if nl not in neighbor_samples:
                            neighbor_samples[nl] = []
                        if len(neighbor_samples[nl]) < 200:  # cap samples for speed
                            neighbor_samples[nl].append((ny, nx))

        if not neighbor_samples:
            return comp_lab  # isolated, shouldn't happen

        best_lab = None
        best_dist = np.inf

        for nl, pts in neighbor_samples.items():
            ys = np.array([p[0] for p in pts], dtype=np.int32)
            xs = np.array([p[1] for p in pts], dtype=np.int32)
            nl_mu = feat[ys, xs, :].mean(axis=0)
            d = float(np.sum((comp_mu - nl_mu) ** 2))
            if d < best_dist:
                best_dist = d
                best_lab = nl

        return int(best_lab)

    # Traverse all pixels
    for y in range(H):
        for x in range(W):
            if visited[y, x]:
                continue
            comp_pixels, comp_lab = bfs_component(y, x)
            if len(comp_pixels) < min_comp_size:
                comp_mu = component_mean_feature(comp_pixels)
                merge_lab = choose_merge_label(comp_pixels, comp_lab, comp_mu)
                if merge_lab != comp_lab:
                    for (py, px) in comp_pixels:
                        labels[py, px] = merge_lab

    return labels
