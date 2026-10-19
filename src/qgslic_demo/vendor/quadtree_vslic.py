from dataclasses import dataclass
from typing import List, Tuple, Dict
import numpy as np
import rasterio
from rasterio.enums import Resampling

# ---------------------------
# Data classes
# ---------------------------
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


# ---------------------------
# IO
# ---------------------------
def read_geotiff_rgb(path: str) -> Tuple[np.ndarray, dict]:
    """
    Returns:
        img: (H, W, 3) uint8 or uint16, as read
        meta: rasterio meta dict
    """
    with rasterio.open(path) as src:
        img = src.read([1, 2, 3])  # (3, H, W)
        meta = src.meta.copy()
    img = np.transpose(img, (1, 2, 0))  # (H, W, 3)
    return img, meta

def write_geotiff(path: str, arr: np.ndarray, meta: dict, dtype=None, count=1):
    out_meta = meta.copy()
    if dtype is None:
        dtype = arr.dtype
    out_meta.update({
        "driver": "GTiff",
        "dtype": np.dtype(dtype).name,
        "count": count,
        "compress": "lzw"
    })

    with rasterio.open(path, "w", **out_meta) as dst:
        if count == 1:
            dst.write(arr.astype(dtype), 1)
        else:
            # arr expected (H, W, count)
            for b in range(count):
                dst.write(arr[:, :, b].astype(dtype), b + 1)


# ---------------------------
# Feature space: RGB -> Lab
# ---------------------------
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


# ---------------------------
# Quadtree
# ---------------------------
def block_variance(patch: np.ndarray) -> float:   # 定义块方差
    """
    patch: (h, w, C)
    """
    flat = patch.reshape(-1, patch.shape[-1])
    return float(np.mean(np.var(flat, axis=0)))

def split_quadtree(feat: np.ndarray, x0: int, y0: int, x1: int, y1: int,
                   min_size: int, tau_var: float, max_depth: int, depth: int = 0) -> List[Block]:
    """
    Simple variance-based quadtree split.
    """
    w = x1 - x0
    h = y1 - y0
    side = max(w, h)

    # Stop by size/depth
    if w <= min_size or h <= min_size or depth >= max_depth:
        return [Block(x0, y0, x1, y1, side)]

    patch = feat[y0:y1, x0:x1, :]
    v = block_variance(patch)

    # Stop by homogeneity
    if v < tau_var:
        return [Block(x0, y0, x1, y1, side)]

    xm = (x0 + x1) // 2
    ym = (y0 + y1) // 2

    blocks = []
    blocks += split_quadtree(feat, x0, y0, xm, ym, min_size, tau_var, max_depth, depth + 1)
    blocks += split_quadtree(feat, xm, y0, x1, ym, min_size, tau_var, max_depth, depth + 1)
    blocks += split_quadtree(feat, x0, ym, xm, y1, min_size, tau_var, max_depth, depth + 1)
    blocks += split_quadtree(feat, xm, ym, x1, y1, min_size, tau_var, max_depth, depth + 1)
    return blocks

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


# ---------------------------
# Variable-scale SLIC (vSLIC)
# ---------------------------
def slic_variable_scale(feat: np.ndarray, clusters: List[Cluster],
                        m: float = 10.0, iters: int = 4) -> Tuple[np.ndarray, List[Cluster]]:
    """
    feat: (H, W, C) float32
    clusters: initial cluster centers with per-cluster scale S
    returns:
      labels: (H, W) int32
      clusters: updated clusters
    """
    H, W, C = feat.shape
    labels = -np.ones((H, W), dtype=np.int32)
    dists = np.full((H, W), np.inf, dtype=np.float32)

    # Precompute coordinate grids (fine for 2k x 2k)
    yy_grid, xx_grid = np.mgrid[0:H, 0:W]
    print("Step 1/3: Precomputing coordinate grids...")

    for _ in range(iters):
        labels.fill(-1)
        dists.fill(np.inf)

        # Assignment
        for k, cl in enumerate(clusters):
            S = cl.S
            x0 = int(max(0, cl.x - 2 * S)); x1 = int(min(W, cl.x + 2 * S + 1))
            y0 = int(max(0, cl.y - 2 * S)); y1 = int(min(H, cl.y + 2 * S + 1))

            patch_feat = feat[y0:y1, x0:x1, :]  # (h, w, C)
            dc = patch_feat - cl.fx[None, None, :]
            dc2 = np.sum(dc * dc, axis=2)

            px = xx_grid[y0:y1, x0:x1].astype(np.float32) - np.float32(cl.x)
            py = yy_grid[y0:y1, x0:x1].astype(np.float32) - np.float32(cl.y)
            ds2 = px * px + py * py

            D = np.sqrt(dc2 + (m * m / (S * S)) * ds2).astype(np.float32)

            subd = dists[y0:y1, x0:x1]
            mask = D < subd
            subd[mask] = D[mask]
            dists[y0:y1, x0:x1] = subd

            subl = labels[y0:y1, x0:x1]
            subl[mask] = k
            labels[y0:y1, x0:x1] = subl

        print(f"Step 2/3: Assignment step {_ + 1}/{iters}...")

        # Update centers
        new_clusters: List[Cluster] = []
        for k, cl in enumerate(clusters):
            ys, xs = np.where(labels == k)
            if xs.size == 0:
                new_clusters.append(cl)
                continue
            fx = feat[ys, xs, :].mean(axis=0)
            x_mean = float(xs.mean())
            y_mean = float(ys.mean())
            new_clusters.append(Cluster(fx=fx.astype(np.float32), x=x_mean, y=y_mean, S=cl.S))  # keep S fixed
        print(f"Step 3/3: Update step {_ + 1}/{iters}...")
        clusters = new_clusters

    return labels, clusters


# ---------------------------
# Connectivity enforcement
# ---------------------------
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


# ---------------------------
# Optional visualization
# ---------------------------
def labels_to_random_color(labels: np.ndarray, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    labs = np.unique(labels)
    color_map = {int(l): rng.integers(0, 255, size=(3,), dtype=np.uint8) for l in labs}
    H, W = labels.shape
    out = np.zeros((H, W, 3), dtype=np.uint8)
    for l, c in color_map.items():
        out[labels == l] = c
    return out


# ---------------------------
# Pipeline
# ---------------------------
def run_vslic(
    in_tif: str,
    out_labels_tif: str,
    out_vis_tif: str = None,
    out_quadtree_tif: str = None,
    # quadtree
    min_block: int = 32,
    tau_var: float = 25.0,
    max_depth: int = 10,
    # seeds / scale
    Smin: int = 8,
    Smax: int = 128,
    seed_avoid_r: int = 8,
    # vslic
    m: float = 10.0,
    iters: int = 10,
    # connectivity
    min_comp_size: int = 50,
):
    print("Step 1/7: Reading input GeoTIFF...")
    img_rgb, meta = read_geotiff_rgb(in_tif)
    print("Step 2/7: Converting RGB to Lab...")
    feat = rgb_to_lab(img_rgb)  # (H, W, 3) float32
    print("Step 3/7: Computing gradient magnitude...")
    grad = compute_grad_mag(feat[..., 0])  # L channel

    H, W, _ = feat.shape
    print("Step 4/7: Building quadtree blocks...")
    blocks = split_quadtree(feat, 0, 0, W, H, min_block, tau_var, max_depth)
    print(f"  Blocks: {len(blocks)}")
    print("Step 5/7: Initializing clusters...")
    clusters = init_clusters(feat, blocks, grad, Smin, Smax, seed_avoid_r=seed_avoid_r)

    if out_quadtree_tif is not None:
        print("Step 4.5/7: Writing quadtree blocks raster...")
        block_ids = np.zeros((H, W), dtype=np.int32)
        for i, blk in enumerate(blocks):
            block_ids[blk.y0:blk.y1, blk.x0:blk.x1] = i
        write_geotiff(out_quadtree_tif, block_ids, meta, dtype=np.int32, count=1)

    print("Step 6/7: Running variable-scale SLIC...")
    labels, _ = slic_variable_scale(feat, clusters, m=m, iters=iters)
    print("Step 6/7: Enforcing connectivity...")
    labels = enforce_connectivity(labels, feat, min_comp_size=min_comp_size)

    # Reindex labels to 0..K-1 (clean output)
    print("Step 7/7: Reindexing labels and writing outputs...")
    uniq = np.unique(labels)
    remap = {int(l): i for i, l in enumerate(uniq)}
    labels_re = np.vectorize(lambda v: remap[int(v)], otypes=[np.int32])(labels).astype(np.int32)

    # Write labels GeoTIFF (int32)
    write_geotiff(out_labels_tif, labels_re, meta, dtype=np.int32, count=1)

    # Optional visualization
    if out_vis_tif is not None:
        vis = labels_to_random_color(labels_re)
        write_geotiff(out_vis_tif, vis, meta, dtype=np.uint8, count=3)

    print(f"Done. blocks={len(blocks)}, superpixels={len(np.unique(labels_re))}")
    print(f"Labels written: {out_labels_tif}")
    if out_vis_tif:
        print(f"Vis written:    {out_vis_tif}")


# ---------------------------
# Main
# ---------------------------
def main(
    in_tif: str = "data/USA_ROI1/rgb.tif",
    out_labels: str = "cache/quadtree_vslic_labels.tif",
    out_vis: str = None,
    out_quadtree: str = "cache/quadtree_vslic_blocks.tif",
    # quadtree
    min_block: int = 64,
    tau_var: float = 50.0,
    max_depth: int = 8,
    # seeds / scale
    Smin: int = 16,
    Smax: int = 128,
    seed_avoid_r: int = 8,
    # vslic
    m: float = 30.0,
    iters: int = 5,
    # connectivity
    min_comp_size: int = 200,
):
    run_vslic(
        in_tif=in_tif,
        out_labels_tif=out_labels,
        out_vis_tif=out_vis,
        out_quadtree_tif=out_quadtree,
        min_block=min_block,
        tau_var=tau_var,
        max_depth=max_depth,
        Smin=Smin,
        Smax=Smax,
        seed_avoid_r=seed_avoid_r,
        m=m,
        iters=iters,
        min_comp_size=min_comp_size
    )

if __name__ == "__main__":
    main()
