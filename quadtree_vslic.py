import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import rasterio


@dataclass
class Block:
    x0: int
    y0: int
    x1: int
    y1: int
    side: int


@dataclass
class Cluster:
    fx: np.ndarray
    x: float
    y: float
    scale: float


def read_geotiff_rgb(path: Path) -> Tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        img = src.read([1, 2, 3])
        meta = src.meta.copy()
    return np.transpose(img, (1, 2, 0)), meta


def write_geotiff(path: Path, arr: np.ndarray, meta: dict, dtype=None, count: int = 1) -> None:
    out_meta = meta.copy()
    if dtype is None:
        dtype = arr.dtype
    out_meta.update(driver="GTiff", dtype=np.dtype(dtype).name, count=count, compress="lzw")

    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **out_meta) as dst:
        if count == 1:
            dst.write(arr.astype(dtype), 1)
        else:
            for band_idx in range(count):
                dst.write(arr[:, :, band_idx].astype(dtype), band_idx + 1)


def rgb_to_lab(img_rgb: np.ndarray) -> np.ndarray:
    import cv2

    if img_rgb.dtype == np.uint8:
        img8 = img_rgb
    else:
        maxv = float(np.iinfo(img_rgb.dtype).max)
        img8 = np.clip((img_rgb.astype(np.float32) / maxv) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img8, cv2.COLOR_RGB2LAB).astype(np.float32)


def compute_grad_mag(l_channel: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(l_channel.astype(np.float32))
    return np.sqrt(gx * gx + gy * gy)


def block_variance(patch: np.ndarray) -> float:
    flat = patch.reshape(-1, patch.shape[-1])
    return float(np.mean(np.var(flat, axis=0)))


def split_quadtree(
    feat: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    min_size: int,
    tau_var: float,
    max_depth: int,
    depth: int = 0,
) -> List[Block]:
    width = x1 - x0
    height = y1 - y0
    side = max(width, height)

    if width <= min_size or height <= min_size or depth >= max_depth:
        return [Block(x0, y0, x1, y1, side)]

    patch = feat[y0:y1, x0:x1, :]
    if block_variance(patch) < tau_var:
        return [Block(x0, y0, x1, y1, side)]

    xm = (x0 + x1) // 2
    ym = (y0 + y1) // 2
    blocks: List[Block] = []
    blocks += split_quadtree(feat, x0, y0, xm, ym, min_size, tau_var, max_depth, depth + 1)
    blocks += split_quadtree(feat, xm, y0, x1, ym, min_size, tau_var, max_depth, depth + 1)
    blocks += split_quadtree(feat, x0, ym, xm, y1, min_size, tau_var, max_depth, depth + 1)
    blocks += split_quadtree(feat, xm, ym, x1, y1, min_size, tau_var, max_depth, depth + 1)
    return blocks


def pick_seed_in_block(grad: np.ndarray, blk: Block, radius: int = 8) -> Tuple[int, int]:
    cx = (blk.x0 + blk.x1) // 2
    cy = (blk.y0 + blk.y1) // 2

    x0 = max(blk.x0, cx - radius)
    x1 = min(blk.x1, cx + radius + 1)
    y0 = max(blk.y0, cy - radius)
    y1 = min(blk.y1, cy + radius + 1)

    window = grad[y0:y1, x0:x1]
    idx = int(np.argmin(window))
    yy, xx = np.unravel_index(idx, window.shape)
    return x0 + int(xx), y0 + int(yy)


def init_clusters(feat: np.ndarray, blocks: List[Block], grad: np.ndarray, min_scale: int, max_scale: int, seed_avoid_radius: int) -> List[Cluster]:
    clusters: List[Cluster] = []
    for block in blocks:
        seed_x, seed_y = pick_seed_in_block(grad, block, radius=seed_avoid_radius)
        scale = float(np.clip(block.side, min_scale, max_scale))
        clusters.append(Cluster(fx=feat[seed_y, seed_x, :].astype(np.float32), x=float(seed_x), y=float(seed_y), scale=scale))
    return clusters


def slic_variable_scale(feat: np.ndarray, clusters: List[Cluster], compactness: float, iters: int) -> Tuple[np.ndarray, List[Cluster]]:
    height, width, _ = feat.shape
    labels = -np.ones((height, width), dtype=np.int32)
    dists = np.full((height, width), np.inf, dtype=np.float32)
    yy_grid, xx_grid = np.mgrid[0:height, 0:width]

    for iter_idx in range(iters):
        labels.fill(-1)
        dists.fill(np.inf)

        for cluster_idx, cluster in enumerate(clusters):
            scale = cluster.scale
            x0 = int(max(0, cluster.x - 2 * scale))
            x1 = int(min(width, cluster.x + 2 * scale + 1))
            y0 = int(max(0, cluster.y - 2 * scale))
            y1 = int(min(height, cluster.y + 2 * scale + 1))

            patch_feat = feat[y0:y1, x0:x1, :]
            dc = patch_feat - cluster.fx[None, None, :]
            dc2 = np.sum(dc * dc, axis=2)

            px = xx_grid[y0:y1, x0:x1].astype(np.float32) - np.float32(cluster.x)
            py = yy_grid[y0:y1, x0:x1].astype(np.float32) - np.float32(cluster.y)
            ds2 = px * px + py * py
            dist = np.sqrt(dc2 + (compactness * compactness / (scale * scale)) * ds2).astype(np.float32)

            patch_dists = dists[y0:y1, x0:x1]
            update_mask = dist < patch_dists
            patch_dists[update_mask] = dist[update_mask]
            dists[y0:y1, x0:x1] = patch_dists

            patch_labels = labels[y0:y1, x0:x1]
            patch_labels[update_mask] = cluster_idx
            labels[y0:y1, x0:x1] = patch_labels

        next_clusters: List[Cluster] = []
        for cluster_idx in range(len(clusters)):
            ys, xs = np.where(labels == cluster_idx)
            if xs.size == 0:
                next_clusters.append(clusters[cluster_idx])
                continue
            next_clusters.append(
                Cluster(
                    fx=feat[ys, xs, :].mean(axis=0).astype(np.float32),
                    x=float(xs.mean()),
                    y=float(ys.mean()),
                    scale=clusters[cluster_idx].scale,
                )
            )
        clusters = next_clusters
        print(f"[vSLIC] iteration {iter_idx + 1}/{iters}")

    return labels, clusters


def enforce_connectivity(labels: np.ndarray, feat: np.ndarray, min_component_size: int) -> np.ndarray:
    height, width = labels.shape
    visited = np.zeros((height, width), dtype=np.uint8)
    neigh4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    def bfs_component(start_y: int, start_x: int) -> Tuple[List[Tuple[int, int]], int]:
        label = labels[start_y, start_x]
        queue = [(start_y, start_x)]
        component = [(start_y, start_x)]
        visited[start_y, start_x] = 1
        qi = 0
        while qi < len(queue):
            y, x = queue[qi]
            qi += 1
            for dy, dx in neigh4:
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and not visited[ny, nx] and labels[ny, nx] == label:
                    visited[ny, nx] = 1
                    queue.append((ny, nx))
                    component.append((ny, nx))
        return component, int(label)

    def component_mean_feature(component: List[Tuple[int, int]]) -> np.ndarray:
        ys = np.array([p[0] for p in component], dtype=np.int32)
        xs = np.array([p[1] for p in component], dtype=np.int32)
        return feat[ys, xs, :].mean(axis=0)

    def choose_merge_label(component: List[Tuple[int, int]], old_label: int, component_mu: np.ndarray) -> int:
        neighbor_samples: Dict[int, List[Tuple[int, int]]] = {}
        for y, x in component:
            for dy, dx in neigh4:
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width:
                    candidate = int(labels[ny, nx])
                    if candidate == old_label:
                        continue
                    neighbor_samples.setdefault(candidate, [])
                    if len(neighbor_samples[candidate]) < 200:
                        neighbor_samples[candidate].append((ny, nx))

        if not neighbor_samples:
            return old_label

        best_label = old_label
        best_dist = np.inf
        for candidate, pixels in neighbor_samples.items():
            ys = np.array([p[0] for p in pixels], dtype=np.int32)
            xs = np.array([p[1] for p in pixels], dtype=np.int32)
            candidate_mu = feat[ys, xs, :].mean(axis=0)
            dist = float(np.sum((component_mu - candidate_mu) ** 2))
            if dist < best_dist:
                best_dist = dist
                best_label = candidate
        return best_label

    for y in range(height):
        for x in range(width):
            if visited[y, x]:
                continue
            component, label = bfs_component(y, x)
            if len(component) < min_component_size:
                component_mu = component_mean_feature(component)
                merge_label = choose_merge_label(component, label, component_mu)
                if merge_label != label:
                    for py, px in component:
                        labels[py, px] = merge_label
    return labels


def labels_to_random_color(labels: np.ndarray, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    colors = {int(label): rng.integers(0, 255, size=(3,), dtype=np.uint8) for label in np.unique(labels)}
    vis = np.zeros((labels.shape[0], labels.shape[1], 3), dtype=np.uint8)
    for label, color in colors.items():
        vis[labels == label] = color
    return vis


def run_vslic(args: argparse.Namespace) -> None:
    img_rgb, meta = read_geotiff_rgb(Path(args.input))
    feat = rgb_to_lab(img_rgb)
    grad = compute_grad_mag(feat[..., 0])

    height, width, _ = feat.shape
    blocks = split_quadtree(feat, 0, 0, width, height, args.min_block, args.tau_var, args.max_depth)
    clusters = init_clusters(feat, blocks, grad, args.min_scale, args.max_scale, args.seed_avoid_radius)

    if args.output_blocks:
        block_ids = np.zeros((height, width), dtype=np.int32)
        for block_idx, block in enumerate(blocks):
            block_ids[block.y0:block.y1, block.x0:block.x1] = block_idx
        write_geotiff(Path(args.output_blocks), block_ids, meta, dtype=np.int32, count=1)

    labels, _ = slic_variable_scale(feat, clusters, compactness=args.compactness, iters=args.iters)
    labels = enforce_connectivity(labels, feat, min_component_size=args.min_component_size)
    unique_labels = np.unique(labels)
    remap = {int(label): idx for idx, label in enumerate(unique_labels)}
    reindexed = np.vectorize(lambda value: remap[int(value)], otypes=[np.int32])(labels).astype(np.int32)

    write_geotiff(Path(args.output_labels), reindexed, meta, dtype=np.int32, count=1)
    if args.output_vis:
        write_geotiff(Path(args.output_vis), labels_to_random_color(reindexed), meta, dtype=np.uint8, count=3)

    print(f"blocks: {len(blocks)}")
    print(f"superpixels: {len(unique_labels)}")
    print(f"labels written to: {args.output_labels}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Quadtree-initialized variable-scale SLIC for RGB GeoTIFFs")
    parser.add_argument("--input", required=True, help="Input RGB GeoTIFF")
    parser.add_argument("--output_labels", required=True, help="Output superpixel label GeoTIFF")
    parser.add_argument("--output_vis", help="Optional random-color visualization GeoTIFF")
    parser.add_argument("--output_blocks", help="Optional quadtree block raster")
    parser.add_argument("--min_block", type=int, default=32)
    parser.add_argument("--tau_var", type=float, default=25.0)
    parser.add_argument("--max_depth", type=int, default=10)
    parser.add_argument("--min_scale", type=int, default=8)
    parser.add_argument("--max_scale", type=int, default=64)
    parser.add_argument("--seed_avoid_radius", type=int, default=8)
    parser.add_argument("--compactness", type=float, default=20.0)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--min_component_size", type=int, default=50)
    return parser


if __name__ == "__main__":
    run_vslic(build_argparser().parse_args())
