from pathlib import Path
from typing import List, Optional

import numpy as np
import rasterio
import torch
from torch_geometric.data import Data


def list_tiffs(folder: Path) -> List[Path]:
    return sorted(list(folder.glob("*.tif")) + list(folder.glob("*.tiff")))


def build_edge_index_from_superpixels(sp_label: np.ndarray, connectivity: int = 8) -> torch.Tensor:
    height, width = sp_label.shape
    edges = set()

    def add_edge(a: int, b: int) -> None:
        if a == b or a < 0 or b < 0:
            return
        edges.add((a, b))
        edges.add((b, a))

    for y in range(height - 1):
        for x in range(width - 1):
            center = int(sp_label[y, x])
            right = int(sp_label[y, x + 1])
            down = int(sp_label[y + 1, x])
            if center != right:
                add_edge(center, right)
            if center != down:
                add_edge(center, down)

    if connectivity == 8:
        for y in range(height - 1):
            for x in range(width - 1):
                add_edge(int(sp_label[y, x]), int(sp_label[y + 1, x + 1]))
        for y in range(1, height):
            for x in range(width - 1):
                add_edge(int(sp_label[y, x]), int(sp_label[y - 1, x + 1]))

    if not edges:
        return torch.zeros((2, 0), dtype=torch.long)
    return torch.from_numpy(np.array(list(edges), dtype=np.int64).T)


def normalize_rgb(img: np.ndarray, max_value: float) -> np.ndarray:
    rgb = img[:3].astype(np.float32)
    rgb = np.clip(rgb, 0, max_value) / max_value
    return np.transpose(rgb, (1, 2, 0))


def compute_superpixel_features(rgb: np.ndarray, sp_label: np.ndarray) -> torch.Tensor:
    height, width, _ = rgb.shape
    num_sp = int(sp_label.max()) + 1
    features = []

    for sp_id in range(num_sp):
        mask = sp_label == sp_id
        if not np.any(mask):
            features.append(np.zeros(13, dtype=np.float32))
            continue

        pixels = rgb[mask]
        mean_rgb = pixels.mean(axis=0)
        std_rgb = pixels.std(axis=0)

        area = float(mask.sum())
        ys, xs = np.where(mask)
        height_span = ys.max() - ys.min() + 1
        width_span = xs.max() - xs.min() + 1
        aspect = height_span / (width_span + 1e-6)

        perimeter_y = (np.diff(mask, axis=0) != 0).sum()
        perimeter_x = (np.diff(mask, axis=1) != 0).sum()
        perimeter = float(perimeter_y + perimeter_x)
        compactness = 4.0 * np.pi * area / (perimeter ** 2 + 1e-6)

        gray_pixels = pixels.mean(axis=1)
        local_mean = float(gray_pixels.mean())
        local_std = float(gray_pixels.std())
        cy = float(ys.mean() / height)
        cx = float(xs.mean() / width)

        features.append(
            np.hstack(
                [
                    mean_rgb,
                    std_rgb,
                    [area, aspect, compactness, local_mean, local_std, cy, cx],
                ]
            ).astype(np.float32)
        )

    x = torch.from_numpy(np.vstack(features)).float()
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True) + 1e-6
    return (x - mean) / std


def derive_node_labels(pixel_label: np.ndarray, sp_label: np.ndarray, road_label: int, unlabeled_value: int) -> torch.Tensor:
    num_sp = int(sp_label.max()) + 1
    node_labels = np.full(num_sp, -1, dtype=np.int64)

    pixel_classes = np.full_like(pixel_label, -1, dtype=np.int32)
    pixel_classes[pixel_label > 0] = 0
    pixel_classes[pixel_label == road_label] = 1
    pixel_classes[pixel_label == unlabeled_value] = -1

    for sp_id in range(num_sp):
        mask = sp_label == sp_id
        cls_vals = pixel_classes[mask]
        cls_vals = cls_vals[cls_vals >= 0]
        if cls_vals.size == 0:
            continue

        road_ratio = np.mean(cls_vals == 1)
        other_ratio = np.mean(cls_vals == 0)
        if road_ratio > 0.1 and road_ratio > other_ratio:
            node_labels[sp_id] = 1
        elif other_ratio > 0.5:
            node_labels[sp_id] = 0

    return torch.from_numpy(node_labels).long()


def save_superpixel_label_raster(sp_label: np.ndarray, node_labels: torch.Tensor, profile: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out_arr = np.full_like(sp_label, 255, dtype=np.uint8)
    labels_np = node_labels.cpu().numpy()
    for sp_id in range(len(labels_np)):
        if labels_np[sp_id] < 0:
            continue
        out_arr[sp_label == sp_id] = 1 if labels_np[sp_id] == 1 else 0

    profile = profile.copy()
    profile.update(count=1, dtype=rasterio.uint8, nodata=255)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(out_arr, 1)


def load_training_graphs(
    img_dir: Path,
    sp_dir: Path,
    save_node_label_dir: Optional[Path],
    connectivity: int,
    image_scale: float,
    label_band: int,
    road_label: int,
    unlabeled_value: int,
) -> List[Data]:
    dataset: List[Data] = []
    for img_path in list_tiffs(img_dir):
        stem = img_path.stem
        sp_path = sp_dir / f"{stem}_slic.tif"
        if not sp_path.exists():
            print(f"[WARN] missing superpixel raster for {img_path.name}")
            continue

        with rasterio.open(img_path) as src:
            img = src.read()
            profile = src.profile
        with rasterio.open(sp_path) as src:
            sp_label = src.read(1)

        if img.shape[0] < max(3, label_band):
            print(f"[WARN] {img_path.name} does not contain required bands")
            continue
        if img.shape[1:] != sp_label.shape:
            print(f"[WARN] size mismatch for {img_path.name}")
            continue

        rgb = normalize_rgb(img, max_value=image_scale)
        pixel_label = img[label_band - 1].astype(np.int32)
        x = compute_superpixel_features(rgb, sp_label)
        y = derive_node_labels(pixel_label, sp_label, road_label=road_label, unlabeled_value=unlabeled_value)
        train_mask = y >= 0
        if x.size(0) < 2:
            continue

        if save_node_label_dir is not None:
            save_superpixel_label_raster(sp_label, y, profile, save_node_label_dir / f"{stem}_sp_labels.tif")

        data = Data(x=x, y=y, train_mask=train_mask, edge_index=build_edge_index_from_superpixels(sp_label, connectivity))
        data.patch_name = img_path.name
        data.img_path = str(img_path)
        data.sp_label = torch.from_numpy(sp_label)
        data.img_profile = profile
        dataset.append(data)
    return dataset


def load_inference_graphs(img_dir: Path, sp_dir: Path, connectivity: int, image_scale: float) -> List[Data]:
    dataset: List[Data] = []
    for img_path in list_tiffs(img_dir):
        stem = img_path.stem
        sp_path = sp_dir / f"{stem}_slic.tif"
        if not sp_path.exists():
            print(f"[WARN] missing superpixel raster for {img_path.name}")
            continue

        with rasterio.open(img_path) as src:
            img = src.read()
            profile = src.profile
        with rasterio.open(sp_path) as src:
            sp_label = src.read(1)

        if img.shape[0] < 3 or img.shape[1:] != sp_label.shape:
            print(f"[WARN] invalid input pair for {img_path.name}")
            continue

        x = compute_superpixel_features(normalize_rgb(img, max_value=image_scale), sp_label)
        if x.size(0) < 2:
            continue

        data = Data(x=x, edge_index=build_edge_index_from_superpixels(sp_label, connectivity))
        data.patch_name = img_path.name
        data.img_path = str(img_path)
        data.sp_label = torch.from_numpy(sp_label)
        data.img_profile = profile
        dataset.append(data)
    return dataset
