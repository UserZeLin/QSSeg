"""Runtime functions for the frozen ROI2 Proposed experiment."""
from pathlib import Path
import json

import numpy as np
import rasterio

NODATA = 65535


def configuration(root, profile="proposed"):
    root = Path(root)
    scenes = json.loads((root / "config/scenes.json").read_text(encoding="utf-8"))
    profiles = json.loads((root / "config/profiles.json").read_text(encoding="utf-8"))
    if profile not in profiles:
        raise ValueError(f"Unknown profile {profile!r}. Available profiles: {', '.join(profiles)}")

    profile_scenes = profiles[profile]
    if set(scenes) != set(profile_scenes):
        raise ValueError("Scene and profile configurations must define the same models")
    for name, settings in profile_scenes.items():
        scenes[name].update(settings)
    return scenes


def quadtree(scene):
    """Build the RGB-guided adaptive tree and initial seeds."""
    from .segmentation import build_tree

    settings = scene["config"]["segmentation"]
    descriptor_settings = json.loads(
        (scene["root"] / "config/structural.json").read_text(encoding="utf-8")
    )
    if scene["rgb"].shape != (2048, 2048, 3) or scene["rgb"].dtype != np.uint8:
        raise ValueError("Inference tiles must be 2048x2048 uint8 RGB")

    gsd = abs(float(scene["profile"]["transform"].a))
    scene.update(
        build_tree(
            scene["rgb"],
            gsd,
            settings,
            descriptor_settings,
            backend=scene.get("backend", "auto"),
        )
    )
    return {
        "scene": scene["name"],
        "method": settings["method"],
        "working_shape": [2048, 2048],
        "leaves": len(scene["clusters"]),
        "initial_centers": len(scene["clusters"]),
        "no_K_budget": True,
        "descriptor_references": scene["descriptor_references"],
        "backend": scene["acceleration_backend"],
        "window_preparation_backend": scene["window_preparation_backend"],
    }


def extract_features(scene):
    from .proposed import extract_features as extract_proposed_features

    return extract_proposed_features(scene)


def gcn_filter(scene, device="cpu"):
    from .proposed import filter_nodes

    return filter_nodes(scene, device)


def classify(scene):
    from .proposed import classify as classify_proposed

    return classify_proposed(scene)


def extract_centers(scene):
    """Choose a real pixel inside each object's core, nearest to its centroid."""
    ids = scene["objects"]
    object_count = len(scene["area"])
    width = scene["width"]
    has_core = np.bincount(ids[scene["core"]], minlength=object_count) > 0
    minimum = np.full(object_count, np.inf)
    positions = np.full(object_count, np.iinfo(np.int64).max, dtype=np.int64)
    columns = np.arange(width)[None, :]

    for select_positions in (False, True):
        for row_start in range(0, scene["height"], 256):
            block = ids[row_start : row_start + 256]
            rows = np.arange(row_start, row_start + block.shape[0])[:, None]
            eligible = scene["core"][row_start : row_start + block.shape[0]] | ~has_core[block]
            distance = (rows - scene["centroid_y"][block]) ** 2 + (
                columns - scene["centroid_x"][block]
            ) ** 2
            if select_positions:
                selected = eligible & (distance == minimum[block])
                flat = np.broadcast_to(rows * width + columns, block.shape)[selected]
                np.minimum.at(positions, block[selected], flat)
            else:
                np.minimum.at(minimum, block[eligible], distance[eligible])

    center_y, center_x = np.divmod(positions, width)
    assert np.array_equal(ids[center_y, center_x], np.arange(object_count))
    assert np.all(scene["core"][center_y[has_core], center_x[has_core]])
    scene.update(center_y=center_y, center_x=center_x, center_uses_core=has_core)
    return {
        "scene": scene["name"],
        "centers": object_count,
        "core_centers": int(has_core.sum()),
        "fallback_centers": int((~has_core).sum()),
    }


def fill_from_centers(scene):
    """Map each predicted class back to its original superpixel pixels."""
    ids = scene["objects"]
    node_ids = ids[scene["center_y"], scene["center_x"]]
    lookup = np.full(len(scene["area"]), NODATA, dtype=np.uint16)
    lookup[node_ids] = scene["node_prediction"]
    result = lookup[ids]
    assert np.all(result[~scene["keep"][ids]] == NODATA)
    scene["final"] = result
    return {
        "scene": scene["name"],
        "filled_pixels": result.size,
        "nodata": int(np.sum(result == NODATA)),
        "center_to_object_lookup_exact": True,
    }


def write_raster(path, array, profile, nodata):
    profile = profile.copy()
    profile.update(
        count=1,
        dtype=str(array.dtype),
        nodata=nodata,
        compress="deflate",
        predictor=3 if array.dtype.kind == "f" else 2,
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )
    with rasterio.open(path, "w", **profile) as dataset:
        dataset.write(array, 1)
