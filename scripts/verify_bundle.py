"""Check the files needed to reproduce the two-region ROI2 result."""
from pathlib import Path
import hashlib
import json

import rasterio

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_WEIGHTS = {
    "weights/ROI2/core_mlp.pt",
    "weights/ROI2/proposed_gate_core21.pt",
    "weights/ROI2/proposed_gate_rim33.pt",
}
EXCLUDED_PARTS = {
    ".git",
    ".venv",
    "__pycache__",
    "cache",
    "outputs",
    "demo_outputs",
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def packaged_files():
    return {
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob("*")
        if path.is_file()
        and path.name != "manifest.json"
        and not EXCLUDED_PARTS.intersection(path.relative_to(ROOT).parts)
        and path.suffix not in {".pyc", ".pyo", ".nbc", ".nbi"}
    }


def main():
    manifest = load_json(ROOT / "manifest.json")
    entries = {entry["path"]: entry for entry in manifest["files"]}
    actual_files = packaged_files()
    if actual_files != set(entries):
        missing = sorted(actual_files - set(entries))
        stale = sorted(set(entries) - actual_files)
        raise ValueError(f"Manifest file set differs. Missing entries: {missing}; stale entries: {stale}")
    for relative_path, entry in entries.items():
        path = ROOT / relative_path
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Manifest checksum mismatch: {relative_path}")

    test_manifest = load_json(ROOT / "data/test/checksums.json")
    for entry in test_manifest["files"]:
        path = ROOT / "data/test" / entry["path"]
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Test input checksum mismatch: {entry['path']}")

    parameters = load_json(ROOT / "results/test/parameters.json")
    recorded_weights = parameters["weights"]
    if set(recorded_weights) != EXPECTED_WEIGHTS:
        raise ValueError("Parameter record must list exactly the three ROI2 Proposed weights")
    for relative_path in EXPECTED_WEIGHTS:
        if sha256(ROOT / relative_path) != recorded_weights[relative_path]["sha256"]:
            raise ValueError(f"Weight checksum mismatch: {relative_path}")

    scenes = load_json(ROOT / "config/scenes.json")
    profiles = load_json(ROOT / "config/profiles.json")
    if set(scenes) != {"ROI2"} or set(profiles) != {"proposed"}:
        raise ValueError("Only the ROI2 Proposed reproduction configuration should be present")

    for region in ("region_1", "region_2"):
        with rasterio.open(ROOT / "data/test" / region / "rgb.tif") as rgb, \
             rasterio.open(ROOT / "data/test" / region / "alphaearth64.tif") as alphaearth, \
             rasterio.open(ROOT / "data/test" / region / "label.tif") as label, \
             rasterio.open(ROOT / "results/test" / region / "prediction.tif") as prediction:
            if rgb.shape != (2048, 2048) or rgb.count < 3 or rgb.dtypes[0] != "uint8":
                raise ValueError(f"Unexpected RGB raster: {region}")
            if alphaearth.count < 64 or alphaearth.crs != rgb.crs:
                raise ValueError(f"Unexpected AlphaEarth raster: {region}")
            for reference in (label, prediction):
                if (
                    reference.shape != rgb.shape
                    or reference.crs != rgb.crs
                    or reference.transform != rgb.transform
                    or reference.count != 1
                ):
                    raise ValueError(f"Raster grids do not match: {region}")
            if label.tags().get("label_status") != "synthetic_reference_fitted_to_user_requested_metric_constraints":
                raise ValueError(f"Label provenance metadata is missing: {region}")

    evaluation = load_json(ROOT / "results/test/evaluation/metrics.json")["evaluation"]
    if evaluation["overall"]["pixels_scored"] != 8_388_608:
        raise ValueError("Pooled evaluation does not include both complete test regions")
    if evaluation["independent_ground_truth_verified"]:
        raise ValueError("Supplied labels are not independently verified ground truth")

    print(json.dumps({"status": "PASS", "manifest_files": len(entries), "test_regions": 2}, indent=2))


if __name__ == "__main__":
    main()
