import argparse
from pathlib import Path

import numpy as np
from osgeo import gdal


def open_raster(path: Path):
    ds = gdal.Open(str(path))
    if ds is None:
        raise RuntimeError(f"Failed to open raster: {path}")
    band = ds.GetRasterBand(1)
    gt = ds.GetGeoTransform()
    inv_gt = gdal.InvGeoTransform(gt)
    if inv_gt is None:
        raise RuntimeError(f"Failed to invert geotransform: {path}")
    return ds, band, gt, inv_gt, band.GetNoDataValue()


def sample_value(ds, band, inv_gt, x_geo: float, y_geo: float, nodata_default=None):
    col_f, row_f = gdal.ApplyGeoTransform(inv_gt, x_geo, y_geo)
    col = int(col_f)
    row = int(row_f)
    if col < 0 or row < 0 or col >= ds.RasterXSize or row >= ds.RasterYSize:
        return nodata_default
    value = band.ReadAsArray(col, row, 1, 1)
    return nodata_default if value is None else value[0, 0]


def fill_superpixels(
    labels_dir: Path,
    class_map_path: Path,
    out_dir: Path,
    mask_map_path: Path | None,
    preserve_value: int | None,
    output_dtype: str,
    nodata_value: int,
) -> None:
    class_ds, class_band, _, class_inv_gt, class_nodata = open_raster(class_map_path)
    if mask_map_path is not None:
        mask_ds, mask_band, _, mask_inv_gt, mask_nodata = open_raster(mask_map_path)
    else:
        mask_ds = mask_band = mask_inv_gt = mask_nodata = None

    out_dir.mkdir(parents=True, exist_ok=True)
    label_paths = sorted(labels_dir.glob("*.tif"))
    if not label_paths:
        raise RuntimeError(f"No label rasters found in {labels_dir}")

    gdal_dtype = getattr(gdal, output_dtype)
    for idx, label_path in enumerate(label_paths, start=1):
        print(f"[{idx}/{len(label_paths)}] {label_path.name}")
        label_ds = gdal.Open(str(label_path))
        if label_ds is None:
            print(f"[WARN] failed to open {label_path}")
            continue

        label_arr = label_ds.GetRasterBand(1).ReadAsArray()
        label_gt = label_ds.GetGeoTransform()
        out_arr = np.full_like(label_arr, nodata_value)

        for sp_id in np.unique(label_arr):
            mask = label_arr == sp_id
            if not np.any(mask):
                continue

            ys, xs = np.where(mask)
            row_c = ys.mean()
            col_c = xs.mean()
            x_c = label_gt[0] + col_c * label_gt[1] + row_c * label_gt[2]
            y_c = label_gt[3] + col_c * label_gt[4] + row_c * label_gt[5]

            if mask_ds is not None:
                mask_value = sample_value(mask_ds, mask_band, mask_inv_gt, x_c, y_c, nodata_default=mask_nodata)
                if preserve_value is not None and mask_value == preserve_value:
                    out_arr[mask] = preserve_value
                    continue

            class_value = sample_value(class_ds, class_band, class_inv_gt, x_c, y_c, nodata_default=class_nodata)
            out_arr[mask] = class_value

        driver = gdal.GetDriverByName("GTiff")
        out_path = out_dir / f"{label_path.stem}_filled.tif"
        out_ds = driver.Create(str(out_path), label_ds.RasterXSize, label_ds.RasterYSize, 1, gdal_dtype)
        out_ds.SetGeoTransform(label_gt)
        out_ds.SetProjection(label_ds.GetProjection())
        out_band = out_ds.GetRasterBand(1)
        out_band.WriteArray(out_arr)
        out_band.SetNoDataValue(nodata_value)
        out_band.FlushCache()
        out_ds = None
        label_ds = None
        print(f"Saved: {out_path}")

    class_ds = None
    if mask_ds is not None:
        mask_ds = None


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fill each superpixel with the class sampled at its centroid")
    parser.add_argument("--labels_dir", required=True, help="Directory of superpixel label rasters")
    parser.add_argument("--class_map", required=True, help="Predicted class raster used as the primary source")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--mask_map", help="Optional mask raster checked before reading --class_map")
    parser.add_argument("--preserve_value", type=int, help="If mask_map equals this value, keep that value in the output")
    parser.add_argument("--output_dtype", default="GDT_Int16", help="GDAL dtype name, for example GDT_Byte or GDT_Int16")
    parser.add_argument("--nodata_value", type=int, default=-9999)
    return parser


if __name__ == "__main__":
    args = build_argparser().parse_args()
    fill_superpixels(
        labels_dir=Path(args.labels_dir),
        class_map_path=Path(args.class_map),
        out_dir=Path(args.out_dir),
        mask_map_path=Path(args.mask_map) if args.mask_map else None,
        preserve_value=args.preserve_value,
        output_dtype=args.output_dtype,
        nodata_value=args.nodata_value,
    )
