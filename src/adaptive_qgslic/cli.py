"""Command-line interface for the complete inference pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import PipelineConfig, run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Adaptive quadtree-vSLIC object-based semantic mapping"
    )
    parser.add_argument("--rgb", type=Path, required=True, help="Three-band VHR GeoTIFF")
    parser.add_argument(
        "--alphaearth", type=Path, required=True, help="Aligned AlphaEarth embedding GeoTIFF"
    )
    parser.add_argument("--gcn-checkpoint", type=Path, required=True)
    parser.add_argument("--mlp-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--min-block", type=int, default=32)
    parser.add_argument("--tau-var", type=float, default=25.0)
    parser.add_argument("--max-depth", type=int, default=10)
    parser.add_argument("--min-scale", type=int, default=8)
    parser.add_argument("--max-scale", type=int, default=64)
    parser.add_argument("--compactness", type=float, default=20.0)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--min-component-size", type=int, default=50)
    parser.add_argument("--core-radius-px", type=int, default=3)
    parser.add_argument("--gcn-threshold", type=float)
    parser.add_argument(
        "--presplit-depth",
        type=int,
        default=4,
        help="Use 4 for the verified ROI2 fast path; use 0 for generic scenes",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = PipelineConfig(
        min_block=args.min_block,
        tau_var=args.tau_var,
        max_depth=args.max_depth,
        min_scale=args.min_scale,
        max_scale=args.max_scale,
        compactness=args.compactness,
        iterations=args.iterations,
        min_component_size=args.min_component_size,
        core_radius_px=args.core_radius_px,
        gcn_threshold=args.gcn_threshold,
        presplit_depth=args.presplit_depth,
    )
    diagnostics = run_pipeline(
        args.rgb,
        args.alphaearth,
        args.gcn_checkpoint,
        args.mlp_checkpoint,
        args.output_dir,
        config=config,
        device=args.device,
    )
    print(f"Finished: {diagnostics['outputs']['semantic_map']}")
    print(f"Nodes: {diagnostics['nodes']:,}")
    print(f"Runtime: {diagnostics['timing_s']['total']:.3f} s")


if __name__ == "__main__":
    main()
