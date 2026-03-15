import argparse
from pathlib import Path

import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

from gcn_common import load_inference_graphs


class SAGE(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 64, dropout: float = 0.5):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.lin = nn.Linear(hidden_channels, 1)
        self.dropout = dropout

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = self.lin(x)
        return x.view(-1)


def load_model(model_path: Path, device: torch.device):
    ckpt = torch.load(model_path, map_location=device)
    model = SAGE(
        in_channels=int(ckpt["in_channels"]),
        hidden_channels=int(ckpt.get("hidden_channels", 64)),
        dropout=float(ckpt.get("dropout", 0.5)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, float(ckpt.get("threshold", 0.5))


def save_road_masks(model: nn.Module, dataset, out_dir: Path, device: torch.device, threshold: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    seen = set()

    with torch.no_grad():
        for data in dataset:
            if data.patch_name in seen:
                continue
            seen.add(data.patch_name)
            data = data.to(device)
            pred = (torch.sigmoid(model(data)) > threshold).long().cpu().numpy()
            sp_label = data.sp_label.numpy()
            road_mask = (pred[sp_label] == 1).astype("uint8") * 255

            with rasterio.open(data.img_path) as src:
                profile = src.profile
            profile.update(count=1, dtype=rasterio.uint8, nodata=0)

            out_path = out_dir / f"{Path(data.patch_name).stem}_road.tif"
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(road_mask, 1)
            print(f"Saved: {out_path}")


def run(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dataset = load_inference_graphs(Path(args.img_dir), Path(args.sp_dir), args.connectivity, args.image_scale)
    if not dataset:
        raise RuntimeError("No valid graphs were loaded. Check the image and superpixel directories.")

    model, stored_threshold = load_model(Path(args.model_path), device)
    threshold = args.threshold if args.threshold is not None else stored_threshold
    save_road_masks(model, dataset, Path(args.out_dir), device, threshold)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run GraphSAGE inference on superpixel graphs")
    parser.add_argument("--img_dir", required=True)
    parser.add_argument("--sp_dir", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--image_scale", type=float, default=10000.0)
    parser.add_argument("--connectivity", type=int, choices=[4, 8], default=8)
    parser.add_argument("--threshold", type=float, help="Override the threshold stored in the checkpoint")
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_argparser().parse_args())
