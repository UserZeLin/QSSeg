import argparse
import json
from pathlib import Path
from typing import Iterable, Tuple

import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import SAGEConv

from gcn_common import load_training_graphs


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


def eval_binary_metrics(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, threshold: float) -> Tuple[float, float, float]:
    with torch.no_grad():
        probs = torch.sigmoid(logits[mask])
        pred = (probs > threshold).long()
        true = labels[mask]
        tp = int(((pred == 1) & (true == 1)).sum())
        fp = int(((pred == 1) & (true == 0)).sum())
        fn = int(((pred == 0) & (true == 1)).sum())
        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1 = 2.0 * precision * recall / (precision + recall + 1e-6)
    return precision, recall, f1


def compute_pos_weight(dataset: Iterable, device: torch.device):
    labels = [item.y[item.train_mask] for item in dataset]
    all_labels = torch.cat(labels, dim=0)
    num_neg = int((all_labels == 0).sum())
    num_pos = int((all_labels == 1).sum())
    if num_pos == 0:
        return None
    return torch.tensor([num_neg / num_pos], dtype=torch.float32, device=device)


def save_road_masks(model: nn.Module, dataset, out_dir: Path, device: torch.device, threshold: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    seen = set()
    model.eval()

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


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dataset = load_training_graphs(
        img_dir=Path(args.img_dir),
        sp_dir=Path(args.sp_dir),
        save_node_label_dir=Path(args.node_label_dir) if args.node_label_dir else None,
        connectivity=args.connectivity,
        image_scale=args.image_scale,
        label_band=args.label_band,
        road_label=args.road_label,
        unlabeled_value=args.unlabeled_value,
    )
    if not dataset:
        raise RuntimeError("No valid graphs were loaded. Check the image and superpixel directories.")

    split = max(1, int(len(dataset) * args.train_ratio))
    train_set = dataset[:split]
    val_set = dataset[split:] or dataset[-1:]

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)

    model = SAGE(dataset[0].x.size(1), hidden_channels=args.hidden_channels, dropout=args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    pos_weight = compute_pos_weight(train_set, device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight) if pos_weight is not None else nn.BCEWithLogitsLoss()

    best_f1 = -1.0
    model_path = Path(args.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            mask = batch.train_mask
            if int(mask.sum()) == 0:
                continue
            logits = model(batch)
            loss = criterion(logits[mask], batch.y.float()[mask])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        model.eval()
        acc_sum = 0.0
        p_sum = 0.0
        r_sum = 0.0
        f1_sum = 0.0
        batches = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                mask = batch.train_mask
                if int(mask.sum()) == 0:
                    continue
                logits = model(batch)
                pred = (torch.sigmoid(logits) > args.threshold).long()
                acc_sum += float((pred[mask] == batch.y[mask]).float().mean().item())
                precision, recall, f1 = eval_binary_metrics(logits, batch.y, mask, args.threshold)
                p_sum += precision
                r_sum += recall
                f1_sum += f1
                batches += 1

        avg_loss = total_loss / max(len(train_loader), 1)
        avg_acc = acc_sum / max(batches, 1)
        avg_p = p_sum / max(batches, 1)
        avg_r = r_sum / max(batches, 1)
        avg_f1 = f1_sum / max(batches, 1)
        print(
            f"Epoch {epoch:03d} | loss={avg_loss:.4f} | val_acc={avg_acc:.4f} | "
            f"road_P={avg_p:.4f} | road_R={avg_r:.4f} | road_F1={avg_f1:.4f}"
        )

        if avg_f1 > best_f1:
            best_f1 = avg_f1
            torch.save(
                {
                    "in_channels": int(dataset[0].x.size(1)),
                    "hidden_channels": int(args.hidden_channels),
                    "dropout": float(args.dropout),
                    "state_dict": model.state_dict(),
                    "threshold": float(args.threshold),
                },
                model_path,
            )

    meta = {
        "img_dir": str(Path(args.img_dir).resolve()),
        "sp_dir": str(Path(args.sp_dir).resolve()),
        "model_path": str(model_path.resolve()),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "hidden_channels": int(args.hidden_channels),
        "dropout": float(args.dropout),
        "connectivity": int(args.connectivity),
        "threshold": float(args.threshold),
        "best_val_f1": float(best_f1),
        "num_graphs": int(len(dataset)),
    }
    model_path.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.pred_dir:
        save_road_masks(model, dataset, Path(args.pred_dir), device, args.threshold)

    print(f"Saved best model to: {model_path}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train GraphSAGE to classify superpixels as road or non-road")
    parser.add_argument("--img_dir", required=True, help="Tile directory. First 3 bands must be RGB.")
    parser.add_argument("--sp_dir", required=True, help="Superpixel rasters named <stem>_slic.tif")
    parser.add_argument("--model_path", default="outputs/gcn_model.pt")
    parser.add_argument("--pred_dir", help="Optional directory to export road masks after training")
    parser.add_argument("--node_label_dir", help="Optional directory to export derived node labels")
    parser.add_argument("--image_scale", type=float, default=10000.0)
    parser.add_argument("--label_band", type=int, default=5, help="1-based band index for pixel labels")
    parser.add_argument("--road_label", type=int, default=9)
    parser.add_argument("--unlabeled_value", type=int, default=0)
    parser.add_argument("--connectivity", type=int, choices=[4, 8], default=8)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--hidden_channels", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    train(build_argparser().parse_args())
