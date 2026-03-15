import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class SplitData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray


class MLPClassifier(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden1: int = 128, hidden2: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_feature_columns(df: pd.DataFrame) -> List[str]:
    cols = sorted(col for col in df.columns if col.startswith("A"))
    if len(cols) != 64:
        raise ValueError(f"Expected 64 feature columns like A00-A63, got {len(cols)}")
    return cols


def stratified_split_indices(y: np.ndarray, val_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx = []
    val_idx = []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_ratio)))
        n_val = min(n_val, len(idx) - 1)
        val_idx.append(idx[:n_val])
        train_idx.append(idx[n_val:])
    train_idx = np.concatenate(train_idx)
    val_idx = np.concatenate(val_idx)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def prepare_data(csv_path: str, val_ratio: float, seed: int) -> Tuple[SplitData, Dict[int, int], Dict[int, int], List[str], Dict[str, np.ndarray]]:
    df = pd.read_csv(csv_path)
    if "label" not in df.columns:
        raise ValueError("CSV must contain a 'label' column")

    feat_cols = find_feature_columns(df)
    x = df[feat_cols].to_numpy(dtype=np.float32)
    y_raw = df["label"].to_numpy(dtype=np.int64)

    unique_labels = sorted(np.unique(y_raw).tolist())
    label_to_idx = {int(label): idx for idx, label in enumerate(unique_labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    y = np.array([label_to_idx[int(v)] for v in y_raw], dtype=np.int64)

    train_idx, val_idx = stratified_split_indices(y, val_ratio, seed)
    x_train = x[train_idx]
    x_val = x[val_idx]
    y_train = y[train_idx]
    y_val = y[val_idx]

    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0

    split_data = SplitData(
        x_train=((x_train - mean) / std).astype(np.float32),
        y_train=y_train.astype(np.int64),
        x_val=((x_val - mean) / std).astype(np.float32),
        y_val=y_val.astype(np.int64),
    )
    norm_params = {"mean": mean.astype(np.float32).reshape(-1), "std": std.astype(np.float32).reshape(-1)}
    return split_data, label_to_idx, idx_to_label, feat_cols, norm_params


def compute_macro_f1(pred: np.ndarray, true: np.ndarray, num_classes: int) -> float:
    f1s = []
    for cls in range(num_classes):
        tp = np.sum((pred == cls) & (true == cls))
        fp = np.sum((pred == cls) & (true != cls))
        fn = np.sum((pred != cls) & (true == cls))
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1s.append(float(2.0 * precision * recall / (precision + recall + 1e-8)))
    return float(np.mean(f1s))


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> Tuple[float, float]:
    model.eval()
    pred_all = []
    true_all = []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device))
            pred_all.append(torch.argmax(logits, dim=1).cpu().numpy())
            true_all.append(yb.numpy())
    pred_np = np.concatenate(pred_all)
    true_np = np.concatenate(true_all)
    return float((pred_np == true_np).mean()), compute_macro_f1(pred_np, true_np, num_classes)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    split_data, label_to_idx, idx_to_label, feat_cols, norm_params = prepare_data(args.csv, args.val_ratio, args.seed)
    x_train = torch.from_numpy(split_data.x_train)
    y_train = torch.from_numpy(split_data.y_train)
    x_val = torch.from_numpy(split_data.x_val)
    y_val = torch.from_numpy(split_data.y_val)

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=args.batch_size, shuffle=False)

    model = MLPClassifier(x_train.shape[1], len(idx_to_label), args.hidden1, args.hidden2, args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_f1 = -1.0
    best_path = out_dir / "ae64_mlp_best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())

        val_acc, val_f1 = evaluate(model, val_loader, device, len(idx_to_label))
        print(f"Epoch {epoch:03d} | loss={running_loss / max(len(train_loader), 1):.4f} | val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "in_dim": int(x_train.shape[1]),
                    "num_classes": int(len(idx_to_label)),
                    "hidden1": int(args.hidden1),
                    "hidden2": int(args.hidden2),
                    "dropout": float(args.dropout),
                    "feature_cols": feat_cols,
                    "label_to_idx": label_to_idx,
                    "idx_to_label": idx_to_label,
                    "mean": norm_params["mean"],
                    "std": norm_params["std"],
                    "best_val_macro_f1": float(best_f1),
                },
                best_path,
            )

    meta = {
        "csv": str(Path(args.csv).resolve()),
        "best_model": str(best_path.resolve()),
        "val_ratio": float(args.val_ratio),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "hidden1": int(args.hidden1),
        "hidden2": int(args.hidden2),
        "dropout": float(args.dropout),
        "num_classes": int(len(idx_to_label)),
        "best_val_macro_f1": float(best_f1),
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Best model saved to: {best_path}")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train an MLP baseline on AlphaEarth 64D embeddings")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out_dir", default="outputs/ae64_mlp")
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden1", type=int, default=128)
    parser.add_argument("--hidden2", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    train(build_argparser().parse_args())
