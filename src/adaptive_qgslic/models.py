"""Small downstream models used by the object-based inference pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


class ManualSAGE(nn.Module):
    """Two-layer GraphSAGE inference without a torch-geometric dependency."""

    def __init__(self, state_dict: dict[str, torch.Tensor]) -> None:
        super().__init__()
        required = {
            "conv1.lin_l.weight",
            "conv1.lin_l.bias",
            "conv1.lin_r.weight",
            "conv2.lin_l.weight",
            "conv2.lin_l.bias",
            "conv2.lin_r.weight",
            "lin.weight",
            "lin.bias",
        }
        missing = required.difference(state_dict)
        if missing:
            raise KeyError(f"GCN checkpoint is missing tensors: {sorted(missing)}")
        for name, value in state_dict.items():
            self.register_buffer(name.replace(".", "_"), value.detach().clone())

    @staticmethod
    def _sage_layer(
        x: torch.Tensor,
        edge_index: torch.Tensor,
        lin_l_weight: torch.Tensor,
        lin_l_bias: torch.Tensor,
        lin_r_weight: torch.Tensor,
    ) -> torch.Tensor:
        source, target = edge_index
        aggregate = torch.zeros_like(x)
        aggregate.index_add_(0, target, x[source])
        degree = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
        degree.index_add_(
            0,
            target,
            torch.ones(source.numel(), device=x.device, dtype=x.dtype),
        )
        aggregate = aggregate / degree.clamp_min(1).unsqueeze(1)
        return (
            aggregate.matmul(lin_l_weight.t())
            + lin_l_bias
            + x.matmul(lin_r_weight.t())
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = torch.relu(
            self._sage_layer(
                x,
                edge_index,
                self.conv1_lin_l_weight,
                self.conv1_lin_l_bias,
                self.conv1_lin_r_weight,
            )
        )
        x = torch.relu(
            self._sage_layer(
                x,
                edge_index,
                self.conv2_lin_l_weight,
                self.conv2_lin_l_bias,
                self.conv2_lin_r_weight,
            )
        )
        return x.matmul(self.lin_weight.t()).squeeze(1) + self.lin_bias


class MLPClassifier(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        hidden1: int = 128,
        hidden2: int = 64,
        dropout: float = 0.2,
    ) -> None:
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


def load_gcn(
    checkpoint_path: Path,
    device: torch.device,
    default_threshold: float = 0.15,
) -> tuple[ManualSAGE, float, int]:
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    state_dict = checkpoint["state_dict"]
    model = ManualSAGE(state_dict).to(device).eval()
    threshold = float(checkpoint.get("threshold", default_threshold))
    parameter_count = int(sum(value.numel() for value in state_dict.values()))
    return model, threshold, parameter_count


def load_mlp(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[MLPClassifier, np.ndarray, np.ndarray, dict[int, int], int]:
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    in_dim = int(checkpoint["in_dim"])
    num_classes = int(checkpoint["num_classes"])
    model = MLPClassifier(
        in_dim=in_dim,
        num_classes=num_classes,
        hidden1=int(checkpoint.get("hidden1", 128)),
        hidden2=int(checkpoint.get("hidden2", 64)),
        dropout=float(checkpoint.get("dropout", 0.2)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    mean = np.asarray(checkpoint["mean"], dtype=np.float32).reshape(-1)
    std = np.asarray(checkpoint["std"], dtype=np.float32).reshape(-1)
    std[std < 1.0e-6] = 1.0
    if mean.size != in_dim or std.size != in_dim:
        raise ValueError("MLP normalization vectors do not match its input size")

    raw_mapping: Any = checkpoint.get("idx_to_label")
    if raw_mapping is None:
        label_mapping = {index: index for index in range(num_classes)}
    else:
        label_mapping = {int(key): int(value) for key, value in raw_mapping.items()}
    parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
    return model, mean, std, label_mapping, parameter_count


@torch.inference_mode()
def predict_gcn_probability(
    model: ManualSAGE,
    features: torch.Tensor,
    edge_index: torch.Tensor,
) -> np.ndarray:
    probabilities = torch.sigmoid(model(features, edge_index))
    return probabilities.detach().cpu().numpy().astype(np.float32, copy=False)


@torch.inference_mode()
def predict_mlp_labels(
    model: MLPClassifier,
    features: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    label_mapping: dict[int, int],
    device: torch.device,
    batch_size: int = 262_144,
) -> np.ndarray:
    normalized = (features.astype(np.float32, copy=False) - mean) / std
    prediction_index = np.empty(normalized.shape[0], dtype=np.int64)
    for start in range(0, normalized.shape[0], batch_size):
        stop = min(start + batch_size, normalized.shape[0])
        batch = torch.from_numpy(normalized[start:stop]).to(device)
        prediction_index[start:stop] = (
            torch.argmax(model(batch), dim=1).cpu().numpy()
        )
    output = np.empty(prediction_index.shape, dtype=np.int32)
    for index in np.unique(prediction_index):
        if int(index) not in label_mapping:
            raise KeyError(f"MLP checkpoint has no output mapping for class {index}")
        output[prediction_index == index] = label_mapping[int(index)]
    return output
