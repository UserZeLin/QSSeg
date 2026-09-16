from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adaptive_qgslic.graph_cpu import construct_graph_fast
from adaptive_qgslic.models import MLPClassifier
from adaptive_qgslic.semantic import build_core_mask, fuse_node_predictions


class CoreTests(unittest.TestCase):
    def test_mlp_parameter_count(self) -> None:
        model = MLPClassifier(64, 31, 128, 64)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 18_591)

    def test_graph_shape(self) -> None:
        labels = np.array(
            [[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 3, 3], [2, 2, 3, 3]],
            dtype=np.int32,
        )
        rgb = np.zeros((4, 4, 3), dtype=np.uint8)
        features, edge_index, diagnostics = construct_graph_fast(rgb, labels)
        self.assertEqual(tuple(features.shape), (4, 13))
        self.assertEqual(edge_index.shape[0], 2)
        self.assertEqual(diagnostics["nodes"], 4)

    def test_core_and_fusion(self) -> None:
        labels = np.zeros((7, 7), dtype=np.int32)
        core = build_core_mask(labels, radius_px=2)
        self.assertEqual(int(core.sum()), 9)
        fused, transmitted = fuse_node_predictions(
            np.array([0.1, 0.8], dtype=np.float32),
            np.array([5, 7], dtype=np.int32),
            threshold=0.15,
        )
        np.testing.assert_array_equal(fused, np.array([0, 7], dtype=np.int32))
        np.testing.assert_array_equal(transmitted, np.array([False, True]))


if __name__ == "__main__":
    unittest.main()
