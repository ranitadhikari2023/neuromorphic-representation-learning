"""WP5 unit tests for DVS128 channel serialization, SpatialPatchEventTokenizer, and token cache."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from neuromorphic_learning.data.base import sparse_event_collate
from neuromorphic_learning.data.datasets.phase3.dvs_gesture_raw_events import (
    SpatialPatchEventTokenizer,
    serialize_dvs_events_to_channels,
)
from neuromorphic_learning.tokenization.registry import build_tokenizer


class TestWP5CrossModalDatasets(unittest.TestCase):
    """Verify DVS128 32x32x2 polarity serialization and 4x4x2 spatial-patch tokenizer."""

    def test_dvs_channel_serialization_preserves_polarity_and_order(self) -> None:
        dtype = np.dtype([("t", "<i8"), ("x", "<i8"), ("y", "<i8"), ("p", "<i8")])
        events = np.array(
            [(2000, 31, 31, 1), (1000, 0, 0, 0), (1500, 0, 0, 1)],
            dtype=dtype,
        )
        t_t, ch_t, p_t, dur = serialize_dvs_events_to_channels(events, width=32, height=32)
        self.assertEqual(t_t.tolist(), [1000, 1500, 2000])
        self.assertEqual(ch_t.tolist(), [0, 1, 2047])
        self.assertEqual(p_t.tolist(), [1, 1, 1])
        self.assertEqual(dur, 2000.0)

    def test_spatial_patch_tokenizer_contract(self) -> None:
        tok = build_tokenizer(
            {"tokenizer": {"name": "dvs_spatial_patch", "token_dim": 64, "threshold": 4.0, "step_us": 1000.0}},
            num_channels=2048,
        )
        self.assertIsInstance(tok, SpatialPatchEventTokenizer)

        # Create synthetic DVS channel batch
        s1 = {"t_us": torch.arange(500, 10500, 500, dtype=torch.int64), "x": torch.arange(20) * 100 % 2048, "p": torch.ones(20, dtype=torch.int8), "duration_us": 12000.0}
        s2 = {"t_us": torch.arange(1000, 9000, 1000, dtype=torch.int64), "x": torch.arange(8) * 200 % 2048, "p": torch.ones(8, dtype=torch.int8), "duration_us": 10000.0}
        batch = sparse_event_collate([(s1, 0), (s2, 1)], num_channels=2048)

        out = tok(batch)
        self.assertEqual(out.tokens.ndim, 3)
        self.assertEqual(out.tokens.shape[2], 64)
        self.assertIsNotNone(out.token_timestamps_us)
        self.assertTrue((out.token_lengths > 0).all().item())


if __name__ == "__main__":
    unittest.main()
