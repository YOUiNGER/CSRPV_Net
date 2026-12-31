"""Small CPU checks for the frozen segmentation protocol."""

import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("cv2") is None or find_spec("torch") is None:
    raise unittest.SkipTest("Install PyTorch and OpenCV to run inference tests.")

import torch

from csrpv.inference import TiledInfer, binarize, cleanup_fast, f16r, hist_match_to_ref


class InferenceTests(unittest.TestCase):
    def test_cached_precision_and_strict_threshold(self):
        raw = np.full((12, 12), 0.5001, dtype=np.float32)
        raw[3:6, 3:6] = 0.74
        cached = f16r(raw)
        self.assertEqual(cached.dtype, np.float32)
        self.assertEqual(cached[0, 0], 0.5)
        expected = np.zeros_like(raw, dtype=np.uint8)
        expected[3:6, 3:6] = 1
        np.testing.assert_array_equal(binarize(cached, 0.50), expected)
        # The nearest half-precision value to 0.74 is slightly above it.
        np.testing.assert_array_equal(binarize(cached.astype(np.float16), 0.74), expected)

    def test_component_size_boundaries_and_diagonal_connectivity(self):
        mask = np.zeros((24, 24), dtype=np.uint8)
        mask[1, 1:4] = 1
        np.fill_diagonal(mask[3:7, 9:13], 1)
        mask[9:22, 2:22] = 1
        mask[11:14, 4:9] = 0
        mask[15:19, 14:18] = 0

        expected = mask.copy()
        expected[1, 1:4] = 0
        expected[11:14, 4:9] = 1
        np.testing.assert_array_equal(cleanup_fast(mask), expected)

    def test_histogram_matching_uses_each_channel_separately(self):
        rgb = np.array([[[20, 100, 40], [40, 50, 100]]], dtype=np.uint8)
        cdfs = np.array(
            [np.interp(np.arange(256), [0, mid, 255], [0, 0.5, 1]) for mid in (50, 100, 170)]
        )
        expected = np.array([[[50, 255, 170], [255, 100, 255]]], dtype=np.uint8)
        np.testing.assert_array_equal(hist_match_to_ref(rgb, cdfs), expected)

    def test_scene_blending_and_nodata(self):
        class ZeroLogits(torch.nn.Module):
            def forward(self, batch):
                return torch.zeros_like(batch[:, :1])

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        predictor = TiledInfer(ZeroLogits(), torch.device("cpu"))
        rgb = np.full((72, 75, 3), 127, dtype=np.uint8)
        rgb[:64, :64] = 0
        rgb[70, 72] = 0
        cdf = np.tile(np.arange(1, 257) / 256, (3, 1))
        result = predictor.predict_scene(rgb, cdf, nodata=0)
        expected = np.full(rgb.shape[:2], 0.5, dtype=np.float32)
        expected[:64, :64] = 0.0
        np.testing.assert_array_equal(result, expected)


if __name__ == "__main__":
    unittest.main()
