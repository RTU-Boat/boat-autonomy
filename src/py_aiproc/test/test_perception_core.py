import math
import unittest

import numpy as np

from py_aiproc.perception_core import (
    bearing_from_pixel,
    depth_to_meters,
    encode_depth_for_segmentation,
    estimate_mask_range,
    polygon_bounds,
)


class DepthConversionTests(unittest.TestCase):
    def test_32fc1_is_already_meters_and_invalid_values_become_nan(self):
        source = np.array([[1.25, 0.0], [np.inf, 3.5]], dtype=np.float32)
        result = depth_to_meters(source, "32FC1")
        self.assertAlmostEqual(float(result[0, 0]), 1.25)
        self.assertTrue(np.isnan(result[0, 1]))
        self.assertTrue(np.isnan(result[1, 0]))
        self.assertAlmostEqual(float(result[1, 1]), 3.5)

    def test_16uc1_converts_millimeters_to_meters(self):
        source = np.array([[1250, 4000]], dtype=np.uint16)
        result = depth_to_meters(source, "16UC1")
        np.testing.assert_allclose(result, [[1.25, 4.0]])

    def test_legacy_mono8_uses_explicit_scale(self):
        source = np.array([[8, 16]], dtype=np.uint8)
        result = depth_to_meters(source, "mono8", mono8_meters_per_unit=0.125)
        np.testing.assert_allclose(result, [[1.0, 2.0]])

    def test_unknown_encoding_is_rejected(self):
        with self.assertRaises(ValueError):
            depth_to_meters(np.ones((2, 2)), "rgb8")

    def test_segmentation_encoding_preserves_training_scale(self):
        source = np.array([[np.nan, 1.0, 2.0, 100.0]], dtype=np.float32)
        result = encode_depth_for_segmentation(source, meters_per_unit=0.125)
        np.testing.assert_array_equal(result, [[0, 8, 16, 255]])


class GeometryTests(unittest.TestCase):
    def test_mask_range_ignores_invalid_and_out_of_range_pixels(self):
        depth = np.array([[0.0, 1.0], [2.0, np.nan]], dtype=np.float32)
        mask = np.ones((2, 2), dtype=bool)
        self.assertAlmostEqual(
            estimate_mask_range(depth, mask, percentile=50.0),
            1.5,
        )

    def test_empty_valid_mask_returns_nan(self):
        depth = np.zeros((2, 2), dtype=np.float32)
        self.assertTrue(math.isnan(estimate_mask_range(depth, depth > 0.0)))

    def test_center_pixel_has_near_zero_bearing(self):
        bearing = bearing_from_pixel(319.5, 640, math.radians(72.0))
        self.assertAlmostEqual(bearing, 0.0)

    def test_polygon_bounds_are_clipped(self):
        bounds = polygon_bounds([(-2, 3), (10, 4), (5, 12)], 8, 10)
        self.assertEqual(bounds, (0, 3, 8, 10))


if __name__ == "__main__":
    unittest.main()
