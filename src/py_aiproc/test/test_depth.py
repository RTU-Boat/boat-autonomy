import unittest
import numpy as np
from py_aiproc.depth import decode


class DepthTests(unittest.TestCase):
    def test_millimetres_preserved_above_network_range(self):
        segmentation, metres = decode(np.array([0, 2000, 65000], dtype=np.uint16), "16UC1")
        np.testing.assert_array_equal(segmentation, [0, 8, 255])
        np.testing.assert_allclose(metres, [0, 2, 65])

    def test_float_depth_and_invalid_pixels(self):
        segmentation, metres = decode(np.array([8.25, np.nan, -1, np.inf]), "32FC1")
        np.testing.assert_array_equal(segmentation, [33, 0, 0, 0])
        np.testing.assert_array_equal(metres, [8.25, 0, 0, 0])

    def test_legacy_depth(self):
        encoded = np.array([3, 8], dtype=np.uint8)
        segmentation, metres = decode(encoded, "mono8")
        np.testing.assert_array_equal(segmentation, encoded)
        np.testing.assert_allclose(metres, [.75, 2])
