"""Small calibrated fixtures for interpolation, occlusion and depth-map packing."""

import unittest

import numpy as np

import stereo


def plane(pair, cx=4.0, cy=4.0):
    # z = 20 + 1.5 X + 0.1 Y. Both cameras see the same continuous plane.
    y, x = np.indices((9, 9))
    z = 20 / (1 - (1.5 * (x - cx) + 0.1 * (y - cy)) / 400)
    return stereo.Depth(
        pair, np.zeros(3), np.eye(3), 400.0, cx, cy,
        z.astype("f"), np.zeros((3, 3, 3), dtype="u1"), 1.0,
    )


class SamplingTest(unittest.TestCase):
    def test_subpixel_phase_does_not_move_a_slanted_plane(self):
        for phase in [-0.49, 0.49]:
            src = plane((1, 2))
            other = plane((1, 3), 4 + phase, 4.29)
            pts = stereo.consistency(src, [other], robust=True)
            center = pts[(pts[:, 0] == 0) & (pts[:, 1] == 0)]
            np.testing.assert_allclose(center[:, 2:5], [[20, 2, 0]], atol=2e-6, rtol=0)

    def test_missing_neighbor_preserves_measured_pixel_only(self):
        src = plane((1, 2))
        src.z.fill(0)
        src.z[4, 4] = 20
        other = plane((2, 3), 4.4, 4.3)
        other.z[4, 4] = 20
        for invalid in [0, np.nan, np.inf, -1, 10, 40]:
            other.z[4, 5] = invalid
            pts = stereo.consistency(src, [other], robust=True)
            np.testing.assert_allclose(pts[:, 2:5], [[20, 2, 0]], atol=2e-6)
        for invalid in [0, np.nan, np.inf, -1]:
            other.z[4, 4] = invalid
            self.assertEqual(len(stereo.consistency(src, [other], robust=True)), 0)

    def test_outer_ring_of_fit_cannot_drag_disparity_across_an_edge(self):
        try:
            import cv2 as cv
        except (ImportError, OSError):
            self.skipTest("OpenCV unavailable")
        y, x = np.indices((13, 28), dtype="f")
        right = np.tile([90, 114, 146, 121], (13, 7)).astype("u1")
        outer = np.maximum(abs(y - 6), abs(x - 15)) >= 2
        disp = np.where(outer, 3, 7).astype("f")
        warp = cv.remap(right, x - disp, y, cv.INTER_LINEAR)
        gradient = cv.Sobel(right, cv.CV_32F, 1, 0, ksize=3, scale=1 / 8)
        gradient = cv.remap(gradient, x - disp, y, cv.INTER_LINEAR)
        for sign in [-1, 1]:
            left = np.rint(warp - sign * outer * gradient * 0.4).astype("u1")
            trial = disp.copy()
            stereo.refine_disparity(left, right, trial, disp > 0, cv)
            self.assertEqual(trial[6, 15], 7)

    def test_visibility_never_extends_the_center_across_a_step_or_gap(self):
        for value in [0, 10, 40, np.nan, np.inf]:
            z = np.full((8, 8), 20.0, dtype="f")
            z[:4, 0] = value
            z[7, 7] = value
            np.testing.assert_array_equal(stereo.encode_disparity(z, 100, 4), [[0, 160], [160, 0]])

    def test_visibility_keeps_slopes_with_a_single_consistent_code(self):
        z = plane((1, 2)).z[:4, :4]
        # The whole block spans > 0.8% in depth, yet each adjacent
        # footprint is continuous and all disparities support the code.
        self.assertGreater(z.max() / z.min(), 1.008)
        code = stereo.encode_disparity(z, 400, 4)
        self.assertEqual(int(code[0, 0]), round(32 * 20 * 1.01))
        # Longer baseline makes the same smooth slope too steep to
        # represent with a single disparity at the current precision.
        np.testing.assert_array_equal(stereo.encode_disparity(z, 3000, 4), [[0]])

    def test_partial_visibility_cells_are_unknown(self):
        z = np.full((7, 11), 10, dtype="f")
        np.testing.assert_array_equal(stereo.encode_disparity(z, 100, 4), [[320, 320, 0], [0, 0, 0]])
        for h in range(4):
            self.assertFalse(stereo.encode_disparity(z[:h], 100, 4).any())
            self.assertFalse(stereo.encode_disparity(z[:, :h], 100, 4).any())


if __name__ == "__main__":
    unittest.main()
