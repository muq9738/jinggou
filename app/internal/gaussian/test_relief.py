import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from detail import Relief, wall_positions


class TestRelief(unittest.TestCase):
    def setUp(self):
        self.uv = np.indices((15, 15)).reshape(2, -1).T.astype(float)
        self.pts = np.column_stack((self.uv, np.zeros(len(self.uv))))
        self.basis = Rotation.from_rotvec([0.6, -1, 0.2]).as_matrix()
        self.origin = np.array([15.0, -8.0, 10.0])

    def measure(self, offset, samples=None, votes=5):
        cloud = (self.pts if samples is None else samples) + [0.0, 0.0, offset]
        rows = np.zeros((len(cloud), 8))
        rows[:, :3] = cloud @ self.basis.T + self.origin
        rows[:, 3] = votes
        rows[:, 4] = 0.20
        surface = Relief(rows, 1.0, {})
        pts = self.pts @ self.basis.T + self.origin
        result = surface.displace(pts, self.basis)
        return (result - pts) @ self.basis

    def test_moves_only_along_surface_normal(self):
        for z in (-0.65, 0.65):
            diff = self.measure(z)
            np.testing.assert_allclose(diff[:, :2], 0.0, atol=1e-12)
            self.assertTrue(np.all(abs(diff[:, 2]) < abs(z)))
            self.assertGreater(np.median(diff[:, 2] / z), 0.65)

    def test_do_not_bridge_an_edge_or_extrapolate_a_line(self):
        self.assertLess(
            abs(self.measure(1.0, self.pts[self.pts[:, 0] == 5])).max(), 1e-10
        )
        self.assertLess(abs(self.measure(1.0, votes=2)).max(), 1e-10)
        self.assertLess(abs(self.measure(7.0)).max(), 1e-10)

    def test_rows_at_other_depth_do_not_pull_surface(self):
        observed = self.pts.copy()
        observed[::13, 2] += 4.0
        diff = self.measure(0.6, observed)
        truth = self.measure(0.6)
        self.assertLess(np.median(abs(diff[:, 2] - truth[:, 2])), 0.1)

    def test_supplemental_wall_geometry_for_both_orientations(self):
        for sign in (-1, 1):
            panel = dict(origin=[-7, 2], step=1., n=[sign, 0.], t=[0., 1.], a=sign * 4.)
            baseline = wall_positions(panel, self.uv, None)
            np.testing.assert_allclose(baseline[:, 0], 4.)
            np.testing.assert_allclose(baseline[:, 1:], self.uv + [-7, 2])
            rows = np.zeros((len(baseline), 5))
            rows[:, :3] = baseline + [.6, 0., 0.]
            rows[:, 3] = 6
            relief = Relief(rows, 1., {})
            for grid in (self.uv, self.uv + [.25, -.25]):
                displaced = wall_positions(panel, grid, relief)
                np.testing.assert_allclose(displaced[:, 1:], grid + [-7, 2])
                self.assertGreater(np.median(displaced[:, 0]), 4.4)
                self.assertLessEqual(displaced[:, 0].max(), 4.6)
