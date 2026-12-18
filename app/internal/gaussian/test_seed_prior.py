"""Unit tests of the smooth seed prior without reading any imagery."""

import unittest
from types import SimpleNamespace as NS

import numpy as np
import pycolmap
import seed_prior
from scipy.spatial.transform import Rotation


def track(xyz, ids=(1, 2, 3), error=1.0):
    return NS(
        xyz=np.asarray(xyz, dtype=float),
        error=error,
        track=NS(elements=[NS(image_id=i) for i in ids], length=lambda: len(ids)),
    )


def view(center, angles, cam):
    rot = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    pose = NS(rotation=NS(matrix=lambda: rot))
    return NS(
        has_pose=True,
        camera=cam,
        projection_center=lambda: np.array(center),
        cam_from_world=lambda: pose,
    )


class TestSeedPrior(unittest.TestCase):
    def setUp(self):
        cam = pycolmap.Camera(
            model="SIMPLE_RADIAL", width=1000, height=700, params=[900, 500, 350, 0.03]
        )
        self.model = NS(
            images={
                1: view([0, 0, 0], [0, 0, 1], cam),
                2: view([1, 0, 0], [2, -1, 1], cam),
                3: view([0, 0.6, 0.2], [3, -4, 3], cam),
            }
        )
        self.sample = np.array([0.4, 0.7, 5.0])
        self.samples = [
            track([x / 10, y / 10, 5.0]) for x in range(-4, 5) for y in range(-4, 5)
        ]
        self.samples[40].xyz[2] += 0.03

    def test_projected_covariance(self):
        def uv(x):
            projections = []
            for cam in self.model.images.values():
                ray = cam.cam_from_world().rotation.matrix() @ (
                    x - cam.projection_center()
                )
                projections.extend(cam.camera.img_from_cam(ray))
            return np.array(projections)

        p = self.sample
        jac = np.column_stack(
            [(uv(p + d) - uv(p - d)) / 2e-5 for d in np.eye(3) * 1e-5]
        )
        cov = seed_prior._covariance(self.model, [track(p)], p[None])[0]
        np.testing.assert_allclose(
            cov, np.linalg.inv(jac.T @ jac), rtol=1e-6, atol=1e-10
        )

    def test_invalid(self):
        rows = [track(self.sample, ids) for ids in [(1,), (1, 1), (1, 4), (1, 2, 4)]]
        rows.append(track(-self.sample))
        cov = seed_prior._covariance(self.model, rows, np.array([r.xyz for r in rows]))
        np.testing.assert_array_equal(cov, 0)
        report = {}
        self.assertEqual(
            seed_prior.seed_positions(self.model, [], report).shape, (0, 3)
        )
        self.assertEqual(report["seedPrior"]["moved"], 0)
        old = np.array([p.xyz for p in self.samples])
        np.testing.assert_array_equal(
            seed_prior.seed_positions(NS(images={}), self.samples, report), old
        )

    def test_singular_and_unsupported(self):
        cam1 = self.model.images[1]
        singular = NS(images={1: cam1, 2: cam1, 3: cam1})
        cam2 = NS(camera=NS(model_name="PINHOLE"), has_pose=True)
        unsupported = NS(images={1: cam1, 2: cam2, 3: cam2})
        p = self.sample
        for model in (singular, unsupported):
            cov = seed_prior._covariance(model, [track(p)], p[None])[0]
            np.testing.assert_array_equal(cov, 0)

    def test_preserves_observations(self):
        original = np.asarray([p.xyz for p in self.samples])
        report = {}
        new = seed_prior.seed_positions(self.model, self.samples, report)
        self.assertEqual(new.shape, original.shape)
        self.assertTrue(np.isfinite(new).all())
        self.assertGreater(report["seedPrior"]["moved"], 0)
        self.assertLess(new[40, 2], original[40, 2])
        self.assertLess(np.linalg.norm(new - original, axis=1).max(), 0.1)
        np.testing.assert_array_equal(
            original, np.asarray([p.xyz for p in self.samples])
        )

    def test_tied_neighbor_order(self):
        # The hard-neighbour prototype is order sensitive on this regular
        # lattice. A compact boundary should resolve this failure.
        def delta(method):
            x = method.seed_positions(self.model, self.samples, {})
            y = method.seed_positions(self.model, self.samples[::-1], {})
            return np.linalg.norm(x - y[::-1], axis=1).max()

        smooth = delta(seed_prior)
        self.assertLess(smooth, 1e-10)

    def test_no_linear_fit_and_smooth_bound(self):
        x = np.linspace(-1, 1, 32)
        line = np.column_stack((x, x * 0, x * 0))
        plane = np.column_stack((x, x * x, x * 0))
        q = np.array([[0.0, 0.0, 0.2]])
        cov = np.eye(3)[None]
        priors = np.repeat(cov[None], len(x), axis=1)
        np.testing.assert_array_equal(
            seed_prior.constrained_step(q, cov, line[None], priors, [0.01]), 0
        )
        d = seed_prior.constrained_step(q, cov, plane[None], priors, [0.01])
        self.assertLess(d[0, 2], 0)
        self.assertLessEqual(np.linalg.norm(d), 0.01)


if __name__ == "__main__":
    unittest.main()
