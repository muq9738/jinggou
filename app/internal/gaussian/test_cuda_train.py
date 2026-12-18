"""CPU regression tests for the photo-only gsplat training pipeline."""
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from plyfile import PlyData

import cuda_train as train


def make_camera(i):
    return dict(name=f"相机/{i}.png", width=32, height=24, center=[(i-1)*.2, 0., 0.],
                R=np.eye(3).tolist(), K=[[24., 0., 16.], [0., 24., 12.], [0., 0., 1.]])


def write_map(dataset, folder, name, image):
    path = dataset / "stereo" / folder / (name + ".geometric.bin")
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w, channels = image.shape
    with path.open("wb") as f:
        f.write(f"{w}&{h}&{channels}&".encode("ascii"))
        image.transpose(2, 0, 1).astype("<f4").tofile(f)
    return path


def populate(work):
    dataset = work / "dataset"
    cameras = [make_camera(i) for i in range(4)]
    (work / "training-cameras.json").write_text(json.dumps(cameras), encoding="utf-8")
    for i, camera in enumerate(cameras):
        name = camera["name"]
        path = dataset / "images" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 24), (112, 130, 107)).save(path)
        if i < 3:
            write_map(dataset, "depth_maps", name, np.full((24, 32, 1), 2.))
            write_map(dataset, "normal_maps", name, np.broadcast_to([0., 0., -1.], (24, 32, 3)))
    return cameras


def initial(path, z=2.01, degree=0):
    positions = np.array([[0., 0., z], [.25, 0., z]], dtype="f4")
    rot = np.array([[1., .01, .05, 0.], [1., 0., 0., 0.]], dtype="f4")
    scale = np.log(np.array([[.2, .2, .04], [.15, .15, .03]], dtype="f4"))
    sh = np.arange(2*(degree + 1)**2*3, dtype="f4").reshape(2, -1, 3) / 100
    train.write_ply(path, positions, rot, scale, np.full(2, 2.), sh)
    return sh


class TestInputs(unittest.TestCase):
    def test_dense_layout_and_truncation(self):
        normal = np.arange(45, dtype="<f4").reshape(3, 5, 3)
        with tempfile.TemporaryDirectory() as d:
            path = write_map(Path(d), "normal_maps", "斜墙.jpg", normal)
            np.testing.assert_array_equal(train.read_map(path, 5, 3, 3), normal)
            with self.assertRaises(ValueError):
                train.read_map(path, 3, 5, 3)
            path.write_bytes(path.read_bytes()[:-4])
            with self.assertRaises(ValueError):
                train.read_map(path, 5, 3, 3)

    def test_ply_sh_storage(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "盘.ply"
            initial(path)
            self.assertEqual(train.load_init(path, 0)["rest"].shape, (2, 0, 3))
            self.assertFalse(train.load_init(path, 3)["rest"].any())
            sh = initial(path, degree=3)
            row = PlyData.read(path)["vertex"].data[0]
            self.assertEqual(row["f_rest_15"], sh[0, 1, 1])
            self.assertEqual(row["f_rest_44"], sh[0, -1, 2])
            stored = train.load_init(path, 3)
            np.testing.assert_allclose(stored["rest"], sh[:, 1:])
            np.testing.assert_allclose(np.linalg.norm(stored["rotation"], axis=1), 1., atol=1e-6)

    def test_three_distinct_stations_and_valid_normals(self):
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            cameras = populate(work)
            views = [train.photo(work / "dataset", c, 16) for c in cameras]
            np.testing.assert_allclose(views[0].K[:2, 2], [8., 6.])
            self.assertEqual(views[0].target.shape, (12, 16, 4))
            self.assertAlmostEqual(views[0].matrix()[0, 3], .2)
            self.assertIsNone(views[-1].target)
            with self.assertRaises(ValueError):
                train.prepare_targets([views[0], views[1], views[1]])
            views[1].target[6, 8] = [2., 1., 0., 0.]
            report = train.prepare_targets(views)
            self.assertEqual(report["verifiedViews"], 3)
            self.assertEqual(report["missingGeometry"], 1)
            self.assertFalse(views[1].target[6, 8].any())
            self.assertTrue(views[1].target[6, 9].any())
            for v in views:
                v.center *= .001
            with self.assertRaises(ValueError):
                train.prepare_targets(views)

    def test_colmap_camera_transfer(self):
        import pycolmap as c
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            sparse = work / "dataset/sparse"
            sparse.mkdir(parents=True)
            model = c.Reconstruction()
            camera = c.Camera.create_from_model_id(1, c.CameraModelId.PINHOLE, 24., 32, 24)
            model.add_camera_with_trivial_rig(camera)
            pose = c.Rigid3d(c.Rotation3d(), np.array([.2, 0., 0.]))
            image = c.Image(name="相机/0.png", camera_id=1, image_id=1)
            model.add_image_with_trivial_frame(image, pose)
            model.write(sparse)
            self.assertEqual(train.save_cameras(work), 1)
            row, = json.loads((work / "training-cameras.json").read_text(encoding="utf-8"))
            self.assertEqual(row, make_camera(0))
            self.assertIsNone(train.torch)

    @unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "gsplat")), "optional CUDA packages")
    def test_cpu_gradients_and_train_loop(self):
        # Mirror production process isolation even under unittest discovery.
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--cpu"], check=True)


def cpu_tests():
    torch = train.load_torch()
    torch.set_num_threads(1)
    from gsplat.cuda import _torch_impl as impl

    class CpuSplat:
        """Use gsplat's PyTorch projection/SH; composite tiny scenes front-to-back."""
        __version__ = "test-cpu"
        spherical_harmonics = staticmethod(impl._spherical_harmonics)

        @staticmethod
        def rasterization(*, means, quats, scales, opacities, colors, viewmats, Ks, width, height,
                          packed, sh_degree, render_mode, rasterize_mode):
            assert packed and render_mode == "RGB" and rasterize_mode == "antialiased"
            if sh_degree is not None:
                assert colors.ndim == 3 and colors.shape[0] == len(means) and colors.shape[2] == 3
                R = viewmats[0, :3, :3]
                camera = means @ R.T + viewmats[0, :3, 3]
                dirs = torch.nn.functional.normalize(camera @ R, dim=-1)
                feat = (impl._spherical_harmonics(sh_degree, dirs, colors) + .5).clamp_min(0)
            else:
                assert colors.shape == (len(means), 6)
                feat = colors
            cov, _ = impl._quat_scale_to_covar_preci(quats, scales, compute_preci=False)
            radii, uv, z, conic, comp = impl._fully_fused_projection(
                means, cov, viewmats, Ks, width, height, calc_compensations=True)
            y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
            pixels = torch.stack((x + .5, y + .5), -1)
            dx, dy = (pixels[:, :, None] - uv[0]).unbind(-1)
            a, b, c = conic[0].unbind(-1)
            alpha = (opacities * comp[0] * (radii[0, :, 0] > 0)
                     * torch.exp(-.5 * (a*dx**2 + 2*b*dx*dy + c*dy**2)))
            order = z[0].argsort()
            alpha = alpha[..., order]
            moving = (1 - alpha).cumprod(-1)
            trans = torch.cat((torch.ones_like(moving[..., :1]), moving[..., :-1]), -1)
            return ((alpha * trans) @ feat[order])[None], (1 - moving[..., -1:])[None], {}

    class TestTraining(unittest.TestCase):
        def test_probe_backward(self):
            train.check(CpuSplat, torch.device("cpu"))

        def test_oblique_coplanar_discs_survive_normal_jitter(self):
            # Two overlapping discs on a 45-degree tilted wall at z=10m (x - z = -10)
            # with +/-4 deg local normal jitter (realistic brick/MVS noise).
            # Linear PGSR plane distance + lever-arm-free log_z variance guard must
            # keep all oblique surface pixels supervised with accurate depth.
            q1 = np.array([math.cos(math.radians(-49.) / 2), 0., math.sin(math.radians(-49.) / 2), 0.], dtype="f4")
            q2 = np.array([math.cos(math.radians(-41.) / 2), 0., math.sin(math.radians(-41.) / 2), 0.], dtype="f4")
            seed = dict(
                xyz=np.array([[-.12, 0., 9.88], [.13, 0., 10.13]], dtype="f4"),
                rotation=np.stack([q1, q2]),
                scale=np.log(np.array([[.45, .45, .02], [.45, .45, .02]], dtype="f4")),
                opacity=np.array([2., 2.], dtype="f4"),
                dc=np.zeros((2, 1, 3), dtype="f4"),
                rest=np.zeros((2, 0, 3), dtype="f4"),
            )
            discs = train.Discs(seed, torch.device("cpu"))
            K = torch.tensor([[120., 0., 16.], [0., 120., 16.], [0., 0., 1.]])
            geom, alpha = train.render_geometry(CpuSplat, discs.values(), torch.eye(4), K, 32, 32)
            u = torch.arange(32, dtype=torch.float32) + .5
            z_exact = (10.0 / (1.0 - (u - 16.) / 120.)).expand(32, 32)
            inv_s2 = 1. / math.sqrt(2.)
            n_exact = torch.tensor([inv_s2, 0., -inv_s2]).expand(32, 32, 3)
            target = torch.cat((z_exact[..., None], n_exact), dim=-1)
            dz, dn, counts = train.geometry(geom, alpha, target, 1, K=K)
            self.assertGreater(counts[0].item(), 50)
            self.assertEqual(counts[1].item(), counts[0].item())
            self.assertEqual(counts[2].item(), counts[0].item())
            self.assertLess(dz.item(), 5e-3)
            self.assertLess(dn.item(), 5e-3)

        def test_depth_residual_does_not_torque_oblique_normals(self):
            # A small depth offset at 30m must not apply a 30m lever-arm torque onto rot.
            q = np.array([math.cos(math.radians(-45.) / 2), 0., math.sin(math.radians(-45.) / 2), 0.], dtype="f4")
            seed = dict(
                xyz=np.array([[0., 0., 30.]], dtype="f4"),
                rotation=q[None],
                scale=np.log(np.array([[1.2, 1.2, .05]], dtype="f4")),
                opacity=np.array([2.], dtype="f4"),
                dc=np.zeros((1, 1, 3), dtype="f4"),
                rest=np.zeros((1, 0, 3), dtype="f4"),
            )
            discs = train.Discs(seed, torch.device("cpu"))
            K = torch.tensor([[240., 0., 16.], [0., 240., 16.], [0., 0., 1.]])
            geom, alpha = train.render_geometry(CpuSplat, discs.values(), torch.eye(4), K, 32, 32)
            u = torch.arange(32, dtype=torch.float32) + .5
            z_ref = (30.0 / (1.0 - (u - 16.) / 240.) * 1.02).expand(32, 32)
            inv_s2 = 1. / math.sqrt(2.)
            n_exact = torch.tensor([inv_s2, 0., -inv_s2]).expand(32, 32, 3)
            target = torch.cat((z_ref[..., None], n_exact), dim=-1)
            dz, _, counts = train.geometry(geom, alpha, target, 1, K=K)
            self.assertGreater(counts[2].item(), 20)
            dz.backward()
            self.assertLess(discs.rot.grad.abs().max().item(), 1e-2)
            self.assertGreater(discs.offset.grad.abs().max().item(), 1e-4)

        def test_reject_mixed_depth_and_uncertain_normals(self):
            # Sample 1: clean single surface; Sample 2: mixed layers whose mean log depth is exact;
            # Sample 3: consistent depth (plane_d = 0.25 * 1.01) but uncertain blended normal (||N||=0.25).
            image = torch.tensor([[[0., 0., 0., 1.01, .01, .0001, .1, 0., -.99],
                                   [0., 0., 0., 1.00, 0., .04, 0., 0., -1.],
                                   [0., 0., 0., .2525, .01, .0001, 0., 0., -.25]]], requires_grad=True)
            target = torch.tensor([1., 0., 0., -1.]).expand(1, 3, 4)
            dz, dn, counts = train.geometry(image, torch.ones(1, 3), target, 1)
            self.assertEqual(counts.tolist(), [3, 2, 2, 1])
            (dz + dn).backward()
            self.assertGreater(image.grad[0, 0, 3].item(), 0.)
            self.assertGreater(image.grad[0, 0, 6].item(), 0.)
            self.assertEqual(torch.count_nonzero(image.grad[0, 1]).item(), 0)
            self.assertEqual(torch.count_nonzero(image.grad[0, 2, 6:]).item(), 0)

        def test_supervised_training_and_fail_closed(self):
            with tempfile.TemporaryDirectory() as d:
                work = Path(d)
                populate(work)
                path = work / "dataset/init.ply"
                initial(path)
                report = train.train(work, 8, 32, 2, CpuSplat, torch.device("cpu"))
                self.assertEqual(report, json.loads((work / "training.json").read_text(encoding="utf-8")))
                self.assertEqual(report["supervisedViews"], 3)
                self.assertEqual(report["normalUpdates"], 6)
                self.assertEqual(report["depthUpdates"], 6)
                self.assertEqual(report["supervision"][-1]["normalUpdates"], 0)
                out = train.load_init(work / "model.ply", 2)
                self.assertGreater(np.abs(out["rest"]).max(), 0.)
                self.assertLess(np.max(np.abs(out["xyz"][:, 2] - 2.01)), .04)
                self.assertTrue(np.all(np.exp(out["scale"][:, 2]) <= .45*np.exp(out["scale"][:, :2]).min(1)))
                (work / "model.ply").unlink()
                initial(path, z=4.)
                with self.assertRaisesRegex(ValueError, "法向监督"):
                    train.train(work, 4, 32, 0, CpuSplat, torch.device("cpu"))
                self.assertFalse((work / "model.ply").exists())

        def test_adaptive_random_background_scale_projection_no_reset(self):
            seen = dict(backgrounds=[], scales=[])

            class Strategy:
                def __init__(self, **kw):
                    self.reset_every = kw["reset_every"]

                def check_sanity(self, params, optimizers):
                    pass

                def initialize_state(self, scene_scale):
                    return {}

                def step_pre_backward(self, params, **_):
                    seen["scales"].append(params["scales"].max().item())

                def step_post_backward(self, params, **_):
                    params["scales"].data.add_(1.)  # a grow step that overshoots the cap

            class AdaptiveSplat(CpuSplat):
                strategy = type("S", (), {"DefaultStrategy": Strategy})

                @staticmethod
                def rasterization(*, absgrad=False, backgrounds=None, **kw):
                    image, alpha, info = CpuSplat.rasterization(**kw)
                    if backgrounds is None:
                        return image, alpha, info
                    seen["backgrounds"].append(backgrounds.clone())
                    return image + (1 - alpha) * backgrounds[:, None, None], alpha, info

            cap = train.SCALE_CAP
            train.SCALE_CAP = .5  # tiny scene: scene_scale clamps to 1m
            try:
                with tempfile.TemporaryDirectory() as d:
                    work = Path(d)
                    cameras = populate(work)
                    initial(work / "dataset/init.ply")
                    photos = [train.photo(work / "dataset", im, 32) for im in cameras]
                    report = train.prepare_targets(photos)
                    seed = train.load_init(work / "dataset/init.ply", 0)
                    seed["scale"][:, :2] = math.log(5.)
                    report = train._train_adaptive(work, 40, 32, 0, AdaptiveSplat, torch.device("cpu"),
                                                   photos, cameras, report, seed, None)
            finally:
                train.SCALE_CAP = cap
            self.assertFalse(report["opacityReset"])
            self.assertTrue(report["randomBackground"])
            self.assertEqual(len(seen["scales"]), 40)
            self.assertLessEqual(max(seen["scales"]), math.log(.5) + 1e-6)
            self.assertEqual(len(seen["backgrounds"]), 40)
            self.assertFalse(torch.equal(seen["backgrounds"][0], seen["backgrounds"][1]))

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestTraining)
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


if __name__ == "__main__":
    if sys.argv[1:] == ["--cpu"]:
        sys.exit(0 if cpu_tests() else 1)
    unittest.main()
