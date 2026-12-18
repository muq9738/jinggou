"""Geometry/appearance isolation, alpha targets and view support. CPU only."""
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pycolmap
from PIL import Image
from plyfile import PlyData, PlyElement

import openmvs_maps
import visual_seeds as visual
from test_openmvs_maps import dmap


def camera(x, z, down=False):
    K = np.array([[32, 0, 16.5], [0, 32, 12.5], [0, 0, 1]], 'f')
    C = np.array([x, 0., 0.], 'f')
    return visual.Camera('roof.png', K, np.diag([1, -1, -1] if down else [1, 1, 1]).astype('f'),
                         C, np.full((24, 32), z, dtype='f'), np.zeros((3, 24, 32), 'f'))


class VisualTests(unittest.TestCase):
    def test_photometric_weights_preserve_missing_pixels_and_sensor_rgb(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            view = dict(file="a.bin", width=64, height=32, count=1)
            q = np.zeros((32, 64), dtype="<f4")
            q[12, 10] = .5
            q.tofile(root / "a.bin")
            values = np.asarray(visual.sheet_weights(root, view, (64, 32)))
            self.assertEqual(values[12, 10], 255)
            self.assertTrue(64 <= values[12, 60] < values[12, 15] < 255)
            self.assertEqual(visual.sheet_weights(root, None, (6, 3)).getextrema(), (64, 64))
            for bad in (dict(count=0), dict(file="../a.bin"), dict(file="D:\\a.bin")):
                with self.assertRaises(ValueError):
                    visual.sheet_weights(root, dict(view, **bad), (64, 32))

    def test_extent_limit_uses_seed_units_and_only_affects_outliers(self):
        dtype = [(f"scale_{k}", "<f4") for k in range(3)]
        for unit in [1., .01]:
            with self.subTest(unit=unit):
                seeds = np.full(100, np.log(.2*unit), dtype=dtype)
                scales = np.array([(.25, .83, .01), (.5, 166., .07)])*unit
                v = np.array([tuple(r) for r in np.log(scales)], dtype=dtype)
                report = visual.limit_extents(v, seeds)
                self.assertEqual(report["limited"], 1)
                self.assertAlmostEqual(report["maxRadius"], 3.2*unit, places=5)
                actual = np.exp(np.column_stack([v[k] for k in v.dtype.names]))
                np.testing.assert_allclose(actual, np.minimum(scales, 3.2*unit), rtol=1.e-5)
                self.assertEqual(visual.limit_extents(v, seeds)["limited"], 0)

    def test_two_independent_views_required(self):
        point = np.array([[0, 0, 8]], 'f')
        origin = camera(0., 8)
        for other in (camera(0., 8), camera(.001, 8), camera(12, 8), camera(1, 0),
                      camera(1, np.nan), camera(1, 7.8)):
            self.assertFalse(visual.supported(point, origin, [origin, other])[0])
        pair = [origin, camera(1, 8.03)]
        self.assertTrue(visual.supported(point, origin, pair)[0])
        self.assertTrue(visual.supported(point, origin, pair + [camera(-1, 6)])[0])
        self.assertFalse(visual.supported(point, origin, pair + [camera(-1, 9)])[0])

    def test_peripheral_seed_cannot_enter_an_observed_ray_in_front(self):
        source = camera(0, 8)
        pts = np.array([[0, 0, 7], [0, 0, 8], [0, 0, 10], [20, 0, 8]], 'f')
        result = visual._outside_observations(pts, source, [source, camera(1, 8)])
        self.assertEqual(result.tolist(), [False, False, True, True])

    def test_missing_elevation_only_applies_to_downward_gaps(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            (source/'images').mkdir()
            Image.new('RGB', (32, 24), (20, 30, 40)).save(source/'images/roof.png')
            # Cover the entire left half, including its outermost row/column.
            y, x = np.mgrid[-11:13, -16:0]
            xyz = np.column_stack((x.ravel()/4, y.ravel()/4, np.full(x.size, -8))).astype('f')
            up = camera(0, 0)
            self.assertEqual(list(visual._periphery(source, [up], -xyz, 2)), [])
            down = camera(0, 0, True)
            rows = list(visual._periphery(source, [down], xyz, 2))[0]
            self.assertGreater(len(rows), 0)
            self.assertTrue((rows[:, 0] > 0).all())
            np.testing.assert_allclose(rows[:, 2], -8, atol=1e-4)
            self.assertTrue((rows[:, 7] == 0).all())
            self.assertTrue((rows[:, 9:] == [20, 30, 40]).all())

    def test_new_dataset_preserves_cameras_rgb_and_measurement_inputs(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            source = work/'dataset'
            dest = work/'visual'
            sparse = source/'sparse'
            sparse.mkdir(parents=True)
            (sparse/'cameras.txt').write_text('1 PINHOLE 32 24 32 32 16.5 12.5\n')
            (sparse/'points3D.txt').touch()
            names = [f'组{i}/屋顶.jpg' for i in range(3)]
            rows = []
            for i, name in enumerate(names):
                rows.append(f'{i+1} 1 0 0 0 {-i} 0 0 1 {name}\n\n')
                img = source/'images'/name
                img.parent.mkdir(parents=True)
                Image.new('RGB',(32,24),(20+i,90,100)).save(img)
                dmap(work,i)
            (sparse/'images.txt').write_text(''.join(rows), encoding='utf-8')
            openmvs_maps.convert(work)
            (source/'stereo/fusion.cfg').write_text('\n'.join(names), encoding='utf-8')
            geo = runpy.run_path(str(visual.GEOMETRY))
            sample = np.array([[0,0,8,0,0,-1,.25,3,0,20,90,100]],'<f4')
            sample[0,:9].tofile(work/'surface.bin')
            v, _ = geo['_splats'](sample)
            PlyData([PlyElement.describe(v,'vertex')]).write(source/'init.ply')
            stats = visual.build(source, dest, 70, 20)
            self.assertEqual(stats['core'], 1)
            self.assertGreater(stats['added'], 0)
            self.assertLessEqual(stats['total'], 90)
            self.assertEqual(len(PlyData.read(dest/'init.ply')['vertex']), stats['total'])
            self.assertEqual(len(PlyData.read(source/'init.ply')['vertex']), 1)
            geometry = np.fromfile(work/'surface.bin', '<f4').reshape(-1,9)
            self.assertEqual(geometry.shape,(1,9))
            self.assertEqual(geometry[0,7],3)
            self.assertFalse((dest/'surface.bin').exists())
            model = pycolmap.Reconstruction(dest/'sparse')
            old = pycolmap.Reconstruction(sparse)
            for i, name in enumerate(names):
                self.assertEqual(old.images[i+1].name, name)
                im = model.images[i+1]
                np.testing.assert_allclose(im.projection_center(), [i,0,0])
                with Image.open(dest/'images'/im.name) as saved, Image.open(source/'images'/name) as photo:
                    self.assertEqual(saved.mode,'RGBA')
                    self.assertEqual(saved.getchannel('A').getextrema(),(255,255))
                    np.testing.assert_array_equal(np.asarray(saved)[:,:,:3], np.asarray(photo))


if __name__ == '__main__':
    unittest.main()
