"""Verify standalone orthophotos with GDAL, independently of the writer and report."""
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


cli, fixture, gdalinfo, gdallocationinfo, gdalsrsinfo = sys.argv[1:]


def geokeys(path):
    with path.open('rb') as stream:
        endian = {b'II': '<', b'MM': '>'}[stream.read(2)]
        version, directory = struct.unpack(endian + 'HI', stream.read(6))
        assert version == 42  # The small fixtures use classic TIFF.
        stream.seek(directory)
        count, = struct.unpack(endian + 'H', stream.read(2))
        for _ in range(count):
            tag, kind, length, offset = struct.unpack(endian + 'HHII', stream.read(12))
            if tag == 34735:
                assert kind == 3
                stream.seek(offset)
                return struct.unpack(endian + str(length) + 'H', stream.read(length * 2))
        return ()


with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    source = root / 'triangle.osgb'
    subprocess.run([fixture, '--write-triangle', source], check=True)
    invalid = subprocess.run([cli, source, root / 'invalid', '--ortho-resolution', '0.05xyz'], capture_output=True)
    assert invalid.returncode != 0 and b'ortho-resolution' in invalid.stderr
    tiled_source = root / 'tiled.osgb'
    subprocess.run([fixture, '--write-tiled-triangle', tiled_source], check=True)
    tiled_out = root / 'tiled'
    subprocess.run([cli, tiled_source, tiled_out, '--srs', 'LOCAL'], check=True, stdout=subprocess.DEVNULL)
    tiled = json.loads(subprocess.check_output([gdalinfo, '-json', '-checksum', tiled_out / 'orthophoto/orthophoto.tif']))
    assert tiled['size'] == [400, 400]
    assert all(b['block'] == [256, 256] and b['checksum'] > 0 for b in tiled['bands'])
    cases = [
        ('EPSG:32651', '224107,3366639,42', 32651, (224107, 3366640), 0.02, []),
        ('EPSG:32651', '224107,3366639,42', 32651, (224107, 3366640), 0.05, ['--ortho-resolution', '0.05']),
        ('ENU:0,123,0', '0,0,0', 32651, (500000, 1), 0.02, []),
        ('ENU:-33,151', '0,0,0', 32756, None, 0.02, []),
        ('ENU:89,10', '0,0,0', 5041, None, 0.02, []),
        ('LOCAL', '0,0,0', None, (0, 1), 0.02, []),
    ]
    for index, (srs, origin, epsg, control, expected_res, extra_args) in enumerate(cases):
        out = root / str(index)
        subprocess.run([cli, source, out, '--srs', srs, '--origin', origin, *extra_args], check=True, stdout=subprocess.DEVNULL)
        report = json.loads((out / 'conversion-report.json').read_text(encoding='utf-8'))['orthophoto']
        path = root / f'standalone-{index}.tif'
        raster, world, prj = (out / report[key] for key in ('uri', 'worldFileUri', 'projectionUri'))
        assert [p.relative_to(out).as_posix() for p in (raster, world, prj)] == [
            f'orthophoto/orthophoto.{ext}' for ext in ('tif', 'tfw', 'prj')]
        assert set(raster.parent.iterdir()) == {raster, world, prj}
        shutil.copyfile(raster, path)
        info = json.loads(subprocess.check_output([gdalinfo, '-json', path]))
        assert info['driverShortName'] == 'GTiff'
        assert info['metadata']['IMAGE_STRUCTURE']['COMPRESSION'] == 'DEFLATE'
        assert info['metadata']['IMAGE_STRUCTURE']['PREDICTOR'] == '2'
        if report['width'] >= 256 and report['height'] >= 256:
            assert info['bands'][0]['block'] == [256, 256]
        assert info['size'] == [report['width'], report['height']]
        assert [b['colorInterpretation'] for b in info['bands']] == ['Red', 'Green', 'Blue', 'Alpha']
        west, xstep, xrot, north, yrot, ystep = info['geoTransform']
        assert (xstep, xrot, yrot, ystep) == (expected_res, 0, 0, -expected_res)
        assert math.dist(report['upperLeftEdge'], (west, north)) < 1e-7, (srs, west, north)
        external = json.loads(subprocess.check_output([gdalinfo, '-json', '-oo', 'GEOREF_SOURCES=WORLDFILE', raster]))
        assert math.dist(external['geoTransform'], info['geoTransform']) < 1e-8
        coeffs = list(map(float, world.read_text(encoding='ascii').splitlines()))
        assert len(coeffs) == 6 and coeffs[:4] == [expected_res, 0, 0, -expected_res]
        assert math.dist(coeffs[4:], (west + expected_res / 2, north - expected_res / 2)) < 1e-8
        crs = json.loads(subprocess.check_output([gdalsrsinfo, '-o', 'PROJJSON', prj]))
        if epsg:
            assert crs['id'] == {'authority': 'EPSG', 'code': epsg}
        else:
            assert crs['type'] == 'EngineeringCRS' and 'id' not in crs
            assert [a['unit'] for a in crs['coordinate_system']['axis']] == ['metre', 'metre']
        keys = geokeys(path)
        if epsg:
            assert keys == (1, 1, 1, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg)
            assert info['coordinateSystem']['wkt'].rstrip().endswith(f'ID["EPSG",{epsg}]]')
            assert info['metadata']['']['AREA_OR_POINT'] == 'Area'
            assert report['crs'] == f'EPSG:{epsg}'
        else:
            assert keys == (1, 1, 1, 4, 1024, 0, 1, 32767, 1025, 0, 1, 1,
                            1026, 34737, 17, 0, 3076, 0, 1, 9001)
            local = json.loads(subprocess.check_output([gdalsrsinfo, '-o', 'PROJJSON', path]))
            assert local['type'] == 'EngineeringCRS' and local['name'] == 'Model-local grid'
            assert all(axis['unit'] == 'metre' for axis in local['coordinate_system']['axis'])
            assert report['crs'] == 'LOCAL'
        if control:
            x, y = control
            assert math.hypot(west - x, north - y) < 0.001, (srs, west, north)
            for dx, dy, alpha in [(0.2, -0.8, 255), (0.8, -0.2, 0)]:
                actual = subprocess.check_output([gdallocationinfo, '-geoloc', '-valonly', '-b', '4', path,
                                                  str(x + dx), str(y + dy)])
                assert int(actual) == alpha, (srs, actual)
