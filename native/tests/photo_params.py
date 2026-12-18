"""Check that editing a variable-length XMP packet preserves the JPEG scan and POS labels."""
import csv
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

binary = Path(sys.argv[1]).resolve()
fixture = Path(__file__).resolve().parents[2] / 'app/web/vendor/cesium/Assets/Textures/NaturalEarthII/0/0/0.jpg'
base = fixture.read_bytes()
uri = 'http://www.dji.com/drone-dji/1.0/'
packet = f'''<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:drone-dji="{uri}" drone-dji:FlightYawDegree="-12.5" drone-dji:GimbalRollDegree="+3.00"/></rdf:RDF></x:xmpmeta>'''.encode()
header = b'http://ns.adobe.com/xap/1.0/\0'
segment = header + packet
original = base[:2] + b'\xff\xe1' + struct.pack('>H', len(segment) + 2) + segment + base[2:]


def mpf_segment(primary_size, secondary_offset, order='<'):
    endian = b'II' if order == '<' else b'MM'
    directory = endian + struct.pack(order+'HIH', 42, 8, 1) + struct.pack(order+'HHIII', 0xb002, 7, 32, 26, 0)
    entries = struct.pack(order+'IIIHHIIIHH', 0, primary_size, 0, 0, 0, 0, len(base), secondary_offset, 0, 0)
    payload = b'MPF\0' + directory + entries
    return b'\xff\xe2' + struct.pack('>H', len(payload) + 2) + payload


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    source, stage = tmp / '原片', tmp / 'prepared'
    source.mkdir()
    for group in ('A', 'B'):
        (source / group).mkdir()
        (source / group / 'roof,1.jpeg').write_bytes(original)
    for force in (False, True):
        work = stage.with_name(stage.name + str(force))
        work.mkdir()
        cmd = [str(binary), '--photo-params', str(source), str(work), str(work)]
        if force:
            cmd.append('--force-gimbal')
        subprocess.run(cmd, check=True)
        report = json.loads((work / 'uav-report.json').read_text('utf-8'))
        assert report['summary']['compensated'] == (2 if force else 0)
        with (work / 'POS_residual_of_camera.csv').open(encoding='utf-8', newline='') as file:
            rows = list(csv.reader(file))
        assert len(rows) == 4 and all(len(row) == 15 for row in rows[1:])
        for row, metadata in zip(rows[2:], report['files']):
            photo = Path(metadata['outputPath'])
            assert str(photo) == row[0] and (source / metadata['relativePath']).read_bytes() == original
            data = photo.read_bytes()
            if not force:
                assert data == original
                continue
            end = 4 + int.from_bytes(data[4:6], 'big')
            assert data[end:] == base[2:]
            tree = ET.fromstring(data[6 + len(header):end])
            attrs = next(tree.iter('{http://www.w3.org/1999/02/22-rdf-syntax-ns#}Description')).attrib
            assert [float(attrs[f'{{{uri}}}Gimbal{axis}Degree']) for axis in ('Pitch', 'Roll', 'Yaw')] == [-90, 3, -12.5]
            assert list(map(float, row[11:14])) == [-90, 3, -12.5]

    # Reproduce the split DJI packet with its unmarked 8 KiB reservation before MPF.
    folder, dest = tmp / 'split-packet', tmp / 'out-split'
    folder.mkdir()
    dest.mkdir()
    exif = b'Exif\0\0' + packet[:120]
    trailer = b'<?xpacket end="w"?>\n'
    remainder = packet[120:].ljust(8192 - len(trailer)) + trailer
    tail = b'\xff\xe2\x00\x06MPF\0' + base[2:]
    prefix = base[:2] + b'\xff\xe1' + struct.pack('>H', len(exif) + 2) + exif
    split = folder / 'split.jpg'
    split.write_bytes(prefix + remainder + tail)
    subprocess.run([str(binary), '--photo-params', str(folder), str(dest), str(dest), '--force-gimbal'], check=True)
    data = (dest / 'photos/split.jpg').read_bytes()
    assert data[:len(prefix)] == prefix and data[len(prefix) + 8192:] == tail
    restored = data[len(prefix):len(prefix) + 8192]
    assert restored.startswith(b'\xff\xe1' + struct.pack('>H', 8190) + header)
    attrs = next(ET.fromstring(restored[4 + len(header):]).iter('{http://www.w3.org/1999/02/22-rdf-syntax-ns#}Description')).attrib
    assert float(attrs[f'{{{uri}}}GimbalYawDegree']) == -12.5
    split.write_bytes(prefix + remainder[:-1] + b'?' + tail)
    invalid = tmp / 'out-invalid'
    invalid.mkdir()
    failed = subprocess.run([str(binary), '--photo-params', str(folder), str(invalid), str(invalid)], capture_output=True)
    reason = failed.stderr.decode('utf-8')
    assert failed.returncode and '第 1/1 张「split.jpg」解析照片元数据失败：JPEG 段头无效' in reason

    # DJI_0045 and its batch contain edited, split XMP and a stale primary-image size.
    cases = [(1, True, '<', 0), (2, True, '>', 0), (-1, True, '<', 0), (2, False, '<', 0), (1, True, '<', 1)]
    for delta, stale, order, offset_error in cases:
        span = 8192 + delta
        rest = packet[120:].ljust(span - len(trailer)) + trailer
        mp_at = len(prefix) + span
        first_size = mp_at + len(mpf_segment(0, 0)) + len(base) - 2
        secondary_offset = first_size - (mp_at + 8)
        mpf = mpf_segment(first_size - delta if stale else first_size, secondary_offset + offset_error, order)
        scans = base[2:] + base
        source_bytes = prefix + rest + mpf + scans
        split.write_bytes(source_bytes)
        out = tmp / f'variable-slot-{delta}-{stale}-{offset_error}'
        out.mkdir()
        result = subprocess.run([str(binary), '--photo-params', str(folder), str(out), str(out), '--force-gimbal'], capture_output=True)
        if offset_error:
            # A secondary offset into the middle of a JPEG cannot establish the primary boundary.
            assert result.returncode and 'MPO 主图结束位置与附图索引不符' in result.stderr.decode('utf-8')
            continue
        result.check_returncode()
        output = (out / 'photos/split.jpg').read_bytes()
        assert split.read_bytes() == source_bytes and output[:len(prefix)] == prefix
        restored = output[len(prefix):mp_at]
        assert restored.startswith(b'\xff\xe1' + struct.pack('>H', span - 2) + header)
        attrs = next(ET.fromstring(restored[4 + len(header):]).iter('{http://www.w3.org/1999/02/22-rdf-syntax-ns#}Description')).attrib
        assert float(attrs[f'{{{uri}}}GimbalYawDegree']) == -12.5
        expected_mpf = mpf_segment(first_size, secondary_offset, order)
        assert output[mp_at:] == expected_mpf + scans
        assert output[first_size:] == base

    # Exercise both orders of MPF and XMP. The second JPEG must remain addressable.
    for mpf_first in (True, False):
        folder = tmp / f'mpo-{mpf_first}'
        dest = tmp / f'out-{mpf_first}'
        folder.mkdir()
        dest.mkdir()
        xmp = original[2:len(original) - len(base) + 2]
        mp_length = len(mpf_segment(0, 0))
        first_length = len(base) + len(xmp) + mp_length
        mp_header = 10 if mpf_first else 10 + len(xmp)
        mpf = mpf_segment(first_length, first_length - mp_header)
        picture = base[:2] + (mpf + xmp if mpf_first else xmp + mpf) + base[2:] + base
        (folder / 'pair.mpo').write_bytes(picture)
        subprocess.run([str(binary), '--photo-params', str(folder), str(dest), str(dest), '--force-gimbal'], check=True)
        output = (dest / 'photos/pair.mpo').read_bytes()
        header_at = output.index(b'MPF\0') + 4
        first_size = struct.unpack_from('<I', output, header_at + 26 + 4)[0]
        second_offset = struct.unpack_from('<I', output, header_at + 26 + 16 + 8)[0]
        assert first_size > first_length and first_size == header_at + second_offset
        assert output[first_size:] == base
