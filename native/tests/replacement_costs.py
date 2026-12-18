#!/usr/bin/env python3
"""统计转换器内联 REPLACE 树中，每个父块切换到下一批可绘制子块的完整成本。"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import struct
from urllib.parse import unquote, urlsplit


def local_file(base, uri):
    url = urlsplit(uri)
    if url.scheme or url.netloc or not url.path:
        raise ValueError(f'需要本地文件 URI: {uri}')
    return (base / unquote(url.path)).resolve()


def glb_metrics(path):
    with path.open('rb') as stream:
        magic, version, size, length, kind = struct.unpack('<4sIII4s', stream.read(20))
        if (magic, version, size, kind) != (b'glTF', 2, path.stat().st_size, b'JSON'):
            raise ValueError(f'无效的 GLB 2.0 文件: {path}')
        gltf = json.loads(stream.read(length))
    triangles = primitives = 0
    # 本转换器产出的每个 mesh 实例都在场景中绘制一次。
    for node in gltf['nodes']:
        if 'mesh' not in node:
            continue
        for primitive in gltf['meshes'][node['mesh']]['primitives']:
            if primitive.get('mode', 4) != 4:
                raise ValueError(f'需要三角形 primitive: {path}')
            accessor = primitive.get('indices', primitive['attributes']['POSITION'])
            triangles += gltf['accessors'][accessor]['count'] // 3
            primitives += 1
    textures = {local_file(path.parent, img['uri']) for img in gltf.get('images', [])
                if 'uri' in img and not img['uri'].startswith('data:')}
    return triangles, primitives, textures


def replacement_costs(entry):
    rows = []
    metrics = lru_cache(maxsize=None)(glb_metrics)

    def summarize(tiles):
        glbs, textures = set(), set()
        triangles = primitives = 0
        for tile in tiles:
            path = local_file(entry.parent, tile['content']['uri'])
            faces, batches, images = metrics(path)
            triangles += faces
            primitives += batches
            glbs.add(path)
            textures.update(images)
        glb_bytes = sum(p.stat().st_size for p in glbs)
        image_bytes = sum(p.stat().st_size for p in textures)
        return {'triangles': triangles, 'primitives': primitives, 'glbBytes': glb_bytes,
                'externalTextureBytes': image_bytes, 'externalTextures': len(textures),
                'totalBytes': glb_bytes + image_bytes, 'files': len(glbs) + len(textures),
                'tiles': [{'uri': t['content']['uri'], 'geometricError': t['geometricError']} for t in tiles]}

    def visit(tile):
        if tile.get('refine', 'REPLACE') != 'REPLACE' or 'contents' in tile or 'implicitTiling' in tile:
            raise ValueError('需要转换器生成的单内容显式 REPLACE 树')
        frontier = [item for child in tile.get('children', []) for item in visit(child)]
        if 'content' not in tile:
            return frontier
        if frontier:
            rows.append({'parent': summarize([tile]), 'children': summarize(frontier)})
        return [tile]

    visit(json.loads(entry.read_bytes())['root'])
    return sorted(rows, key=lambda row: row['children']['totalBytes'], reverse=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('entry', type=Path)
    args = parser.parse_args()
    print(json.dumps(replacement_costs(args.entry), ensure_ascii=False, indent=2))
