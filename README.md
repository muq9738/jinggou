# JingGou (景构)

**Local-first native C++17 3D photogrammetry engine: fidelity-first OSGB → 3D Tiles 1.1 conversion, GeoTIFF 1.1 orthophoto generation, and verifiable rendering contracts.**

English · [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/license-MIT-27845f)](LICENSE)
[![3D Tiles: 1.1](https://img.shields.io/badge/3D%20Tiles-1.1-3565d4)](native/SPEC.md)
[![Version: v0.3.0](https://img.shields.io/badge/version-v0.3.0-0969da)](VERSION)
[![Cesium: 1.136](https://img.shields.io/badge/Cesium-1.136-6c5ce7)](app/web/vendor/cesium/SOURCE.json)

## Why JingGou?

Most oblique photogrammetry converters silently quantize coordinates, re-encode textures, or drop unreferenced geometry without telling you. **JingGou** starts from a strict engineering contract ([`native/SPEC.md`](native/SPEC.md)):

- **Fidelity-first default path**: Preserves reachable `PagedLOD` hierarchies, vertex attributes, normals, UVs, triangle winding, and original JPEG/PNG texture bytes. Default compression uses lossless Meshopt (`EXT_meshopt_compression`) with double-precision (`Vec3d`) projection and local centering before writing glTF `FLOAT`.
- **Explicit, isolated lossy options**: Draco quantization, KTX2 UASTC/ETC1S textures, far-field top-level LOD rebuilding (`--rebuild-top`), and lightweight streaming preview generation (`--preview`) are opt-in and tracked explicitly in `conversion-report.json`.
- **Full-model GeoTIFF 1.1 orthophoto**: Generates north-up georeferenced GeoTIFF (`orthophoto.tif`, `.tfw`, `.prj`) with Deflate + Predictor 2 lossless compression and automatic BigTIFF support.
- **Content-addressed checkpoints**: Supports cross-process pause/resume without rewriting completed tiles.
- **Independent verification oracle**: Includes native C++ regression suites, independent WASM `MeshoptDecoder` triangle-winding equivalence checks, CGAL Hausdorff LOD error tooling, and fixed-camera Cesium residency benchmarks.

## Quick Start

### Dependencies (macOS)

Requires a C++17 compiler, CMake, Ninja, OpenSceneGraph 3.6, `libtiff`, `libpng`, `libxml2`, `libexif`, and `sqlite3`. CMake automatically fetches pinned PROJ, Draco, and Basis Universal sources on configure.

```bash
brew install openscenegraph libtiff libpng libxml2 libexif sqlite ninja
```

### Build & Run Tests

```bash
cmake -S native -B native/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build native/build -j 4
ctest --test-dir native/build --output-on-failure
```

### Convert OSGB to 3D Tiles 1.1

```bash
./native/build/osgb-tiles /path/to/osgb /path/to/output \
  --threads 4 \
  --geometry meshopt \
  --texture-format original
```

If `metadata.xml` does not specify a spatial reference:

```bash
./native/build/osgb-tiles /path/to/root.osgb /path/to/output \
  --srs 'EPSG:32651' \
  --origin '224107.81419846753,3366639.462932359,-66.472'
```

See [`native/SPEC.md`](native/SPEC.md) and [`native/README.md`](native/README.md) for the full contract, options, and verification methodology.

## Roadmap

- [x] **v0.1**: Native C++17 OSGB → 3D Tiles 1.1 engine, GeoTIFF orthophoto, checkpoints, lightweight `--preview`, and verification oracle suite
- [x] **v0.2**: Local Go/MyGo desktop workbench, HTTP(S) job queue, video frame extraction, and offline Cesium 1.136 / Three.js viewer (`app/`)
- [x] **v0.3**: Workstation desktop polish (tray residency, sleep inhibition, rotating logs) & drone intake pipeline (Mavic 4 Pro `djmd` telemetry, photo set triage & hovering-set rejection)
- [ ] **v0.4**: Interactive 3D surface & ridge measurement tools inside the offline Cesium viewer
- [ ] **v0.5**: Local photo-to-textured-mesh (3D Tiles) reconstruction pipeline (`COLMAP` / `OpenMVS` / `texrecon`) & modular in-app engine manager
- [ ] **v0.6**: Local photo-to-3D Gaussian Splatting (`Brush` / CUDA `gsplat`) with separated Mesh & 3DGS workspaces
- [ ] **v0.7**: Native C++20 / Apple Metal 3D semantic decomposition & lossless glTF feature metadata (`EXT_mesh_features` / `EXT_structural_metadata`)

## License

MIT License. See [LICENSE](LICENSE).
