# JingGou (景构)

**Local-first native C++17 3D photogrammetry engine: fidelity-first OSGB → 3D Tiles 1.1 conversion, GeoTIFF 1.1 orthophoto generation, and verifiable rendering contracts.**

English · [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/license-MIT-27845f)](LICENSE)
[![3D Tiles: 1.1](https://img.shields.io/badge/3D%20Tiles-1.1-3565d4)](native/SPEC.md)
[![Version: v0.4.0](https://img.shields.io/badge/version-v0.4.0-0969da)](VERSION)
[![Cesium: 1.136](https://img.shields.io/badge/Cesium-1.136-6c5ce7)](app/web/vendor/cesium/SOURCE.json)

## Why JingGou?

Most oblique photogrammetry converters silently quantize coordinates, re-encode textures, or drop unreferenced geometry without telling you. **JingGou** starts from a strict engineering contract ([`native/SPEC.md`](native/SPEC.md)):

- **Fidelity-first default path**: Preserves reachable `PagedLOD` hierarchies, vertex attributes, normals, UVs, triangle winding, and original JPEG/PNG texture bytes. Default compression uses lossless Meshopt (`EXT_meshopt_compression`) with double-precision (`Vec3d`) projection and local centering before writing glTF `FLOAT`.
- **Explicit, isolated lossy options**: Draco quantization, KTX2 UASTC/ETC1S textures, far-field top-level LOD rebuilding (`--rebuild-top`), and lightweight streaming preview generation (`--preview`) are opt-in and tracked explicitly in `conversion-report.json`.
- **Full-model GeoTIFF 1.1 orthophoto**: Generates north-up georeferenced GeoTIFF (`orthophoto.tif`, `.tfw`, `.prj`) with Deflate + Predictor 2 lossless compression and automatic BigTIFF support.
- **Content-addressed checkpoints**: Supports cross-process pause/resume without rewriting completed tiles.
- **Independent verification oracle**: Includes native C++ regression suites, independent WASM `MeshoptDecoder` triangle-winding equivalence checks, CGAL Hausdorff LOD error tooling, and fixed-camera Cesium residency benchmarks.
- **JingGou Studio Desktop & Viewports (`app/`)**: Codex-style 3-pane split command center with a 3D stepped monolith sculptural emblem (`mygo v0.11.1` `TitleBarHiddenInset` + vibrancy, dark graphite / light alabaster / system themes), live **Simplified Chinese / English / Traditional Chinese** switching, flush collapsible task/scene sidebar, inline 5-pipeline Studio composer, embedded Cesium/Three.js 3D Viewport tab with 3 studio backdrops and metric surface measurement, right-hand live Inspector split-pane, local **Textured Mesh** (`COLMAP`/`OpenMVS`/`texrecon`), **3D Gaussian Splatting** (`Brush`/`CUDA gsplat`), and the zero-Python **C++20 / Apple Metal / NVIDIA CUDA 3D Semantic Studio**.

## Quick Start

### Dependencies (macOS)

Requires a C++17 compiler, CMake, Ninja, OpenSceneGraph 3.6, `libtiff`, `libpng`, `libxml2`, `libexif`, and `sqlite3`. CMake automatically fetches pinned PROJ, Draco, and Basis Universal sources on configure.

```bash
brew install open-scene-graph libtiff libpng libxml2 libexif sqlite cmake ninja
```

### Cross-Platform Runtime Dependency Matrix

JingGou checks `JINGGOU_*` environment variables, user settings, managed runtime dir, bundled `bin/`, and finally **system `PATH` / Homebrew / standard install directories** (with `JINGGOU_NO_SYSTEM_TOOLS=1` available to disable system probing in CI/tests).

| Component | Windows x64 | macOS arm64 (Apple Silicon) | macOS Intel (x64) | Linux x64 |
|---|---|---|---|---|
| **COLMAP** (SfM / CUDA PatchMatch) | Auto-download `4.2.1` CUDA zip + PATH | Auto-download `4.2.1` (`COLMAP.app`) + `brew install colmap` (SfM only, no CUDA) | PATH / `brew install colmap` (no official zip) | PATH / `sudo apt install colmap` (no official zip) |
| **OpenMVS** (dense mesh) | Auto-download `v2.4.0` CUDA `.7z` (falls back to `.zip`) + PATH | Auto-download `v2.4.0` zip + PATH | Manual import / source build | Auto-download `v2.4.0` Ubuntu zip + PATH |
| **texrecon** (BSD-3 texturing) | Manual import / PATH (fallback: OpenMVS `TextureMesh`) | `bash app/scripts/build-texrecon.sh` / PATH (fallback: `TextureMesh`) | `bash app/scripts/build-texrecon.sh` / PATH | `bash app/scripts/build-texrecon.sh` / PATH |
| **Brush** (3DGS via wgpu/Metal/Vulkan) | Auto-download `v0.3.0` zip + PATH | Auto-download `v0.3.0` tar.xz + PATH (**default on macOS**) | Manual import / source build | Auto-download `v0.3.0` tar.xz + PATH |
| **CUDA / gsplat** | Optional PyTorch `cu124` + `gsplat` (NVIDIA GPU) | Not applicable (use Brush Metal) | Not applicable (use Brush) | Optional PyTorch `cu124` + `gsplat` when `nvidia-smi` is present (ROCm not supported by gsplat) |
| **uv** (portable Python manager) | Auto-download `0.13.15` zip | Auto-download `0.13.15` tar.gz | Auto-download `0.13.15` tar.gz | Auto-download `0.13.15` tar.gz |
| **FFmpeg** (video extraction) | Bundled + PATH (`winget install Gyan.FFmpeg`) | Bundled + PATH (`brew install ffmpeg`) | Bundled + PATH (`brew install ffmpeg`) | Bundled + PATH (`sudo apt install ffmpeg`) |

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
- [x] **v0.4 — JingGou Studio Flagship**:
  - Codex-style 3-pane split command center + 3D sculptural emblem + `TitleBarHiddenInset` / `VibrancyUnderWindow` shell + custom controls, Project → Runs sidebar tree, Command Palette (`⌘K`), two-column Studio with Workspace Context / EXIF Preflight, loopback File Browser, and 100% trilingual (`zh-CN` / `en` / `zh-TW`) backend & frontend i18n
  - Interactive 3D surface measurement (`viewer-measure.js`) + deduplicated embedded 3D viewports (`?embed=1` + `postMessage` bridge, `Obsidian` / `Twilight` / `Porcelain` studio backdrops)
  - Cross-platform local photo/MP4 **Textured Mesh** (`COLMAP` / `OpenMVS` / `texrecon` / `TextureMesh`) + **3D Gaussian Splatting** (`Brush` Metal/Vulkan / CUDA `gsplat`) + system `PATH`/Homebrew auto-discovery + local macOS DMG & Windows x64 (`llvm-mingw`/NSIS/Wine) installer verification + lightweight Linux unit-test CI (see [`docs/release-verification-v0.4.0.md`](docs/release-verification-v0.4.0.md))
  - Zero-Python native **C++20 / Metal / CUDA 3D Semantic Engine & Studio** ([`docs/semantic-assets.md`](docs/semantic-assets.md)) with lossless semantic glTF / 3D Tiles 1.1, 3D cut-line splitting, and CSV / GeoJSON / DXF survey exports

## License

MIT License. See [LICENSE](LICENSE).
