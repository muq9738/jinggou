# Changelog

## v0.4.0

- Redesign desktop workbench and 3D viewports into a **Codex-style 3-pane split command center** (**JingGou Studio**, 景构) with a brand-new 3D stepped monolith sculptural emblem (`icon.svg` / `icon.png` / relief menu-bar template icon): flush collapsible Project → Runs tree sidebar, inset `11px` hairline-bordered workspace frame with aligned `53px` topbar divider, monochrome graphite (dark) & warm alabaster (light) palettes, two-column inline 5-pipeline **Studio** composer with **Workspace Context** panel (Input Preflight with EXIF/GPS summary & 256px thumbnails, live Pipeline Engine Status, Recent Inputs), embedded **3D Viewport** tab (`?embed=1` deduplicated chrome, `postMessage` theme/lang/selection bridge, Inspector Details sync), responsive **Runs** queue (`table-layout: fixed`, container queries, overflow `⋯` menu), dedicated **Engines** tab, **Settings** tab, **Command Palette** (`⌘K` / `?` shortcuts), custom accessible `<select>` popovers and styled checkboxes/radios, loopback **File Browser** (replacing `window.prompt`/`window.confirm`), and native MyGo `OnFileDrop`, built on `mygo v0.11.1` (`TitleBarHiddenInset` + macOS `VibrancyUnderWindow`).
- Achieve 100% trilingual i18n coverage (**Simplified Chinese**, **English**, and **Traditional Chinese**) across backend coded status/error keys (`be.*` in `internal/gaussian/messages.go` & `internal/api`), all 7+ engine rows, viewer measurement & semantic modules, and embedded Cesium / Three.js viewports, enforced by automated coverage tests (`app/tests/i18n_coverage.test.mjs`).
- Close cross-platform third-party dependency gaps across Windows x64, macOS arm64/Intel, and Linux x64: system `PATH` / Homebrew / standard install directory discovery (`internal/hostpath` with `JINGGOU_NO_SYSTEM_TOOLS=1` test isolation), unified `GOOS/GOARCH` download URL table (Brush v0.3.0, COLMAP 4.2.1 incl. nested macOS `COLMAP.app`, OpenMVS v2.4.0, uv 0.13.15), FFmpeg fallback discovery (`internal/videoframes.LocateFFmpeg`), non-CUDA COLMAP SfM capability & OpenMVS auto-select guard, macOS Metal / Linux ROCm device reporting, Brush default ordering on macOS, and source build script `app/scripts/build-texrecon.sh`.
- Add local Apple Silicon → Windows x64 cross-compilation & Wine verification pipeline (`app/scripts/fetch_windows_toolchain.py`, `app/scripts/build_windows_wine.py`, `app/tests/verify_windows_wine.py`) producing verified `jinggou-setup-0.4.0-amd64.exe` alongside macOS `jinggou-0.4.0-arm64.dmg`, paired with lightweight Linux-only unit-test CI (`.github/workflows/ci.yml`).
- Upgrade cinema 3D viewports (`viewer.html` & `preview.html`) with full-bleed canvas, Codex `8px`/`10px` hairline-bordered HUD bars and Semantic Studio drawer, 3 switchable studio backdrops (`Obsidian #111113`, `Twilight #1b1d24`, `Porcelain #f2f2ef` with WebGL `alpha: false` + CSS radial vignette), and real-time surface measurement (`viewer-measure.js`).
- Integrate local photo / drone MP4 **Textured Mesh** (`COLMAP` + `OpenMVS` + `texrecon`/`TextureMesh` + texture sharpness enhancement + independent GeoTIFF orthophoto output — verified end-to-end on macOS arm64 without CUDA) and **3D Gaussian Splatting** (`Brush` Metal / `CUDA gsplat` — verified end-to-end on macOS arm64), plus the modular runtime manager and configurable artifact retention policy.
- Integrate zero-Python native **C++20 / Apple Metal / NVIDIA CUDA 3D Semantic Engine & Studio** (`native/semantic`, `app/internal/api/semantic_routes.go`, `app/web/semantic-viewer.js`) for local building/roof/solar/vegetation/vehicle classification, 3D cut-line splitting, merge/reclassify overrides, clean scene exports, and CSV / GeoJSON / DXF survey ledgers.

## v0.3.0

- Upgrade desktop shell to `mygo v0.11.1` with menu-bar/system-tray residency, sleep & App Nap inhibition while jobs are running, single-instance window focus, remembered window geometry, native job notifications, and rotating logs (`<DataDir>/logs/app.log` + Settings open-logs action).
- Add Mavic 4 Pro `djmd` embedded flight telemetry parsing and attitude/elevation metadata extraction in `app/internal/videoframes`.
- Add photo set triage (`app/internal/photoset`) with EXIF inspection and automatic rejection of hovering photo sets lacking spatial baseline in `photo-params` preparation.
- Unify cross-platform subprocess handling under `app/internal/process` and include native `geometricError` (`extent/25`) and single-root `--rebuild-top` LOD overview fixes.

## v0.2.0

- Add Go/MyGo local desktop workbench and HTTP(S) task server (`app/cmd/osgb-tiles-app`).
- Bundle completely offline Cesium 1.136 faithful viewer (`viewer.html`) and Three.js lightweight previewer (`preview.html`) with smooth parent-child refinement transitions and quality presets.
- Add persistent job queue with cooperative cancel, cross-process pause/resume checkpoints, parallel conversion slots, and built-in local TLS certificate management.
- Add queued drone video frame extraction (with 2× multi-frame super-resolution and DJI SRT/EXIF telemetry) and photo metadata preparation tools.
- Add signed GitHub release updater and packaging scripts for macOS and Windows.

## v0.1.0

- Initial release of the native C++17 OSGB → 3D Tiles 1.1 conversion engine, GeoTIFF 1.1 orthophoto generator, content-addressed checkpoints, and independent WASM/oracle verification test suite.
