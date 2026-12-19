# Changelog

## v0.4.0

- Redesign desktop workbench and 3D viewports into a **Codex-style 3-pane split command center** (**JingGou Studio**, 景构) with a brand-new 3D stepped monolith sculptural emblem (`icon.svg` / `icon.png` / relief menu-bar template icon): flush collapsible left thread & scene sidebar, inset `11px` hairline-bordered main workspace frame with aligned `53px` topbar divider, monochrome graphite (dark) & warm alabaster (light) palettes, inline 5-pipeline Studio composer (zero creation modals), embedded **3D Viewport** tab, **Runs** queue, dedicated **Engines** tab (7 components), **Settings** tab, and right-hand collapsible live **Inspector** (`Overview` / `Console` / `Artifacts`), built on `mygo v0.11.1` (`TitleBarHiddenInset` + macOS `VibrancyUnderWindow`).
- Add full trilingual UI support (**Simplified Chinese**, **English**, and **Traditional Chinese**) synced across the workbench, all 7 engine rows, and embedded Cesium / Three.js 3D viewports (`app/web/i18n.js`).
- Upgrade cinema 3D viewports (`viewer.html` & `preview.html`) with full-bleed canvas, Codex `8px`/`10px` hairline-bordered HUD bars and Semantic Studio drawer, 3 switchable studio backdrops (`Obsidian #111113`, `Twilight #1b1d24`, `Porcelain #f2f2ef` with WebGL `alpha: false` + CSS radial vignette), and real-time surface measurement (`viewer-measure.js`).
- Integrate local photo / drone MP4 **Textured Mesh** (`COLMAP` + `OpenMVS` + `texrecon` + texture sharpness enhancement + independent GeoTIFF orthophoto output) and **3D Gaussian Splatting** (`Brush` / `CUDA gsplat`), plus the 7-component modular runtime manager and configurable artifact retention policy.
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
