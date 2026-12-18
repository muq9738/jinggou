# Changelog

## v0.2.0

- Add Go/MyGo local desktop workbench and HTTP(S) task server (`app/cmd/osgb-tiles-app`).
- Bundle completely offline Cesium 1.136 faithful viewer (`viewer.html`) and Three.js lightweight previewer (`preview.html`) with smooth parent-child refinement transitions and quality presets.
- Add persistent job queue with cooperative cancel, cross-process pause/resume checkpoints, parallel conversion slots, and built-in local TLS certificate management.
- Add queued drone video frame extraction (with 2× multi-frame super-resolution and DJI SRT/EXIF telemetry) and photo metadata preparation tools.
- Add signed GitHub release updater and packaging scripts for macOS and Windows.

## v0.1.0

- Initial release of the native C++17 OSGB → 3D Tiles 1.1 conversion engine, GeoTIFF 1.1 orthophoto generator, content-addressed checkpoints, and independent WASM/oracle verification test suite.
