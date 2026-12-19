# JingGou v0.4.0 Release Verification Log

Date: 2026-12-19  
Host: macOS arm64 (Apple Silicon), Go `1.27.3`, MyGo `v0.11.1`, Homebrew at `/opt/homebrew`

## Phase 0 — Local Native Build & Package Verification

| Item | Result | Notes |
|------|--------|-------|
| Homebrew deps | PASS | Installed `cmake` 4.5.1, `ninja` 1.13.2, `open-scene-graph` 3.6.5_2, `libexif` 0.6.26 (already present: `libpng` 1.6.59, `libtiff` 4.7.2, `libxml2` 2.15.4, `sqlite` 3.55.0, `onnxruntime` 1.32.0_1) |
| Full build (`python3 app/scripts/build.py --sdk-prefix "$(brew --prefix)"`) | PASS | Built `osgb-tiles` (17.6 MB), `jinggou-semantic` (1.5 MB), `orbit_visibility.dylib` (52.3 KB), bundled `ffmpeg` (47.1 MB), 18 binaries/plugins/libraries; all native & Go tests passed |
| Package artifacts | PASS | `app/dist/darwin-arm64/JingGou.app` (108.6 MB), `app/dist/darwin-arm64/jinggou-0.4.0-arm64.dmg` (32.4 MB), `app/dist/SHA256SUMS` |
| Package verification (`--verify-package app/dist/darwin-arm64`) | PASS | 61 files verified (SHA-256 hashes + Mach-O ad-hoc signature) |
| Updater signing | SKIPPED | `MYGO_UPDATER_PRIVATE_KEY` not set locally; configured via GitHub secret in Release workflow |

## Not Yet Verified (to be updated in later phases)

- Phase 1: Cross-platform third-party discovery & install (macOS Homebrew/PATH, Linux/Windows URLs, FFmpeg fallback, `texrecon` build script)
- Phase 2: 100% trilingual i18n coverage (backend message keys + frontend strings)
- Phase 3: Studio UI overhaul (custom controls, Project→Runs tree, command palette, 2-column Studio, Runs table, Viewport embed + postMessage, file browser + preflight)
- Phase 4: Real MyGo desktop window run & screen capture
- Phase 5: macOS non-CUDA end-to-end reconstruction (Mesh / 3DGS Brush / Semantic)
- Phase 6: GitHub Actions CI/CD workflows
- Unverified platforms on this host: Windows x64 `.exe` / WebView2 / CUDA, Linux desktop / WebKit, macOS Intel (`x86_64`)
