# JingGou v0.4.0 Release Verification Log

Date: 2026-12-19  
Host: macOS arm64 (Apple Silicon M4 Max), Go `1.27.3`, MyGo `v0.11.1`, Homebrew at `/opt/homebrew`

## Phase 0 — Local Native Build & macOS Package Verification

| Item | Result | Notes |
|------|--------|-------|
| Homebrew deps | PASS | `cmake`, `ninja`, `open-scene-graph` 3.6.5_2, `libexif` 0.6.26, `libpng`, `libtiff`, `libxml2`, `sqlite`, `onnxruntime` 1.32.0_1, `llvm`, `makensis` 3.13 |
| Full macOS build (`python3 app/scripts/build.py --sdk-prefix "$(brew --prefix)"`) | PASS | Built `osgb-tiles`, `jinggou-semantic`, `orbit_visibility.dylib`, bundled `ffmpeg`, 18 binaries/plugins/libraries; all 22 native CTests and all 17 Go packages passed |
| macOS package artifacts | PASS | `app/dist/darwin-arm64/JingGou.app` (108.9 MB), `app/dist/v0.4.0/jinggou-0.4.0-arm64.dmg` (32.2 MB), `app/dist/v0.4.0/SHA256SUMS` |
| Package verification (`--verify-package app/dist/darwin-arm64`) | PASS | 61 files verified (SHA-256 hashes + Mach-O ad-hoc signature) |
| Updater signing | SKIPPED | `MYGO_UPDATER_PRIVATE_KEY` not set locally; set it locally when publishing signed updates |

## Phase 1 — Cross-Platform Third-Party Discovery & Install

| Item | Result | Notes |
|------|--------|-------|
| `internal/hostpath` | PASS | Scans `PATH` + platform dirs (`/opt/homebrew/bin`, `/usr/local/bin`, `/opt/local/bin`, Linux `/usr/bin`/`/snap/bin`/`~/.local/bin`, Windows `ProgramFiles`/`choco`/`scoop`/`WinGet`). `TestFindUsesPATHBeforeExtraDirs`, `TestFindUsesExtraDirsAndRequiresExecutable`, `TestFindInSubdir` clear `JINGGOU_NO_SYSTEM_TOOLS`; added `TestFindRespectsNoSystemToolsEnv`. Verified full Go suite passes under both default env and `JINGGOU_NO_SYSTEM_TOOLS=1`. |
| `internal/videoframes.LocateFFmpeg` | PASS | Priority: `JINGGOU_FFMPEG` → bundled `binDir` → system PATH/Homebrew (`hostpath.Find`). Wired into `cmd/osgb-tiles-app/main.go` and `RuntimeStatus.ffmpeg`. |
| Download URL table (`manager.go`) | PASS | Official release URLs configured for Brush v0.3.0 (win/mac-arm64/linux-x64), COLMAP 4.2.1 (win-cuda/mac-arm64), OpenMVS v2.4.0 (win-cuda/mac-arm64/linux-x64), uv 0.13.15 (all 6 targets). Note: target-platform download/extraction was executed on macOS arm64; Windows/Linux online downloads remain to be verified on native hosts. |
| Raw install error preservation (`manager.go`, `gaussian-runtime.js`) | PASS | Non-`CodedError` failures keep concrete `err.Error()` with empty `ErrorKey` so UI renders `"安装失败：<detail>"` instead of masking with generic `be.task.failed`. Verified via `TestRuntimeManagerInstallFailurePreservesRawError` (HTTP 404 & corrupt zip) and Node i18n test. |
| `openmvs.go` auto-select guard | PASS | Guarded `mvsColmapCUDA` auto-branch with `runtime.GOOS != "darwin"` and `colmapHasCUDA(ctx, exe)`. |
| Darwin CUDA status & engine order | PASS | `inspectCUDA` marks `notApplicable: true, device: "metal"` when no CUDA GPU on macOS; `/api/config` returns `platform`; Studio puts `brush` first on darwin. |
| `app/scripts/build-texrecon.sh` | FAIL (upstream) | Upstream `elibs/mve` Makefile hardcodes `-msse2 -msse3 -msse4 -mpopcnt`, which AppleClang rejects on `arm64-apple-darwin`. Script kept for x64 macOS/Linux; Mesh pipeline falls back to OpenMVS `TextureMesh` when `texrecon` is absent. |

## Phase 2 — Trilingual i18n Coverage (Backend Keys + Frontend)

| Item | Result | Notes |
|------|--------|-------|
| Backend message keys | PASS | `internal/gaussian/messages.go` (`MsgArgs`, `CodedError`, `ExtractCodedError`), `api/server.go` (`writeCodedError`/`writeKeyedError`/`writeKeyedErrorArgs`), `api/fsbrowse.go` (`be.fs.*`), `api/gaussian_runtime.go`, `api/semantic_routes.go`. |
| Homebrew COLMAP 4.2.1 finding | FIXED | `colmapHasCUDA` rejects both `"without CUDA"` and `"without GPU support"` (case-insensitive); covered by `TestColmapHasCUDA`. |
| Frontend trilingual coverage | PASS | Full `zh-CN`, `en`, and `zh-TW` dictionaries in `app/web/i18n.js`, including all `<option>`, `<label>`, advanced runtime settings, dialog chrome, and `aria-label`/`title`/`placeholder` attributes across `index.html`, `viewer.html`, and `preview.html`. |
| Automated i18n gate (`app/tests/i18n_coverage.test.mjs`) | PASS | 8/8 checks passing (key parity, no CJK in EN, all Go `be.*` keys present, no hardcoded CJK in JS/HTML, all HTML `data-i18n*` keys present in all 3 locales, no untranslated visible HTML labels/options/aria-labels, raw error passthrough in `tBackend`). Total Node suite: **19/19 passed**. |

## Phase 3 — Studio UI, Preflight & Viewport Linkage

| Item | Result | Notes |
|------|--------|-------|
| Custom controls (`controls.js`) | PASS | Accessible `<select>` popovers with programmatic `value`/`selectedIndex` descriptors + `MutationObserver`, plus pure CSS checkboxes/radios. |
| Loopback FS browser, preflight & thumbnail cache (`fsbrowse.go`, `file-browser.js`, `app.js`) | PASS | `/api/fs/roots`, `/api/fs/list`, `/api/inputs/preflight`, `/api/inputs/thumb` (64-entry LRU). Preflight exposes `truncated`, `maxFiles`, `gpsSampled`, `gpsCount`, `gpsSampleLimit`, and `preflight.warn.truncated` warning; UI shows lower-bound `+` counts and GPS sample denominator. `scheduleStudioPreflight` immediately increments sequence & aborts in-flight requests via `AbortController` on `input`/`change`/clear. Thumbnail cache validates `(modTime, size)` with `ETag` and invalidates on same-path replacement (verified by `TestInputPreflightAndThumb` and `TestInputPreflightTruncationAndKeyedErrors`). |
| Project → Runs tree (`workspace-views.js`) | PASS | Pure `projectKeyOfJob` / `groupJobsByProject` functions + unit tests; collapsible sidebar groups persisted in `localStorage`. |
| Command Palette & shortcuts (`command-palette.js`) | PASS | `⌘K` palette, `?`/`⌘/` shortcuts panel, `/`, `⌘1–5`, `⌘N`, `⌘\`/`⌘B`, `⌘I`, `⌘⇧R`, `Esc`. |
| Embedded Viewport & selection bridge (`semantic-viewer.js`, `app.js`) | PASS | Viewport `?embed=1`, `html.jg-embed`, `postMessage` bridge (`jg:ready`, `jg:theme`, `jg:lang`, `jg:selection`). `semantic-viewer.js` emits `jg:selection` on instance selection and `selection: null` on deselection; parent Inspector opens/updates live selection card accordingly. |

## Phase 4 — Real MyGo Desktop Window (`JingGou.app`)

| Item | Result | Notes |
|------|--------|-------|
| Rebuild & verify (`build.py`) | PASS | Rebuilt `app/dist/darwin-arm64/JingGou.app` (108.9 MB) and `jinggou-0.4.0-arm64.dmg` (32.2 MB); 61 files hash & signature verified. |
| WKWebView launch (historical prior build) | CLAIMED (prior build) | Verified visually on prior v0.4.0 build via `open app/dist/darwin-arm64/JingGou.app` + live Runtime API check; screenshots kept outside repo. |
| Interactive macOS checks (`⌘K`, native picker, Finder drag-drop) | UNTESTED (manual) | macOS Accessibility permission blocks `osascript` synthetic keystrokes (`error 1002`). Finder drag-drop is wired via MyGo `window.OnFileDrop` → `window.__jgNativeFileDrop`. |

## Phase 5 — macOS Non-CUDA End-to-End Reconstruction (Historical Prior Build on Apple M4 Max)

Executed on prior v0.4.0 `JingGou.app --headless` build using 24 real aerial photos (175 MB) from `OpenDroneMap/odm_data_aukerman` (`SONY DSC-WX220`, 100% GPS EXIF). Not re-run after the polish fixes in this commit.

| Item | Result | Timing / Metrics | Notes |
|------|--------|------------------|-------|
| `/api/inputs/preflight` + Engines API downloads (`portable-python`, `openmvs` v2.4.0, `brush` v0.3.0) | CLAIMED (historical) | 36s / 7s / 7s | Verified on prior build; 24 photos, `SONY DSC-WX220`, 100% GPS. |
| **Textured Mesh** (`quality: quick`, OpenMVS + `TextureMesh` fallback) | CLAIMED (historical) | 124.2s | Produced 4,597 files incl. `3dtiles/tileset.json`, `osgb/Block.osgb`, `pcd/cloud_merged.pcd`, `orthophoto/orthophoto.tif` (104 MB). |
| **3DGS Brush Metal** (`quality: quick`) | CLAIMED (historical) | 176.2s | Registered `24/24`, 3,000 Metal steps, `108,485` splats exported (`tileset.json`, `model.glb`, `model.spz`, `model.ply`, `measure.bin`). |
| **3D Semantic Engine** (`jinggou-semantic --capabilities`) | PASS (3D Metal) / SKIPPED (2D) | <1s | Binary links only macOS system frameworks (`Foundation`, `Metal`, `ImageIO`, `CoreGraphics`, `libz`, `libc++`, `libSystem`) and dynamically `dlopen`s `libonnxruntime.dylib` when present (found via Homebrew `onnxruntime` 1.32.0 on build host). `ready_for_3d_export_overrides: true` works zero-dependency on Apple Metal; 2D inference requires external ONNX Runtime + static 2D ONNX model pack (`ready_for_2d: false`). |

## Phase 6 — Local Windows x64 Wine Build & Lightweight CI

Per project workflow, installers are built and verified locally on Apple Silicon macOS (matching `uav-tools`) instead of spending GitHub Actions runner minutes on cross-platform installer builds.

| Item | Result | Notes |
|------|--------|-------|
| `.github/workflows/release.yml` | REMOVED | Replaced with local macOS DMG + local Windows x64 `llvm-mingw`/NSIS/Wine build scripts. |
| `.github/workflows/ci.yml` | PASS | Simplified to lightweight Linux-only `ubuntu-24.04` unit tests (`JINGGOU_NO_SYSTEM_TOOLS=1`, `go vet`, `go test -count=1 ./...`, Node tests + i18n coverage, `test_distribution.py`). |
| Local Windows x64 toolchain (`app/scripts/fetch_windows_toolchain.py`) | PASS | Downloaded & SHA-256 verified `llvm-mingw-20261202-ucrt-macos-universal`, MSYS2 `clang64` SDK (`OpenSceneGraph`, `libtiff`, `libpng`, `libxml2`, `sqlite`, `libexif`, `zlib`, `libjpeg-turbo`), and `Wine Devel 11.21`. |
| Local Windows x64 build (`app/scripts/build_windows_wine.py`) | PASS | Ran isolated Go (`JINGGOU_NO_SYSTEM_TOOLS=1`), Node (19/19), and Python (14/14) tests; cross-compiled `osgb-tiles.exe`, `orbit_visibility.dll`, `jinggou_mesh_polish.exe`, `jinggou-semantic.exe`, and `osgb-tiles-browser.exe`; verified `osgb-tiles.exe --capabilities` in Wine (v0.4.0); verified 29 PE files / 2,270 bundled DLL import entries via `llvm-readobj`; packaged `app/dist/v0.4.0/jinggou-setup-0.4.0-amd64.exe` (57.9 MB, SHA-256 `6bf5266f072b626d895965dc559f5855e075d5073565e9b3c9fc5ad1904d8fb7`) via MyGo + `makensis`. |
| Wine silent install & E2E smoke (`app/tests/verify_windows_wine.py`) | PASS | Silently installed `jinggou-setup-0.4.0-amd64.exe /S` in a fresh Wine prefix: verified PE32+ AMD64 headers (`JingGou.exe`, `osgb-tiles-browser.exe`, `bin/osgb-tiles.exe`, `bin/jinggou-semantic.exe`), resource manifest SHA-256 hashes, `--version` (`osgb-tiles-app 0.4.0 (windows/amd64)`), `--doctor` (`可用：true`), `/api/config`, `/api/fs/roots` (6 roots), lightweight Three.js preview modules, real OSGB → 3D Tiles conversion (`1 GLB` + `tileset.json`), and complete SSE log sequence + terminal event. |

## Not Verified on This Host

The following items require native target hosts or external assets and remain outside the scope of this macOS/Wine verification pass:
- **Windows native WebView2 GUI window**, NVIDIA CUDA PatchMatch / `gsplat` training, and Windows `texrecon` execution (Wine validates PE binaries, installer, CLI, HTTP API, and OSGB conversion, but does not provide WebView2 or CUDA).
- **Linux x64 / arm64** native C++ runtime, portable archive, WebKit desktop shell, and NVIDIA/ROCm GPU probing (only Go `GOOS=linux GOARCH=amd64 CGO_ENABLED=0` cross-compilation was run locally).
- **macOS Intel (`x86_64`)** native build and runtime discovery.
- **Interactive macOS Accessibility checks** (`⌘K`, native picker, Finder drag-and-drop into `JingGou.app`).
- **3D Semantic 2D→3D ONNX inference** (requires external static 2D aerial ONNX model weights exported via `tools/semantic_model_export/export_models.py`, and on clean Macs without Homebrew, an external `libonnxruntime.dylib`).
- **`texrecon` arm64 build** (blocked upstream by hardcoded x86 SSE flags in `elibs/mve`; Mesh pipeline uses OpenMVS `TextureMesh` fallback).
