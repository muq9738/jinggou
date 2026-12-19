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

## Phase 1 — Cross-Platform Third-Party Discovery & Install

| Item | Result | Notes |
|------|--------|-------|
| `internal/hostpath` | PASS | Scans `PATH` + platform dirs (`/opt/homebrew/bin`, `/usr/local/bin`, `/opt/local/bin`, Linux `/usr/bin`/`/snap/bin`/`~/.local/bin`, Windows `ProgramFiles`/`choco`/`scoop`/`WinGet`). Added `DisableSystemSearchForTesting()` and `JINGGOU_NO_SYSTEM_TOOLS=1`. |
| `internal/videoframes.LocateFFmpeg` | PASS | Priority: `JINGGOU_FFMPEG` → bundled `binDir` → system PATH/Homebrew (`hostpath.Find`). Wired into `cmd/osgb-tiles-app/main.go` and `RuntimeStatus.ffmpeg`. |
| Download URL table (`manager.go`) | PASS | Verified official release URLs for Brush v0.3.0 (win/mac-arm64/linux-x64), COLMAP 4.2.1 (win-cuda/mac-arm64), OpenMVS v2.4.0 (win-cuda/mac-arm64/linux-x64), uv 0.13.15 (all 6 targets). |
| Archive layout checks | PASS | `colmap-arm64-macos.zip` contains nested `COLMAP-mac.zip` → `COLMAP.app/Contents/MacOS/colmap`; `relocateColmapDir` handles both nested `.app` and flat `bin/`. `relocateOpenMVSDir` chmod +x on non-Windows. |
| `openmvs.go` auto-select guard | PASS | Guarded `mvsColmapCUDA` auto-branch with `runtime.GOOS != "darwin"` and `colmapHasCUDA(ctx, exe)`. |
| Darwin CUDA status & engine order | PASS | `inspectCUDA` marks `notApplicable: true, device: "metal"` when no CUDA GPU on macOS; `/api/config` returns `platform`; Studio puts `brush` first on darwin. |
| `app/scripts/build-texrecon.sh` | FAIL (upstream) | Cloned `nmoehrle/mvs-texturing@f3374298`, but upstream `elibs/mve` Makefile hardcodes `-msse2 -msse3 -msse4 -mpopcnt`, which AppleClang rejects on `arm64-apple-darwin`. Script kept for x64 macOS/Linux; Mesh pipeline falls back to OpenMVS `TextureMesh` when `texrecon` is absent. |
| Go & Node tests | PASS | `go vet ./...`, `go test` across all touched packages (195 passed), `node --test app/web/semantic_logic_test.mjs app/tests/workspace_views.test.cjs` (10 passed). |

## Phase 2 — Trilingual i18n Coverage (Backend Keys + Frontend)

| Item | Result | Notes |
|------|--------|-------|
| Backend message keys | PASS | Added `internal/gaussian/messages.go` (`MsgArgs`, `CodedError`, `ExtractCodedError`, `ComponentStatus.setDetail`, `setStageKey`); converted `manager.go`, `reconstruct.go`, `mesh.go`, `api/server.go` (`writeCodedError`/`writeKeyedError`), `api/gaussian_runtime.go`, `api/semantic_routes.go`, and `runner.go` FFmpeg hint. Added `RuntimeStatus.ErrorKey/ErrorArgs`. |
| Homebrew COLMAP 4.2.1 finding | FIXED | Live probe revealed Homebrew COLMAP 4.2.1 prints `"without GPU support"` instead of `"without CUDA"`. Updated `colmapHasCUDA` to reject both (case-insensitive) and added `TestColmapHasCUDA`. API now reports `colmap: ready=false, source=system, capabilities=["sfm"], detailKey=be.colmap.noCuda`. |
| Frontend trilingual coverage | PASS | Added 376 trilingual keys (incl. all 87 `be.*` keys) to `app/web/i18n.js`; exported `DICTS`, `tBackend`, `translateApiError`. Removed hardcoded CJK from `gaussian-runtime.js`, `app.js`, `viewer.js`, `preview.js`, `workspace-views.js`, `semantic-logic.js` (`className()` + `// i18n-exempt` taxonomy fallback names), `semantic-viewer.js`, and `viewer-measure.js`. |
| Coverage & regression tests | PASS | `app/tests/i18n_coverage.test.mjs` (5/5 checks), total 15/15 Node tests passed; `go vet ./...`, `go test ./internal/gaussian ./internal/api ./web` passed. |
| Headless EN `/#runtime` check | PASS | Verified via `playwright-cli` in EN mode: only `"简"` and `"繁"` language buttons contain CJK characters. Screenshot captured at `scratch/phase2-runtime-en.png`. |

## Phase 3 — Studio UI Overhaul

| Item | Result | Notes |
|------|--------|-------|
| Custom controls (`controls.js`) | PASS | Accessible `<select>` popovers with programmatic `value`/`selectedIndex` descriptors + `MutationObserver`, plus pure CSS checkboxes/radios. |
| Loopback FS browser & preflight (`fsbrowse.go`, `file-browser.js`) | PASS | `/api/fs/roots`, `/api/fs/list`, `/api/inputs/preflight`, `/api/inputs/thumb` (64-entry LRU), loopback-only 403 tests pass; replaced all `window.prompt`/`window.confirm` in `gaussian-runtime.js` and `semantic-viewer.js`. |
| Project → Runs tree (`workspace-views.js`) | PASS | Pure `projectKeyOfJob` / `groupJobsByProject` functions + unit tests; collapsible sidebar groups persisted in `localStorage`. |
| Command Palette & shortcuts (`command-palette.js`) | PASS | `⌘K` palette, `?`/`⌘/` shortcuts panel, `/`, `⌘1–5`, `⌘N`, `⌘\`/`⌘B`, `⌘I`, `⌘⇧R`, `Esc`. |
| Two-column Studio + Workspace Context | PASS | Side-by-side at 1280×800 (`@container (max-width: 860px)`), sticky footer, live Input Preflight, Pipeline Engine Status, Recent Inputs. |
| Runs table & Viewport embed | PASS | `table-layout: fixed`, container queries, overflow `⋯` menu, `white-space: nowrap`; Viewport `?embed=1`, `html.jg-embed`, `postMessage` bridge, Details inspector button. |
| Visual QA (`playwright-cli`) | PASS | 7 screenshots captured at 1280×800 and 1600×1000 (dark/light, EN/zh-TW); EN Studio shows only `简`/`繁` CJK buttons after polish commit `314d3e1`. |

## Phase 4 — Real MyGo Desktop Window (`JingGou.app`)

| Item | Result | Notes |
|------|--------|-------|
| Rebuild & verify (`build.py --stage-only`) | PASS | Rebuilt `app/dist/darwin-arm64/JingGou.app` (108.9 MB) and `jinggou-0.4.0-arm64.dmg` (32.2 MB); 61 files hash & signature verified. |
| Real WKWebView launch | PASS | Launched `open app/dist/darwin-arm64/JingGou.app` and captured screenshot (`scratch/phase4-mygo-desktop.png`, 547 KB; kept out of repo to avoid exposing other desktop apps). Native vibrancy sidebar, traffic lights, 3D logo, styled checkbox, and 2-column Studio render cleanly. |
| Live Runtime API inside `.app` | PASS | `colmap: ready=false, source=system, capabilities=["sfm"], detailKey=be.colmap.noCuda`; `ffmpeg: ready=true, source=bundled`; `cuda: notApplicable=true, device=metal`; `semantic: .../Contents/Resources/bin/jinggou-semantic`. |
| Interactive checks (`⌘K`, native picker, Finder drag-drop) | MANUAL | macOS Accessibility permission blocks `osascript` synthetic keystrokes (`error 1002`). Confirmed menu bar has only `JingGou / Edit / Window` (does not intercept `⌘K`). Finder drag-drop wired via MyGo `window.OnFileDrop` → `window.__jgNativeFileDrop`. |
| Demo video (`docs/media/v0.4.0-demo.mov`) | SKIPPED | Skipped recording full desktop screen to avoid capturing unrelated personal desktop apps in the public repo. |

## Not Yet Verified (to be updated in later phases)

- Phase 5: macOS non-CUDA end-to-end reconstruction (Mesh / 3DGS Brush / Semantic)
- Phase 6: GitHub Actions CI/CD workflows
- Unverified platforms on this host: Windows x64 `.exe` / WebView2 / CUDA, Linux desktop / WebKit, macOS Intel (`x86_64`)
