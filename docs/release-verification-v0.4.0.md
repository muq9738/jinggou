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

## Not Yet Verified (to be updated in later phases)

- Phase 3: Studio UI overhaul (custom controls, Project→Runs tree, command palette, 2-column Studio, Runs table, Viewport embed + postMessage, file browser + preflight)
- Phase 4: Real MyGo desktop window run & screen capture
- Phase 5: macOS non-CUDA end-to-end reconstruction (Mesh / 3DGS Brush / Semantic)
- Phase 6: GitHub Actions CI/CD workflows
- Unverified platforms on this host: Windows x64 `.exe` / WebView2 / CUDA, Linux desktop / WebKit, macOS Intel (`x86_64`)
