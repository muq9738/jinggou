# Windows 有 NVIDIA 显卡 · 轻量商业合规路线（COLMAP CUDA `geometric.bin` + Brush）

本路线专为 **Windows + NVIDIA GPU** 机器设计，直接把 **BSD-3 的 COLMAP CUDA `patch_match_stereo`** 接入景构的可插拔 `geometric.bin` 管线与 **Apache-2.0 的 Brush（Vulkan）** 训练器，并复用最新修复的 `viewer-measure.js` 测距引擎。

## 为什么优先走这条路线

| 对比项 | OpenMVS 路线 | PyTorch + gsplat CUDA 路线 | **本路线（COLMAP CUDA + Brush）** |
|---|---|---|---|
| 开源商业许可 | AGPL-3.0（闭源受限） | BSD / Apache | **全 BSD-3 / Apache-2.0（零 AGPL）** |
| Python 依赖体积 | 轻量 | 需装 PyTorch + CUDA + gsplat（~5+ GB） | **轻量 `requirements.txt` + opencv（~300 MB）** |
| 稠密 MVS 速度 | Windows 仅 CPU（极慢） | COLMAP CUDA GPU（快） | **COLMAP CUDA GPU（快）** |
| 高斯训练与分层 | Brush Vulkan + 深度监督 | gsplat（无 V6/V7 分层） | **Brush Vulkan + 完整 V7/V9 深度监督与分层** |
| 测距精度 | 新版 `viewer-measure.js` | 新版 `viewer-measure.js` | **新版 `viewer-measure.js`（Mac 红房子 126/144、0 米级）** |

## 1. Windows 实机准备清单（4 件套）

1. **带 CUDA 的 Windows COLMAP**（例如官方 `COLMAP-*-windows-cuda.zip` 解压目录中的 `bin\colmap.exe`）。
2. **景构定制版 Brush**（`brush_app.exe`，需支持 `--growth-stop-iter`、`--match-alpha-weight`、`BRUSH_PHOTO_TARGETS`）。
3. **轻量 Python 虚拟环境**（无需 PyTorch/gsplat）：
   ```powershell
   python -m venv C:\Tools\jinggou\venv
   C:\Tools\jinggou\venv\Scripts\python.exe -m pip install -r app\internal\gaussian\requirements.txt opencv-python-headless
   ```
4. **可见性动态库与 CLI**：
   - `orbit_visibility.dll`（本仓库已交叉编译好，位于 `.agent/station/v4/geometry/metal-v9/win/orbit_visibility.dll`，也可在 Windows 上用 `cl /O2 /LD app\scripts\gaussian\orbit_visibility.cpp` 编译）。
   - `gaussian-reconstruct.exe`（从本仓库 `app/` 交叉编译：`CGO_ENABLED=0 GOOS=windows GOARCH=amd64 go build -o gaussian-reconstruct.exe ./cmd/gaussian-reconstruct`）。

## 2. 环境变量（Go 应用 / `gaussian-reconstruct.exe` 通用）

```powershell
$env:JINGGOU_MVS_SOURCE    = "colmap-cuda"
$env:JINGGOU_MVS_BACKEND   = "cuda"
$env:JINGGOU_COLMAP        = "C:\Tools\COLMAP\bin\colmap.exe"
$env:JINGGOU_BRUSH         = "C:\Tools\jinggou\brush_app.exe"
$env:JINGGOU_PYTHON        = "C:\Tools\jinggou\venv\Scripts\python.exe"
$env:JINGGOU_ORBIT_LIBRARY = "C:\Tools\jinggou\orbit_visibility.dll"
$env:JINGGOU_BRUSH_GUIDED  = "1"
$env:JINGGOU_SEPARATE_PRIORS = "1"
# 不要设置 JINGGOU_OPENMVS_BIN（全程零 OpenMVS）
```

## 3. 一键预检与四景实机验收

先做预检（约 5 秒，确认 GPU、COLMAP CUDA、Brush、轻量 Python、`orbit_visibility.dll` 与 `test_mvs_measure.cjs`）：

```powershell
.\app\scripts\gaussian\win_colmap_brush_accept.ps1 -Mode check `
  -ColmapExe "C:\Tools\COLMAP\bin\colmap.exe" `
  -BrushExe  "C:\Tools\jinggou\brush_app.exe" `
  -PythonExe "C:\Tools\jinggou\venv\Scripts\python.exe" `
  -OrbitDll  "C:\Tools\jinggou\orbit_visibility.dll"
```

先跑 1 组红房子冒烟（`-Smoke`，120 步，约 1–2 分钟），再跑四景全量验收（4200 步）：

```powershell
.\app\scripts\gaussian\win_colmap_brush_accept.ps1 -Mode run `
  -ColmapExe      "C:\Tools\COLMAP\bin\colmap.exe" `
  -BrushExe       "C:\Tools\jinggou\brush_app.exe" `
  -PythonExe      "C:\Tools\jinggou\venv\Scripts\python.exe" `
  -OrbitDll       "C:\Tools\jinggou\orbit_visibility.dll" `
  -ReconstructExe "C:\Tools\jinggou\gaussian-reconstruct.exe" `
  -Scenes @(
    "red=D:\uav-data\red\photos",
    "204=D:\uav-data\204\photos",
    "692=D:\uav-data\692\photos",
    "227=D:\uav-data\227\photos"
  ) `
  -OutRoot "D:\accept\win-colmap-brush-001"
```

## 4. 实机验收通过门槛

- **产物完整**：每景输出 `tileset.json`、`model.glb`、`model.spz`、`model.ply`、`surface.bin`、`observed.ply`、`conversion-report.json`，且 `depthSource == "colmap-cuda"`、`depthBackend == "cuda"`。
- **稳定性与显存**：四景全程无 OOM / 驱动重置，记录 `nvidia-smi.csv` 峰值显存与分阶段耗时（对比 Mac M4 Max 红房子 777s）。
- **测距回归**：用同一批 `query.json` 在 Windows 或 Mac 上以 `node` 重放 `viewer-measure.js`，核对红房子目标：出值 `≥ 120/144`、中位差 `≤ 3 cm`、最大差 `≤ 45 cm`、**0 个米级异常**。
