# JingGou（景构）

**本地优先的 C++17 原生实景三维引擎：保真 OSGB → 3D Tiles 1.1 转换、全域 GeoTIFF 1.1 正射底图，以及可独立验证的渲染与数据合同。**

[English](README.md) · 简体中文

[![License: MIT](https://img.shields.io/badge/license-MIT-27845f)](LICENSE)
[![3D Tiles: 1.1](https://img.shields.io/badge/3D%20Tiles-1.1-3565d4)](native/SPEC.md)
[![Version: v0.4.0](https://img.shields.io/badge/version-v0.4.0-0969da)](VERSION)
[![Cesium: 1.136](https://img.shields.io/badge/Cesium-1.136-6c5ce7)](app/web/vendor/cesium/SOURCE.json)

## 核心特性

- **默认保真优先**（详见 [`native/SPEC.md`](native/SPEC.md)）：
  - 完整还原 `PagedLOD` 与外部引用形成的可达层级，不丢弃最细层内容；
  - 默认保留顶点、UV、法线、顶点色、三角形朝向与原始 JPEG/PNG 字节；
  - SRS 投影与局部居中全程采用 `double`（`Vec3d`），最后再写入 glTF `FLOAT`；
  - 默认采用无量化 Meshopt 压缩（`EXT_meshopt_compression`），发布前执行完整性校验。
- **有损优化显式隔离**：
  - Draco 量化、KTX2 UASTC/ETC1S 纹理、远景父层重建（`--rebuild-top`）与轻量流式预览（`--preview`）均为显式开关，转换报告如实记录参数与误差。
- **全域 GeoTIFF 1.1 正射底图**：
  - 自动输出北朝上带地理参考的 `orthophoto.tif` / `.tfw` / `.prj`，采用 Predictor 2 + Deflate 无损压缩，大图自动切换 BigTIFF。
- **内容寻址检查点**：
  - 支持跨进程暂停与续转，已完成的瓦片资产逐字节复用、不重复写入。
- **独立验证闭环**：
  - 内置原生 C++ 回归测试、基于独立 WASM `MeshoptDecoder` 的逐面朝向与渲染等价性测试、CGAL 双向 Hausdorff 误差工具，以及固定机位 Cesium 驻留性能基准脚本。
- **JingGou Studio 桌面工作台与三维视口（`app/`）**：
  - Codex 风格三栏分屏工作台与全新 3D 立体层构晶石标志（`mygo v0.11.1` 无框通透窗口 + 石墨深邃 / 暖白浅色 / 自动主题）、**简体中文 / English / 繁體中文** 三语实时切换、可折叠任务/场景侧栏、内联五管线创作台、内嵌三维视口 Tab（曜石黑/暮蓝灰/瓷白摄影棚背景 + 实景测距）与右侧实时检视分栏；
  - 集成照片/视频直通 **实景网格（Mesh 3D Tiles）**、**3D 高斯泼溅（Brush / CUDA gsplat）** 与零 Python 原生 **C++20 / Apple Metal / CUDA 三维智能解译工作台**（[`docs/semantic-assets.md`](docs/semantic-assets.md)）。

## 快速开始

### 依赖安装（macOS）

需要 C++17 编译器、CMake、Ninja、OpenSceneGraph 3.6、`libtiff`、`libpng`、`libxml2`、`libexif` 与 `sqlite3`。CMake 配置时会自动拉取固定版本的 PROJ、Draco 与 Basis Universal。

```bash
brew install open-scene-graph libtiff libpng libxml2 libexif sqlite cmake ninja
```

### 跨平台第三方依赖矩阵

JingGou 按以下优先级探测组件：`JINGGOU_*` 环境变量 → 用户设置 → 托管运行目录 → 随包 `bin/` → **系统 `PATH` / Homebrew / 标准安装目录**（设置 `JINGGOU_NO_SYSTEM_TOOLS=1` 可在 CI/测试中禁用系统探测）。

| 组件 | Windows x64 | macOS arm64（Apple Silicon） | macOS Intel（x64） | Linux x64 |
|---|---|---|---|---|
| **COLMAP**（空三 / CUDA PatchMatch） | 自动下载 `4.2.1` CUDA zip + PATH | 自动下载 `4.2.1`（`COLMAP.app`）+ `brew install colmap`（仅 SfM，无 CUDA） | PATH / `brew install colmap`（无官方包） | PATH / `sudo apt install colmap`（无官方包） |
| **OpenMVS**（稠密构网） | 自动下载 `v2.4.0` CUDA `.7z`（自动回退 `.zip`）+ PATH | 自动下载 `v2.4.0` zip + PATH | 手动导入 / 源码编译 | 自动下载 `v2.4.0` Ubuntu zip + PATH |
| **texrecon**（BSD-3 贴图） | 手动导入 / PATH（缺失回退 OpenMVS `TextureMesh`） | `bash app/scripts/build-texrecon.sh` / PATH（回退 `TextureMesh`） | `bash app/scripts/build-texrecon.sh` / PATH | `bash app/scripts/build-texrecon.sh` / PATH |
| **Brush**（3DGS · wgpu/Metal/Vulkan） | 自动下载 `v0.3.0` zip + PATH | 自动下载 `v0.3.0` tar.xz + PATH（**macOS 默认引擎**） | 手动导入 / 源码编译 | 自动下载 `v0.3.0` tar.xz + PATH |
| **CUDA / gsplat** | 可选 PyTorch `cu124` + `gsplat`（N 卡） | 不适用（请使用 Brush Metal） | 不适用（请使用 Brush） | 检测到 `nvidia-smi` 时可选 PyTorch `cu124` + `gsplat`（gsplat 不支持 ROCm） |
| **uv**（便携 Python 管理器） | 自动下载 `0.13.15` zip | 自动下载 `0.13.15` tar.gz | 自动下载 `0.13.15` tar.gz | 自动下载 `0.13.15` tar.gz |
| **FFmpeg**（视频抽帧） | 随包 + PATH（`winget install Gyan.FFmpeg`） | 随包 + PATH（`brew install ffmpeg`） | 随包 + PATH（`brew install ffmpeg`） | 随包 + PATH（`sudo apt install ffmpeg`） |

### 编译与运行测试

```bash
cmake -S native -B native/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build native/build -j 4
ctest --test-dir native/build --output-on-failure
```

### 命令行转换

```bash
./native/build/osgb-tiles /path/to/osgb /path/to/output \
  --threads 4 \
  --geometry meshopt \
  --texture-format original
```

若 `metadata.xml` 未提供空间参考，可手动指定：

```bash
./native/build/osgb-tiles /path/to/root.osgb /path/to/output \
  --srs 'EPSG:32651' \
  --origin '224107.81419846753,3366639.462932359,-66.472'
```

更多行为合同、参数说明与验证结果见 [`native/SPEC.md`](native/SPEC.md) 与 [`native/README.md`](native/README.md)。

## 迭代路线（Roadmap）

- [x] **v0.1**：C++17 原生 OSGB → 3D Tiles 1.1 引擎、GeoTIFF 正射底图、断点续转、轻量 `--preview` 与独立验证测试套
- [x] **v0.2**：Go/MyGo 本地桌面工作台、HTTP(S) 并行队列、无人机视频抽帧超分与离线 Cesium 1.136 / Three.js 预览器（`app/`）
- [x] **v0.3**：工作站级桌面打磨（托盘常驻、防休眠、轮转日志）与无人机素材前处理（Mavic 4 Pro `djmd` 遥测解析、照片集体检与悬停无基线拦截）
- [x] **v0.4 — JingGou Studio 旗舰版**：
  - Codex 风格三栏分屏工作台与 3D 立体标志 + 原生无框窗口质感 + 自定义表单控件、Project → Runs 项目树、命令面板（`⌘K`）、双栏创作台与工作区上下文/EXIF 预检、本机文件浏览器及前后端 100% 三语（简体 / English / 繁體）覆盖
  - 嵌入式三维视口去重（`?embed=1` + `postMessage` 联动 + 摄影棚三色背景切换）+ 离线 3D 实景测距（`viewer-measure.js`）
  - 跨平台本地照片/MP4 **实景网格（COLMAP / OpenMVS / texrecon / TextureMesh）** 与 **3D 高斯泼溅（Brush Metal/Vulkan / CUDA gsplat）** + 系统 `PATH`/Homebrew 自动探测 + 本机 macOS DMG 与 Windows x64（`llvm-mingw`/NSIS/Wine）安装包实测验证 + 轻量 Linux 单元测试 CI（详见 [`docs/release-verification-v0.4.0.md`](docs/release-verification-v0.4.0.md)）
  - 零 Python 原生 **C++20 / Metal / CUDA 三维语义引擎与交互工作台**（[`docs/semantic-assets.md`](docs/semantic-assets.md)），支持 3D 划线拆分、纯净底图剥离与 CSV / GeoJSON / DXF 勘测导出

## 许可证

MIT License，详见 [LICENSE](LICENSE)。
