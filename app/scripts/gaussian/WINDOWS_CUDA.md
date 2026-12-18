# Windows 航拍高斯重建实验

本地命令行程序与景构桌面端共用重建代码。这个实验包供 Windows x64 和 NVIDIA 显卡验证，不含桌面安装器、显卡驱动、第三方运行库或航拍数据。目前已交叉编译，待 Windows NVIDIA 实机验证。不要把生成的距离直接用于工程结算。

## 准备

1. 安装 64 位 CPython 3.10 和支持 CUDA 12.4 的 NVIDIA 驱动。该预编译依赖组合针对能运行对应 CUDA 内核的显卡。更新架构的 GPU 可能需要更新的 PyTorch 与相匹配的 gsplat。
2. 从 [COLMAP 4.2.1 官方发布](https://github.com/colmap/colmap/releases/tag/4.2.1) 获取 `colmap-x64-windows-cuda.zip`，完整解压，保留 bin 和 plugins 的相对位置。命令中传入实际的 `bin\colmap.exe`。
3. 将实验包解压到可写目录。在解压目录打开 PowerShell。若使用源码，在仓库根目录运行命令并将示例中的可执行文件改成自己构建的路径。

## 安装与自检

首次运行会创建当前目录下的专用环境 `.agent\gaussian-cuda`，联网安装依赖。自检分进程加载 pycolmap 和 PyTorch，检查 PatchMatch 命令行参数，再用很小的场景执行一次真实的 GPU 正向光栅化和反向传播。自检通过后仍需跑实际照片。只执行自检时不会访问照片。

```powershell
$colmap = "D:\COLMAP\bin\colmap.exe"
$setup = ".\app\scripts\gaussian\windows_cuda.py"
py -3.10-64 $setup --colmap $colmap --install
```

安装组合使用 [PyTorch 2.4.1 CUDA 12.4](https://pytorch.org/get-started/previous-versions/) 和 [gsplat 1.5.3 的 Windows 预编译包](https://docs.gsplat.studio/whl/pt24cu124/gsplat/)。已有匹配环境时也可指定 `--venv D:\path\to\venv` 并省略 `--install`。找不到 DLL 时先核实 COLMAP 是否完整解压，并检查 Microsoft Visual C++ x64 运行库。发现不兼容的 CUDA 内核时，先用适配显卡的环境通过自检。

## 重建

将下列路径替换成本机路径。照片目录只需要有重叠的 JPEG / PNG 照片。输出目录必须为空或尚未创建，且位于原片目录之外。参数通过子进程传递，不会修改系统环境变量。不要把参考网格、外部定位文件作为照片输入。

```powershell
py -3.10-64 $setup --colmap $colmap --run .\gaussian-reconstruct.exe -engine cuda -quality balanced -input "D:\UAV\204\photos" -output "D:\UAV\results\204-cuda"
```

`-quality` 可选 quick、balanced、standard 或 high。建议先跑小组原片确认流程，再用均衡档做四组对照。使用 Ctrl+C 可取消。没有可用的 CUDA 设备、深度图或监督时任务失败，不会自动切换到 Brush。

若安装了 Brush，指定 `$env:JINGGOU_BRUSH` 为 Brush 可执行文件路径，可使用相同命令将 `-engine` 改为 `brush`，并更换独立输出目录。只使用 Brush 时可以直接设置 `JINGGOU_PYTHON` 和 `JINGGOU_BRUSH` 并运行命令行程序，此时无须 CUDA 自检。

## 核对结果

- `conversion-report.json` 中检查 `engine`、`registered`、`mvs`、`training.device`、`training.supervisedViews`、`training.depthSamples` 与 `training.normalSamples`。训练日志中的深度和法向更新次数只表示有有效样本的步数。另看每轮实际有效样本数与覆盖范围。
- `model.ply`、`model.spz`、`model.glb` 和 `tileset.json` 用于观察屋面、立面、细线和遮挡。训练效果与测量质量分开评价。
- 仅在照片自带定位且通过尺度检查时导出 `surface.bin`。距离来自独立多视表面。无法判断前后层时允许拒测。整片前景缺失仍可能选中背景。用同一相机和固定像素对复核，测量成功率、差值分布、米级异常和拒测数量同时报告。
- 外部参考仅在成品落盘后做独立对照。先检查配准的全场和外围覆盖，再判断差值。保留原始产物和固定样本。没有可靠参考的场景只统计出值，不能把定位残差当成测量精度。
