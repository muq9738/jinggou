# 用 OpenMVS 和 Brush 做航拍高斯重建

景构 V7 的桌面、任务 API 和 Go 命令行共用一条实验管线。配置外部工具后，在「照片建模 → 新建高斯模型」中选「OpenMVS + Brush · 多视重建（实验）」，导入带 GPS 的原片并指定空输出目录。应用内嵌 [portable_mvs.py](portable_mvs.py) 等 Python 脚本，可以从任意工作目录启动。开发时也能直接运行 Python 入口。

| 平台 | PatchMatch 默认后端 | Brush 训练 | 验证情况 |
|---|---|---|---|
| Windows x64 | CPU | wgpu 选择 Vulkan，显卡可为非 NVIDIA 设备 | Go 入口经交叉编译检查，完整重建仍待 Windows 实机验证 |
| macOS Apple Silicon | Metal | Metal | 已用 204 庭院航片跑通景构任务 API、深度监督训练和导出 |

**Brush 训练仍需支持相应后端的显卡。** CPU 选项只影响稠密匹配。这条管线无需 PyTorch、gsplat 或 CUDA。Windows 请准备不依赖 CUDA 的 OpenMVS 构建及适合本机显卡的 Vulkan 驱动。

## V7 的几何、漫游与测量

1. 从同一航次的原片、EXIF、GPS 解算相机。地理配准成功后，OpenMVS 估计深度和法向。桌面使用 `full` 档，深度长边上限 2560 px。定位不足时在空三后报告错误并停止，不使用外部位置表或参考模型修正尺度。
2. [多视表面融合](multiview_surface.py)从 OpenMVS 点云中寻找与 pycolmap 融合结果互补的样本，再投回原片机位核对深度、交会角及遮挡。两次融合共享同一组深度图，不能当成两个独立机位。每个测量点至少有三个机位支持。个别机位报告空域冲突时，需要支持票具有足够优势才能保留。局部平面条件合格时只调整法向，保留测得的点位。
3. 把核验结果分别采样为米制测量表面和训练初值。Brush 训练长边上限 1920 px，4200 步，最多训练 125 万个二阶球谐高斯。随后自动检测立面、拟合原片细节，按可见性约束高斯。直接提取立面失败时，尝试多尺度提取，再用原分辨率去畸变图的檐线确认轮廓。没有可靠的重复窗格与后檐线索时，保留缺口。桌面不读手绘轮廓，不按项目指定平地假设。
4. 在「预览高斯模型」中，若有独立推测层，先显示「含推测结构 · 仅供漫游」。点击「切回照片测量」后可进行两点测距，点击「显示推测结构」再看合成效果。没有推测时直接显示照片拟合层。

| 产物 | 用途 |
|---|---|
| `tileset.json`、`model.glb`、`model.ply`、`model.spz` | 完整漫游模型，可能包含推测层 |
| `observed.ply` | 实拍基底，仍可能含单张照片投影和估计的立面位置 |
| `inferred.ply`、`observed.json`、`observed.glb` | 仅在存在推测时生成。第一个文件存放推测高斯，后两个文件用于关闭推测层后预览基底 |
| `surface.bin` | 独立的多视照片测量表面。两份瓦片描述使用相同的根变换、测量表面版本与点数 |
| `conversion-report.json` | 查看 `mvs.primaryVerified`、`mvs.complementaryPoints`、`mvs.count`、`layers.inferred`、`training.guided` 和各阶段耗时 `stageSeconds` |

请保留整个成品目录。推测结构只供漫游，不能据此核实门窗布局或量取尺寸。查看器在含推测的合成视图中关闭测量。实拍基底的视觉高斯和测量点各自独立，玻璃、薄边或整片缺失的前景仍可能造成拒测或错误命中。场景尺度与位置来自照片，外业精度需用独立控制点验证。

预览初始视角依据 `asset.extras.navigationSphere`。导出时按 SPZ 的实际透明度编码，取所有编码值大于零的高斯和各自三倍标准差外包范围。这样完全透明的离群点不会把主体挤到角落。原始瓦片包围盒、所有高斯和测量点都保留。旧成品缺少这个提示时沿用原有取景。

## 单视立面及外围分层试验

启动实验构建前设置 `JINGGOU_SEPARATE_PRIORS=1`。Python 单独运行时在 `--complete-structures` 后加 `--separate-priors`。默认关闭，以便复现 V7。

该模式的训练初值只有多视点。双站候选在空间采样前，与三站核心点投影的局部高度及其离散度比较，出现孤立的远距离跳变时，再用附近的重投影深度块核实。训练后，新增立面采样和细节点需要原始深度和独立视角支持，单视区域不替换已有表面。最后单独合成建筑结构、单视立面、单站外围及估高外围。推测范围用 `layers.inferredRanges` 表示，索引相对于 `inferred.ply`，零起点，含起点不含终点。较少的外围初值可能削弱透光处的画质。训练所得高斯仍可能漂移，照片拟合层不能用作测量点云。

## 多视表面监督试验

使用[表面约束版 Brush](brush-sheets/README.md)并在启动景构前设置 `JINGGOU_PHOTO_SHEETS=1`。独立 Python 入口使用 `--complete-structures --photo-sheets` 和 `--orbit-library`。该模式自动启用深度训练和单视推测分层，其他桌面操作不变。它继续使用 Windows 的 CPU PatchMatch 和 Vulkan 训练路径，macOS 使用 Metal。

融合后凡是局部拟合改变了法向，就按最终方向重查各相机的朝向、深度、遮挡和交会角，更新实际支持数和残差。核验失败时保留原来通过验证的方向。报告中的 `mvs.localNormals` 和 `mvs.revertedNormals` 分别统计采用与撤回的改动。支持塔状模式的 OpenMVS 会收到禁用合成圆柱的选项。

训练时，照片像素根据离有效多视观测的距离分配权重，保留整张照片的颜色损失。深度均值、层厚与局部斜率共同约束高斯，斜率项不跨越明显断层。合成推测结构始终在训练及颜色拟合结束后产生。报告里 `training.sheetSupervision` 应为 true，`training.seeding.weightedPhotos` 应与注册照片数一致。多视测量表面单独生成，不能把漂浮点减少或推测层遮住空洞解释为测量精度提高。

## 准备运行环境

以下命令从 `app/scripts/gaussian` 执行，请将示例路径替换为实际安装位置。直接运行 Python 脚本时，保留 `scripts/gaussian` 与 `internal/gaussian` 的相对位置。

- **照片**　至少三张有重叠的 JPEG 或 PNG，可以有子目录。只放本组原片，输出目录应在照片目录之外。桌面可选空目录，直接运行 `portable_mvs.py` 需要使用尚未创建的输出路径。保留足够空间存放去畸变图、深度图、法向图和训练中间文件。
- **外置 OpenMVS**　单独安装 [OpenMVS](https://github.com/cdcseacave/openMVS) 的 `InterfaceCOLMAP`、`DensifyPointCloud` 和动态库，Windows 可执行文件带 `.exe`。需要能输出 D2 针孔深度、相机空间法向和融合点云的版本。旧 DM 格式、全景图和降采样的深度图不能直接使用。Mac 的 Metal 模式需要支持 `--gpu-device` 的构建。
- **Brush**　使用支持 `--growth-stop-iter` 和 `--match-alpha-weight` 的 [Brush CLI 0.3.0](https://github.com/ArthurBrussee/brush/releases/tag/v0.3.0)。标准版支持几何初始化、颜色及不透明度训练。持续深度监督还需实现 `BRUSH_PHOTO_TARGETS` 的定制版。附有深度扩展的独立实验包提供 `brush-depth/README.md` 和修改文件。
- **可见性库**　使用与本机 Python 架构一致的 [C++17 动态库](orbit_visibility.cpp)。已有可信且匹配的库时可省略下方编译步骤。

**分发前请复核许可。** 本次实验将 OpenMVS 作为独立安装的命令行工具。所用源码的 [LICENSE](https://github.com/cdcseacave/openMVS/blob/develop/LICENSE) 标注 GNU AGPL 第 3 版。准备商业发行、捆绑分发或提供网络服务时，请结合实际版本、修改内容、集成与部署方式评估许可风险。当前实验没有完成商业许可审查。

## 配置桌面和 Go 命令行

应用启动时读取以下环境变量。更改后请完全退出并从同一终端重启，已打开的应用不会自动继承新环境。

| 变量 | 含义 |
|---|---|
| `JINGGOU_PYTHON` | 安装了 `internal/gaussian/requirements.txt` 中依赖的 Python 解释器 |
| `JINGGOU_BRUSH` | Brush CLI 可执行文件 |
| `JINGGOU_OPENMVS_BIN` | 含两个 OpenMVS 可执行文件的目录，配置该项启用引擎探测 |
| `JINGGOU_ORBIT_LIBRARY` | 可见性动态库。未指定时，桌面在原生转换器旁的 `gaussian` 目录寻找 `orbit_visibility.dll` 或 `orbit_visibility.dylib` |
| `JINGGOU_OPENMVS_BACKEND` | Windows 使用 `cpu`，macOS 默认 `metal`，也可选 `cpu` |
| `JINGGOU_MVS_TOOL` | 可插拔深度后端：实现 COLMAP `geometric.bin` 契约的外部 MVS 可执行文件。配置后优先于 OpenMVS，`JINGGOU_OPENMVS_BIN` 可留空 |
| `JINGGOU_MVS_BACKEND` | 深度计算设备，覆盖 `JINGGOU_OPENMVS_BACKEND`。OpenMVS 只接受 `cpu`/`metal`，外部工具还可用 `vulkan`、`dx12`、`wgpu` |
| `JINGGOU_BRUSH_GUIDED` | 默认 `0`。搭配定制 Brush 时设为 `1`，V7 的深度监督实验使用这一配置。无法确认深度更新时任务会失败 |

### Windows x64

用已加载 MSVC x64 环境的 PowerShell 执行。示例针对本轮代码构建的便携版。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r ..\..\internal\gaussian\requirements.txt
cl /nologo /std:c++17 /O2 /EHsc /LD orbit_visibility.cpp /Fe:orbit_visibility.dll
$env:JINGGOU_PYTHON = (Resolve-Path -LiteralPath ".\.venv\Scripts\python.exe").Path
$env:JINGGOU_BRUSH = "D:\Tools\Brush\brush_app.exe"
$env:JINGGOU_OPENMVS_BIN = "D:\Tools\OpenMVS\bin"
$env:JINGGOU_ORBIT_LIBRARY = (Resolve-Path -LiteralPath ".\orbit_visibility.dll").Path
$env:JINGGOU_OPENMVS_BACKEND = "cpu"
$env:JINGGOU_BRUSH_GUIDED = "0"
& "D:\Tools\Jinggou\osgb-tiles-app.exe"
```

### macOS Apple Silicon

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r ../../internal/gaussian/requirements.txt
clang++ -std=c++17 -O3 -dynamiclib orbit_visibility.cpp -o orbit_visibility.dylib
export JINGGOU_PYTHON="$PWD/.venv/bin/python"
export JINGGOU_BRUSH="$HOME/Tools/Brush/brush_app"
export JINGGOU_OPENMVS_BIN="$HOME/Tools/OpenMVS/bin"
export JINGGOU_ORBIT_LIBRARY="$PWD/orbit_visibility.dylib"
export JINGGOU_OPENMVS_BACKEND=metal
export JINGGOU_BRUSH_GUIDED=0
"/Applications/JingGou.app/Contents/MacOS/JingGou"
```

### 任务 API 与命令行

在包含 V7 的应用中，请查 `GET /api/config`。`gaussianEngines` 应列出 `openmvs`，否则检查 `gaussianOpenMVSError`、`gaussianError`、工具路径及库的架构。启动探测不能替代实际 GPU 训练。向 `POST /api/gaussian/jobs` 提交时，明确指定引擎可以避免沿用旧客户端的默认档位。以下为 Windows 请求体示例。

```json
{
  "input": "D:/UAV/photos",
  "output": "D:/UAV/result-v7",
  "gaussianEngine": "openmvs",
  "quality": "full"
}
```

需要脱离界面运行时，可以在源码树使用同一组环境变量和 Go 工具链，从本说明所在目录启动下方命令。Windows 下把两个目录替换为本机路径。此入口与桌面共用任务处理代码，无需启动 HTTP 服务。

```sh
go -C ../.. run ./cmd/gaussian-reconstruct -engine openmvs -quality full -input "$HOME/UAV/photos" -output "$HOME/UAV/result-v7"
```

直接运行 Python 时请通过参数传入路径。使用下文的 `--complete-structures` 和 `--orbit-library` 组合即可进入当前 V7 管线。只有定制 Brush 才应额外指定 `--guided`。Go 入口内嵌了脚本，源码改动后需要重新构建应用。

## 单独检查 Python 管线

仅检查基础深度、训练及导出时，可以用前文准备好的环境运行下列短训。以下两条命令都没有启用立面与结构处理。

```powershell
& $env:JINGGOU_PYTHON -I -B -X utf8 -u .\portable_mvs.py --input "D:\UAV\photos" --output "D:\UAV\smoke" --openmvs-bin $env:JINGGOU_OPENMVS_BIN --brush $env:JINGGOU_BRUSH --backend cpu --smoke
```

```sh
"$JINGGOU_PYTHON" -I -B -X utf8 -u portable_mvs.py \
  --input "$HOME/UAV/photos" --output "$HOME/UAV/smoke" \
  --openmvs-bin "$JINGGOU_OPENMVS_BIN" --brush "$JINGGOU_BRUSH" \
  --backend metal --smoke
```

## 实验与验收

- `--smoke` 采用最长边 960 像素、120 步、最多 25 万高斯，只用于核对链路。完整训练时，`--complete-structures` 的多视深度长边上限为 2560 px，其余模式为 2048 px。Brush 均使用 1920 px 长边上限、4200 步、最多 125 万高斯和 2 阶球谐。重新运行时更换输出路径。
- 对照深度监督时，使用同一个已改造的 Brush 和同一批原片运行两次，仅第二次添加 `--guided`。该模式使用至少三个独立视角的有效目标，每四步轮换一个目标，默认权重 0.003。法向用于高斯初始化和深度采样。每次从头恢复相机并融合，跨次差异还可能来自重建与训练波动。
- 先看 `conversion-report.json` 的 `registered`、`mvs.count`、`training.splats` 及 `training.guided`。监督模式的 `training.depthUpdates` 应为短训 30 次或常规 1050 次，`training.depthSamples` 应大于零。计数记录通过筛选的训练单元，不能换算为测距精度。后端记录 `depthBackend` 是所请求的匹配模式，`backendLog` 保存部分设备日志，不能由 CPU 型号判断 Brush 显卡。
- 没有可靠定位时，带 `--orbit-library` 的流程和景构的 OpenMVS 任务会停止。只需局部浏览可选桌面 Brush 兼容模式，或直接运行 Python 基础流程，不加可见性库及依赖该库的开关。没有有效地理参考的基础流程不提供 `surface.bin`。
- 若提示 DMap 相机不符，请检查相机是否去畸变、分辨率是否一致，以及外部工具是否另行归一化。若提示未确认监督，请检查 `--brush` 是否指向定制程序并支持 `BRUSH_PHOTO_TARGETS`。若未完成任务，先查看终端错误。临时工作目录在正常退出和异常清理时会被移除。

安装基础依赖后，可从本目录运行 `python -B -m unittest test_openmvs_maps test_multiview_surface test_visual_seeds test_portable_mvs`。用相应虚拟环境的 Python 执行。测试使用合成数据与模拟外部命令，无需 GPU。

## V2 基础流程的视觉和测量分层

以下各节说明 Python 入口保留的实验选项。桌面 OpenMVS 任务直接使用 V7 自动流程，不需要逐项运行历史实验。

- 测量使用经至少三个独立机位核验的表面。单独的 [visual_seeds.py](visual_seeds.py) 为渲染创建一份训练数据，保留相机、RGB 和三站核心点，在核心采样不足的区域加入其他机位可复核的高斯初值。要求交会角大于 2°、轴深差低于 0.6%，对其他视角深度明确显示为空的区域剔除候选。
- 在航拍边缘缺少立体观测时，向下的视线可以使用单幅深度或邻近多视点的局部高度作为低置信度初始位置。这部分仅供外观训练，仍可能出现树冠扁平、墙柱重影和遮挡错位。`training.seeding.peripheral` 统计外围初值，其中 `estimated` 是借助周边高程估计的数量。此类外推不进入测量表面或深度监督。
- 训练时保留照片颜色，加入不透明度损失，适用于主体和地面占主导的真实航拍。对有大量天空的航拍或透明前景，需另行验证。加 `--guided` 才会使用持续的几何深度监督。
- 封装前用初始圆盘半径中位数的 16 倍和第 99 百分位数的 4 倍取较大者，限制过大高斯的各轴标准差，防止远处高斯转到近裁剪面时遮住整幅画面。实际阈值和涉及的高斯数量在 `training.extentControl`。应用于 PLY、SPZ、GLB 和包围盒。

## V3 大角度漫游

在上述命令中指定 `--orbit-library`，即可在 V2 限幅之后、模型导出之前启用 [环绕优化](orbit_refine.py)。省略此参数沿用 V2。需要有可靠的地理参考，场景采用 Z 轴向上的航拍坐标。请只指定自己构建或信任的本地库。该模块使用 CPU，训练阶段依然需要 Brush 支持的 GPU。

1. [C++17 可见性计算](orbit_visibility.cpp) 在每个原片机位按深度合成高斯，记录各高斯的可见权重及主要观测方向。Python 结合多视深度区分遮挡和应当留空的区域。
2. 对主要依靠一个机位的高斯，沿视线收紧过长的轴，选择性地向可支持的表面移动。限制极端长条，用二阶球谐减弱偏离实拍方向时的异常颜色。
3. 用周边低处的颜色和高度轮廓估计有限范围的地面及内缩遮挡层。若墙面候选会挡住已有观测，就向内退让或舍弃。按原片做两次可见性加权颜色修正。优化过程不读取测试相机路径。

### Windows x64

在 x64 Native Tools 命令环境下可用 MSVC 重新编译。已有匹配的库时可跳过编译。以下示例需要带深度扩展的 Brush。

```powershell
cl /nologo /std:c++17 /O2 /EHsc /LD orbit_visibility.cpp /Fe:orbit_visibility.dll
.\.venv\Scripts\python.exe -I -B -X utf8 -u .\portable_mvs.py --input "D:\UAV\photos" --output "D:\UAV\orbit-v3" --openmvs-bin "D:\Tools\OpenMVS\bin" --brush "D:\Tools\Brush\brush_app.exe" --backend cpu --guided --orbit-library .\orbit_visibility.dll
```

### macOS Apple Silicon

```sh
clang++ -std=c++17 -O3 -dynamiclib orbit_visibility.cpp -o orbit_visibility.dylib
.venv/bin/python -I -B -X utf8 -u portable_mvs.py \
  --input "$HOME/UAV/photos" --output "$HOME/UAV/orbit-v3" \
  --openmvs-bin "$HOME/Tools/OpenMVS/bin" --brush "$HOME/Tools/Brush/brush_app" \
  --backend metal --guided --orbit-library ./orbit_visibility.dylib
```

### 复核与限制

- 可加 `--smoke` 验证短训。使用原版 Brush 时去掉 `--guided`，V3 仍可工作。用虚拟环境执行 `python -B -m unittest test_orbit_refine`，设置环境变量 `ORBIT_LIBRARY` 为编译好的库路径可同时验证原生投影和颜色回拟。
- `conversion-report.json` 的 `training.splats` 是输入高斯数，顶层 `splats` 是最终总数。按 PLY 顺序，前 `orbit.original` 个为优化后的主体，之后依次为 `orbit.terrain` 个估计地面点和 `orbit.wall` 个估计遮挡点。后两组不写入 `surface.bin`。立面背后、玻璃、树冠及拍摄范围外仍可能出现平滑色块、层纹或错误遮挡。补面仅供浏览。
- 四景对照复用了同一批 V2 Metal 成品、原片机位和深度，固定训练差异。上述 CLI 会从照片重建，结果可能受训练波动影响。已在 Mac 用 CPU 稠密匹配和 Metal 短训跑通 204 整条链路。Windows x64 动态库用 llvm-mingw 交叉编译并在 Wine 下验证了可见性及颜色计算。仍需 Windows 实机验证 Vulkan 训练。

## V4 实拍约束与大角度遮挡

使用与 V3 相同的本地动态库。额外指定 `--observed-only`，会从 V2 的高斯、相机和深度出发运行 [实拍优化](observed_refine.py)，跳过 V3 的估计地面和遮挡墙。两版不会串联。Windows 上使用无 CUDA 依赖的 OpenMVS CPU 构建和支持当前显卡的 Brush / wgpu。Mac 可用 Metal 做匹配及训练。V4 的可见性、几何和颜色修正均可用 CPU 完成。

在本目录使用 Windows PowerShell，可按下例启动。使用上游 Brush 时去掉 `--guided`。需要兼容的图形驱动，未在 Windows 实机验证完整训练。

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 -u .\portable_mvs.py --input "D:\UAV\photos" --output "D:\UAV\orbit-v4" --openmvs-bin "D:\Tools\OpenMVS\bin" --brush "D:\Tools\Brush\brush_app.exe" --backend cpu --guided --orbit-library .\orbit_visibility.dll --observed-only
```

macOS 命令可沿用 V3 示例，换用全新输出目录并追加 `--observed-only`。如果只核对链路，可加 `--smoke`。完整的四景实验共享原有 V2 Metal 训练结果，重做外观处理与投影。命令行从头估计相机和训练可能产生差异。

### 可选的局部约束

- 204 庭院在常规分辨率下追加 `--photo-outlines examples/courtyard-204.json`。该[示例](examples/courtyard-204.json)是人工在 204 的两张去畸变照片上绘制的轮廓，只适用于同一组相机和照片，不能用于短训尺寸或其他场景。重建后相机内参、裁剪有变化时应重新核对轮廓。窗墙的外观来自实拍，立面垂直于水平面的假设只供漫游使用。
- 692 斜屋面场地较平，仅此组使用 `--flat-ground`。估计地面低端高度后，降低明显在其下方且无任何单站深度吻合的高斯的不透明度。它能减少把屋顶颜色投到地底的错误，也会增加缺口。坡地、沟槽、台阶落差大时可能丢失真实结构。227 与红房子均不使用这两项。
- 227 与红房子使用 `--native-detail`。在去畸变实拍图上按原尺寸再拟合三轮，宽度上限为 2048 像素。只把颜色常数项变化量的 20% 写回高斯，保持透明度、位置和形状。全部采用高分辨率拟合量会放大部分细纹错位。
- 任一选项均会启用 V4，仍须指定 `--orbit-library`。V4 全程不读环绕相机、不使用参考网格。原始的独立测量文件沿用多视融合结果，视觉优化不写入测量层。

### 轮廓文件

`size` 是去畸变图像宽高，原点在左上，像素中心位于半整数坐标。各 `levels` 条目用一组 [照片名、左、上、右、下] 矩形估计屋檐或顶面高度，矩形右、下边界不含。每个区域需有一簇稳定深度，不同机位的高度必须相符。每个 `surfaces` 条目填写标签 `label`、相机文件名 `photo`、多边形 `outline` 和高度名 `level`。

- `edge` 指定屋顶边缘两个端点。以测得高度回投端点，沿竖直方向建立局部窗墙。省略时使用近水平面。单张照片无法证明立面平整、背面形状或厚度。
- 水平檐面可增加第二张照片 `paired` 及其 `pairedOutline`。在 25 个平行高度上比较局部纹理、亮度与深度。弱匹配退回深度图或估计高度。第二视角轮廓限制替换旧点的位置。
- `spacing` 控制去畸变图上的采样间距，单位为像素。启用 `original` 时从同名高分辨率原片获取颜色，通过光流与残余畸变拟合对齐。保留特征的配准残差只用于判断图片对齐。
- 仅在约束区内退休主要依赖这些机位的旧高斯。细分长条后从已有可见表面采样，进行 5 次全局颜色拟合。有轮廓时另做 7 次局部拟合。没有实拍依据的区域可能透明，薄面仍可能在反向观察时出现错误外观。

查看 `conversion-report.json` 中的 `orbit`。最终点数应为 `input + 2 × subdivided + photoSamples + sourceSamples − retired`，缺项视作零。每个局部的 `accepted` 是采用的采样数，`twoDepth` 是其中双站深度吻合的数量。`stereo` 记录两张照片的局部匹配数。两组证据可能重合。数量和训练机位回放均不能作为独立精度证明。运行 `python -B -m unittest test_observed_refine test_orbit_refine test_portable_mvs` 可复核几何及调用路径。

## V5　从照片自动定位稀疏立面

在照片流程里同时启用 `--auto-surfaces` 和 `--orbit-library`。自动模式不能和 `--photo-outlines` 共用。检测流程不读取示例文件或环绕机位，输入只需相机、照片、深度和基础高斯。需要有效的地理参考和向上的高程轴。以下示例采用带深度扩展的 Brush，普通版可去掉 `--guided`。

Windows x64 使用 CPU 版 OpenMVS、Vulkan 版 Brush 和本机 C++17 动态库。请在本手册所在目录执行。

```powershell
.\.venv\Scripts\python.exe -I -B -X utf8 -u .\portable_mvs.py --input "D:\UAV\photos" --output "D:\UAV\orbit-v5" --openmvs-bin "D:\Tools\OpenMVS\bin" --brush "D:\Tools\Brush\brush_app.exe" --backend cpu --guided --orbit-library .\orbit_visibility.dll --auto-surfaces
```

Apple Silicon 使用 Metal 版 OpenMVS 和 Brush。也可加 `--smoke` 做短训，低分辨率会改变检测数量。

```sh
.venv/bin/python -I -B -X utf8 -u portable_mvs.py --input "$HOME/UAV/photos" --output "$HOME/UAV/orbit-v5" --openmvs-bin "$HOME/Tools/OpenMVS/bin" --brush "$HOME/Tools/Brush/brush_app" --backend metal --guided --orbit-library ./orbit_visibility.dylib --auto-surfaces
```

- [自动检测模块](automatic_surfaces.py)先按实测高程的峰值提取屋顶连通域，再从照片的亮度梯度投票选取檐线。对稀疏视角下的浅色直墙，依据檐线沿重力方向展开，在弧面转折、深度突变和遮挡物处截断。仅在几何支撑不足且满足图像条件时提出局部约束。暗色、反光、复杂折面可能漏检或误判。像素轮廓是计算结果。
- 雨檐需两站高度、基线及投影重合度相符。把候选投回另一张照片，裁掉超出其轮廓且无本机位深度依据的部分，再沿高度搜索匹配。未检出合格约束或照片尺寸混用时，仍执行全局可见性检查与颜色拟合。
- 每个高斯中心和外缘在各机位做深度检查。多站反复显示应为空的前景或跨越遮挡边界的高斯会缩小。单机位冲突、缺失深度和被近物遮住本身不会触发中心否决。随后在实拍上重拟合颜色。可信表面少时可能增加空缺。
- `conversion-report.json` 的 `orbit.detected` 保存自动检出轮廓与高程。`occlusion.shrunk` 是缩小数量，`veto` 是其中至少两站显示为空且无中心深度支持的数量。`inferredRear` 仅在两站支持后檐、所有相机都在内侧时报告估计四角，使用 PLY 局部坐标。没有根据推测补墙，也没有修改测量层。没有该字段不代表背面已覆盖。
- 四景对比沿用 V4 的基础训练和相机。204 不附加任何场景选项，692 继承 `--flat-ground`，227 和红房子继承 `--native-detail`。后两项不提供任何人工轮廓。其他场地需根据地形决定是否适合低点过滤。
- 运行 `python -B -m unittest test_automatic_surfaces test_observed_refine test_orbit_refine test_portable_mvs` 复核。Windows x64 动态库已在 Wine 下用 204 成品运行可见性和颜色残差计算，仍需 Windows 实机确认从照片训练到导出。

## V6 引入的实拍与推测分层及当前 V7 命令

`--complete-structures` 包含 V5 的自动几何检测，沿用同一个可见性动态库。它与人工输入 `--photo-outlines` 互斥。当前版本还自动启用 V7 的多视融合和高分辨率细节拟合。实测表面、相机和训练监督始终不读取推测结构。

### 运行

从本说明所在目录执行。Windows 使用 x64 DLL、CPU 版 OpenMVS 和支持 Vulkan 的 Brush，macOS 使用 arm64 动态库和 Metal。命令假设已按前文准备好带深度扩展的 Brush。使用标准 Brush 请去掉 `--guided`。短训可追加 `--smoke`，结果只用于检查链路，检测器可能因分辨率或深度缺失而放弃补全。

```powershell
& $env:JINGGOU_PYTHON -I -B -X utf8 -u .\portable_mvs.py --input "D:\UAV\photos" --output "D:\UAV\orbit-v7" --openmvs-bin $env:JINGGOU_OPENMVS_BIN --brush $env:JINGGOU_BRUSH --backend cpu --guided --orbit-library $env:JINGGOU_ORBIT_LIBRARY --complete-structures
```

```sh
"$JINGGOU_PYTHON" -I -B -X utf8 -u portable_mvs.py \
  --input "$HOME/UAV/photos" --output "$HOME/UAV/orbit-v7" \
  --openmvs-bin "$JINGGOU_OPENMVS_BIN" --brush "$JINGGOU_BRUSH" \
  --backend metal --guided --orbit-library "$JINGGOU_ORBIT_LIBRARY" --complete-structures
```

## 可插拔深度后端

深度图的来源可以在不改动融合、测量表面和 Brush 目标的前提下替换。三种取值都产出同一份
`dataset/stereo/{depth_maps,normal_maps}/<name>.geometric.bin`，下游只认这个契约。

| `--depth-backend` | 行为 |
|---|---|
| `openmvs`（默认） | 沿用 `InterfaceCOLMAP` + `DensifyPointCloud`，把私有 D2 `.dmap` 转换成 `geometric.bin` |
| `external` | 调用 `--mvs-tool` 指定的外部可执行文件，直接产出 `geometric.bin`，然后只做校验直通 |
| `precomputed` | 直接校验已有的 `geometric.bin`，用于离线回放、单元测试或独立工具集成 |

外部工具的调用契约固定为
`--dataset <work/dataset> --output <work/dataset/stereo> --backend <cpu|metal|vulkan|dx12|wgpu> --max-resolution <width>`。
它必须为每张已配准照片写出深度与法向图（`width&height&channels&` 头 + 行主序 f32，法向为相机坐标系单位向量或零），
可选写出 `confidence_maps/<name>.geometric.bin`（取值 `[0, 1]`），并在日志里回显 `backend=<请求的设备>`；
缺少这一行会判定为后端被静默降级并失败。可选的 `openmvs.ply` 等价候选点云缺失时，
`multiview_surface.combine` 只用已验证的主点云继续，不报错。

### 几何与可见性

[建筑先验模块](architectural_prior.py)把不同机位的深度突变方向转换到世界坐标，用法向一致性和跨边界重复投票限制高斯的法向厚度与沿边界法线的扩散。保留另外两个切向。自动检出轮廓后，先将原片中可见权重较高的高斯恢复到基底参数，再按轮廓拟合颜色。V7 已移除按推测后檐削减基底高斯的步骤。其余场景按实拍进行低权重颜色拟合。

如果有可定位的后檐、所有相机都在内侧且能检测出相邻墙面上的重复窗格，就沿重力方向展开侧墙，排除散乱纹理和疑似文字。模块至少需要五个候选窗格、三排和两列，并检查宽高与间距的一致性。窗距、楼层位置、材料和亮度来自侧墙。背向开间、窗洞深度、窗台、墙脚和转角厚度是建筑假设。屋顶缺口根据屋面高度众数和原片投影估计。投影时检查深度冲突，再从登记相机渲染合成层，移除可见贡献过大的推测点。缺乏充分依据时只优化基底。

### 输出与局限

- `observed.ply` 只含实拍基底。V5 已包含从单张照片推算的立面位置，有纹理也不代表几何经过双站验证。
- `inferred.ply` 单独存放推测。没有推测时省略此文件。外部高斯工具可在同一局部坐标系加载这两个文件。景构通过 `observed.json` 和 `tileset.json` 切换预览。
- `model.ply` 将基底置前、推测置后，SPZ 和 GLB 也是合成版。不要将它们与分层文件重复加载。独立测量使用原有 `surface.bin`。
- `conversion-report.json` 的 `orbit` 沿用 V5 的处理记录，`layers` 给出图层文件、点数、顺序及推测依据。`planeConstrained` 和 `edgeConstrained` 是保护高可见点之前的候选计数。若有 `layers.rear`，其中 `windowSamples` 是侧面样本数，`estimatedColumns` 和 `observedRowCenters` 用于推测背面窗格。不能据此确认门窗布局、楼层或尺寸。
- 透光可能来自未拍到的路面、树木、天井或遮挡物。避免把它们都当成缺墙。深度错误、非直角楼体和不同外立面材质会导致推测偏差。
- 复核命令为 `python -B -m unittest test_architectural_prior test_automatic_surfaces test_orbit_refine test_portable_mvs`。设置 `ORBIT_LIBRARY` 为动态库路径可运行原生可见性用例。
