# JingGou 三维语义分割与独立资产提取接口规范

本文档说明 JingGou 实景三维语义分割与资产提取模块（Phase 1–4）的完整接口规范，覆盖 Python CLI、Go 任务系统与 HTTP API、Web 3D 交互纠错以及供下游（如 `FrameTrail/realworld`）消费的资产契约。

---

## 一、核心设计原则

1. **普通重建零侵入**：`jobs.Spec` 的语义字段（`semanticAnalysis`、`semanticBackend`、`semanticExport`、`sourceJobId`）默认均为零值/`false`。未开启时，格式转换、`mesh`、`brush`、`cuda`、`openmvs` 与 `osgb-tiles` 行为 100% 保持原样。
2. **非破坏式资产接口**：原始 `3dtiles/`、`osgb/`、`pcd/`、`model.ply` 等产物原样不动。语义结果与人工修订以伴生文件形式存放于 `semantic/` 子目录。
3. **无自制哈希或内容锁**：所有清单与修订记录（`semantic_manifest.json`、`semantic_overrides.json`）仅使用业务对象 ID、坐标变换与真实消费字段，**不包含**任何自制哈希、摘要、指纹或整包锁死字段。
4. **本地离线运行**：2D/3D 推理、实例分割、交互修订与多格式导出全部在本机运行（Apple Silicon MPS / NVIDIA CUDA / CPU），不上传航拍或地理数据。

---

## 二、语义类别字典（Taxonomy v1）与 FrameTrail 层映射

`semantic_labels.npy` 为一维 `uint8` 数组，**长度与目标点云顶点数 $N$ 严格一致且索引 1:1 保持不变**（可用 `np.load(path, mmap_mode="r").reshape(-1)` 直接读取）。

| `class_id` | 英文标识 (`key`) | 中文名称 | 默认 `FrameTrail layer` | 说明 |
| --- | --- | --- | --- | --- |
| `0` | `unknown` | 未知/遮挡/低置信度 | `0` | 保留未知表达，不伪造完整度 |
| `1` | `ground_terrain` | 裸地/地形/农田 | `0` | 地面基底层 |
| `2` | `road_paved` | 道路/巷道/硬化地面 | `0` | 地面基底层 |
| `3` | `courtyard_wall` | 院落/围墙/低矮附属设施 | `0` | 院落与围墙（实例级） |
| `4` | `water` | 水体 | `0` | 地面水体 |
| `5` | `building` | 建筑物主体 | `1` | 建筑主体层（父实例） |
| `6` | `roof` | 屋顶 | `1` | 建筑屋顶层（子实例，可挂靠 `building`） |
| `7` | `solar_panel` | 光伏板/光伏阵列 | `1` | 建筑附属层（可挂靠 `roof`/`building`） |
| `8` | `tree_canopy` | 树木/树冠 | `2` | 冠层植被层（实例级） |
| `9` | `shrub_grass` | 灌木/草地/低矮植被 | `2` | 低矮植被层 |
| `10` | `vehicle` | 车辆 | `0` | 可移动物体（实例级） |
| `11` | `person_movable` | 人员及其他可移动物体 | `0` | 可移动物体（实例级） |
| `12` | `anomaly_low_support` | 重建异常/低支持度区域 | `0` | 多视角支持度异常点 |

---

## 三、数据产物与下游消费契约（FrameTrail 对齐）

输出目录 `semantic/` 结构如下：

- `semantic_manifest.json`（`schema: "uavtools.semantic_assets.v1"`）：
  - `coordinate_frame`：`local_enu_z_up`（单位 `meter`），包含 `enu_to_ecef_column_major` 4×4 列主序矩阵。
  - `taxonomy` & `frametrail_class_to_layer`：供 `FrameTrail/realworld` `layering.method = "semantic_mask"` 直接映射。
  - `bindings`：点云（`points`）、网格面片（`mesh`）、3DGS（`gaussian`）与 `3D Tiles 1.1`（`tileset_mesh_3d`、`tileset_gaussian_3d`）绑定索引。
  - `instances`：实例清单，含 `instance_id`、`object_id`、`semantic_class_id`、`parent_instance_id`、`children_instance_ids`、`bbox_min`/`bbox_max`、`oriented_bbox`、`area_m2`、`confidence`、`effective_views`、`support_ratio`、`quality_hint`、`exports`。
  - `coverage_summary`：类别点数统计与覆盖比例。
  - `overrides_history`：人工纠错业务修订记录（合并/拆分/重分类历史）。
- `semantic_labels.npy` (`uint8`, shape `(N,)`) & `instance_ids.npy` (`int32`, shape `(N,)`) & `semantic_confidence.npy` (`float32`, shape `(N,)`)。
- `semantic_overrides.json`（`schema: "uavtools.semantic_overrides.v1"`）：非破坏式人工交互修订日志。
- `exports/`：
  - `exports/full_scene/semantic_cloud.{ply,pcd}`：全场景带 `semantic_class`、`instance_id`、`confidence` 属性的二进制点云。
  - `exports/classes/<class_key>.{ply,pcd,obj,glb,_gs.ply,_gs.spz}`：按类别提取的资产。
  - `exports/assets/<object_id>.{ply,pcd,obj,glb,_gs.ply,_gs.spz}`：按实例提取的资产（整栋 `building` 自动聚合其子 `roof` 与 `solar_panel`，保持局部 ENU 原点，附带 `local_enu_transform`）。
  - `exports/3dtiles_mesh/tileset.json`：含 `EXT_mesh_features`（`_FEATURE_ID_0`）与 `EXT_structural_metadata`（`class_id`、`class_key`、`instance_id`、`parent_instance_id`、`confidence`）的 3D Tiles 1.1 网格瓦片集，标准 `Cesium 1.136` 可直接 `Cesium3DTileStyle` 着色和 `scene.pick` 拾取。

---

## 四、零 Python 原生 C++20 引擎（`uav-semantic`）与离线模型导出

推荐优先使用原生 C++20 流式语义引擎 `uav-semantic`（内置双平台各自最优底层，零 Python 运行时依赖）：

- **macOS M2+（Apple Silicon）**：Apple Metal Compute 统一内存零拷贝 3D 回投 & 16×16 Tile 3DGS 反投 + ONNX Runtime CoreML EP（`MLProgram` + `MLComputeUnits=ALL`，ANE + Metal GPU FP16）+ 原生 `ImageIO` 解码。
- **Windows 10+（NVIDIA GPU）**：动态加载 `uav_semantic_cuda.dll`（CUDA 流式 3D 回投 & 16×16 Tile `__shared__` 3DGS 核）+ ONNX Runtime TensorRT EP（FP16 引擎缓存）/ CUDA EP + 原生 Win32 WIC 解码；无独显时自动回退至 AVX2 多线程 SIMD。
- **核心算法升级**：64-bit Morton 512K 滑窗流式回投、子模关键帧优选（`--keyframe-ratio`）、法向/色差感知 3D 表面保边 Graph-Cut、Flat-Hash 超点与 RANSAC 建筑→屋顶→光伏层级、3DGS 7-极点各向异性椭球空间积分与无损 `_FEATURE_ID_0` Draco/Meshopt 压缩 3D Tiles 1.1 直出。

```bash
# 开发者侧导出静态航拍 ONNX 模型（一次性，运行时无需 Python）
.agent/venv-semantic/bin/python tools/semantic_model_export/export_models.py --out-dir .agent/semantic-models

# 运行零 Python 原生 C++20 引擎（自动探测 Metal/CUDA 与 CoreML/TensorRT）
uav-semantic --capabilities
uav-semantic --work-dir /path/to/workspace --out-dir /path/to/workspace/output/semantic --models-dir .agent/semantic-models --export
```

### 4.1 兼容 Python CLI 接口（`app/internal/semantic/cli.py`）

使用隔离环境（默认 `.agent/venv-semantic/bin/python`）运行：

```bash
PYTHONPATH=app/internal .agent/venv-semantic/bin/python -m semantic.cli \
  --work-dir /path/to/workspace \
  --out-dir /path/to/workspace/output/semantic \
  --backend hybrid \
  --export
```

支持模式与关键参数：
- **原生工作空间模式**：`--work-dir <dir>`（自动读取 `dataset/sparse`、`dataset/images`、`scene.json` 及 `pcd/cloud_merged.pcd` / `mvs/scene_dense.ply` / `model.ply`）。
- **外置对齐场景模式**：`--cameras-json undistorted_cams_v2.json --images-dir <dir> --points <npz|ply|pcd> [--zmaps-npz mesh_and_zmaps.npz] [--gs-ply model.ply]`。
- **交互纠错修订**：`--out-dir <semantic_dir> --override-file op.json` 或 `--override-json '{"action":"merge","instance_ids":[101,102]}'`（支持 `reclassify` / `merge` / `split`）。
- **预览属性流生成**：`--out-dir <semantic_dir> --points-stream --stream-target auto --max-stream-points 400000`。
- **增量重导出**：`--out-dir <semantic_dir> --export-only [--export-classes ...] [--export-instances ...]`。

---

## 五、Go 任务系统与 HTTP API

### 5.1 任务参数扩展（`jobs.Spec`）
在 `POST /api/gaussian/jobs`（或 `POST /api/jobs`）提交实景网格 / 高斯泼溅任务时，可选传入：
- `semanticAnalysis` (`bool`, 默认 `false`)：重建完成后增量执行三维语义分割；
- `semanticBackend` (`"hybrid"` | `"mask2former"`, 默认 `"hybrid"`)；
- `semanticExport` (`bool`, 默认 `false`)：是否在语义分析后自动导出多格式资产；
- `sourceJobId` (`string`)：关联历史已完成任务的任务 ID（由追加语义接口自动填充）。

### 5.2 运行时配置（`/api/gaussian/runtime`）
- `GET /api/gaussian/runtime` 返回 `semantic` 组件状态（`ready`、`path`、`source`、`device`、`modelsReady`、`models`、`detail`）。
- `PUT /api/gaussian/runtime/settings` 支持持久化 `semanticPython` 与 `semanticDevice`（`""` / `"mps"` / `"cuda"` / `"cpu"`）。
- `POST /api/gaussian/runtime/install` 支持 `component: "semantic"`（`mode: "system-python"` 或 `"use-existing"`）按需配置独立语义虚拟环境。

### 5.3 任务语义接口（同时注册于 `/api/jobs/{id}/semantic...`、`/api/gaussian/jobs/{id}/semantic...`、`/api/conversions/jobs/{id}/semantic...`）
- `POST /api/{scope}/jobs/{id}/semantic`：对已完成任务追加三维语义分析任务（复用原任务 `dataset/`、`mvs/`、`output/`；若历史任务未保留 `dataset/sparse`，自动按原照片目录增量恢复空三缓存后执行，支持取消与断线恢复）。
- `GET /api/{scope}/jobs/{id}/semantic/manifest`：返回 `semantic_manifest.json`。
- `GET /api/{scope}/jobs/{id}/semantic/points?target=auto|points|gaussian&maxPoints=400000&format=bin|json`：返回紧凑 Float32 步长 6（`[x, y, z, class_id, instance_id, confidence]`）点云属性流或 JSON。
- `POST /api/{scope}/jobs/{id}/semantic/overrides`：提交 `reclassify` / `merge` / `split` 修订并即时同步 `.npy`、`semantic_overrides.json` 与 `semantic_manifest.json`。
- `POST /api/{scope}/jobs/{id}/semantic/export`：按指定 `classes`、`instances`、`fullCloud`、`tiles3d` 调用 `exporter.py` 导出资产并返回下载地址前缀 `filesBaseUrl`。
- `GET /api/{scope}/jobs/{id}/semantic/files/{path...}`：通过 `os.OpenRoot` 安全读取或下载导出的 GLB / OBJ / PLY / PCD / 3DGS / 3D Tiles 文件（加 `?download=1` 触发附件下载）。

---

## 六、Web 控制台与 3D 预览交互

1. **主工作台**：
   - 新建「实景网格」与「高斯泼溅」弹窗默认关闭语义分割开关；勾选后可选择推理后端与自动导出。
   - 已完成任务详情页提供「追加语义分析」按钮及语义覆盖率/实例摘要；引擎管理面板展示「三维语义分割环境」状态。
2. **Cesium 3D 预览（`viewer.html` / `viewer.js` / `semantic-viewer.js`）与 Three.js 轻量预览（`preview.html` / `preview.js`）**：
   - 仅当任务存在 `semantic_manifest.json` 时激活右上「语义」按钮与左侧控制面板；无语义数据时对普通看图零干扰。
   - **渲染模式**：实景真彩色 / 语义类别着色 / 实例随机着色 / 置信度热力图（Mesh 借助 `Cesium3DTileStyle` 读取 `EXT_structural_metadata`；Gaussian/点云通过 `PointPrimitiveCollection` 着色）。
   - **类别显隐与孤立**：支持按类别勾选显隐、单类「孤立」查看与「全部显示」复位。
   - **实例拾取**：Mesh 通过 `scene.pick` 读取 `_FEATURE_ID_0` 属性，Gaussian/点云通过 `viewer-measure.js` 导出的 `buildPickGrid` + `visitRay` 空间网格拾取返回 `instance_id`、父子层级与置信度。
   - **交互纠错与一键导出**：支持单选/多选实例执行「重分类」「合并选中实例」「拆分实例（主轴/空间区域/X轴平面）」并实时回写，支持一键导出选中实例、可见类别或全场景资产并直接下载。
