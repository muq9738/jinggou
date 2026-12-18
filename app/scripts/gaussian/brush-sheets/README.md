# 景构多视表面监督扩展

用于 [Brush 0.3.0](https://github.com/ArthurBrussee/brush/releases/tag/v0.3.0) 的独立实验构建。[准备脚本](prepare.py)在新目录复制编译所需的源码，向 brush-train 接入 [stereo.rs](stereo.rs)。保留原项目的 [Apache 2.0 许可](LICENSE) 和源码声明。单独安装的 OpenMVS 有自己的许可条件。

在本目录内启动 Python，传入已解压的 Brush 源码和全新构建路径。使用 Rust 2024 版语法。训练和涉及梯度的测试需要本机支持 wgpu 的显卡。

~~~powershell
python .\prepare.py D:\src\brush D:\build\brush-sheets
Set-Location D:\build\brush-sheets
cargo test --release -p brush-train --lib stereo::tests -- --nocapture
cargo build --release --bin brush_app
$env:JINGGOU_BRUSH = "$PWD\target\release\brush_app.exe"
$env:JINGGOU_PHOTO_SHEETS = "1"
~~~

~~~sh
python3 prepare.py "$HOME/src/brush" "$HOME/build/brush-sheets"
cd "$HOME/build/brush-sheets"
cargo test --release -p brush-train --lib stereo::tests -- --nocapture
cargo build --release --bin brush_app
export JINGGOU_BRUSH="$PWD/target/release/brush_app"
export JINGGOU_PHOTO_SHEETS=1
~~~

随后在同一环境中按[多视重建说明](../PORTABLE_MVS.md)配置外部工具并启动景构。照片端自动生成深度目标与权重图。若从 Python 命令行启动，使用 `--complete-structures --photo-sheets` 和可见性库。新构建不接受旧的单独深度训练选项。关闭表面监督后，深度版实验仍需搭配原来的训练器。

## 数据和梯度

- 针孔相机按去畸变后的像素中心定位，轴向深度记为 z。q 为 1 / (1 + z d0 / (f B))，d0、焦距 f、基线 B 来自深度目标。仅使用标定通过的照片。在独立渲染中用零阶球谐系数表示 q、64 倍的 (q − 0.5)² 以及常数 1，背景置零。第三个通道作为可微的累计光学权重。
- 第一个通道除以累计权重得到均值。第二个通道先消除比例，再由均值得方差。仅对目标存在、累计透明度足够、方差和深度残差均小的像素施加均值、厚度与斜率损失。相距很远的多层贡献不应被强制拉到中间。
- 水平和垂直差分只跨有效且相邻目标连续的像素。用差分的离散散度回传，避免 wgpu 对重叠切片的读写冲突。轴向中心、旋转、尺度和不透明度接收梯度。辅助通道不改变外观球谐系数，不对排序或投影位置求导。
- 原图权重 w 的下限是 64/255。颜色损失乘 w。不透明度目标为 1，损失乘 w²，避免把置信度当成物体应有的透明度。遮挡区域仍可能出现错误表面，约束通过并不保证重建正确。
- 训练每四步轮换一个目标。正式运行应有 1050 条 depth_step 记录，短测为 30 条。任务同时检查视图数、损失有限性、有效像素数和权重图标志。几何监督只作用于外观训练，不回写测量表面。
