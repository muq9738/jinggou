"""Install optional prebuilt Windows dependencies and run the product GPU preflight."""
import argparse
import os
import platform
from pathlib import Path
import subprocess
import sys
import venv

SOURCE = Path(__file__).resolve().parents[2] / "internal/gaussian"


def install(directory):
    if sys.version_info[:2] != (3, 10) or platform.machine().lower() != "amd64" or sys.maxsize <= 2**32:
        raise ValueError("预编译环境使用 64 位 CPython 3.10，请用 py -3.10-64 启动")
    if directory.exists() and not (directory / "pyvenv.cfg").is_file() and any(directory.iterdir()):
        raise ValueError("请选择空目录或已创建的专用虚拟环境")
    venv.EnvBuilder(with_pip=True).create(directory)
    python = directory / "Scripts/python.exe"
    pip = [python, "-I", "-m", "pip", "install", "--only-binary=:all:"]
    subprocess.run(pip + ["--upgrade", "pip"], check=True)
    subprocess.run(pip + ["--index-url", "https://download.pytorch.org/whl/cu124",
                          "torch==2.4.1+cu124"], check=True)
    subprocess.run(pip + ["--find-links", "https://docs.gsplat.studio/whl/pt24cu124/gsplat/",
                          "gsplat==1.5.3+pt24cu124", "torch==2.4.1+cu124",
                          "-r", SOURCE / "requirements-cuda.txt"], check=True)
    subprocess.run([python, "-I", "-m", "pip", "check"], check=True)
    return python


def check_colmap(exe):
    if not exe.is_file() or exe.suffix.lower() != ".exe":
        raise ValueError("请传入 COLMAP 压缩包中 bin 目录下的 colmap.exe 完整路径")
    env = dict(os.environ, PATH=str(exe.parent) + os.pathsep + os.environ.get("PATH", ""),
               QT_PLUGIN_PATH=str(exe.parent.parent / "plugins"))
    help_text = subprocess.run([exe, "patch_match_stereo", "-h"], check=True, timeout=30, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout
    for key in (b"geom_consistency", b"filter", b"gpu_index"):
        if b"PatchMatchStereo." + key not in help_text:
            raise ValueError("此版本不支持所需的 PatchMatch 参数，请安装带 CUDA 的 COLMAP")


def check_python(python):
    if not python.is_file():
        raise ValueError("未找到虚拟环境，首次安装请指定 --install")
    options = [python, "-I", "-B", "-X", "utf8", "-u"]
    # Load these native libraries in different processes, just like the product.
    subprocess.run(options + ["-c", "import numpy, plyfile, pyproj, scipy.spatial, PIL.Image, pycolmap; "
                              "from pycolmap import stereo_fusion, StereoFusionOptions, "
                              "create_pose_prior_bundle_adjuster, UndistortCameraOptions, "
                              "FeatureExtractionOptions; print('pycolmap', pycolmap.__version__)"], check=True)
    subprocess.run(options + [SOURCE / "cuda_train.py", "--check"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--colmap", type=Path, required=True, help="本机 CUDA 版 colmap.exe")
    parser.add_argument("--venv", type=Path, default=Path(".agent/gaussian-cuda"), help="专用 Python 环境")
    parser.add_argument("--install", action="store_true", help="创建虚拟环境并联网安装预编译依赖")
    parser.add_argument("--run", nargs=argparse.REMAINDER, help="最后一个选项，后接景构或测试程序路径及参数")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("此安装入口仅用于 Windows x64")
    directory = args.venv.resolve()
    colmap = args.colmap.resolve()
    check_colmap(colmap)
    python = install(directory) if args.install else directory / "Scripts/python.exe"
    check_python(python)
    print("已通过 COLMAP 参数检查和 gsplat 正反向自检。尚未执行照片重建。", flush=True)
    if args.run:
        env = dict(os.environ, JINGGOU_PYTHON=str(python), JINGGOU_COLMAP=str(colmap))
        subprocess.run([Path(args.run[0]).resolve(), *args.run[1:]], env=env, check=True)
    else:
        for name, value in (("JINGGOU_PYTHON", python), ("JINGGOU_COLMAP", colmap)):
            print(f"$env:{name} = '" + str(value).replace("'", "''") + "'")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Windows CUDA 环境检查失败，{exc}")
