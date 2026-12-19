#!/usr/bin/env python3
"""在 macOS 上用 llvm-mingw 交叉编译 JingGou Windows x64 原生引擎，并用 MyGo + NSIS 打出安装包。

资源目录（DLL、OSG 插件、FFmpeg、许可文件）可复用上一版整包目录或 .tar.gz 归档：
--base 指向包含 bin/native-runtime.json 与 licenses/ 的目录或对应 tar.gz。
脚本重新编译 osgb-tiles.exe、orbit_visibility.dll、jinggou_mesh_polish.exe、jinggou-semantic.exe
与主程序，重写资源清单并用 Wine + llvm-readobj 核验，最后由 MyGo 调用本机 makensis 生成安装包。

前置：python3 app/scripts/fetch_windows_toolchain.py --work <目录>；brew install makensis llvm
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

SCRIPT = Path(__file__).resolve()
APP = SCRIPT.parents[1]
ROOT = APP.parent
sys.path.insert(0, str(SCRIPT.parent))
import build  # noqa: E402

PLATFORM = 'windows-amd64'


def run(command, cwd=None, env=None):
    print('+', ' '.join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], cwd=cwd, env=env, check=True)


def version():
    return json.loads((APP / 'mygo.json').read_text(encoding='utf-8'))['version']


def wine_binary(work):
    found = sorted(work.glob('*.app/Contents/Resources/wine/bin/wine'))
    if not found:
        raise SystemExit(f'缺少 Wine：先运行 fetch_windows_toolchain.py --work {work}')
    return found[0]


def kill_wineserver(wine, prefix):
    """结束该 prefix 的 wineserver，避免 winedevice.exe 服务进程常驻。"""
    wineserver = Path(wine).parent / 'wineserver'
    command = [str(wineserver), '-k'] if wineserver.exists() else [str(wine), 'wineserver', '-k']
    env = dict(os.environ, WINEPREFIX=str(prefix), WINEDEBUG='-all')
    try:
        subprocess.run(command, env=env, timeout=60, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        print(f'wineserver -k 未完成：{error}', flush=True)


def build_native(work):
    llvm_dirs = sorted(path for path in work.glob('llvm-mingw-*') if path.is_dir())
    if not llvm_dirs or not (work / 'clang64').is_dir() or not (work / 'windows-x64.cmake').is_file():
        raise SystemExit(f'工具链不完整：先运行 fetch_windows_toolchain.py --work {work}')
    build_dir = work / 'build'
    sources = sorted((APP / 'build').glob('*/_deps'))
    if not sources:
        raise SystemExit('缺少 PROJ/Draco/Basis 源码缓存：先执行一次 macOS native 构建')
    if not (build_dir / 'build.ninja').is_file():
        run(['cmake', '-S', ROOT / 'native', '-B', build_dir, '-G', 'Ninja',
             '-DCMAKE_BUILD_TYPE=Release', f'-DCMAKE_INSTALL_PREFIX={build_dir / "install"}',
             f'-DCMAKE_TOOLCHAIN_FILE={work / "windows-x64.cmake"}',
             f'-DCMAKE_PREFIX_PATH={work / "clang64"}', f'-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES={work / "entry.cmake"}',
             f'-DFETCHCONTENT_SOURCE_DIR_PROJ={sources[0] / "proj-src"}',
             f'-DFETCHCONTENT_SOURCE_DIR_DRACO={sources[0] / "draco-src"}',
             f'-DFETCHCONTENT_SOURCE_DIR_BASIS_UNIVERSAL={sources[0] / "basis_universal-src"}'])
    run(['ninja', '-C', build_dir, 'osgb-tiles'])
    binary = build_dir / 'osgb-tiles.exe'
    if not binary.is_file():
        raise SystemExit(f'交叉编译没有产出 {binary}')
    return binary


def capabilities(work, binary):
    prefix = work / 'wineprefix'
    wine = wine_binary(work)
    env = dict(os.environ, WINEPREFIX=str(prefix), WINEDEBUG='-all', WINEDLLOVERRIDES='mscoree,mshtml=')
    try:
        output = subprocess.run([str(wine), str(binary), '--capabilities'], env=env, check=True,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=180).stdout
    finally:
        kill_wineserver(wine, prefix)
    return json.loads(output)


def prepare_base_dir(work, base_arg):
    base_path = base_arg.resolve()
    if base_path.is_dir():
        if not (base_path / 'bin' / 'native-runtime.json').is_file():
            raise SystemExit(f'{base_path} 不是打包后的 Windows 资源目录')
        return base_path
    if base_path.is_file() and (base_path.name.endswith('.tar.gz') or base_path.name.endswith('.tgz')):
        extracted = work / 'runtime-base-extracted'
        if extracted.exists():
            shutil.rmtree(extracted)
        extracted.mkdir(parents=True)
        with tarfile.open(base_path, 'r:*') as tf:
            for member in tf.getmembers():
                parts = Path(member.name).parts
                if 'bin' in parts or 'licenses' in parts:
                    idx = parts.index('bin') if 'bin' in parts else parts.index('licenses')
                    rel = Path(*parts[idx:])
                    dest = extracted / rel
                    if member.isdir():
                        dest.mkdir(parents=True, exist_ok=True)
                    elif member.isfile():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with tf.extractfile(member) as src, dest.open('wb') as dst:
                            shutil.copyfileobj(src, dst)
        if not (extracted / 'bin' / 'native-runtime.json').is_file():
            raise SystemExit(f'归档 {base_path} 中缺少 bin/native-runtime.json')
        return extracted
    raise SystemExit(f'--base 必须是 Windows 资源目录或 .tar.gz 归档：{base_path}')


TOP_LEVEL_SKIPS = {'build', 'dist', 'sdk', 'resources'}


def stage_ignore(directory, names):
    top = Path(directory) == APP
    return [n for n in names if n in ('.DS_Store', '__pycache__') or top and n in TOP_LEVEL_SKIPS]


def stage(work, binary, base, current_version):
    workspace = work / 'package'
    if workspace.exists():
        shutil.rmtree(workspace)
    shutil.copytree(APP, workspace / 'app', ignore=stage_ignore)
    resources_root = workspace / 'app' / 'resources'
    resources_root.mkdir()
    for shared in (APP / 'resources').iterdir():
        if shared.is_file():
            shutil.copy2(shared, resources_root / shared.name)
    resources = resources_root / PLATFORM
    shutil.copytree(base, resources)
    # Remove any stale renamed binaries from older uav-tools runtime bases.
    for obsolete in ('uav-semantic.exe', 'uav_mesh_polish.exe'):
        obsolete_path = resources / 'bin' / obsolete
        if obsolete_path.is_file():
            obsolete_path.unlink()
    previous = json.loads((resources / 'bin' / 'native-runtime.json').read_text(encoding='utf-8'))
    shutil.copy2(binary, resources / 'bin' / 'osgb-tiles.exe')
    orbit_src = APP / 'scripts' / 'gaussian' / 'orbit_visibility.cpp'
    polish_src = APP / 'scripts' / 'gaussian' / 'mesh_polish.cpp'
    llvm_dirs = sorted(path for path in work.glob('llvm-mingw-*') if path.is_dir())
    if llvm_dirs:
        cxx = llvm_dirs[0] / 'bin' / 'x86_64-w64-mingw32-clang++'
        if orbit_src.is_file():
            run([cxx, '-O3', '-shared', '-std=c++17', '-static',
                 str(orbit_src), '-o', str(resources / 'bin' / 'orbit_visibility.dll')])
        if polish_src.is_file():
            run([cxx, '-O3', '-std=c++17', '-pthread', '-static',
                 str(polish_src), '-o', str(resources / 'bin' / 'jinggou_mesh_polish.exe')])
        sem_dir = ROOT / 'native' / 'semantic'
        if (sem_dir / 'main_cli.cpp').is_file():
            sem_cmd = [
                cxx, '-O3', '-std=c++20', '-pthread', '-static', '-DUAVSEM_NO_ZLIB=1',
                f'-I{ROOT / "native" / "third_party"}',
                f'-I{ROOT / "native" / "src"}',
                f'-I{sem_dir}',
            ]
            ort_candidates = [
                Path('/opt/homebrew/opt/onnxruntime/include/onnxruntime'),
                ROOT / 'native' / 'third_party' / 'onnxruntime',
            ]
            for ort_inc in ort_candidates:
                if (ort_inc / 'onnxruntime_c_api.h').is_file():
                    sem_cmd += ['-DUAVSEM_HAS_ORT_HEADERS=1', f'-I{ort_inc}']
                    break
            sem_cmd += [
                str(sem_dir / 'npy_npz_io.cpp'),
                str(sem_dir / 'morton_spatial.cpp'),
                str(sem_dir / 'backproject_crf.cpp'),
                str(sem_dir / 'backend_cpu_simd.cpp'),
                str(sem_dir / 'instances_hierarchy.cpp'),
                str(sem_dir / 'gaussian_semantics.cpp'),
                str(sem_dir / 'exporter_3dtiles.cpp'),
                str(sem_dir / 'overrides_stream.cpp'),
                str(sem_dir / 'inference_2d_ort.cpp'),
                str(sem_dir / 'windows' / 'backend_win_cuda_loader.cpp'),
                str(sem_dir / 'main_cli.cpp'),
                '-lpsapi', '-lole32', '-lwindowscodecs', '-luuid', '-lshell32',
                '-o', str(resources / 'bin' / 'jinggou-semantic.exe'),
            ]
            run(sem_cmd)
    env = dict(os.environ, GOOS='windows', GOARCH='amd64', CGO_ENABLED='0')
    run(['go', 'build', '-trimpath', '-o', resources / 'osgb-tiles-browser.exe', './cmd/osgb-tiles-app'],
        cwd=workspace / 'app', env=env)
    (resources / 'Start Browser.cmd').write_text(
        '@echo off\ncd /d "%~dp0"\n"%~dp0osgb-tiles-browser.exe" --browser\nif errorlevel 1 pause\n',
        encoding='ascii', newline='\r\n')
    manifest = json.loads((APP / 'mygo.json').read_text(encoding='utf-8'))
    app_name = manifest.get('name', 'JingGou')
    slug = manifest.get('slug', 'jinggou')
    (resources / 'README-Windows.txt').write_text(
        'Windows x64 完整包：请先解压整个目录，保留 bin、插件、DLL 和 licenses。\n'
        f'便携桌面包：双击 {app_name}.exe，打开桌面界面并自动启用内置 HTTPS 服务（0.0.0.0:42225）。\n'
        f'可选个人安装：运行 {slug}-setup-*.exe，默认安装到当前用户的 LocalAppData\\Programs，无需管理员权限。\n'
        '没有 WebView2 或不想安装：运行 Start Browser.cmd；在浏览器手动填写本机路径，按终端 Ctrl+C 停止。\n'
        '若需要桌面窗口，可从微软下载 WebView2 安装器，以普通用户身份运行：\n'
        'https://go.microsoft.com/fwlink/p/?LinkId=2124703\n', encoding='utf-8-sig')
    found = capabilities(work, resources / 'bin' / 'osgb-tiles.exe')
    if found.get('version') != current_version:
        raise SystemExit(f'native 版本 {found.get("version")} 与 mygo.json 的 {current_version} 不一致')
    build.write_runtime_manifest(resources, PLATFORM, previous['plugins'], previous['pluginDirectories'], found)
    build.verify_resources(resources, expected_platform=PLATFORM)
    readobj = shutil.which('llvm-readobj') or '/opt/homebrew/opt/llvm/bin/llvm-readobj'
    if Path(readobj).is_file():
        run([sys.executable, APP / 'tests' / 'verify_windows_imports.py', resources / 'bin', '--llvm-readobj', readobj])
    print(f'资源已就绪：{resources}（native {current_version}）', flush=True)
    return workspace / 'app'


def find_makensis(explicit):
    candidates = [explicit] if explicit else []
    candidates += [shutil.which('makensis'), '/opt/homebrew/opt/makensis/bin/makensis', '/opt/homebrew/bin/makensis']
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate).resolve()
    raise SystemExit('缺少 makensis：brew install makensis，或用 --makensis 指定')


def package(work, app_dir, makensis):
    share = makensis.parents[1] / 'share' / 'nsis'
    if not (share / 'Include').is_dir():
        raise SystemExit(f'{makensis} 缺少 NSIS 资源目录 {share}')
    env = dict(os.environ, NSISDIR=str(share), PATH=str(makensis.parent) + os.pathsep + os.environ.get('PATH', ''))
    run(['go', 'tool', 'mygo', 'build', '--platform', 'windows/amd64'], cwd=app_dir, env=env)
    slug = json.loads((app_dir / 'mygo.json').read_text(encoding='utf-8')).get('slug', 'jinggou')
    installers = sorted((app_dir / 'dist' / PLATFORM).glob(f'{slug}-setup-*-amd64.exe'))
    if not installers:
        raise SystemExit('MyGo 没有生成安装包')
    return installers[-1]


def deliver(installer, current_version, target_dir=None):
    target_dir = target_dir or APP / 'dist' / f'v{current_version}'
    target_dir.mkdir(parents=True, exist_ok=True)
    copy = target_dir / installer.name
    shutil.copy2(installer, copy)
    sums = target_dir / 'SHA256SUMS'
    entries = {}
    if sums.is_file():
        for line in sums.read_text(encoding='utf-8').splitlines():
            value, _, name = line.partition('  ')
            if name:
                entries[name] = value
    entries[copy.name] = build.sha(copy)
    sums.write_text(''.join(f'{value}  {name}\n' for name, value in sorted(entries.items())), encoding='utf-8')
    print(f'安装包：{copy}\nSHA-256：{build.sha(copy)}', flush=True)
    return copy


def run_preflight_tests():
    env = dict(os.environ, JINGGOU_NO_SYSTEM_TOOLS='1')
    run(['go', 'test', '-p=2', '-count=1', './...'], cwd=APP, env=env)
    node_tests = [
        APP / 'web' / 'semantic_logic_test.mjs',
        *sorted((APP / 'tests').glob('*.test.cjs')),
        *sorted((APP / 'tests').glob('*.test.mjs')),
    ]
    run(['node', '--test', *node_tests], cwd=ROOT)
    run([sys.executable, APP / 'tests' / 'test_distribution.py'], cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True, help='工具链工作目录，与 fetch_windows_toolchain.py 相同')
    parser.add_argument('--base', type=Path, required=True, help='上一版 Windows 资源目录或 .tar.gz 归档')
    parser.add_argument('--skip-native', action='store_true', help='复用已有的 <work>/build/osgb-tiles.exe')
    parser.add_argument('--skip-package', action='store_true', help='只准备资源目录，不生成安装包')
    parser.add_argument('--skip-tests', action='store_true', help='跳过打包前单元测试')
    parser.add_argument('--makensis', type=Path, help='makensis 路径；默认用 PATH 或 Homebrew 安装')
    parser.add_argument('--dist', type=Path, help='产物目录；默认 app/dist/v<版本>')
    args = parser.parse_args()
    if not args.skip_tests:
        run_preflight_tests()
    work = args.work.resolve()
    current = version()
    binary = work / 'build' / 'osgb-tiles.exe'
    if not args.skip_native:
        binary = build_native(work)
    elif not binary.is_file():
        raise SystemExit(f'缺少 {binary}：去掉 --skip-native 重新编译')
    base = prepare_base_dir(work, args.base)
    app_dir = stage(work, binary, base, current)
    if args.skip_package:
        return 0
    installer = package(work, app_dir, find_makensis(args.makensis))
    deliver(installer, current, args.dist)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (subprocess.CalledProcessError, RuntimeError) as error:
        sys.exit(str(error))
