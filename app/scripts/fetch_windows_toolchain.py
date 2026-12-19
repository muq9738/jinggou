#!/usr/bin/env python3
"""Prepare Windows x64 cross-compilation toolchain on macOS: llvm-mingw, MSYS2 clang64 SDK, and Wine.

Toolchain files are cached under --work (for example .agents-debug/sessions/<session>/winbuild)
and are not committed to the repository. Re-running fills only missing pieces with SHA-256 checks.
"""
import argparse
import concurrent.futures
import hashlib
from pathlib import Path
import subprocess
import sys
import tarfile
import urllib.request

MIRROR = 'https://repo.msys2.org/mingw/clang64/'
LLVM = {
    'url': 'https://github.com/mstorsjo/llvm-mingw/releases/download/20261202/llvm-mingw-20261202-ucrt-macos-universal.tar.xz',
    'name': 'llvm.tar.xz',
    'digest': 'cbf33e0d169989c45f250c01e22f6db85471def1c53474a9b408419de2f2e4fa',
}
WINE = {
    'url': 'https://github.com/Gcenx/macOS_Wine_builds/releases/download/11.21/wine-devel-11.21-macos-x64.tar.xz',
    'name': 'wine.tar.xz',
    'digest': '9909b486657e10ab66c7279371ae1f990345b596b3b1b3a0cf21f28af24fa0ce',
}
PACKAGES = ['OpenSceneGraph', 'libtiff', 'libpng', 'libxml2', 'sqlite', 'libexif', 'zlib', 'libjpeg-turbo']

TOOLCHAIN_CMAKE = '''set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR AMD64)
set(cross_root "{work}/{llvm_dir}")
set(sdk_root "{work}/clang64")
set(CMAKE_C_COMPILER "${{cross_root}}/bin/x86_64-w64-mingw32-clang")
set(CMAKE_CXX_COMPILER "${{cross_root}}/bin/x86_64-w64-mingw32-clang++")
set(CMAKE_RC_COMPILER "${{cross_root}}/bin/x86_64-w64-mingw32-windres")
set(CMAKE_FIND_ROOT_PATH "${{sdk_root}}" "${{cross_root}}/x86_64-w64-mingw32")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
'''

ENTRY_CMAKE = '''function(add_windows_entrypoint)
  file(WRITE "${CMAKE_BINARY_DIR}/utf8.rc" "1 24 \\"${CMAKE_SOURCE_DIR}/cmake/utf8.manifest\\"\\n")
  target_sources(osgb-tiles PRIVATE "${CMAKE_BINARY_DIR}/utf8.rc")
  target_link_options(osgb-tiles PRIVATE -municode)
  set_property(SOURCE "${draco_SOURCE_DIR}/src/draco/io/ply_reader.cc" TARGET_DIRECTORY draco_io APPEND PROPERTY COMPILE_OPTIONS -include algorithm)
  set_property(SOURCE
    "${draco_SOURCE_DIR}/src/draco/compression/point_cloud/algorithms/float_points_tree_encoder.cc"
    "${draco_SOURCE_DIR}/src/draco/compression/attributes/kd_tree_attributes_encoder.cc"
    TARGET_DIRECTORY draco_points_enc APPEND PROPERTY COMPILE_OPTIONS -include iterator)
  target_link_libraries(osgb-tiles PRIVATE psapi)
endfunction()
cmake_language(DEFER CALL add_windows_entrypoint)
'''


def digest(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()


def download(work, spec):
    path = work / spec['name']
    if not path.is_file():
        print(f'下载 {spec["url"]}', flush=True)
        temporary = path.with_suffix(path.suffix + '.part')
        with urllib.request.urlopen(spec['url'], timeout=600) as response, temporary.open('wb') as target:
            while chunk := response.read(1 << 20):
                target.write(chunk)
        temporary.replace(path)
    if digest(path) != spec['digest']:
        raise RuntimeError(f'{spec["name"]} 摘要与固定值不一致')
    return path


def extract(work, spec):
    archive = download(work, spec)
    with tarfile.open(archive) as tar:
        tar.extractall(work)


def clang64_index(work):
    path = work / 'clang64.files'
    if not path.is_file():
        print(f'下载 {MIRROR}clang64.files', flush=True)
        with urllib.request.urlopen(MIRROR + 'clang64.files', timeout=300) as response:
            path.write_bytes(response.read())
    raw = work / 'db.tar'
    subprocess.run(['/usr/bin/tar', '-c', '-f', str(raw), '@' + str(path)], check=True)
    metas, owners = {}, {}
    with tarfile.open(raw) as db:
        for member in db:
            if not member.isfile():
                continue
            key, label = member.name.rsplit('/', 1)
            data = db.extractfile(member).read().decode()
            if label == 'desc':
                metas[key] = dict(block.strip().split('\n', 1) for block in data.strip().split('\n\n') if '\n' in block.strip())
            if label == 'files':
                for line in data.splitlines():
                    if line.startswith('clang64/bin/') and line.lower().endswith('.dll'):
                        owners[Path(line).name.lower()] = key
    return metas, owners


def install(work, key, metas):
    meta = metas[key]
    name = meta['%FILENAME%']
    path = work / name
    if not path.is_file():
        print(f'下载 {name}', flush=True)
        with urllib.request.urlopen(MIRROR + name, timeout=600) as response:
            path.write_bytes(response.read())
    if digest(path) != meta['%SHA256SUM%']:
        raise RuntimeError(f'{name} 摘要与仓库索引不一致')
    subprocess.run(['/usr/bin/tar', 'xf', path, '--include', 'clang64/*'], cwd=work, check=True)


def sdk(work):
    metas, _ = clang64_index(work)
    for name in PACKAGES:
        matches = [key for key, meta in metas.items() if meta['%NAME%'].lower() == 'mingw-w64-clang-x86_64-' + name.lower()]
        if len(matches) != 1:
            raise RuntimeError(f'{name} 在 clang64 索引中的匹配数不是 1：{matches}')
        install(work, matches[0], metas)


def write_toolchain_files(work, llvm_dir):
    (work / 'windows-x64.cmake').write_text(TOOLCHAIN_CMAKE.format(work=work, llvm_dir=llvm_dir), encoding='utf-8')
    (work / 'entry.cmake').write_text(ENTRY_CMAKE, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True, help='工具链目录，例如 .agents-debug/sessions/<会话>/winbuild')
    parser.add_argument('--only', choices=['llvm', 'sdk', 'wine'], action='append', help='只准备指定部分，可重复')
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    wanted = set(args.only or ['llvm', 'sdk', 'wine'])
    tasks = []
    with concurrent.futures.ThreadPoolExecutor() as pool:
        if 'sdk' in wanted:
            tasks.append(pool.submit(sdk, work))
        if 'llvm' in wanted:
            tasks.append(pool.submit(extract, work, LLVM))
        if 'wine' in wanted:
            tasks.append(pool.submit(extract, work, WINE))
        for task in tasks:
            task.result()
    llvm_dirs = sorted(path.name for path in work.glob('llvm-mingw-*') if path.is_dir())
    if not llvm_dirs:
        raise RuntimeError('缺少 llvm-mingw 目录')
    write_toolchain_files(work, llvm_dirs[0])
    wine = sorted(work.glob('*.app/Contents/Resources/wine/bin/wine'))
    print(f'工具链目录：{work}')
    print(f'llvm-mingw：{llvm_dirs[0]}；clang64 SDK：{(work / "clang64").is_dir()}；Wine：{bool(wine)}')
    print('NSIS 请另行安装：brew install makensis', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
