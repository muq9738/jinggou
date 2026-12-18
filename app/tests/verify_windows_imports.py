"""Compare loader imports with exports of the actual bundled Windows DLLs."""
import argparse
from pathlib import Path
import re
import subprocess


def verify(directory, llvm_readobj):
    binaries = [directory / 'osgb-tiles.exe', *directory.rglob('*.dll')]
    imports = []
    exports = {}
    for binary in binaries:
        info = subprocess.check_output([llvm_readobj, '--coff-imports', '--coff-exports', binary], text=True)
        names = set()
        ordinals = set()
        for block in re.findall(r'^Export \{\n(.*?)^\}', info, re.M | re.S):
            ordinal = re.search(r'^  Ordinal: (\d+)$', block, re.M)
            name = re.search(r'^  Name: (.+)$', block, re.M)
            if ordinal:
                ordinals.add(int(ordinal[1]))
            if name:
                names.add(name[1])
        exports[binary.name.casefold()] = (names, ordinals)
        for module, block in re.findall(r'^Import \{\s*Name: ([^\n]+)\n(.*?)^\}', info, re.M | re.S):
            for name, number in re.findall(r'^  Symbol: (.*?) \((\d+)\)$', block, re.M):
                imports.append((binary.name, module, name, int(number)))
    missing = []
    checked = 0
    for consumer, module, name, ordinal in imports:
        if module.casefold() not in exports:
            continue
        names, ordinals = exports[module.casefold()]
        checked += 1
        available = name in names if name else ordinal in ordinals
        if not available:
            missing.append(f'{consumer} -> {module}: {name or ordinal}')
    if not checked or missing:
        raise RuntimeError('随包 DLL 导入检查失败\n' + '\n'.join(missing))
    print(f'{len(binaries)} 个 PE 文件，{checked} 个随包 DLL 导入入口通过核对')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Windows 分发包的 bin 目录')
    parser.add_argument('--llvm-readobj', default='llvm-readobj')
    args = parser.parse_args()
    verify(args.directory, args.llvm_readobj)
