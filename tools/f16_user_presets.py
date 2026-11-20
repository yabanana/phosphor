#!/usr/bin/env python3
"""F16-B0: write the untracked CMakeUserPresets.json of a worktree (b0-spec §4.1).

The committed CMakePresets.json holds hidden base presets only; this script adds the presets people build with
(`f16-writer`, `f16-writer-asan`, `f16-reference`), each inheriting a hidden `f16-deps` preset that points every
FetchContent dependency at a read-only local cache, so configuring never downloads.  The cache is created once from an
existing build's `_deps` directory (default: the main checkout's build/release/_deps).

  python3 -I tools/f16_user_presets.py [--worktree DIR] [--cache DIR] [--from-deps DIR] [--check]
"""
import argparse
import json
import shutil
import stat
import subprocess
import sys
from pathlib import Path

DEPS = {  # FetchContent name (upper case) -> source directory name
    'GLM': 'glm-src', 'MESHOPTIMIZER': 'meshoptimizer-src', 'TINYGLTF': 'tinygltf-src',
    'MIKKTSPACE': 'mikktspace-src', 'METAL_CPP': 'metal_cpp-src', 'IMGUI': 'imgui-src', 'DOCTEST': 'doctest-src',
}
DEFAULT_CACHE = Path.home() / 'Library/Caches/phosphor-f16/deps'
PRESETS = [('f16-writer', 'f16-writer-base'), ('f16-writer-asan', 'f16-writer-asan-base'), ('f16-reference', 'f16-reference-base')]


def main_checkout(worktree: Path) -> Path:
    out = subprocess.run(['git', '-C', str(worktree), 'worktree', 'list', '--porcelain'], capture_output=True, text=True, check=True).stdout
    return Path(out.splitlines()[0].split(' ', 1)[1])


def make_read_only(path: Path) -> None:
    for item in [path, *path.rglob('*')]:
        if item.is_symlink():
            continue
        mode = item.stat().st_mode
        item.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def ensure_cache(cache: Path, from_deps: Path) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    for name in DEPS.values():
        target = cache / name
        if target.is_dir():
            continue
        source = from_deps / name
        if not source.is_dir():
            sys.exit(f'missing dependency source {source}: build the main checkout once, or pass --from-deps')
        shutil.copytree(source, target, symlinks=True)
        make_read_only(target)
        print(f'cached {name} from {source}')


def user_presets(cache: Path) -> dict:
    deps = {'name': 'f16-deps', 'hidden': True,
            'cacheVariables': {f'FETCHCONTENT_SOURCE_DIR_{key}': str(cache / name) for key, name in DEPS.items()}}
    configure = [deps] + [{'name': name, 'inherits': [base, 'f16-deps']} for name, base in PRESETS]
    build = [{'name': name, 'configurePreset': name, 'jobs': 4} for name, _ in PRESETS]
    return {'version': 6, 'configurePresets': configure, 'buildPresets': build}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--worktree', type=Path, default=Path.cwd())
    parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    parser.add_argument('--from-deps', type=Path)
    parser.add_argument('--check', action='store_true', help='verify the file and the cache, write nothing')
    args = parser.parse_args()
    worktree = args.worktree.resolve()
    expected = user_presets(args.cache)
    target = worktree / 'CMakeUserPresets.json'
    if args.check:
        problems = [f'cache missing {args.cache / n}' for n in DEPS.values() if not (args.cache / n).is_dir()]
        if not target.is_file() or json.loads(target.read_text()) != expected:
            problems.append(f'{target} missing or different from the generated presets')
        for p in problems:
            print('f16_user_presets:', p)
        return 1 if problems else 0
    ensure_cache(args.cache, args.from_deps or main_checkout(worktree) / 'build/release/_deps')
    target.write_text(json.dumps(expected, indent=2) + '\n')
    print(f'wrote {target}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
