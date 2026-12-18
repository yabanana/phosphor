#!/usr/bin/env python3
"""F16 ticket 14b (runner side, brief 14b1): write the glTF assets of the 14b keys (`ASSETS` of tools/f16_keys/14b.py) with the
generator of tools/f15_vertex_color_check.py (`scene_text`), in this process: CPU only, no GPU process (the generator's own command
line is on the GPU process list, tools/f16_gpu_process_set.json, because its run mode starts the renderer).

  python3 -I tools/f16_vc_assets.py [--root DIR]                    every asset at DIR/<key folder>/plane.gltf (default:
                                                                    build/f16-assets/14b under the repository, where the keys look)
  python3 -I tools/f16_vc_assets.py --module 19 [--root DIR]        every asset of tools/f16_keys/19.py (brief 19b) at
                                                                    DIR/<key folder>/plane.gltf (DIR defaults to build/f16-assets/<module>)
  python3 -I tools/f16_vc_assets.py --root DIR --defaults [--base-alpha A]
                                                                    the six scene() cases of the generator without options at
                                                                    DIR/defaults/<case>.gltf (the byte-identity check of brief 14b1)
Prints one line per file: `<name> <sha256> <path>`.  Exit 0; 2 on a usage error.
"""
import argparse
import hashlib
import importlib.util
import pathlib
import sys

TOOLS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import f15_vertex_color_check as vc  # noqa: E402


def keys_module(ticket="14b"):
    spec = importlib.util.spec_from_file_location(f"f16_keys_{ticket}_assets", TOOLS / "f16_keys" / f"{ticket}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def write_assets(root, module="14b"):
    """Every ASSETS entry of tools/f16_keys/<module>.py at root/<sanitized key>/plane.gltf (the module's own `sanitize`); returns
    [(key, sha256, path)]."""
    keys = keys_module(module)
    out = []
    for name, spec in keys.ASSETS.items():
        path = pathlib.Path(root) / keys.sanitize(name) / "plane.gltf"
        out.append((name, _write(path, vc.scene_text(spec["case"], spec["alpha_mode"], spec["base_alpha"], spec["plane"])), path))
    return out


def write_defaults(root, base_alpha=None):
    """The six scene() cases of the generator (WRITE_CASES) at root/defaults/<case>.gltf; returns [(case, sha256, path)]."""
    out = []
    for case in vc.WRITE_CASES:
        path = pathlib.Path(root) / "defaults" / f"{case}.gltf"
        out.append((case, _write(path, vc.scene_text(case, None, base_alpha, True)), path))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=pathlib.Path, default=None)
    parser.add_argument("--module", choices=("14b", "19"), default="14b")
    parser.add_argument("--defaults", action="store_true")
    parser.add_argument("--base-alpha", type=float)
    args = parser.parse_args(argv)
    if args.base_alpha is not None and not args.defaults:
        parser.error("--base-alpha belongs to --defaults")
    if args.module != "14b" and args.defaults:
        parser.error("--module belongs to the assets mode")
    root = args.root if args.root is not None else TOOLS.parent / "build" / "f16-assets" / args.module
    rows = write_defaults(root, args.base_alpha) if args.defaults else write_assets(root, args.module)
    for name, digest, path in rows:
        print(f"{name} {digest} {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
