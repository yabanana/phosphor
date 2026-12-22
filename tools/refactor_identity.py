#!/usr/bin/env python3
"""Identity of a binary's images, graph dumps and counters against the parent revision (refactoring ticket 07).

  refactor_identity.py compare BASE NEW --parent SHA [--flip-byte]
  refactor_identity.py freeze NEW --commit SHA --parent SHA --ticket ID [--changed NAME ...]

Run from the checkout of the candidate: git and the manifest are read from the current directory.  The candidate is one
commit on top of the branch it will join (squash or merge commit), so its first parent is the revision it started from.
The first link is a freeze on a manifest without links: any --parent is taken and there is nothing to declare.
Exit: 0 ok, 1 a difference, 2 refused.
"""
import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

MANIFEST = pathlib.Path(".scratch/refactoring/baseline/manifest.json")
PIXEL_SUFFIXES = (".png", ".pfm", ".dot")
GRAPH_COUNTERS = ("passes", "render_passes", "memoryless", "barriers", "dram_bytes", "heap_bytes")


class Refused(Exception):
    pass


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def counters(report):
    values = {"gpu_allocations": report["gpu_allocations"]}
    values.update({f"graph.{name}": report["graph"][name] for name in GRAPH_COUNTERS})
    # A run without GPU timing has no timed units.
    values["timed units"] = [unit["name"] for unit in report.get("passes", [])]
    return values


def outputs(folder):
    """{relative name: digest of an image or graph dump, or the counters of a report} under folder."""
    found = {}
    for path in sorted(folder.rglob("*")):
        name = path.relative_to(folder).as_posix()
        if path.suffix in PIXEL_SUFFIXES:
            found[name] = sha256(path.read_bytes())
        elif path.suffix == ".json":
            document = json.loads(path.read_text())
            if "schema_version" in document:  # a benchmark report; the other JSON files are run metadata
                found[name] = counters(document)
    return found


def digests(values):
    """The manifest form of outputs(): a report counts by its counters, its times change on every run."""
    return {name: value if isinstance(value, str) else sha256(json.dumps(value, sort_keys=True).encode())
            for name, value in values.items()}


def differing(old, new):
    return sorted(name for name in old.keys() | new.keys() if old.get(name) != new.get(name))


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True)


def load_links():
    return json.loads(MANIFEST.read_text())["links"] if MANIFEST.exists() else []


def run_info(folder):
    return json.loads((folder / "run.json").read_text())


def check_base(base, new, parent):
    links = load_links()
    if not links or links[-1]["commit"] != parent:
        raise Refused(f"the last link of {MANIFEST} is not {parent}")
    link = links[-1]
    if digests(outputs(base)) != link["files"]:
        raise Refused(f"the files of BASE {base} do not match the last link")
    info = run_info(new)
    if (info["build"], info["layers"]) != (link["build"], link["layers"]):
        raise Refused(f"build type or validation layers differ: link {link['build']} {link['layers']}, "
                      f"NEW {info['build']} {info['layers']}")
    if git("diff", "--quiet", parent, info["commit"] + "^", "--", "src", "shaders").returncode != 0:
        raise Refused(f"src or shaders differ between {parent} and the parent of {info['commit']}: a link was skipped")


def report_differences(base, new):
    old, fresh = outputs(base), outputs(new)
    names = differing(old, fresh)
    for name in names:
        before, after = old.get(name), fresh.get(name)
        if isinstance(before, dict) and isinstance(after, dict):
            for key in differing(before, after):
                print(f"{name}: {key} {before.get(key)} -> {after.get(key)}")
        else:
            side = "only in BASE" if after is None else "only in NEW" if before is None else "differs"
            print(f"{name}: {side}")
    return 1 if names else 0


def compare(args):
    base, new = pathlib.Path(args.base), pathlib.Path(args.new)
    check_base(base, new, args.parent)
    if not args.flip_byte:
        return report_differences(base, new)
    with tempfile.TemporaryDirectory() as folder:
        copy = pathlib.Path(folder) / "new"
        shutil.copytree(new, copy)
        victim = next(path for path in sorted(copy.rglob("*")) if path.suffix in PIXEL_SUFFIXES)
        data = victim.read_bytes()
        victim.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        return report_differences(base, copy)


def freeze(args):
    new = pathlib.Path(args.new)
    links = load_links()
    files = digests(outputs(new))
    if links:
        if links[-1]["commit"] != args.parent:
            raise Refused(f"--parent {args.parent} is not the last link, {links[-1]['commit']}")
        changed = differing(links[-1]["files"], files)
        if changed != sorted(args.changed):
            print(f"changed files {changed} are not the declared ones {sorted(args.changed)}")
            return 1
    info = run_info(new)
    links.append({"commit": args.commit, "parent": args.parent, "ticket": args.ticket, "changed": sorted(args.changed),
                  "build": info["build"], "layers": info["layers"], "files": files})
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({"links": links}, indent=2) + "\n")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("compare")
    command.add_argument("base")
    command.add_argument("new")
    command.add_argument("--parent", required=True)
    command.add_argument("--flip-byte", action="store_true", help="negative control: alter one byte of a copy of NEW")
    command.set_defaults(action=compare)
    command = commands.add_parser("freeze")
    command.add_argument("new")
    command.add_argument("--commit", required=True)
    command.add_argument("--parent", required=True)
    command.add_argument("--ticket", required=True)
    command.add_argument("--changed", nargs="+", default=[])
    command.set_defaults(action=freeze)
    args = parser.parse_args(argv)
    try:
        return args.action(args)
    except Refused as refusal:
        print(f"refused: {refusal}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
