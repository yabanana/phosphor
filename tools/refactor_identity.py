#!/usr/bin/env python3
"""Identity of a binary's images, graph dumps and counters against the parent revision (refactoring ticket 07).

  refactor_identity.py run BINARY OUT [--cases FILE]
  refactor_identity.py compare BASE NEW [--flip-byte]
  refactor_identity.py freeze NEW --ticket ID [--changed NAME ...]

Only run starts the renderer; each case waits for the GPU lock.  It records the HEAD of the source tree that
CMakeCache.txt beside BINARY names.  Nothing in the binary names its commit: build it at that HEAD first.
OUT must not exist.  A cases file is a JSON list of entries like those of CASES.  Run from the checkout of the candidate:
git and the manifest are read from the current directory.  The candidate is one commit on top of the branch it will join
(squash or merge commit), so its first parent is the revision it started from.
The first link is a freeze on a manifest without links: there is nothing to declare.  To check that it repeats, freeze
the first run, compare a second one with it, and commit the manifest only if it passes.
Exit: 0 ok, 1 a difference, 2 refused.
"""
import argparse
import csv
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

TOOLS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import gpu_lock  # noqa: E402
from run_checked import run_checked  # noqa: E402

MANIFEST = pathlib.Path(".scratch/refactoring/baseline/manifest.json")
PIXEL_SUFFIXES = (".png", ".pfm", ".dot")
GRAPH_COUNTERS = ("passes", "render_passes", "memoryless", "barriers", "dram_bytes", "heap_bytes")
FRAME_GRAPH_COMPILE = 4  # diagnostics/frame_trace.h
LAYER_VARIABLES = ("MTL_DEBUG_LAYER", "MTL_SHADER_VALIDATION")


def material(name, *args):
    return ["--scene", "procedural", "--bench", "2", "--material-scenario", name, "--render-path", "visibility",
            "--geometry-path", "mesh", *args]


def bench(number, *args):
    return ["--scene", "procedural", "--bench", str(number), *args]


# A pair captures frame 0, where the graph is compiled, and frame 31, drawn with the cached graph; the other entries
# capture their last frame only.
CASES = [
    *({"name": f"bench{n}", "args": bench(n), "pair": True} for n in range(1, 9)),
    {"name": "subsurface-thin-gi-back", "pair": True,
     "args": material("subsurface-thin-gi-back", "--rt", "on", "--lighting", "restir", "--gi", "ddgi",
                      "--reflections", "ssr", "--lighting-denoise", "custom")},
    {"name": "base-grid-sun", "pair": True,
     "args": material("base-grid-sun", "--reflections", "ssr", "--lighting-denoise", "custom")},
    {"name": "transmission-thin-volume", "pair": True,
     "args": material("transmission-thin-volume", "--rt", "on", "--reflections", "rt")},
    {"name": "terrain", "pair": True,
     "args": material("terrain", "--reflections", "ssr", "--lighting-denoise", "custom")},
    {"name": "oit-planes-4-light", "pair": True,
     "args": material("oit-planes-4/light=1", "--rt", "on", "--shadows", "rt", "--lighting", "clustered",
                      "--transparency", "on")},
    # The forced overflow of tools/f6_check.sh: the check fails on purpose.
    {"name": "meshlet-overflow", "exit": 1,
     "args": bench(7, "--inject-input", "--geometry-path", "mesh", "--meshlet-cull", "two-phase",
                   "--debug-meshlets", "1", "--debug-meshlets-corrupt", "count", "--no-pipeline-archive")},
    {"name": "async-compute", "args": bench(3, "--debug-async-compute")},
    {"name": "resize", "args": bench(3, "--resize-every", "10")},
    {"name": "f16", "script": "f16_exact.sh"},
]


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
    result = subprocess.run(["git", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise Refused(result.stderr.strip())
    return result.stdout.strip()


def load_links():
    return json.loads(MANIFEST.read_text()) if MANIFEST.exists() else []


def run_info(folder):
    return json.loads((folder / "run.json").read_text())


def compiled_on_cached_frame(trace):
    with trace.open(newline="") as file:
        flags = next(int(row["flags"]) for row in csv.DictReader(file) if row["kind"] == "frame" and row["index"] == "31")
    return bool(flags & FRAME_GRAPH_COMPILE)


def run_case(binary, case, folder):
    """Runs one case into folder; returns why it failed, or None."""
    if "script" in case:
        command = ["zsh", str(TOOLS / case["script"]), str(binary.parent), str(folder)]
        result = run_checked(command, folder.with_suffix(".log"), timeout=3600, marker=False)
        return "; ".join(result["failures"]) or None
    folder.mkdir()
    command = [str(binary), *case["args"], "--no-ui", "--fixed-timestep", "--pipeline-sync",
               "--report", str(folder / "report.json"), "--dump-graph", str(folder / "graph.dot")]
    written = [folder / "report.json", folder / "graph.dot"]
    if case.get("pair"):
        sequence, trace = folder / "sequence", folder / "trace.csv"
        command += ["--warmup", "0", "--frames", "32", "--capture-sequence", str(sequence), "--capture-every", "31",
                    "--frame-trace", str(trace)]
        written += [sequence / "frame-000000.png", sequence / "frame-000031.png", trace]
    else:
        command += ["--warmup", "30", "--frames", "1", "--capture", str(folder / "frame.png")]
        written.append(folder / "frame.png")
    result = run_checked(command, folder / "log.txt", case.get("exit", 0), timeout=900)
    if not result["passed"]:
        return "; ".join(result["failures"])
    # An output missing from both captures would compare as equal.
    missing = [path.name for path in written if not path.is_file()]
    if missing:
        return f"not written: {', '.join(missing)}"
    if case.get("pair") and compiled_on_cached_frame(trace):
        return "frame 31 compiled the graph"
    return None


def run(args):
    binary, out = pathlib.Path(args.binary).resolve(), pathlib.Path(args.out).resolve()
    cases = json.loads(pathlib.Path(args.cases).read_text()) if args.cases else CASES
    cache = dict(re.findall(r"^(\w+):\w+=(.*)$", (binary.parent / "CMakeCache.txt").read_text(), re.M))
    source = cache["CMAKE_HOME_DIRECTORY"]
    modified = git("-C", source, "status", "--porcelain", "--", "src", "shaders", "cmake", "tools/variant_gen", "CMakeLists.txt")
    if modified:
        raise Refused(f"no commit has the sources of {binary}: {source} is modified\n{modified}")
    info = {"commit": git("-C", source, "rev-parse", "HEAD"), "build": cache["CMAKE_BUILD_TYPE"],
            "layers": {name: os.environ[name] for name in LAYER_VARIABLES if name in os.environ}}
    out.mkdir(parents=True)  # files of an earlier capture would enter the comparison
    for case in cases:
        with gpu_lock.hold():
            failure = run_case(binary, case, out / case["name"])
        if failure:
            print(f"{case['name']}: {failure}")
            return 1
        print(f"{case['name']}: ok", flush=True)
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    return 0


def check_follows(info, link):
    """Refuses a run that is neither the next step after `link` nor another run of its commit."""
    if (info["build"], info["layers"]) != (link["build"], link["layers"]):
        raise Refused(f"build type or validation layers differ: link {link['build']} {link['layers']}, "
                      f"NEW {info['build']} {info['layers']}")
    if info["commit"] != link["commit"] and git("diff", "--name-only", link["commit"], info["commit"] + "^", "--", "src", "shaders"):
        raise Refused(f"src or shaders differ between {link['commit']} and the parent of {info['commit']}: a link was skipped")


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
    base, new, links = pathlib.Path(args.base), pathlib.Path(args.new), load_links()
    if not links or digests(outputs(base)) != links[-1]["files"]:
        raise Refused(f"the files of BASE {base} do not match the last link of {MANIFEST}")
    check_follows(run_info(new), links[-1])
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
    links, info = load_links(), run_info(new)
    files = digests(outputs(new))
    if links:
        if info["commit"] == links[-1]["commit"]:
            raise Refused(f"{info['commit']} is already the last link")
        check_follows(info, links[-1])
        changed = differing(links[-1]["files"], files)
        if changed != sorted(args.changed):
            print(f"changed files {changed} are not the declared ones {sorted(args.changed)}")
            return 1
    parent = links[-1]["commit"] if links else git("rev-parse", info["commit"] + "^")
    links.append({"commit": info["commit"], "parent": parent, "ticket": args.ticket, "changed": sorted(args.changed),
                  "build": info["build"], "layers": info["layers"], "files": files})
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(links, indent=2) + "\n")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("run")
    command.add_argument("binary")
    command.add_argument("out")
    command.add_argument("--cases")
    command.set_defaults(action=run)
    command = commands.add_parser("compare")
    command.add_argument("base")
    command.add_argument("new")
    command.add_argument("--flip-byte", action="store_true", help="negative control: alter one byte of a copy of NEW")
    command.set_defaults(action=compare)
    command = commands.add_parser("freeze")
    command.add_argument("new")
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
