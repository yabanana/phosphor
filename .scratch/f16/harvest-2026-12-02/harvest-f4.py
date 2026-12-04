#!/usr/bin/env python3
"""F16 general targeted harvest after the final battery (orchestrator, 2026-12-03): every archive miss of every capture.

harvest-f3.py covered the raster-transport lit specialisations only (constant 28).  Attempt 2 of the final battery also missed
reflection_probe_only_lobe / light_cluster_shade_lobe (the corpus RT-off rig), phx_exact, visibility_tile, meshlet_tcand_*,
transparent_order_*, forward_fs ("Forward v2", the glass clip) and the constant-28 transparency functions.  Every miss line ends
"Failed with error: ..." and fails tools/run_checked.py's log rule, so each one is a capture error.

  plan  BATTERY_OUT [EXTRA_DIR ...]   scan engine.log / log.txt (+ .status.json) under the folders for "Pipeline archive miss"
                                      lines; choose a small set of capture commands covering every (pipeline, function) pair
                                      (greedy set cover, cheapest first by --frames); writes build/f16-harvest/f4/plan.json
  run-plan BIN                        each run under tools/gpu_lock.py with --harvest-pipelines RAW (output options removed,
                                      the binary replaced by BIN); one GPU process at a time
  process [--merge]                   normalise, keep (--constant 28 + --function for every function the run covered) the
                                      descriptors the archive does not hold (--skip-present), drop linked descriptors of RT runs,
                                      merge into shaders/pipelines.mtl4-json with jq -S (only with --merge)
"""
import json
import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
H = REPO / "build/f16-harvest/f4"
MISS = re.compile(r"Pipeline archive miss: ([^(]+?) \(Failed with error: Specialized function (\w+)")
# Battery attempt 4 (2026-12-04): kernels the archive does not hold at all miss with "Failed to find <stage> function: NAME"
# (volume_*, di_guide_capture); filter_pipeline_harvest.py keeps them through --function.  The burst pipeline is never archived by design
# (tools/f16_check.py BURST_ARCHIVE_MISS); marker trees run their own old binaries (their steps now pass --no-pipeline-archive).
MISSING = re.compile(r"Pipeline archive miss: ([^(]+?) \(Failed with error: Failed to find \w+ function:? (\w+)")
NEVER_ARCHIVED = ("Transparency burst",)
OUTPUT_PREFIXES = ("--capture", "--export", "--report", "--harvest-pipelines", "--gpu-capture", "--dump-graph", "--frame-trace")
NOLINK = pathlib.Path(__file__).with_name("harvest-nolink.py")
CANON = pathlib.Path(__file__).with_name("harvest-canon.py")


def strip(command):
    """The engine arguments without the binary and without every output option (an option's value is dropped with it)."""
    out, args, i = [], list(command[1:]), 0
    while i < len(args):
        a = args[i]
        if a.startswith(OUTPUT_PREFIXES):
            nxt = args[i + 1] if i + 1 < len(args) else "--"
            i += 1 if ("=" in a or nxt.startswith("--")) else 2
            continue
        out.append(a)
        i += 1
    return out


def frames(args):
    total = 0
    for flag in ("--frames", "--warmup"):
        if flag in args:
            try:
                total += int(args[args.index(flag) + 1])
            except (ValueError, IndexError):
                pass
    return total


def plan_commands(out):
    """Battery step id -> the engine argv of a step that invokes the binary directly (plan.txt: `ID LOCK argv...`)."""
    commands = {}
    plan = pathlib.Path(out) / "plan.txt"
    if plan.is_file():
        for line in plan.read_text().splitlines():
            words = line.split()
            if len(words) < 3 or line.startswith("#"):
                continue
            at = next((i for i, w in enumerate(words) if w.endswith("/phosphor")), None)
            if at is not None:
                commands[words[0]] = words[at:]
    return commands


def command_of(log, steps):
    status = log.with_name(log.name + ".status.json")
    if status.is_file():
        return json.loads(status.read_text()).get("command") or []
    if (log.parent / "command.json").is_file():
        return json.loads((log.parent / "command.json").read_text()).get("command") or []
    found = re.match(r"(.+)\.r\d+\.log$", log.name)
    return steps.get(found.group(1), []) if found else []


def scan(folders):
    found = {}
    steps = {}
    for folder in folders:
        root = pathlib.Path(folder)
        for parent in (root, *root.parents):
            if (parent / "plan.txt").is_file():
                steps.update(plan_commands(parent))
                break
    for folder in folders:
        for log in sorted(list(pathlib.Path(folder).glob("**/*.log")) + list(pathlib.Path(folder).glob("**/log.txt"))):
            text = log.read_text(errors="replace")
            pairs = {(label.strip(), function) for label, function in MISS.findall(text) + MISSING.findall(text)
                     if label.strip() not in NEVER_ARCHIVED}
            if not pairs:
                continue
            command = command_of(log, steps)
            if not command or "/markers/" in command[0]:
                continue
            args = strip(command)
            key = " ".join(args)
            entry = found.setdefault(key, {"args": args, "pairs": set(), "sources": []})
            entry["pairs"] |= pairs
            entry["sources"].append(str(log))
    return found


def every(found):
    """One run per distinct capture command: a (pipeline, function) pair can miss with several specialisations (constant 28 = 11 / 15,
    material unions), which one capture per pair would not cover."""
    runs = {}
    for n, key in enumerate(sorted(found, key=lambda k: frames(found[k]["args"]))):
        e = found[key]
        rt = "--rt" in e["args"] and e["args"][e["args"].index("--rt") + 1] == "on"
        runs[f"run{n:02d}"] = {"args": e["args"], "pairs": sorted(map(list, e["pairs"])), "rt": rt, "source": e["sources"][0]}
    return runs


def cover(found):
    left = set().union(*(e["pairs"] for e in found.values())) if found else set()
    chosen, n = {}, 0
    while left:
        key = max(found, key=lambda k: (len(found[k]["pairs"] & left), -frames(found[k]["args"])))
        gain = found[key]["pairs"] & left
        if not gain:
            break
        e = found[key]
        rt = "--rt" in e["args"] and e["args"][e["args"].index("--rt") + 1] == "on"
        chosen[f"run{n:02d}"] = {"args": e["args"], "pairs": sorted(map(list, e["pairs"])), "rt": rt, "source": e["sources"][0]}
        left -= gain
        n += 1
    return chosen


def drop_framework_libraries(doc):
    """Battery attempt 4 (2026-12-04): a --upscaler temporal run also records MetalFX's own library (/System/Library/Frameworks/...),
    its functions and the pipelines that use them; the archive is for phosphor.metallib only, so they are dropped (the rest unchanged)."""
    framework = {lib["label"] for lib in doc.get("libraries", []) if lib.get("path", "").startswith("/System/Library/Frameworks/")}
    if not framework:
        return doc
    functions = doc.get("function_descriptors", {})
    dropped = {d["label"] for d in functions.get("library_function_descriptors", []) if d.get("library") in framework}
    specialized = functions.get("specialized_function_descriptors", [])
    dropped |= {d["label"] for d in specialized if d["function_descriptor"][len("fnd:"):] in dropped}

    def refs(value):
        if isinstance(value, str):
            return [value[len("fnd:"):]] if value.startswith("fnd:") else []
        if isinstance(value, dict):
            return [r for v in value.values() for r in refs(v)]
        if isinstance(value, list):
            return [r for v in value for r in refs(v)]
        return []

    doc["pipeline_descriptors"] = {k: [d for d in v if not set(refs(d)) & dropped] for k, v in doc.get("pipeline_descriptors", {}).items()}
    functions["library_function_descriptors"] = [d for d in functions.get("library_function_descriptors", []) if d["label"] not in dropped]
    functions["specialized_function_descriptors"] = [d for d in specialized if d["label"] not in dropped]
    doc["libraries"] = [lib for lib in doc["libraries"] if lib["label"] not in framework]
    return doc


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    if argv[0] == "plan":
        folders = [a for a in argv[1:] if a != "--all"]
        found = scan(folders)
        runs = every(found) if "--all" in argv else cover(found)
        H.mkdir(parents=True, exist_ok=True)
        (H / "plan.json").write_text(json.dumps(runs, indent=1))
        pairs = sorted({tuple(p) for r in runs.values() for p in r["pairs"]})
        print(f"{len(found)} capture commands with misses, {len(pairs)} (pipeline, function) pairs, {len(runs)} runs")
        for name, run in runs.items():
            print(name, "rt" if run["rt"] else "-", frames(run["args"]), ",".join(sorted({p[1] for p in run["pairs"]})))
        return 0
    if argv[0] == "add":  # add NAME PIPELINE:FUNCTION[,PIPELINE:FUNCTION...] -- COMMAND... (a capture whose log has no command record)
        name, pairs, command = argv[1], [p.split(":", 1) for p in argv[2].split(",")], argv[argv.index("--") + 1:]
        runs = json.loads((H / "plan.json").read_text())
        args = strip(command)
        rt = "--rt" in args and args[args.index("--rt") + 1] == "on"
        runs[name] = {"args": args, "pairs": pairs, "rt": rt, "source": "manual"}
        (H / "plan.json").write_text(json.dumps(runs, indent=1))
        print(name, "rt" if rt else "-", " ".join(args))
        return 0
    if argv[0] == "run-plan":
        binary = argv[1]
        runs = json.loads((H / "plan.json").read_text())
        (H / "raw").mkdir(exist_ok=True)
        (H / "logs").mkdir(exist_ok=True)
        for name, run in runs.items():
            raw = H / "raw" / f"{name}.json"
            if raw.is_file() and raw.stat().st_size:
                print(f"{name} skip (raw exists)")
                continue
            with open(H / "logs" / f"{name}.log", "w") as log:
                code = subprocess.run(["python3", "-I", "tools/gpu_lock.py", binary, *run["args"], "--harvest-pipelines", str(raw)],
                                      cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
            text = (H / "logs" / f"{name}.log").read_text(errors="replace")
            marker = re.findall(r"^EXIT (-?\d+)$", text, re.M)
            print(f"{name} rc={code} EXIT={marker[-1] if marker else 'none'} raw={'yes' if raw.is_file() else 'no'}", flush=True)
        return 0
    if argv[0] == "verify":  # verify BIN: every plan command with the archive (no harvest); counts the archive misses per run
        binary = argv[1]
        runs = json.loads((H / "plan.json").read_text())
        (H / "verify").mkdir(exist_ok=True)
        bad = 0
        for name, run in runs.items():
            log_path = H / "verify" / f"{name}.log"
            with open(log_path, "w") as log:
                code = subprocess.run(["python3", "-I", "tools/gpu_lock.py", binary, *run["args"]], cwd=REPO, stdout=log,
                                      stderr=subprocess.STDOUT).returncode
            text = log_path.read_text(errors="replace")
            misses = sorted({f"{a.strip()}:{f}" for a, f in MISS.findall(text) + MISSING.findall(text) if a.strip() not in NEVER_ARCHIVED})
            hits = re.findall(r"archive hits (\d+), misses (\d+)", text)
            marker = re.findall(r"^EXIT (-?\d+)$", text, re.M)
            bad += bool(misses) or code != 0
            print(f"{name} rc={code} EXIT={marker[-1] if marker else 'none'} {hits[-1] if hits else 'no-pipelines-line'} misses={misses}", flush=True)
        print(f"verify: {len(runs)} runs, {bad} with misses or a non-zero exit")
        return 1 if bad else 0
    if argv[0] == "process":
        before = REPO / "shaders/pipelines.mtl4-json"
        plan = json.loads((H / "plan.json").read_text())
        (H / "norm").mkdir(exist_ok=True)
        (H / "kept").mkdir(exist_ok=True)
        finals = []
        for name, run in plan.items():
            raw = H / "raw" / f"{name}.json"
            if not raw.is_file():
                print(f"{name} NO RAW")
                return 1
            doc = drop_framework_libraries(json.loads(raw.read_text()))
            if len(doc.get("libraries", [])) != 1:
                print(f"{name} STOP libraries={len(doc.get('libraries', []))}")
                return 1
            for lib in doc["libraries"]:
                lib["path"] = "@PHOSPHOR_METALLIB@"
            norm = H / "norm" / f"{name}.json"
            norm.write_text(json.dumps(doc, sort_keys=True, indent=2))
            # The misses specialise MATERIAL_FEATURES (22: phx_exact::visibility_resolve 22=1, the lobes 22=106), TEXTURE_TRANSFORM
            # (26: visibility_tile 25=1 26=1) or the transport constant (28); filter_pipeline_harvest.py takes one constant per call.
            for constant in ("22", "26", "28"):
                filt = ["--constant", constant] + [w for f in sorted({p[1] for p in run["pairs"]}) for w in ("--function", f)]
                kept = H / "kept" / f"{name}.c{constant}.json"
                r = subprocess.run(["python3", "-I", "tools/filter_pipeline_harvest.py", str(norm), *filt, "--skip-present", str(before),
                                    "--output", str(kept)], cwd=REPO, capture_output=True, text=True)
                if r.returncode:
                    print(f"{name} c{constant} FILTER FAILED: {(r.stdout + r.stderr).strip().splitlines()[-1:]}")
                    return 1
                final = kept
                if run["rt"]:
                    nolink = H / "kept" / f"{name}.c{constant}.nolink.json"
                    r = subprocess.run(["python3", "-I", str(NOLINK), str(kept), str(nolink)], cwd=REPO, capture_output=True, text=True)
                    if r.returncode:
                        print(f"{name} c{constant} NOLINK FAILED: {(r.stdout + r.stderr).strip()[-300:]}")
                        return 1
                    final = H / "kept" / f"{name}.c{constant}.final.json"
                    r = subprocess.run(["python3", "-I", "tools/filter_pipeline_harvest.py", str(nolink), *filt, "--output", str(final)],
                                       cwd=REPO, capture_output=True, text=True)
                    if r.returncode:
                        print(f"{name} c{constant} REFILTER FAILED: {(r.stdout + r.stderr).strip().splitlines()[-1:]}")
                        return 1
                counts = {k.split("_")[0]: len(v) for k, v in json.loads(final.read_text()).get("pipeline_descriptors", {}).items() if v}
                if counts:
                    print(f"{name} c{constant} kept {counts}")
                    finals.append(str(final))
        canon = H / "canon"
        canon.mkdir(exist_ok=True)
        for old in canon.glob("*.json"):
            old.unlink()
        r = subprocess.run(["python3", "-I", str(CANON), str(before), str(canon), *finals], cwd=REPO, capture_output=True, text=True)
        (H / "canon.log").write_text(r.stdout + r.stderr)
        print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()[-300:])
        if r.returncode:
            print("CANON STOP (see canon.log)")
            return 1
        finals = [str(canon / pathlib.Path(f).name.replace(".final.json", ".canon.json")) for f in finals]
        print(f"{len(finals)} kept corpora")
        if "--merge" in argv or "--dry-merge" in argv:
            merged = H / "merged.json"
            r = subprocess.run(["python3", "-I", "tools/merge_pipeline_harvests.py", "--output", str(merged), str(before), *finals], cwd=REPO)
            if r.returncode:
                print("MERGE FAILED")
                return 1
            text = subprocess.run(["jq", "-S", ".", str(merged)], capture_output=True, text=True, check=True).stdout
            counts = lambda doc: {k.split("_")[0]: len(v) for k, v in doc["pipeline_descriptors"].items()}
            print(f"script {counts(json.loads(before.read_text()))} -> merged {counts(json.loads(text))}")
            if "--merge" in argv:
                before.write_text(text)
                print("merged into shaders/pipelines.mtl4-json")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
