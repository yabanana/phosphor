#!/usr/bin/env python3
"""F16 closure attempt 7, WP HARV: targeted pipeline-archive harvest of the frozen tree, re-runnable per round (r1, r2, ...).

Never tools/harvest_pipelines.sh (a full re-harvest overwrites shaders/pipelines.mtl4-json and drops every targeted F15/F16
entry).  The F15/F16 template instead (6f628209, ef9d7a6f, 172c9fde; .scratch/f16/harvest-2026-12-02/harvest-f4.py):
normalise, tools/filter_pipeline_harvest.py --constant N [--function F]... --skip-present, tools/merge_pipeline_harvests.py, jq -S.
Work folder: build/f16-harvest-a7.noindex/<round>/ (H below).

  ROUND scan [--tree PREFIX]... DIR [DIR ...]
        every log under the folders (*.log, log.txt) with "Pipeline archive miss" lines.  A miss line counts only when the
        __FILE__ path it prints (<tree>/src/platform/metal/pipeline_cache.cpp) starts with an accepted --tree prefix (default:
        this worktree), so marker trees, the F15 base and other binaries are excluded by construction (listed as exclusions).
        The capture command comes from <log>.status.json, a sibling summary.json run named like the log, command.json, a corpus
        status record (status.json / summary-*.json run records), or the battery plan.txt.  Exclusions (EXCLUDED_* below, each
        with its reason) are written to H/exclusions.txt.  Result: H/plan.json, one run per distinct capture command.
  ROUND harvest BIN [--only RUN]...
        each plan run with --harvest-pipelines H/raw/<run>.json (the binary replaced by BIN, every output option redirected into
        H/out/<run>/, capture options kept: a capture signal can request its own pipelines), one GPU process at a time under
        tools/gpu_lock.py; existing RAWs are kept.
  ROUND process [--merge | --dry-merge]
        per run: drop MetalFX's framework library, normalise (`.libraries[].path = "@PHOSPHOR_METALLIB@"`), then for every
        function-constant index that a specialisation of a missed function carries, tools/filter_pipeline_harvest.py
        --constant N --function F (each unspecialised missed function) --skip-present shaders/pipelines.mtl4-json; keep only the
        pipelines that reference a missed function (restrict), drop linked descriptors of RT runs (never looked up), re-filter
        without --skip-present (prunes orphaned function descriptors); canonicalise labels across runs
        (harvest-a7-canon.py, a copy of .scratch/f16/harvest-2026-12-02/harvest-canon.py); merge with tools/merge_pipeline_harvests.py and jq -S.
        Prints, per run, the kept descriptors next to the miss lines the run logged (a kept count above the miss count is a STOP).
        Class-plan rule: a pipeline specialised with a MATERIAL_FEATURES value outside the generated class plan (--class-plan, default
        build/release/generated/pipeline/material_class_plan.json) is dropped and listed in H/exclusions-class-plan.txt.
        --dedup: drop the pipeline descriptors whose complete label-independent identity repeats an earlier one (list in
        H/dedup-removed.txt).  STOP when tools/material_class_archive.py check fails or the count exceeds row 10 (2876).
  ROUND entries
        the harvested (pipeline kind, function, constants) entries per run and source, from H/kept/*.final.json.
  ROUND run-cmds CMDS.json BIN OUT [--archive FILE]
        round 2: extra commands that are no f16_check key (JSON [{"name", "argv"}]), one process each, archive ON, logs in OUT/<name>/.
  ROUND verify BIN [--archive FILE] [--tag T] [--only RUN]...
        every plan command with the archive (no harvest), outputs redirected into H/verify-T/out/<run>; counts the archive misses.
"""
import collections
import json
import pathlib
import re
import shutil
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
SCRIPT = REPO / "shaders/pipelines.mtl4-json"
FILTER = REPO / "tools/filter_pipeline_harvest.py"
MERGE = REPO / "tools/merge_pipeline_harvests.py"
CANON = REPO / ".scratch/f16/closure-a7/harvest-a7-canon.py"  # harvest-canon.py + the vertex-colour twins in UNREAD
NOLINK = REPO / ".scratch/f16/harvest-2026-12-02/harvest-nolink.py"
CLASS_CHECK = REPO / "tools/material_class_archive.py"
CLASS_PLAN = REPO / "build/release/generated/pipeline/material_class_plan.json"  # variant_gen classes output (F15.2, ADR-0003)
MATERIAL_FEATURES = 22
ROW10_DESCRIPTORS = 2876  # tools/f16_costs.py BUDGETS["10"]

MISS = re.compile(r"(\S+)/src/platform/metal/pipeline_cache\.cpp:\d+: Pipeline archive miss: ([^\n]+?) \(Failed with error: "
                  r"(?:Specialized function (\S+) was not found|Failed to find \w+ function:? (\w+))")
ANY_MISS = re.compile(r"Pipeline archive miss: ")

# Pair-level exclusions: pipelines that are never archived by design (harvest plan 2.5, .scratch/f16/harvest-2026-12-02/harvest-plan.md).
EXCLUDED_PAIRS = {
    ("Transparency burst", "transparency_burst_fs"):
        "debug only (--debug-oit-burst), never archived by design: tools/f16_check.py BURST_ARCHIVE_MISS, harvest plan 2.5 (12.md:582)",
    ("Imageblock probe fill", "imageblock_probe_fill"):
        "requested only with --debug-imageblock N (engine_f16_oit.cpp), harvest plan 2.5; INFO lines, step PASS (172c9fde precedent)",
    ("Imageblock probe fold", "imageblock_probe_fold"):
        "requested only with --debug-imageblock N (engine_f16_oit.cpp), harvest plan 2.5; INFO lines, step PASS (172c9fde precedent)",
    ("particle_compact_write_reversed", "particle_compact_write_reversed"):
        "corrupt copy, only with --debug-particles-corrupt (particle_passes.cpp), harvest plan 2.5 (negative control)",
    ("particle_spawn_uncounted", "particle_spawn_uncounted"):
        "corrupt copy, only with --debug-particles-corrupt (particle_passes.cpp), harvest plan 2.5 (negative control)",
}
# Command-level exclusions: the whole capture is a negative control or a debug override (its pipelines are not product pipelines).
EXCLUDED_FLAGS = {
    "--debug-decals-corrupt": "negative-control twin of a decal rig (constant 29 debug values 257/513/1025, harvest plan 2.5: never harvested)",
    "--debug-material-module": "debug material-module override (exact-all), harvest plan 2.1: never in a harvest run",
    "--debug-particles-corrupt": "corrupt particle copies, harvest plan 2.5",
    "--debug-oit-burst": "debug only, harvest plan 2.1",
    "--debug-imageblock": "debug probe, harvest plan 2.5",
}
EXCLUDED_PATHS = {
    "/archive-check/": "tools/archive_check.sh negative scenarios (c-partial: the debug_* kernels are absent from the partial archive by "
                       "design; d-stale: a stale archive): the misses are the scenario's expected result",
}
# Output options (value = a path the run writes); redirected into the run's own folder.  Dropped: options that would change the run.
OUTPUT_OPTIONS = {"--capture", "--capture-linear", "--capture-linear-sequence", "--capture-sequence", "--debug-lobe-guide-dump",
                  "--denoised-fixture-output", "--dump-graph", "--export-class-manifest", "--export-reference", "--frame-trace",
                  "--report", "--volume-oracle", "--export-fog", "--debug-particles-dump"}
DROP_WITH_VALUE = {"--harvest-pipelines", "--gpu-capture-dir", "--gpu-capture-frame", "--gpu-capture-max", "--gpu-capture-over",
                   "--pipeline-archive"}
DROP_FLAGS = {"--gpu-capture", "--no-pipeline-archive"}


def work(round_name):
    h = REPO / "build/f16-harvest-a7.noindex" / round_name
    h.mkdir(parents=True, exist_ok=True)
    return h


def plan_commands(out):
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


def record_commands(folder):
    """name -> command of the run records of a folder (f16_check summary.json runs, corpus status records)."""
    found = {}
    for path in list(folder.glob("summary*.json")) + list(folder.glob("status*.json")):
        try:
            doc = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        for run in doc.get("runs", []) if isinstance(doc, dict) else []:
            if isinstance(run, dict) and run.get("name") and run.get("command"):
                found[run["name"]] = run["command"]
    return found


def command_of(log, steps):
    status = log.with_name(log.name + ".status.json")
    if status.is_file():
        return json.loads(status.read_text()).get("command") or []
    stem = log.name[:-len(".log")] if log.name.endswith(".log") else None
    if stem:
        records = record_commands(log.parent)
        if stem in records:
            return records[stem]
    if (log.parent / "command.json").is_file():
        return json.loads((log.parent / "command.json").read_text()).get("command") or []
    if log.name == "engine.log":
        # corpus layout <out>/<folder>/<model>/engine.log: the record of the model in <out>/<folder>/status.json or the run summary
        for parent in (log.parent.parent, log.parent.parent.parent):
            for path in list(parent.glob("*.json")):
                try:
                    doc = json.loads(path.read_text())
                except (ValueError, OSError):
                    continue
                for rec in _records(doc):
                    if isinstance(rec, dict) and rec.get("command") and str(log.parent / "engine.png") in rec.get("command", []):
                        return rec["command"]
                    if isinstance(rec, dict) and rec.get("command") and str(log.parent / "report.json") in rec.get("command", []):
                        return rec["command"]
    found = re.match(r"(.+)\.r\d+\.log$", log.name)
    return steps.get(found.group(1), []) if found else []


def _records(doc):
    if isinstance(doc, list):
        for v in doc:
            yield from _records(v)
    elif isinstance(doc, dict):
        if "command" in doc:
            yield doc
        for v in doc.values():
            if isinstance(v, (dict, list)):
                yield from _records(v)


def strip_key(command):
    """Dedupe key: the arguments without the binary and without output options."""
    out, args, i = [], list(command[1:]), 0
    while i < len(args):
        a = args[i]
        if a in OUTPUT_OPTIONS or a in DROP_WITH_VALUE:
            i += 2
            continue
        if a in DROP_FLAGS:
            i += 1
            continue
        out.append(a)
        i += 1
    return " ".join(out)


def rewrite(command, binary, folder):
    """The command with BIN and every output option's value redirected into `folder`."""
    out, args, i, n = [str(binary)], list(command[1:]), 0, 0
    while i < len(args):
        a = args[i]
        if a in OUTPUT_OPTIONS and i + 1 < len(args):
            n += 1
            out += [a, str(folder / f"o{n}-{pathlib.Path(args[i + 1]).name}")]
            i += 2
            continue
        if a in DROP_WITH_VALUE:
            i += 2
            continue
        if a in DROP_FLAGS:
            i += 1
            continue
        out.append(a)
        i += 1
    return out


def cmd_scan(h, argv):
    trees, folders, keys, nocommand, i = [], [], {}, [], 0
    while i < len(argv):
        if argv[i] == "--tree":
            trees.append(argv[i + 1].rstrip("/"))
            i += 2
        elif argv[i] == "--keys-plan":
            # an f16_check plan.json: a log named like a key (`/` and `=` written as `_`) without its own command record
            for key, entry in json.loads(pathlib.Path(argv[i + 1]).read_text()).get("plan", {}).items():
                if entry.get("capture"):
                    keys[key.replace("/", "_").replace("=", "_")] = entry["capture"]
            i += 2
        else:
            folders.append(pathlib.Path(argv[i]).resolve())
            i += 1
    if not trees:
        trees = [str(REPO)]
    steps = {}
    for folder in folders:
        for parent in (folder, *folder.parents):
            if (parent / "plan.txt").is_file():
                steps.update(plan_commands(parent))
                break
    plan_path = h / "plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.is_file() else {}
    by_key = {strip_key(r["command"]): name for name, r in plan.items()}
    exclusions = []
    other_trees = collections.Counter()
    for folder in folders:
        logs = sorted(set(folder.glob("**/*.log")) | set(folder.glob("**/log.txt")))
        for log in logs:
            text = log.read_text(errors="replace")
            if not ANY_MISS.search(text):
                continue
            lines = MISS.findall(text)
            if len(lines) != len(ANY_MISS.findall(text)):
                print(f"STOP unparsed miss line in {log}")
                return 1
            ours = collections.Counter()
            for tree, label, spec, plain in lines:
                if not any(tree == t or tree.startswith(t + "/") for t in trees):
                    other_trees[tree] += 1
                    continue
                ours[(label.strip(), spec or plain)] += 1
            if not ours:
                exclusions.append((str(log), "*", f"binary of another tree ({sorted({t for t, *_ in lines})[0]})"))
                continue
            path_reason = next((r for p, r in EXCLUDED_PATHS.items() if p in str(log)), None)
            if path_reason:
                exclusions += [(str(log), f"{l}:{f}", path_reason) for (l, f) in sorted(ours)]
                continue
            kept = collections.Counter()
            for pair, count in ours.items():
                if pair in EXCLUDED_PAIRS:
                    exclusions.append((str(log), f"{pair[0]}:{pair[1]}", EXCLUDED_PAIRS[pair]))
                else:
                    kept[pair] = count
            if not kept:
                continue
            command = command_of(log, steps) or keys.get(log.name[:-len(".log")] if log.name.endswith(".log") else "", [])
            if not command:
                nocommand.append((str(log), sorted(kept)))
                continue
            flag = next((f for f in EXCLUDED_FLAGS if f in command), None)
            if flag:
                exclusions += [(str(log), f"{l}:{f}", f"{flag}: {EXCLUDED_FLAGS[flag]}") for (l, f) in sorted(kept)]
                continue
            key = strip_key(command)
            name = by_key.get(key)
            if name is None:
                name = f"run{len(plan):03d}"
                by_key[key] = name
                rt = "--rt" in command and command[command.index("--rt") + 1] == "on"
                plan[name] = {"command": command, "rt": rt, "sources": [], "misses": {}}
            entry = plan[name]
            entry["sources"].append(str(log))
            for (label, function), count in kept.items():
                k = f"{label}|{function}"
                entry["misses"][k] = max(entry["misses"].get(k, 0), count)
    plan_path.write_text(json.dumps(plan, indent=1))
    with open(h / "exclusions.txt", "a") as out:
        for log, pair, reason in exclusions:
            out.write(f"{log}\t{pair}\t{reason}\n")
    for log, pairs in nocommand:
        print(f"NOCOMMAND {log}: {pairs}")
    for tree, count in other_trees.most_common():
        print(f"excluded tree {tree}: {count} miss lines")
    reasons = collections.Counter(r for _, _, r in exclusions)
    for reason, count in reasons.most_common():
        print(f"excluded {count} x {reason[:150]}")
    print(f"plan: {len(plan)} runs, {sum(len(r['misses']) for r in plan.values())} (pipeline, function) entries")
    for name, r in plan.items():
        print(name, "rt" if r["rt"] else "-", len(r["sources"]), ",".join(sorted(r["misses"])))
    return 1 if nocommand else 0


def gpu_run(command, log_path):
    with open(log_path, "w") as log:
        return subprocess.run(["python3", "-I", str(REPO / "tools/gpu_lock.py"), *command], cwd=REPO, stdout=log,
                              stderr=subprocess.STDOUT).returncode


def selected(plan, argv):
    only = [argv[i + 1] for i, a in enumerate(argv) if a == "--only"]
    return {n: r for n, r in plan.items() if not only or n in only}


def cmd_harvest(h, argv):
    binary = pathlib.Path(argv[0]).resolve()
    plan = json.loads((h / "plan.json").read_text())
    for d in ("raw", "logs", "out"):
        (h / d).mkdir(exist_ok=True)
    bad = 0
    for name, run in selected(plan, argv[1:]).items():
        raw = h / "raw" / f"{name}.json"
        if raw.is_file() and raw.stat().st_size:
            print(f"{name} skip (raw exists)")
            continue
        folder = h / "out" / name
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        command = rewrite(run["command"], binary, folder) + ["--harvest-pipelines", str(raw)]
        (folder / "command.json").write_text(json.dumps({"command": command}, indent=1))
        code = gpu_run(command, h / "logs" / f"{name}.log")
        text = (h / "logs" / f"{name}.log").read_text(errors="replace")
        marker = re.findall(r"^EXIT (-?\d+)$", text, re.M)
        ok = raw.is_file() and marker and str(code) == marker[-1]
        bad += not ok
        print(f"{name} rc={code} EXIT={marker[-1] if marker else 'none'} raw={'yes' if raw.is_file() else 'no'}"
              f"{'' if ok else '  <-- signal or no RAW: discard'}", flush=True)
        if not ok and raw.is_file():
            raw.rename(raw.with_suffix(".discarded.json"))
    return 1 if bad else 0


def drop_framework_libraries(doc):
    framework = {lib["label"] for lib in doc.get("libraries", []) if lib.get("path", "").startswith("/System/Library/Frameworks/")}
    if not framework:
        return doc
    functions = doc.get("function_descriptors", {})
    dropped = {d["label"] for d in functions.get("library_function_descriptors", []) if d.get("library") in framework}
    specialized = functions.get("specialized_function_descriptors", [])
    dropped |= {d["label"] for d in specialized if d["function_descriptor"][len("fnd:"):] in dropped}
    doc["pipeline_descriptors"] = {k: [d for d in v if not set(refs(d)) & dropped] for k, v in doc.get("pipeline_descriptors", {}).items()}
    functions["library_function_descriptors"] = [d for d in functions.get("library_function_descriptors", []) if d["label"] not in dropped]
    functions["specialized_function_descriptors"] = [d for d in specialized if d["label"] not in dropped]
    doc["libraries"] = [lib for lib in doc["libraries"] if lib["label"] not in framework]
    return doc


def refs(value):
    if isinstance(value, str):
        return [value[len("fnd:"):]] if value.startswith("fnd:") else []
    if isinstance(value, dict):
        return [r for v in value.values() for r in refs(v)]
    if isinstance(value, list):
        return [r for v in value for r in refs(v)]
    return []


def function_table(doc):
    """label -> (library function name, {constant index: value}) for every function descriptor of a corpus."""
    fd = doc.get("function_descriptors", {})
    lib = {d["label"]: d["name"] for d in fd.get("library_function_descriptors", [])}
    table = {label: (name, {}) for label, name in lib.items()}
    for d in fd.get("specialized_function_descriptors", []):
        table[d["label"]] = (lib.get(d["function_descriptor"][4:], "?"),
                             {c["id"]["data"]: c["value"]["data"] for c in d.get("constant_values", [])})
    return table


def describe(doc):
    """[(kind, [(function, constants)...])] of every pipeline descriptor."""
    table = function_table(doc)
    out = []
    for kind, descriptors in doc.get("pipeline_descriptors", {}).items():
        for d in descriptors:
            out.append((kind.split("_")[0], [(table[r][0], table[r][1]) for r in refs(d) if r in table]))
    return out


def run_filter(args):
    r = subprocess.run(["python3", "-I", str(FILTER), *args], cwd=REPO, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError((r.stdout + r.stderr).strip().splitlines()[-1:])
    return r.stdout.strip()


def identity(entry):
    name, constants = entry
    return name, tuple(sorted((k, json.dumps(v)) for k, v in constants.items()))


def stage_text(stages):
    return " + ".join(f"{fn}{{{','.join(f'{k}={v}' for k, v in sorted(cs.items()))}}}" for fn, cs in stages)


def restrict(src, dst, functions, archived, permitted):
    """Keep the pipelines with a stage whose function is a missed one AND whose specialisation (name + constant values) the archive
    lacks: every miss line of the scan has the form "Specialized function F was not found" / "Failed to find ... function F", so a
    pipeline whose functions the archive all holds never produced one (e.g. a flexible fallback the harvest records).  Function
    descriptors are pruned by the re-filter.
    Class-plan rule (F15.2, ADR-0003; tools/material_class_archive.py check, ctest f15_material_class_archive): the archive holds only
    the MATERIAL_FEATURES values of the generated class plan, so a pipeline specialised with any other nonzero value is dropped and
    returned (it is an exclusion: no product scene manifest has that feature union)."""
    doc = json.loads(src.read_text())
    table = function_table(doc)

    def wanted(d):
        return any(r in table and table[r][0] in functions and identity(table[r]) not in archived for r in refs(d))

    def unplanned(d):
        return sorted({table[r][1][MATERIAL_FEATURES] for r in refs(d) if r in table and table[r][1].get(MATERIAL_FEATURES)} - permitted)

    dropped, out = [], {}
    for kind, descriptors in doc.get("pipeline_descriptors", {}).items():
        out[kind] = []
        for d in descriptors:
            if not wanted(d):
                continue
            if unplanned(d):
                dropped.append(f"{kind.split('_')[0]}: {stage_text([table[r] for r in refs(d) if r in table])}")
                continue
            out[kind].append(d)
    doc["pipeline_descriptors"] = out
    dst.write_text(json.dumps(doc, indent=2, sort_keys=True))
    return dropped


sys.path.insert(0, str(REPO / "tools"))
import filter_pipeline_harvest as fph  # noqa: E402


def semantic_key(functions, kind, d):
    return next(iter(fph.semantic_keys({"function_descriptors": functions, "pipeline_descriptors": {kind: [d]}})))


def dedup(doc, listing):
    """Drop every pipeline descriptor whose complete label-independent identity (tools/filter_pipeline_harvest.semantic_keys: the
    whole descriptor, every function reference replaced by its library function name and constant values; one library) equals an
    earlier descriptor's: metal-tt recomputes every key from the metallib, so the earlier twin yields the same archive entry and a
    lookup that matched the removed one matches it.  The function descriptors that only the removed ones referenced are pruned too
    (the history's own orphans stay).  Writes one line per removed descriptor to `listing`."""
    functions = doc["function_descriptors"]
    table = function_table(doc)
    before_refs = set(refs(doc["pipeline_descriptors"]))
    seen, lines, removed = {}, [], 0
    for kind, descriptors in doc["pipeline_descriptors"].items():
        keep = []
        for i, d in enumerate(descriptors):
            key = semantic_key(functions, kind, d)
            if key in seen:
                first = seen[key]
                lines.append(f"{kind}[{i}] == {first[0]}[{first[1]}]\t{stage_text([table[r] for r in refs(d) if r in table])}"
                             f"\tremoved fnd {','.join(r[:12] for r in refs(d))}\tkept fnd {','.join(r[:12] for r in refs(first[2]))}")
                removed += 1
            else:
                seen[key] = (kind, i, d)
                keep.append(d)
        doc["pipeline_descriptors"][kind] = keep
    after_refs = set(refs(doc["pipeline_descriptors"]))
    gone = before_refs - after_refs
    spec = functions["specialized_function_descriptors"]
    functions["specialized_function_descriptors"] = [d for d in spec if d["label"] not in gone]
    still = after_refs | {d["function_descriptor"][4:] for d in functions["specialized_function_descriptors"]}
    lib_gone = {d["function_descriptor"][4:] for d in spec if d["label"] in gone} | gone
    functions["library_function_descriptors"] = [d for d in functions["library_function_descriptors"]
                                                 if d["label"] not in lib_gone or d["label"] in still]
    listing.write_text("".join(f"{line}\n" for line in lines))
    return removed, len(spec) - len(functions["specialized_function_descriptors"])


def cmd_process(h, argv):
    plan = json.loads((h / "plan.json").read_text())
    before = h / "pipelines.before.mtl4-json"
    if not before.is_file():
        shutil.copy(SCRIPT, before)
    for d in ("norm", "kept", "canon"):
        (h / d).mkdir(exist_ok=True)
    finals, stop = [], False
    archived = {identity(e) for e in function_table(json.loads(before.read_text())).values()}
    class_plan = pathlib.Path(argv[argv.index("--class-plan") + 1]) if "--class-plan" in argv else CLASS_PLAN
    permitted = set(json.loads(class_plan.read_text())["permutations"])
    class_excluded = []
    # --runs-from REGEX: only the runs with a source log matching REGEX (r1: the battery keys, script keys and attempt-6 logs; the
    # corpus-only runs are left out when row 10's byte budget cannot hold them, see the round report)
    runs_from = re.compile(argv[argv.index("--runs-from") + 1]) if "--runs-from" in argv else None
    if runs_from:
        left = sorted(n for n, r in plan.items() if not any(runs_from.search(s) for s in r["sources"]))
        plan = {n: r for n, r in plan.items() if n not in left}
        (h / "runs-left-out.txt").write_text("".join(f"{n}\t{', '.join(json.loads((h / 'plan.json').read_text())[n]['sources'][:3])}\n"
                                                     for n in left))
        print(f"--runs-from: {len(plan)} runs kept, {len(left)} left out (runs-left-out.txt)")
    for name, run in plan.items():
        raw = h / "raw" / f"{name}.json"
        if not raw.is_file():
            print(f"{name} NO RAW")
            return 1
        doc = drop_framework_libraries(json.loads(raw.read_text()))
        if len(doc.get("libraries", [])) != 1:
            print(f"{name} STOP libraries={len(doc.get('libraries', []))}")
            return 1
        for lib in doc["libraries"]:
            lib["path"] = "@PHOSPHOR_METALLIB@"
        norm = h / "norm" / f"{name}.json"
        norm.write_text(json.dumps(doc, sort_keys=True, indent=2))
        missed = collections.Counter()
        for k, count in run["misses"].items():
            missed[k.split("|", 1)[1]] += count
        table = function_table(doc)
        constants = sorted({c for fn, cs in table.values() if fn in missed for c in cs})
        plain = sorted({fn for fn, cs in table.values() if fn in missed and not cs})
        absent = sorted(set(missed) - {fn for fn, _ in table.values()})
        if absent:
            print(f"{name} STOP missed functions absent from the harvest: {absent}")
            stop = True
            continue
        fargs = [w for f in sorted(missed) for w in ("--function", f)]
        parts = []
        for c in constants or [0]:
            kept = h / "kept" / f"{name}.c{c}.json"
            run_filter([str(norm), "--constant", str(c), *fargs, "--skip-present", str(before), "--output", str(kept)])
            parts.append(kept)
        union = h / "kept" / f"{name}.union.json"
        r = subprocess.run(["python3", "-I", str(MERGE), "--output", str(union), *map(str, parts)], cwd=REPO, capture_output=True, text=True)
        if r.returncode:
            print(f"{name} STOP union merge: {(r.stdout + r.stderr).strip()[-300:]}")
            return 1
        restricted = h / "kept" / f"{name}.restricted.json"
        for entry in restrict(union, restricted, set(missed), archived, permitted):
            class_excluded.append(f"{name}\t{entry}\t{run['sources'][0]}")
        source = restricted
        if run["rt"]:
            nolink = h / "kept" / f"{name}.nolink.json"
            r = subprocess.run(["python3", "-I", str(NOLINK), str(restricted), str(nolink)], cwd=REPO, capture_output=True, text=True)
            if r.returncode:
                print(f"{name} STOP nolink: {(r.stdout + r.stderr).strip()[-300:]}")
                return 1
            source = nolink
        final = h / "kept" / f"{name}.final.json"
        parts_final = []
        for c in constants or [0]:
            part = h / "kept" / f"{name}.final.c{c}.json"
            run_filter([str(source), "--constant", str(c), *fargs, "--output", str(part)])
            parts_final.append(part)
        r = subprocess.run(["python3", "-I", str(MERGE), "--output", str(final), *map(str, parts_final)], cwd=REPO, capture_output=True, text=True)
        if r.returncode:
            print(f"{name} STOP final merge: {(r.stdout + r.stderr).strip()[-300:]}")
            return 1
        got = collections.Counter()
        described = describe(json.loads(final.read_text()))
        for kind, stages in described:
            for fn in {fn for fn, _ in stages if fn in missed}:
                got[fn] += 1
        over = {fn: (got[fn], missed[fn]) for fn in got if got[fn] > missed[fn]}
        line = " ".join(f"{fn}={got[fn]}/{missed[fn]}" for fn in sorted(missed))
        unplanned = sum(1 for e in class_excluded if e.startswith(f"{name}\t"))
        print(f"{name} kept {len(described)} [{line}] constants={constants} plain={plain}"
              f"{f'  class-plan excluded {unplanned}' if unplanned else ''}"
              f"{'  STOP more kept than missed: ' + str(over) if over else ''}")
        stop |= bool(over)
        if described:
            finals.append(final)
    (h / "exclusions-class-plan.txt").write_text(
        "# pipelines dropped by the class-plan rule (MATERIAL_FEATURES value outside " + str(class_plan) + " permutations)\n"
        + "".join(f"{e}\n" for e in class_excluded))
    if class_excluded:
        print(f"class-plan rule: {len(class_excluded)} harvested pipelines excluded (exclusions-class-plan.txt)")
    if stop:
        print("STOP (see above)")
        return 1
    for old in (h / "canon").glob("*.json"):
        old.unlink()
    r = subprocess.run(["python3", "-I", str(CANON), str(before), str(h / "canon"), *map(str, finals)], cwd=REPO, capture_output=True, text=True)
    (h / "canon.log").write_text(r.stdout + r.stderr)
    print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()[-300:])
    if r.returncode:
        print("CANON STOP (see canon.log)")
        return 1
    canon = [h / "canon" / f.name.replace(".final.json", ".canon.json") for f in finals]
    if "--merge" in argv or "--dry-merge" in argv:
        merged = h / "merged.json"
        r = subprocess.run(["python3", "-I", str(MERGE), "--output", str(merged), str(before), *map(str, canon)], cwd=REPO)
        if r.returncode:
            print("MERGE FAILED")
            return 1
        counts = lambda d: {k.split("_")[0]: len(v) for k, v in d["pipeline_descriptors"].items()}
        if "--dedup" in argv:
            doc = json.loads(merged.read_text())
            removed, pruned = dedup(doc, h / "dedup-removed.txt")
            print(f"dedup: {removed} pipeline descriptors with an identical earlier twin removed, {pruned} specialised function "
                  f"descriptors pruned (dedup-removed.txt)")
            merged.write_text(json.dumps(doc, indent=2, sort_keys=True))
        text = subprocess.run(["jq", "-S", ".", str(merged)], capture_output=True, text=True, check=True).stdout
        new = json.loads(text)
        total = sum(counts(new).values())
        print(f"script {counts(json.loads(before.read_text()))} -> merged {counts(new)} total {total}"
              f"{'' if total <= ROW10_DESCRIPTORS else f'  OVER row 10 ({ROW10_DESCRIPTORS})'}")
        r = subprocess.run(["python3", "-I", str(CLASS_CHECK), "check", "--plan", str(class_plan), "--archive", str(merged)],
                           cwd=REPO, capture_output=True, text=True)
        print(f"material_class_archive check rc={r.returncode}: {(r.stdout + r.stderr).strip()}")
        if r.returncode or total > ROW10_DESCRIPTORS:
            print("STOP (class plan or row 10)")
            return 1
        if "--merge" in argv:
            SCRIPT.write_text(text)
            print("merged into shaders/pipelines.mtl4-json")
    return 0


def cmd_entries(h, argv):
    plan = json.loads((h / "plan.json").read_text())
    for name, run in plan.items():
        final = h / "kept" / f"{name}.final.json"
        if not final.is_file():
            continue
        described = describe(json.loads(final.read_text()))
        if not described:
            continue
        src = run["sources"][0]
        print(f"## {name} ({len(described)}; source {src}{' +' + str(len(run['sources']) - 1) if len(run['sources']) > 1 else ''})")
        print(f"   misses: {', '.join(sorted(run['misses']))}")
        for kind, stages in described:
            print(f"   {kind}: " + " + ".join(f"{fn}{{{','.join(f'{k}={v}' for k, v in sorted(cs.items()))}}}" for fn, cs in stages))
    return 0


def cmd_verify(h, argv):
    binary = pathlib.Path(argv[0]).resolve()
    rest = argv[1:]
    archive = rest[rest.index("--archive") + 1] if "--archive" in rest else None
    tag = rest[rest.index("--tag") + 1] if "--tag" in rest else "after"
    plan = json.loads((h / "plan.json").read_text())
    folder = h / f"verify-{tag}"
    (folder / "out").mkdir(parents=True, exist_ok=True)
    bad, results = 0, {}
    for name, run in selected(plan, rest).items():
        out = folder / "out" / name
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        command = rewrite(run["command"], binary, out) + (["--pipeline-archive", archive] if archive else [])
        code = gpu_run(command, folder / f"{name}.log")
        text = (folder / f"{name}.log").read_text(errors="replace")
        misses = sorted({f"{l.strip()}|{s or p}" for _, l, s, p in MISS.findall(text)} - {f"{a}|{b}" for a, b in EXCLUDED_PAIRS})
        hits = re.findall(r"archive hits (\d+), misses (\d+)", text)
        marker = re.findall(r"^EXIT (-?\d+)$", text, re.M)
        results[name] = {"rc": code, "exit": marker[-1] if marker else None, "pipelines": hits[-1] if hits else None, "misses": misses}
        bad += bool(misses)
        print(f"{name} rc={code} EXIT={marker[-1] if marker else 'none'} {('hits %s misses %s' % hits[-1]) if hits else 'no PIPELINES line'} "
              f"misses={misses}", flush=True)
    (folder / "verify.json").write_text(json.dumps(results, indent=1))
    print(f"verify {tag}: {len(results)} runs, {bad} with archive misses")
    return 1 if bad else 0


def cmd_run_captures(h, argv):
    """run-captures KEYPLAN BIN OUT [--archive FILE]: every capture command of an f16_check plan.json (f16_check --run stops at the
    first capture whose log has an error line, and an archive miss line is one), one process each under tools/gpu_lock.py, outputs
    redirected into OUT/<key>/, the log in OUT/<key>/engine.log next to command.json (the record scan reads)."""
    keyplan, binary, out = pathlib.Path(argv[0]), pathlib.Path(argv[1]).resolve(), pathlib.Path(argv[2]).resolve()
    archive = argv[argv.index("--archive") + 1] if "--archive" in argv else None
    plan = json.loads(keyplan.read_text()).get("plan", {})
    total = 0
    for key, entry in plan.items():
        if not entry.get("capture"):
            continue
        folder = out / key.replace("/", "_").replace("=", "_")
        if (folder / "engine.log").is_file():
            print(f"{key} skip (log exists)")
            continue
        folder.mkdir(parents=True, exist_ok=True)
        command = rewrite(entry["capture"], binary, folder) + (["--pipeline-archive", archive] if archive else [])
        (folder / "command.json").write_text(json.dumps({"key": key, "command": command}, indent=1))
        code = gpu_run(command, folder / "engine.log")
        text = (folder / "engine.log").read_text(errors="replace")
        marker = re.findall(r"^EXIT (-?\d+)$", text, re.M)
        misses = len(ANY_MISS.findall(text))
        total += misses
        print(f"{key} rc={code} EXIT={marker[-1] if marker else 'none'} archive-miss-lines={misses}", flush=True)
    print(f"run-captures: {total} archive miss lines")
    return 0


def cmd_run_cmds(h, argv):
    """run-cmds CMDS.json BIN OUT [--archive FILE]: the extra commands of a round (CMDS.json = [{"name": N, "argv": [...]}, ...], argv[0]
    a placeholder for the binary; commands that are no f16_check key, e.g. the R7 hold scenarios and the scene-load rigs), one process
    each under tools/gpu_lock.py, archive ON (or FILE), output options redirected into OUT/<name>/, the log in OUT/<name>/engine.log next
    to command.json (the record the scan reads).  These runs are NOT judged by f16_check's error rule (judged = a key capture or a
    script key, tools/run_checked.py:172): the scan keeps them apart by their /disc/extra/ path."""
    cmds = json.loads(pathlib.Path(argv[0]).read_text())
    binary, out = pathlib.Path(argv[1]).resolve(), pathlib.Path(argv[2]).resolve()
    archive = argv[argv.index("--archive") + 1] if "--archive" in argv else None
    total = 0
    for entry in cmds:
        folder = out / entry["name"].replace("/", "_").replace("=", "_")
        if (folder / "engine.log").is_file():
            print(f"{entry['name']} skip (log exists)")
            continue
        folder.mkdir(parents=True, exist_ok=True)
        command = rewrite(entry["argv"], binary, folder) + (["--pipeline-archive", archive] if archive else [])
        (folder / "command.json").write_text(json.dumps({"key": entry["name"], "command": command}, indent=1))
        code = gpu_run(command, folder / "engine.log")
        text = (folder / "engine.log").read_text(errors="replace")
        marker = re.findall(r"^EXIT (-?\d+)$", text, re.M)
        misses = len(ANY_MISS.findall(text))
        total += misses
        print(f"{entry['name']} rc={code} EXIT={marker[-1] if marker else 'none'} archive-miss-lines={misses}", flush=True)
    print(f"run-cmds: {total} archive miss lines")
    return 0


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    h = work(argv[0])
    commands = {"scan": cmd_scan, "harvest": cmd_harvest, "process": cmd_process, "entries": cmd_entries, "verify": cmd_verify,
                "run-captures": cmd_run_captures, "run-cmds": cmd_run_cmds}
    if argv[1] not in commands:
        print(__doc__)
        return 2
    return commands[argv[1]](h, argv[2:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
