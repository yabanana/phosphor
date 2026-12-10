#!/usr/bin/env python3
"""F16 closure attempt 7, WP HARV: the archive-miss census of one verification round, per reason (CPU only, reads logs).

  python3 -I .scratch/f16/closure-a7/harvest-a7-census.py ROUND [--tag after]

Reads build/f16-harvest-a7.noindex/ROUND/{disc-after,verify-TAG,disc-neg,disc}: every "Pipeline archive miss" line of every log is
classified with this precedence (the reasons of exclusions.txt, plus decision D16):
  other-tree     the __FILE__ path of the line is not this worktree (a marker or base binary)
  control-pair   a pipeline that is never archived by design (burst, imageblock probes, particle corrupt copies)
  control-flag   the capture command carries a negative-control / debug flag (--debug-decals-corrupt, --debug-material-module, ...)
  D16-stack      the run is a left-out run (runs-left-out.txt) of a stack folder (lg-st-, st-): MATERIAL_FEATURES 288 is outside
                 material_class_plan.json (exclusions-class-plan.txt)
  D16-legacy     the run is a left-out run (runs-left-out.txt) of a legacy column folder (lg-, a9-lg-): is_diag, misses not judged
  FINDING        anything else: a miss to fix (harvest it within row 10) or to explain
For a D16 line the function must also be one of the functions of the two D16 lists (corpus-only-not-harvested.txt,
exclusions-class-plan.txt); another function is a FINDING.  Exit 1 when a FINDING exists.
"""
import collections
import importlib.util
import json
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
HARV = REPO / ".scratch/f16/closure-a7/harv-r1"
spec = importlib.util.spec_from_file_location("harvest_a7", REPO / ".scratch/f16/closure-a7/harvest-a7.py")
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)

STACK = ("lg-st-", "st-")
LEGACY = ("lg-", "a9-lg-")


def d16_functions():
    names = set()
    for path in (HARV / "corpus-only-not-harvested.txt", HARV / "exclusions-class-plan.txt"):
        for line in path.read_text().splitlines():
            if line.startswith("#"):
                continue
            text = (line.split("\t")[1] if "\t" in line else line).split(": ", 1)[1]  # drop the "kind: " prefix
            names |= {re.sub(r"\{.*", "", part).strip() for part in text.split(" + ")}
    return names


def folder_of(log, plan_run):
    """The corpus folder of a log: .../corpus/<folder>/<model>/engine.log, or every corpus source folder of a plan run."""
    found = re.findall(r"/corpus/([^/]+)/", str(log))
    if found:
        return found
    return sorted({m for s in plan_run["sources"] for m in re.findall(r"/corpus/([^/]+)/", s)}) if plan_run else []


def classify(label, function, tree, log, command, folders, left_out, functions, d16_allowed):
    if str(tree).rstrip("/") != str(REPO):
        return "other-tree"
    if (label.strip(), function) in h.EXCLUDED_PAIRS:
        return "control-pair"
    flag = next((f for f in h.EXCLUDED_FLAGS if f in command), None)
    if flag:
        return f"control-flag {flag}"
    if d16_allowed and folders and all(f.startswith(STACK + LEGACY) for f in folders) and function in functions:
        return "D16-stack" if all(f.startswith(STACK) for f in folders) else "D16-legacy"
    return "FINDING"


def main(argv):
    round_name = argv[0]
    tag = argv[argv.index("--tag") + 1] if "--tag" in argv else "after"
    base = REPO / "build/f16-harvest-a7.noindex" / round_name
    plan = json.loads((base / "plan.json").read_text())
    left_out = {line.split("\t")[0] for line in (base / "runs-left-out.txt").read_text().splitlines() if line}
    functions = d16_functions()
    status = 0
    residual = collections.Counter()
    for name, root, by_run in (("disc-after (capture keys, script keys, corpus columns)", base / "disc-after", False),
                               (f"verify-{tag} (every plan run)", base / f"verify-{tag}", True)):
        census = collections.defaultdict(lambda: collections.Counter())
        logs_with = collections.defaultdict(set)
        findings = []
        total_logs = 0
        logs = sorted(set(root.glob("*.log")) | set(root.glob("**/engine.log"))) if by_run else sorted(
            p for p in root.glob("**/*.log") if p.name not in ("captures.log", "keys.log", "corpus-native.log", "corpus-apple9.log", "keyplan.txt"))
        for log in logs:
            if by_run and log.name == "verify.json":
                continue
            text = log.read_text(errors="replace")
            total_logs += 1
            lines = h.MISS.findall(text)
            if len(lines) != len(h.ANY_MISS.findall(text)):
                print(f"UNPARSED miss line in {log}")
                status = 1
            if not lines:
                continue
            run = plan.get(log.stem) if by_run else None
            command = run["command"] if run else (h.command_of(log, {}) or [])
            folders = folder_of(log, run)
            allowed = (not by_run) or (log.stem in left_out)
            for tree, label, spec_fn, plain in lines:
                reason = classify(label, spec_fn or plain, tree, log, command, folders, left_out, functions, allowed)
                census[reason][f"{label.strip()}|{spec_fn or plain}"] += 1
                if by_run and not reason.startswith(("control", "other")):
                    residual[log.stem] += 1
                logs_with[reason].add(str(log.relative_to(root)))
                if reason == "FINDING":
                    findings.append((str(log), label.strip(), spec_fn or plain))
        print(f"\n== {name}: {total_logs} logs read")
        if not census:
            print("   0 archive miss lines")
        for reason in sorted(census):
            print(f"   {reason}: {sum(census[reason].values())} miss lines in {len(logs_with[reason])} logs, "
                  f"{len(census[reason])} distinct (label|function)")
            for pair, count in census[reason].most_common(12):
                print(f"        {count:5d}  {pair}")
        if findings:
            status = 1
            print(f"   FINDINGS ({len(findings)}):")
            for log, label, function in sorted(set(findings))[:60]:
                print(f"        {log}: {label} | {function}")
    # cross-check: the per-run residual against the CPU dry process of every run on the committed script (r1chk: `process
    # --dry-merge` with the committed script as the "before" file).  A run keeps descriptors (or has class-plan exclusions) exactly
    # when the committed script still lacks one of its missed specialisations, so only those runs may still log a miss.
    chk = base.parent / f"{round_name}chk" / "process.log"
    if chk.is_file() and (base / f"verify-{tag}").is_dir():
        expect = {}
        for line in chk.read_text().splitlines():
            m = re.match(r"(run\d+) kept (\d+) .*?(?:class-plan excluded (\d+))?(?:  STOP.*)?$", line)
            if m:
                expect[m.group(1)] = int(m.group(2)) + int(m.group(3) or 0)
        ran = {p.stem for p in (base / f"verify-{tag}").glob("run*.log")}
        wrong = sorted((n, expect.get(n), residual.get(n, 0)) for n in ran
                       if (expect.get(n, 0) > 0) != (residual.get(n, 0) > 0))
        print(f"\n== per-run cross-check against the dry process of the committed script: {len(ran)} runs, "
              f"{sum(1 for n in ran if expect.get(n, 0) > 0)} runs still lack descriptors, "
              f"{sum(1 for n in ran if residual.get(n, 0) > 0)} runs log residual misses, {len(wrong)} disagree")
        for n, e, r in wrong:
            print(f"        {n}: dry process keeps {e}, verification logs {r} residual miss lines")
        if wrong:
            status = 1
    # before / after per corpus folder (the pre-harvest discovery r1/disc against the rerun)
    def per_folder(root):
        counts = collections.Counter()
        for log in root.glob("corpus/*/*/engine.log"):
            counts[log.parent.parent.name] += len(h.ANY_MISS.findall(log.read_text(errors="replace")))
        return counts
    before, after = per_folder(base / "disc"), per_folder(base / "disc-after")
    if before and after:
        print(f"\n== corpus miss lines per folder, pre-harvest discovery -> verification "
              f"(total {sum(before.values())} -> {sum(after.values())}, {len(after)} folders)")
        for folder in sorted(before):
            print(f"   {folder:28s} {before[folder]:4d} -> {after.get(folder, 0):4d}")
    # the negative control
    neg = base / "disc-neg"
    if neg.is_dir():
        total, keys_missing = 0, []
        by_pair = collections.Counter()
        for log in sorted(neg.glob("captures/*/engine.log")):
            lines = h.MISS.findall(log.read_text(errors="replace"))
            total += len(lines)
            if lines:
                keys_missing.append(log.parent.name)
            for _tree, label, spec_fn, plain in lines:
                by_pair[f"{label.strip()}|{spec_fn or plain}"] += 1
        print(f"\n== negative control (capture keys on the pre-harvest archive): {total} miss lines in {len(keys_missing)} keys, "
              f"{len(by_pair)} distinct (label|function)")
        for pair, count in by_pair.most_common(40):
            print(f"        {count:5d}  {pair}")
        print(f"   keys with misses: {', '.join(keys_missing)}")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
