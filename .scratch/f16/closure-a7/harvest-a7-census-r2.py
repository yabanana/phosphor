#!/usr/bin/env python3
"""F16 closure attempt 7, WP HARV round 2: the archive-miss census of the round-2 runs, per reason and per judged status (CPU only).

  python3 -I .scratch/f16/closure-a7/harvest-a7-census-r2.py [--tag after]

Reads build/f16-harvest-a7.noindex/r2/{disc, disc-after, verify-TAG, disc-neg}: every "Pipeline archive miss" line of every log is
classified, with this precedence:
  other-tree      the __FILE__ path of the line is not this worktree (a marker or base binary)
  control-pair    a pipeline that is never archived by design (burst, imageblock probes, particle corrupt copies)
  control-flag    the command carries a negative-control / debug flag (--debug-decals-corrupt, --debug-material-module, ...)
  unjudged-extra  the run is one of the extra commands (disc/extra/, the R7 hold scenarios and the scene-load rigs) or a plan run
                  whose only sources are such logs: no f16_check step judges an archive miss there (tools/run_checked.py:172,
                  tools/f16_check.py:426-439: only key captures and script keys are judged)
  D16-stack / D16-legacy   the corpus folders of decision D16 (round 1): the functions of harv-r1's two lists
  unjudged-diag   a diag-/a9-diag- corpus folder (is_diag, tools/f16_corpus.py:343): not judged; the function must be one of the D16 lists
  FINDING         anything else: a judged miss to fix (harvest it within row 10) or to explain
For an unjudged-extra line whose function is in this round's exclusions-class-plan.txt the reason says so (MATERIAL_FEATURES 100 is
outside material_class_plan.json).  Exit 1 when a FINDING exists.
"""
import collections
import importlib.util
import json
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[3]
R1 = REPO / ".scratch/f16/closure-a7/harv-r1"
BASE = REPO / "build/f16-harvest-a7.noindex/r2"
spec = importlib.util.spec_from_file_location("harvest_a7", REPO / ".scratch/f16/closure-a7/harvest-a7.py")
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)

DIAG = ("diag-", "a9-diag-")
STACK = ("lg-st-", "st-")
LEGACY = ("lg-", "a9-lg-")


def functions_of(paths):
    names = set()
    for path in paths:
        for line in path.read_text().splitlines():
            if line.startswith("#") or ": " not in line:
                continue
            text = (line.split("\t")[1] if "\t" in line else line).split(": ", 1)[1]
            names |= {re.sub(r"\{.*", "", part).strip() for part in text.split(" + ")}
    return names


def corpus_folders(log):
    return re.findall(r"/corpus/([^/]+)/", str(log))


def classify(label, function, tree, log, command, d16, classplan, plan_run):
    if str(tree).rstrip("/") != str(REPO):
        return "other-tree"
    if (label.strip(), function) in h.EXCLUDED_PAIRS:
        return "control-pair"
    flag = next((f for f in h.EXCLUDED_FLAGS if f in command), None)
    if flag:
        return f"control-flag {flag}"
    sources = plan_run["sources"] if plan_run else [str(log)]
    if all("/extra/" in s for s in sources):
        if any("/extra/r7-tt/" in s for s in sources):  # round 2c: hold=tt (MATERIAL_FEATURES 96 / 511, in the class plan) is not harvested either
            return "unjudged-extra (hold=tt: dropped from the harvest in round 2c, row 10)"
        return "unjudged-extra (class plan: MATERIAL_FEATURES 100)" if function in classplan else "unjudged-extra"
    folders = corpus_folders(log)
    if folders and all(f.startswith(STACK + LEGACY) for f in folders) and function in d16:
        return "D16-stack" if all(f.startswith(STACK) for f in folders) else "D16-legacy"
    if folders and all(f.startswith(DIAG) for f in folders):
        # tools/f16_corpus.py:343 is_diag (diag-, a9-diag-): archive misses are not judged there.  Round 1 did not run the diag
        # column; the models are those of the D16 legacy columns (ClearCoat, Iridescence): same functions, not harvested (no row-10 room).
        return "unjudged-diag (D16 functions)" if function in d16 else "FINDING (diag, other function)"
    return "FINDING"


def logs_of(root, by_run):
    if by_run:
        return sorted(set(root.glob("*.log")))
    skip = ("captures.log", "keys.log", "extra.log", "corpus-native.log", "corpus-apple9.log", "keyplan.txt", "keyplan-all.txt")
    return sorted(p for p in root.glob("**/*.log") if p.name not in skip)


def main(argv):
    tag = argv[argv.index("--tag") + 1] if "--tag" in argv else "after"
    plan = json.loads((BASE / "plan.json").read_text())
    d16 = functions_of([R1 / "corpus-only-not-harvested.txt", R1 / "exclusions-class-plan.txt"])
    classplan = functions_of([BASE / "exclusions-class-plan.txt"])
    status = 0
    for name, root, by_run in (("disc (pre-round-2 archive, every capture, script keys, extras)", BASE / "disc", False),
                               ("disc-after (round-2 archive: captures, script keys, extras, corpus columns)", BASE / "disc-after", False),
                               (f"verify-{tag} (the {len(plan)} plan runs)", BASE / f"verify-{tag}", True)):
        if not root.is_dir():
            continue
        census = collections.defaultdict(collections.Counter)
        logs_with = collections.defaultdict(set)
        findings, total = [], 0
        for log in logs_of(root, by_run):
            text = log.read_text(errors="replace")
            total += 1
            lines = h.MISS.findall(text)
            if len(lines) != len(h.ANY_MISS.findall(text)):
                print(f"UNPARSED miss line in {log}")
                status = 1
            if not lines:
                continue
            run = plan.get(log.stem) if by_run else None
            command = run["command"] if run else (h.command_of(log, {}) or [])
            for tree, label, spec_fn, plain in lines:
                reason = classify(label, spec_fn or plain, tree, log, command, d16, classplan, run)
                census[reason][f"{label.strip()}|{spec_fn or plain}"] += 1
                logs_with[reason].add(str(log.relative_to(root)))
                if reason == "FINDING":
                    findings.append((str(log.relative_to(root)), label.strip(), spec_fn or plain))
        print(f"\n== {name}: {total} logs read")
        if not census:
            print("   0 archive miss lines")
        for reason in sorted(census):
            print(f"   {reason}: {sum(census[reason].values())} miss lines in {len(logs_with[reason])} logs, "
                  f"{len(census[reason])} distinct (label|function)")
            for pair, count in census[reason].most_common(8):
                print(f"        {count:5d}  {pair}")
        if findings:
            status = 1
            print(f"   FINDINGS ({len(findings)}):")
            for log, label, function in sorted(set(findings))[:60]:
                print(f"        {log}: {label} | {function}")
    neg = BASE / "disc-neg"
    if neg.is_dir():
        total, keys_missing, by_pair = 0, [], collections.Counter()
        for log in sorted(neg.glob("captures/*/engine.log")):
            lines = h.MISS.findall(log.read_text(errors="replace"))
            total += len(lines)
            if lines:
                keys_missing.append(log.parent.name)
            for _tree, label, spec_fn, plain in lines:
                by_pair[f"{label.strip()}|{spec_fn or plain}"] += 1
        extra = {p.parent.name: len(h.ANY_MISS.findall(p.read_text(errors="replace"))) for p in sorted(neg.glob("extra/*/engine.log"))}
        print(f"\n== negative control (capture keys on the pre-round-2 archive): {total} miss lines in {len(keys_missing)} keys, "
              f"{len(by_pair)} distinct (label|function)")
        for pair, count in by_pair.most_common(20):
            print(f"        {count:5d}  {pair}")
        print(f"   keys with misses: {', '.join(keys_missing)}")
        print(f"   extra commands with misses: { {k: v for k, v in extra.items() if v} }")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
