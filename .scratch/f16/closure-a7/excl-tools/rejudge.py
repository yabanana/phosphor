#!/usr/bin/env python3
"""WP EXCL review 2: re-judge saved O7 twins (CPU only) with two versions of the tools, and compare the classes.

  python3 -I rejudge.py judge TOOLS FOLDER... > classes.json     class and facts of every `*.o7.json` under the folders, by tools/f16_battery.py
                                                                  o7_twin_verdict of the TOOLS folder
  python3 -I rejudge.py compare BEFORE.json AFTER.json            the classes side by side; the paths whose class changed are listed
  python3 -I rejudge.py sequence TOOLS FOLDER...                  the sequence rig's steady spans (T1-T3, A, shortfalls) of saved `activation-sequence*` folders
  python3 -I rejudge.py alloc TOOLS FOLDER...                     f16_activation_allocations.py runtime on saved rig folders (report.json, engine.log, trace.csv)
  python3 -I rejudge.py gate TOOLS ENGINE_LOG                     the matrix rig's judge pieces (switch / gate reasons) on a saved engine.log

A twin's log is the `.o7.log` beside its `.o7.json` (tools/f16_o7_shim.py twin_log).  Stdlib only.
"""
import collections
import json
import pathlib
import sys


def judge(tools, folders):
    sys.path.insert(0, tools)
    import f16_battery
    import f16_o7_shim
    out = {}
    for folder in folders:
        for report in sorted(pathlib.Path(folder).rglob("*.o7.json")):
            facts = {}
            klass, detail = f16_battery.o7_twin_verdict(str(report), f16_o7_shim.twin_log(report), facts=facts)
            out[str(report)] = {"class": klass, "detail": detail[:300], "facts": {k: facts[k] for k in ("t1", "held", "held_total", "absent") if k in facts}}
    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    return 0


def compare(before, after):
    old, new = json.load(open(before)), json.load(open(after))
    table = collections.Counter((old[p]["class"], new.get(p, {}).get("class")) for p in old)
    for (a, b), n in sorted(table.items()):
        print(f"{n:5d}  {a} -> {b}" + ("" if a == b else "   CHANGED"))
    for path in sorted(old):
        if old[path]["class"] != new.get(path, {}).get("class"):
            print(f"  {path}: {old[path]['class']} -> {new[path]['class']} | {new[path]['detail'][:200]}")
    return 0


def sequence(tools, folders):
    """The sequence rig's steady-span check (finding 3 of review 2) on saved runs: T1-T3 from `seq/engine.log`, A from `trace.csv`."""
    sys.path.insert(0, tools)
    import f16_activation_gate as act
    for folder in map(pathlib.Path, folders):
        text = (folder / "seq" / "engine.log").read_text(errors="replace")
        trace, _ = act.read_trace(folder / "trace.csv")
        toggles = act.sequence_toggles(text, len(trace))
        first = act.first_unheld(trace, toggles[0], len(trace)) if toggles else None
        short = act.steady_shortfalls(toggles, first) if hasattr(act, "steady_shortfalls") and toggles and first is not None else "n/a"
        print(f"{folder.name}: toggles {toggles} A {first} shortfalls {short}")
    return 0


def alloc(tools, folders):
    """tools/f16_activation_allocations.py runtime (warm-up 120, every 150: the hitch and matrix rigs) on saved rig folders holding
    `report.json` and `engine.log` (and the `trace.csv` the new tool reads beside them): the exit code, the window and the reasons."""
    import subprocess
    for folder in map(pathlib.Path, folders):
        done = subprocess.run([sys.executable, "-I", f"{tools}/f16_activation_allocations.py", "runtime", "--report", str(folder / "report.json"),
                               "--log", str(folder / "engine.log"), "--warmup", "120", "--toggle-every", "150"], capture_output=True, text=True)
        lines = (done.stdout + done.stderr).splitlines()
        note = [line.strip()[:210] for line in lines if line.startswith(("first activation window", "not met", "invalid"))]
        print(f"{done.returncode} {folder} | " + " | ".join(note))
    return 0


def gate(tools, log):
    sys.path.insert(0, tools)
    import f16_activation_gate as act
    text = pathlib.Path(log).read_text(errors="replace")
    switch, parsed = act.parse_switch(text), act.parse_gate(text)
    print("switch_reasons", act.switch_reasons(switch), "| gate_reasons", act.gate_reasons(parsed), "| gate", parsed)
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "judge":
        sys.exit(judge(sys.argv[2], sys.argv[3:]))
    if len(sys.argv) == 4 and sys.argv[1] == "compare":
        sys.exit(compare(sys.argv[2], sys.argv[3]))
    if len(sys.argv) >= 4 and sys.argv[1] == "alloc":
        sys.exit(alloc(sys.argv[2], sys.argv[3:]))
    if len(sys.argv) >= 4 and sys.argv[1] == "sequence":
        sys.exit(sequence(sys.argv[2], sys.argv[3:]))
    if len(sys.argv) == 4 and sys.argv[1] == "gate":
        sys.exit(gate(sys.argv[2], sys.argv[3]))
    print(__doc__, file=sys.stderr)
    sys.exit(2)
