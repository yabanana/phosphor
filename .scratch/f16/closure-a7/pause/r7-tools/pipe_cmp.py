#!/usr/bin/env python3
"""R7 review round: per command index, compare the last PIPELINES line (archive misses, fallbacks/draws) and the lobe guide lines
('Lobe guide:' allocations, 'Lobe guide released', LOBE-GUIDE-ALLOCATION) of two run_cmds.py log folders.  Usage: pipe_cmp.py BASE_LOGS NEW_LOGS"""
import pathlib
import re
import sys

PIPE = re.compile(r"^PIPELINES requests (\d+) \| archive hits (\d+), misses (\d+).*fallbacks (\d+) \(draws (\d+)\)")


def facts(path):
    text = path.read_text(errors="replace")
    pipes = [PIPE.match(l) for l in text.splitlines() if l.startswith("PIPELINES ")]
    pipes = [m for m in pipes if m]
    last = pipes[-1].groups() if pipes else None
    return {
        "misses": int(last[2]) if last else None,
        "fallbacks": int(last[3]) if last else None,
        "draws": int(last[4]) if last else None,
        "guide": text.count("Lobe guide: "),
        "released": text.count("Lobe guide released"),
        "events": text.count("LOBE-GUIDE-ALLOCATION"),
        "fallback_sites": sorted(set(re.findall(r"overflow skip twin not final|transparent candidate list deferred", text))),
    }


base, new = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
diffs = 0
totals = {"misses": [0, 0], "draws": [0, 0]}
for b in sorted(base.glob("*.log")):
    n = new / b.name
    if not n.exists():
        print(f"{b.name}: missing in new")
        diffs += 1
        continue
    fb, fn = facts(b), facts(n)
    for k in totals:
        totals[k][0] += fb[k] or 0
        totals[k][1] += fn[k] or 0
    changed = {k: (fb[k], fn[k]) for k in fb if fb[k] != fn[k]}
    if changed:
        diffs += 1
        print(f"{b.name}: " + ", ".join(f"{k} {v[0]} -> {v[1]}" for k, v in changed.items()))
print(f"PIPECMP logs={len(list(base.glob('*.log')))} differing={diffs} misses base {totals['misses'][0]} new {totals['misses'][1]} "
      f"fallback draws base {totals['draws'][0]} new {totals['draws'][1]}")
