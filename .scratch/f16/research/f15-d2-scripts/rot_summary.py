#!/usr/bin/env python3
"""Summarise f15_d2_rotation.sh output: per-binary absolute values and per-replica paired deltas (median, all values)."""
import json, statistics, sys
from pathlib import Path

d = Path(sys.argv[1]); pairs = [p.split(":") for p in sys.argv[2:]]
runs = {}
for f in sorted(d.glob("*.json")):
    rep, name = f.stem.split("-", 1)
    r = json.loads(f.read_text()); p = {x["name"]: x["gpu_ms"] for x in r["passes"]}
    runs.setdefault(name, {})[int(rep)] = {"p50": r["gpu_ms"]["p50"], "p95": r["gpu_ms"]["p95"], "fp95": r["frame_ms"]["p95"], "alloc": r["gpu_allocations"],
                                           "sky": p.get("Physical sky and aerial perspective", {}).get("p95", float("nan")),
                                           "r50": p.get("F13 reflection sample 0", {}).get("p50", float("nan")),
                                           "r95": p.get("F13 reflection sample 0", {}).get("p95", float("nan"))}
reps = sorted(set.intersection(*(set(v) for v in runs.values())))
print(f"replicas {reps}")
print("| binary | GPU p50 median | GPU p95 median (min-max) | refl. sample 0 p50 / p95 median | sky p95 median (min-max) | GPU allocations |")
print("|---|---|---|---|---|---|")
for n, v in runs.items():
    xs = [v[r] for r in reps]; m = lambda k: statistics.median(x[k] for x in xs)
    print(f"| {n} | {m('p50'):.3f} | {m('p95'):.3f} ({min(x['p95'] for x in xs):.2f}-{max(x['p95'] for x in xs):.2f}) | {m('r50'):.3f} / {m('r95'):.3f} | "
          f"{m('sky'):.3f} ({min(x['sky'] for x in xs):.3f}-{max(x['sky'] for x in xs):.3f}) | {sorted(set(x['alloc'] for x in xs))} |")
print()
print("| A -> B | median delta GPU p95 | per-replica GPU p95 deltas | median delta GPU p50 | median delta refl. sample 0 p95 |")
print("|---|---|---|---|---|")
for a, b in pairs:
    d95 = [runs[b][r]["p95"] - runs[a][r]["p95"] for r in reps]; d50 = [runs[b][r]["p50"] - runs[a][r]["p50"] for r in reps]
    dr = [runs[b][r]["r95"] - runs[a][r]["r95"] for r in reps]
    print(f"| {a} -> {b} | {statistics.median(d95):+.3f} | {' / '.join(f'{x:+.2f}' for x in d95)} | {statistics.median(d50):+.3f} | {statistics.median(dr):+.3f} |")
