#!/usr/bin/env python3
"""Summarise an f15_d2_aba.sh directory: per pair GPU p50/p95/p99, frame p95, allocations, sky sentinel and chosen passes; median deltas."""
import json, statistics, sys
from pathlib import Path

PASSES = ["F13 reflection sample 0", "Physical sky and aerial perspective", "F13 world-radius RTAO", "Material resolve"]


def load(path):
    r = json.loads(path.read_text())
    passes = {p["name"]: p["gpu_ms"] for p in r.get("passes", [])}
    return {"p50": r["gpu_ms"]["p50"], "p95": r["gpu_ms"]["p95"], "p99": r["gpu_ms"]["p99"], "frame_p95": r["frame_ms"]["p95"],
            "frame_p50": r["frame_ms"]["p50"], "alloc": r["gpu_allocations"], "passes": passes}


def main():
    d = Path(sys.argv[1]); label = sys.argv[2] if len(sys.argv) > 2 else d.name
    rows = []
    for rep in (1, 2, 3):
        a, b = load(d / f"{rep}-base.json"), load(d / f"{rep}-new.json")
        rows.append((rep, a, b))
    print(f"### {label}")
    print("| pair | base GPU p50 / p95 | new GPU p50 / p95 | delta p50 / p95 | frame p95 base / new | sky p95 base / new | refl. sample 0 p95 base / new | alloc |")
    print("|---|---|---|---|---|---|---|---|")
    d50, d95, dref, dref50 = [], [], [], []
    for rep, a, b in rows:
        sky = PASSES[1]; ref = PASSES[0]
        sa = a["passes"].get(sky, {}).get("p95", float("nan")); sb = b["passes"].get(sky, {}).get("p95", float("nan"))
        ra = a["passes"].get(ref, {}); rb = b["passes"].get(ref, {})
        d50.append(b["p50"] - a["p50"]); d95.append(b["p95"] - a["p95"])
        dref.append(rb.get("p95", 0) - ra.get("p95", 0)); dref50.append(rb.get("p50", 0) - ra.get("p50", 0))
        print(f"| {rep} | {a['p50']:.2f} / {a['p95']:.2f} | {b['p50']:.2f} / {b['p95']:.2f} | {d50[-1]:+.2f} / {d95[-1]:+.2f} | "
              f"{a['frame_p95']:.2f} / {b['frame_p95']:.2f} | {sa:.3f} / {sb:.3f} | {ra.get('p95', float('nan')):.3f} / {rb.get('p95', float('nan')):.3f} | {a['alloc']} / {b['alloc']} |")
    print(f"\nmedian delta GPU p50 {statistics.median(d50):+.3f} ms, GPU p95 {statistics.median(d95):+.3f} ms; "
          f"`F13 reflection sample 0` median delta p50 {statistics.median(dref50):+.3f}, p95 {statistics.median(dref):+.3f} ms; "
          f"absolute new GPU p95 {min(r[2]['p95'] for r in rows):.2f}-{max(r[2]['p95'] for r in rows):.2f} ms")
    # passes whose p95 median delta exceeds 0.03 ms
    names = set(rows[0][1]["passes"]) & set(rows[0][2]["passes"])
    big = []
    for n in names:
        ds = [r[2]["passes"].get(n, {}).get("p95", 0) - r[1]["passes"].get(n, {}).get("p95", 0) for r in rows]
        m = statistics.median(ds)
        if abs(m) >= 0.03: big.append((m, n))
    for m, n in sorted(big, reverse=True)[:8]:
        print(f"  pass p95 median delta {m:+.3f}  {n}")


if __name__ == "__main__":
    main()
