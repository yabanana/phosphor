#!/usr/bin/env python3
"""F16 R7 (closure round attempt 7, review finding 2): list the run-time lobe guide allocations of one renderer run.

  python3 -I tools/f16_guide_allocations.py LOG [--expect-activations N] [--allow-measured]

LOG is the combined output (stdout and stderr) of ONE `phosphor` run made with PHOSPHOR_TRACE_GPU_ALLOCATIONS=1.  The engine prints
`LOBE-GUIDE-ALLOCATION frame F | cause activation | allocations A-B | bytes N | measured M` (src/app/engine.cpp, after the DI's
prepareFrame) for every lobe guide that appears after the first frame of the scene load: the latch's union going 0 -> non-zero at run
time.  A growth of an existing guide (a resize) is a resize reallocation and is not listed (second review, finding 3); a `cause growth`
line from an older binary is still parsed.  A-B is the range of GpuMemory's allocation counter that frame's DI prepare used; N is the
allocatedSize sum of the frame slots' 'Lobe guide' buffers.  The traced lines name each allocation K (since F16.42 4ccf292a the
engine writes `GPU allocation K (frame F): ...` and an explicit heap as `CATEGORY heap 'LABEL'`; both forms are read):
  `GPU allocation K: CATEGORY 'LABEL' BYTES bytes`  every resource that GpuMemory creates and every heap of newPlacementHeap (the
                                                    transient heap); CATEGORY may hold spaces (`Ray tracing`), LABEL apostrophes;
  `GPU allocation K: placement heap BYTES bytes`    a page heap of the placement sub-allocator (no label of its own), created for the
                                                    resource allocated right after it: accepted only when allocation K+1 of the same
                                                    event is labelled, and listed as backing it.
The engine also marks the frame as an activation frame (TRANSPARENCY-ACTIVATION, src/renderer/blend_gate.h) and counts a structure
change when it is measured; those lines are listed too.

The listing: one block per LOBE-GUIDE-ALLOCATION line with its 'Lobe guide' allocations (and the heaps backing them), then the other
labelled allocations of the same range, listed separately (e.g. a 'Lobe guide readback' under --debug-lobe-guide).  Verdict:
  exit 0  for every event: each allocation of its range is traced and labelled (a page heap: backs a labelled allocation), at least
          one is a 'Lobe guide' and their bytes add up to the event's bytes, none is in a measured frame (unless --allow-measured);
          with --expect-activations N, exactly N `activation` events;
  exit 1  one of those conditions fails (each reason printed);
  exit 2  usage, an unreadable LOG, or a LOG without any traced allocation (the run was not made with PHOSPHOR_TRACE_GPU_ALLOCATIONS=1).
Stdlib only; takes no lock and starts no process.
"""
from __future__ import annotations

import argparse
import re
import sys

GUIDE_LABEL = "Lobe guide"  # src/platform/metal/direct_lighting_passes.cpp reserveGuide
EVENT = re.compile(r"^LOBE-GUIDE-ALLOCATION frame (?P<frame>\d+) \| cause (?P<cause>activation|growth) \| allocations (?P<first>\d+)-(?P<last>\d+) "
                   r"\| bytes (?P<bytes>\d+) \| measured (?P<measured>[01])\s*$")
# The label is everything between the first quote after the category and the last `' BYTES bytes` (labels may hold apostrophes).
TRACE = re.compile(r"GPU allocation (?P<index>\d+)(?: \(frame \d+\))?: (?P<category>[^':]+?) '(?P<label>.*)' (?P<bytes>\d+) bytes\s*$")
HEAP = re.compile(r"GPU allocation (?P<index>\d+)(?: \(frame \d+\))?: placement heap (?P<bytes>\d+) bytes\s*$")
ACTIVATION = re.compile(r"^TRANSPARENCY-ACTIVATION frame (?P<frame>\d+) \| allocations (?P<count>\d+) \| measured (?P<measured>[01])\s*$")


def parse(text):
    """(events, traced, activations): the LOBE-GUIDE-ALLOCATION events in order, {index: (category, label, bytes)} (a page heap:
    category "placement heap", label None), the TRANSPARENCY-ACTIVATION lines in order."""
    events, traced, activations = [], {}, []
    for line in text.splitlines():
        m = EVENT.match(line)
        if m:
            events.append({k: (m[k] if k == "cause" else int(m[k])) for k in ("frame", "cause", "first", "last", "bytes", "measured")})
            continue
        m = ACTIVATION.match(line)
        if m:
            activations.append({k: int(m[k]) for k in ("frame", "count", "measured")})
            continue
        m = HEAP.search(line)
        if m:
            traced[int(m["index"])] = ("placement heap", None, int(m["bytes"]))
            continue
        m = TRACE.search(line)
        if m:
            traced[int(m["index"])] = (m["category"], m["label"], int(m["bytes"]))
    return events, traced, activations


def labelled(entry):
    return entry is not None and entry[1] is not None and entry[1] not in ("", "(no label)")


def judge(events, traced, activations, expect_activations=None, allow_measured=False):
    """(listing lines, reasons): the listing and every failed condition (empty: the gate is met)."""
    lines, reasons = [], []
    for e in events:
        where = f"frame {e['frame']}"
        lines.append(f"{where}: {e['cause']}, {e['bytes']} bytes, measured {e['measured']}, allocations {e['first']}-{e['last']}")
        if e["last"] < e["first"]:
            reasons.append(f"{where}: an empty allocation range {e['first']}-{e['last']} (the event allocated nothing)")
        guide_bytes, guides, others = 0, 0, []
        for k in range(e["first"], e["last"] + 1):
            if k not in traced:
                reasons.append(f"{where}: allocation {k} is not traced")
                continue
            category, label, size = traced[k]
            if label is None:  # a page heap: must back the labelled resource allocated right after it in the same event
                backed = traced.get(k + 1) if k + 1 <= e["last"] else None
                if not labelled(backed):
                    reasons.append(f"{where}: placement heap {k} backs no labelled allocation of the event")
                    lines.append(f"  allocation {k}: placement heap {size} bytes")
                elif backed[1] == GUIDE_LABEL:
                    lines.append(f"  allocation {k}: placement heap {size} bytes (backs allocation {k + 1} '{backed[1]}')")
                else:
                    others.append(f"  allocation {k}: placement heap {size} bytes (backs allocation {k + 1} '{backed[1]}')")
                continue
            if not labelled(traced[k]):
                reasons.append(f"{where}: allocation {k} has no label")
                others.append(f"  allocation {k}: {category} '{label}' {size} bytes")
                continue
            if label == GUIDE_LABEL:
                guides += 1
                guide_bytes += size
                lines.append(f"  allocation {k}: {category} '{label}' {size} bytes")
            else:
                others.append(f"  allocation {k}: {category} '{label}' {size} bytes")
        if others:
            lines.append(f"  other allocations in the range ({len(others)}):")
            lines.extend("  " + o for o in others)
        if e["last"] >= e["first"]:
            if guides == 0:
                reasons.append(f"{where}: no '{GUIDE_LABEL}' allocation in the event's range")
            elif guide_bytes != e["bytes"]:
                reasons.append(f"{where}: the '{GUIDE_LABEL}' allocations add up to {guide_bytes} bytes, the event reports {e['bytes']}")
        if e["measured"] and not allow_measured:
            reasons.append(f"{where}: a lobe guide {e['cause']} in a measured frame")
    for a in activations:
        lines.append(f"TRANSPARENCY-ACTIVATION frame {a['frame']}: {a['count']} allocations, measured {a['measured']}")
    count = sum(1 for e in events if e["cause"] == "activation")
    lines.append(f"lobe guide events {len(events)} (activations {count}), activation frames {len(activations)}")
    if expect_activations is not None and count != expect_activations:
        reasons.append(f"{count} lobe guide activation(s), expected {expect_activations}")
    return lines, reasons


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log")
    parser.add_argument("--expect-activations", type=int, default=None)
    parser.add_argument("--allow-measured", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    try:
        with open(args.log, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    except OSError as exc:
        print(f"INVALID: cannot read {args.log}: {exc}", file=sys.stderr)
        return 2
    events, traced, activations = parse(text)
    if not traced:
        print("INVALID: no traced GPU allocation (run with PHOSPHOR_TRACE_GPU_ALLOCATIONS=1)", file=sys.stderr)
        return 2
    lines, reasons = judge(events, traced, activations, args.expect_activations, args.allow_measured)
    for line in lines:
        print(line)
    for reason in reasons:
        print(f"FAIL: {reason}")
    if reasons:
        return 1
    print("OK: every run-time lobe guide allocation is listed and labelled")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
