#!/usr/bin/env python3
"""F16.46 (WP UNION): the judge of one union rig (.scratch/f16/closure-a7/union-rigs.sh).  Stdlib only, CPU only.

  python3 -I union_rig_verdict.py TAG EXPECT MOVE RC LOG REPORT_JSON MIN_HELD DELAYED [OWNER_DELAY [TRANSMISSION]]

First r7_rig_verdict.py's hold judge (kind hold: the delta made, held, applied once, no skipped draw, the solo checks -- measured
fallbackDraws 0, no overflow-skip miss, hold or fallback in the three owners).  Then the union evidence:
  MOVE grow   (sheen-new, tt-new): the held delta grows the pipeline union.
  MOVE shrink (shrink): an unheld edit shrinks the union (not logged: its frames are judged by the hold judge -- no skipped draw, measured
              fallbackDraws 0) while the pane edit is held, whose release grows it back.
  Both are judged by the same union evidence, MOVE only names the rig's shape (any other value: INVALID): the end-of-run line
  "UNION-GATE moving-syncs M | waited W | control C" with M >= 1 (W, the syncs the owners' term closed the gate, is reported: 0 when the
  target's pipelines were final at the first check after the prewarm of the edit's frame), and the per-sync lines "UNION-GATE frame P:
  target T current U owners ready|waiting|unwaited" of the episode.
  EXPECT pass: the hold judge GREEN, M >= 1 with control 0; a per-sync line for every sync of the episode (the edit frame + 1 .. the
               applied frame P of the ROUTE-HOLD line), each "waiting" or "ready" and each target gaining bits over its current union, the
               one at P "ready" (the apply after the owners were ready); and no fallback use at or after the edit frame (report
               pipelines.lastFallbackFrame < the "ROUTE-HOLD K edit at frame F" frame, or no fallback use at all).
  EXPECT fail: the control (union-unwaited, control 1): the hold judge's control evidence (a measured fallback draw, miss, skipped draw or
               list-deferred use) AND a fallback use at or after the edit frame; the delta made.
OWNER_DELAY D > 0 (the owner-delay rigs: --debug-pipeline-delay D --debug-pipeline-delay-scope union, the union-keyed owners' pipelines
  published D frame drains late, the BLEND forms not delayed): the run must print "PIPELINE-DELAY-SCOPE union" (pass and fail alike).
  EXPECT pass also needs the owners' term to have held the apply for the delay: waited W >= D, and the applied frame >= the edit frame
  + D.  EXPECT fail also needs measured fallback draws (report pipelines.fallbackDraws > 0).  0 or absent: the plain rigs.
TRANSMISSION K > 0 (review round 2, D2: the transmission-dependent waits, a mask of shadow_temporal 1, shadow_sun_rt 2,
  subsurface_walk_glass 4): EXPECT pass also needs the end-of-run line "UNION-GATE transmission-waits N | kernels 0xM" with N >= 1 and
  every bit of K in M, and the per-sync lines' "| transmission-waiting 0xW" to show each bit of K on a sync of the episode before the apply
  (the owners' term held the apply for those kernels) and W 0 at the applied frame; with OWNER_DELAY D > 0 also the debug delay's
  "PIPELINE-DELAY held '<kernel>' ..." line for each kernel of K (the union scope delayed it: the waits come from the delay, not from a
  slow compile).  0 or absent: reported, not judged.
Last line "UNION-RUN <TAG> GREEN | RED: ... | FAILS-AS-REQUIRED | DID-NOT-FAIL"; exit 0 when the run met EXPECT.
"""
import json
import pathlib
import re
import subprocess
import sys


def main(argv):
    tag, expect, move, rc, log, report_path, min_held, delayed = argv[1:9]
    owner_delay = int(argv[9]) if len(argv) > 9 else 0
    transmission = int(argv[10], 0) if len(argv) > 10 else 0
    here = pathlib.Path(__file__).resolve().parent
    judge = subprocess.run([sys.executable, "-I", str(here / "r7_rig_verdict.py"), "hold", tag, expect, rc, log, report_path, min_held, delayed],
                           capture_output=True, text=True)
    sys.stdout.write(judge.stdout)
    text = open(log, errors="replace").read()
    try:
        report = json.load(open(report_path))
    except Exception:
        report = {}
    gate = re.search(r"^UNION-GATE moving-syncs (\d+) \| waited (\d+) \| control (\d)$", text, re.M)
    edit = re.search(r"^ROUTE-HOLD [\w-]+ edit at frame (\d+)$", text, re.M)
    pipelines = report.get("pipelines") or {}
    last = pipelines.get("lastFallbackFrame")
    draws = pipelines.get("fallbackDraws")
    edit_frame = int(edit.group(1)) if edit else None
    applied = re.search(r"^ROUTE-HOLD [\w-]+ add-frame \d+ applied-frame (\d+) held-observed \d+$", text, re.M)
    syncs = {int(f): (int(t, 16), int(c, 16), o) for f, t, c, o, _ in
             re.findall(r"UNION-GATE frame (\d+): target 0x([0-9a-f]+) current 0x([0-9a-f]+) owners (\w+)( \| transmission-waiting 0x[0-9a-f]+)?", text)}
    # Review round 2 (D2): the transmission-dependent kernels the owners found not ready, per sync, and the end-of-run count and union.
    waiting = {int(f): int(w, 16) for f, w in re.findall(r"UNION-GATE frame (\d+): .* owners \w+ \| transmission-waiting 0x([0-9a-f]+)", text)}
    twaits = re.search(r"^UNION-GATE transmission-waits (\d+) \| kernels 0x([0-9a-f]+)$", text, re.M)
    held_names = set(re.findall(r"PIPELINE-DELAY held '([\w]+)'", text))
    kernel_names = {1: "shadow_temporal", 2: "shadow_sun_rt", 4: "subsurface_walk_glass"}
    owners = {f: v[2] for f, v in syncs.items()}
    applied_frame = int(applied.group(1)) if applied else None
    print(f"  owners by frame {owners or 'none'} | applied frame {applied_frame}")
    print(f"  transmission-waits {twaits.groups() if twaits else 'missing'} | waiting by frame {({f: hex(w) for f, w in waiting.items() if w}) or 'none'}"
          f" | required 0x{transmission:x} | delay held {sorted(n for n in held_names if n in kernel_names.values()) or 'none'}")
    after = isinstance(last, int) and edit_frame is not None and last >= edit_frame
    print(f"  UNION-GATE {gate.groups() if gate else 'missing'} | edit frame {edit_frame} | fallbackDraws (run) {draws} lastFallbackFrame {last}"
          f" -> fallback at/after the edit {'yes' if after else 'no'}")
    if edit_frame is None:
        print(f"UNION-RUN {tag} {'DID-NOT-FAIL' if expect == 'fail' else 'RED'}: INVALID (no ROUTE-HOLD edit line)")
        return 1
    if move not in ("grow", "shrink"):
        print(f"UNION-RUN {tag} {'DID-NOT-FAIL' if expect == 'fail' else 'RED'}: INVALID (MOVE {move}: grow or shrink)")
        return 1
    scope = re.search(r"^PIPELINE-DELAY-SCOPE union$", text, re.M) is not None
    if owner_delay:
        print(f"  owner delay {owner_delay}: PIPELINE-DELAY-SCOPE union {'yes' if scope else 'missing'}")
    if expect == "fail":
        met = judge.returncode == 0 and after and gate is not None and gate.group(3) == "1"
        if owner_delay: met = met and scope and isinstance(draws, int) and draws > 0
        print(f"UNION-RUN {tag} {'FAILS-AS-REQUIRED' if met else 'DID-NOT-FAIL'}")
        return 0 if met else 1
    red = []
    if judge.returncode != 0: red.append("the hold judge is RED")
    if not gate: red.append("no UNION-GATE line")
    else:
        m, w, c = (int(g) for g in gate.groups())
        if m < 1: red.append("the union never moved (moving-syncs 0)")
        if c != 0: red.append("control set")
        if owner_delay and w < owner_delay: red.append(f"the owners' term waited {w} < {owner_delay} syncs")
    if owner_delay and not scope: red.append("no PIPELINE-DELAY-SCOPE union line")
    if owner_delay and applied_frame is not None and applied_frame < edit_frame + owner_delay:
        red.append(f"the apply at frame {applied_frame} < the edit {edit_frame} + the delay {owner_delay}")
    if applied_frame is None or owners.get(applied_frame) != "ready":
        red.append(f"the apply (frame {applied_frame}) without the owners ready ({owners.get(applied_frame) if applied_frame is not None else None})")
    if applied_frame is not None:   # review round 1 (T2): every sync of the episode
        for f in range(edit_frame + 1, applied_frame + 1):
            if f not in syncs:
                red.append(f"no UNION-GATE line for the episode sync {f}")
                continue
            target, current, o = syncs[f]
            if o not in ("waiting", "ready"): red.append(f"the episode sync {f} owners {o}")
            if (target & ~current) == 0: red.append(f"the target 0x{target:08x} does not grow the current union 0x{current:08x} (sync {f})")
    if transmission:  # review round 2 (D2)
        if not twaits: red.append("no UNION-GATE transmission-waits line")
        else:
            n, k = int(twaits.group(1)), int(twaits.group(2), 16)
            if n < 1 or (k & transmission) != transmission:
                red.append(f"the transmission-dependent waits 0x{transmission:x} not exercised (waits {n}, kernels 0x{k:x})")
        if applied_frame is not None:
            seen = 0
            for f in range(edit_frame + 1, applied_frame): seen |= waiting.get(f, 0)
            if (seen & transmission) != transmission:
                red.append(f"no episode sync before the apply waited for the transmission kernels 0x{transmission & ~seen:x}")
            if waiting.get(applied_frame, 0): red.append(f"transmission kernels 0x{waiting[applied_frame]:x} waiting at the apply")
        if owner_delay:
            for bit, name in kernel_names.items():
                if transmission & bit and name not in held_names: red.append(f"the delay never held {name} (no PIPELINE-DELAY held line)")
    if after: red.append(f"a fallback use at frame {last} >= the edit frame {edit_frame}")
    print(f"UNION-RUN {tag} {'GREEN' if not red else 'RED: ' + '; '.join(red)}")
    return 0 if not red else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
