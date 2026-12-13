#!/usr/bin/env python3
"""F16.46 (WP UNION): the judge of one union rig (.scratch/f16/closure-a7/union-rigs.sh).  Stdlib only, CPU only.

  python3 -I union_rig_verdict.py TAG EXPECT MOVE RC LOG REPORT_JSON MIN_HELD DELAYED

First r7_rig_verdict.py's hold judge (kind hold: the delta made, held, applied once, no skipped draw, the solo checks -- measured
fallbackDraws 0, no overflow-skip miss, hold or fallback in the three owners).  Then the union evidence:
  MOVE grow   (sheen-new, tt-new): the held delta moves the pipeline union -- "UNION-GATE moving-syncs M | waited W | control C" with
              M >= 1 (W, the syncs the owners' term closed the gate, is reported: 0 when the target's pipelines were final at the first
              check after the prewarm of the edit's frame).
  MOVE shrink (shrink): an unheld edit shrinks the union while the pane edit is held -- the UNION-GATE line with M >= 1.
  EXPECT pass: the hold judge GREEN, the UNION-GATE line as above with control 0, the apply after the owners were ready (the log's
               "UNION-GATE frame P: ... owners ready" line for the applied frame P of the ROUTE-HOLD line, every earlier one of the
               episode "waiting" or "ready"), and no fallback use at or after the edit frame (report pipelines.lastFallbackFrame < the
               "ROUTE-HOLD K edit at frame F" frame, or no fallback use at all).
  EXPECT fail: the control (union-unwaited, control 1): the hold judge's control evidence (a measured fallback draw, miss, skipped draw or
               list-deferred use) AND a fallback use at or after the edit frame; the delta made.
Last line "UNION-RUN <TAG> GREEN | RED: ... | FAILS-AS-REQUIRED | DID-NOT-FAIL"; exit 0 when the run met EXPECT.
"""
import json
import pathlib
import re
import subprocess
import sys


def main(argv):
    tag, expect, move, rc, log, report_path, min_held, delayed = argv[1:9]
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
    owners = {int(f): o for f, o in re.findall(r"UNION-GATE frame (\d+): target 0x[0-9a-f]+ current 0x[0-9a-f]+ owners (\w+)", text)}
    applied_frame = int(applied.group(1)) if applied else None
    print(f"  owners by frame {owners or 'none'} | applied frame {applied_frame}")
    after = isinstance(last, int) and edit_frame is not None and last >= edit_frame
    print(f"  UNION-GATE {gate.groups() if gate else 'missing'} | edit frame {edit_frame} | fallbackDraws (run) {draws} lastFallbackFrame {last}"
          f" -> fallback at/after the edit {'yes' if after else 'no'}")
    if edit_frame is None:
        print(f"UNION-RUN {tag} {'DID-NOT-FAIL' if expect == 'fail' else 'RED'}: INVALID (no ROUTE-HOLD edit line)")
        return 1
    if expect == "fail":
        met = judge.returncode == 0 and after and gate is not None and gate.group(3) == "1"
        print(f"UNION-RUN {tag} {'FAILS-AS-REQUIRED' if met else 'DID-NOT-FAIL'}")
        return 0 if met else 1
    red = []
    if judge.returncode != 0: red.append("the hold judge is RED")
    if not gate: red.append("no UNION-GATE line")
    else:
        m, w, c = (int(g) for g in gate.groups())
        if m < 1: red.append("the union never moved (moving-syncs 0)")
        if c != 0: red.append("control set")
    if applied_frame is None or owners.get(applied_frame) != "ready":
        red.append(f"the apply (frame {applied_frame}) without the owners ready ({owners.get(applied_frame) if applied_frame is not None else None})")
    if after: red.append(f"a fallback use at frame {last} >= the edit frame {edit_frame}")
    print(f"UNION-RUN {tag} {'GREEN' if not red else 'RED: ' + '; '.join(red)}")
    return 0 if not red else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
