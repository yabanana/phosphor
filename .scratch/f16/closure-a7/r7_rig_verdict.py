#!/usr/bin/env python3
"""R7 (closure attempt 7): the judge of one run of the R7 rigs (.scratch/f16/closure-a7/r7-rigs.sh).  Stdlib only, CPU only.

  python3 -I r7_rig_verdict.py KIND TAG EXPECT RC LOG REPORT_JSON

KIND solo: route-toggle/blend=1/solo=1 (first toggle measured).  TAG VN = no forced overflow, any other tag = forced overflow
           (--debug-meshlets-corrupt count, exit 1 from the MESHLETS control by design).
  EXPECT pass: verdict PASS on the PIPELINES line and in report.overflow_skip (none without forced overflow); measured misses, drawn
               holds and fallbacks 0 in all three owners; no OVERFLOW-SKIP FAIL line; measured fallbackDraws 0; GPU-SCENE PASS; no
               validation / error line.
  EXPECT fail: the control -- verdict FAIL with an OVERFLOW-SKIP FAIL line and a measured miss, hold or fallback.
KIND late: route-toggle/late=1 (routed-only load, BLEND add at update N, routed instances destroyed at N + 1), forced overflow, --warmup 0.
  EXPECT pass: no miss / hold / fallback in any owner, no "overflow skip not served", no skipped transparent draw
               (transparency.deferred_draws - TRANSPARENCY-GATE held-frames == 0, no "Transparent draw skipped", applied-absent and
               uncovered-blend frames 0), the add held >= 1 frame, exit 1 with EXIT 1, no validation / error line.
  EXPECT ref:  the declared reference (/declared=1): as pass, without the held-frame requirement.
  EXPECT fail: the control -- a miss, a not-served warning, a skipped draw, or an applied-absent / uncovered frame.
Prints its observations and a last line "R7-RUN <TAG> GREEN | RED: ... | FAILS-AS-REQUIRED | DID-NOT-FAIL"; exit 0 when the run met
EXPECT, 1 otherwise.
"""
import json
import re
import sys

OWNERS = ("visibility", "shadows", "direct")
NOISE = re.compile(r"^BENCH |MESHLETS|blend state set to disabled|Validation Enabled|Descriptor.*Validation|Specialization Validation|"
                   r"^GPU-SCENE|^PIPELINES")


def owner(skip, name, key):
    return (skip.get(name) or {}).get(key) or 0


def main(argv):
    kind, tag, expect, rc, log_path, json_path = argv[1], argv[2], argv[3], int(argv[4]), argv[5], argv[6]
    text = open(log_path, errors="replace").read()
    lines = text.splitlines()
    try:
        report = json.load(open(json_path))
    except Exception:  # a crash leaves no report
        report = {}
    exit_line = next((l for l in reversed(lines) if l.startswith("EXIT")), "no EXIT line")
    skip = report.get("overflow_skip") or {}
    fail_lines = [l for l in lines if l.startswith("OVERFLOW-SKIP FAIL")]
    fallback_draws = ((report.get("pipelines") or {}).get("measured") or {}).get("fallbackDraws")
    problems = [l for l in lines if not l.startswith("[INFO]") and re.search(r"error|fault|assert|abort|exception|validation", l, re.I)
                and not NOISE.search(l)]
    gpu_scene = re.findall(r"^GPU-SCENE checks (\d+) \| failures (\d+) \| (PASS|FAIL)", text, re.M)
    reasons = {}
    for m in re.finditer(r"Pipeline fallback use \d+: (.*)", text):
        reasons[m.group(1).strip()] = reasons.get(m.group(1).strip(), 0) + 1
    print(f"{tag}: rc {rc} | {exit_line} | GPU-SCENE {gpu_scene[-1] if gpu_scene else None} | overflow frames "
          f"{(report.get('meshlets') or {}).get('overflow_frames')} | fallbackDraws {fallback_draws} | gpu_allocations {report.get('gpu_allocations')}")
    print(f"  fallback reasons {reasons or 'none'} | OVERFLOW-SKIP FAIL lines {fail_lines or 'none'} | problems {len(problems)} {problems[:3]}")
    red = []
    if kind == "solo":
        pipelines = next((l for l in reversed(lines) if l.startswith("PIPELINES")), "")
        verdict = re.search(r"\| overflow-skip (PASS|FAIL)$", pipelines)
        verdict = verdict.group(1) if verdict else None
        measured = {o: (owner(skip, o, "measured_misses"), owner(skip, o, "measured_holds"), owner(skip, o, "measured_fallbacks")) for o in OWNERS}
        neutral = {o: owner(skip, o, "measured_neutral_holds") for o in OWNERS}
        print(f"  overflow-skip verdict {verdict} (json {skip.get('verdict')}) | measured (misses, holds, fallbacks) {measured} | neutral {neutral}")
        clean = all(m == (0, 0, 0) for m in measured.values())
        forced = tag != "VN"
        if expect == "fail":
            met = verdict == "FAIL" and skip.get("verdict") == "FAIL" and not clean and bool(fail_lines)
            print(f"R7-RUN {tag} {'FAILS-AS-REQUIRED' if met else 'DID-NOT-FAIL'}")
            return 0 if met else 1
        if verdict != ("PASS" if forced else None) or skip.get("verdict") != verdict: red.append(f"verdict {verdict} / json {skip.get('verdict')}")
        if (rc, exit_line) != ((1, "EXIT 1") if forced else (0, "EXIT 0")): red.append(f"exit {rc} / {exit_line}")
        if not clean: red.append("measured misses, holds or fallbacks")
        if fail_lines: red.append("OVERFLOW-SKIP FAIL lines")
        if fallback_draws != 0: red.append(f"measured fallbackDraws {fallback_draws}")
        if not gpu_scene or gpu_scene[-1][2] != "PASS": red.append("GPU-SCENE not PASS")
    elif kind == "late":
        misses = sum(owner(skip, o, "misses") for o in OWNERS)
        holds = sum(owner(skip, o, "holds") for o in OWNERS)
        fallbacks = sum(owner(skip, o, "fallbacks") for o in OWNERS)
        neutral = sum(owner(skip, o, "neutral_holds") for o in OWNERS)
        gate = re.search(r"^TRANSPARENCY-GATE held-frames (\d+) \| applies (\d+) \| applied-absent-frames (\d+) \| uncovered-blend-frames (\d+)",
                         text, re.M)
        held, applies, absent, uncovered = (int(g) for g in gate.groups()) if gate else (0, 0, 0, 0)
        deferred = (report.get("transparency") or {}).get("deferred_draws")
        skipped = deferred - held if deferred is not None else None
        warned = len(re.findall(r"Transparent draw skipped", text))
        not_served = len(re.findall(r"overflow skip not served \(skip pipeline not final\)", text))
        print(f"  overflow-skip misses {misses} holds {holds} neutral {neutral} fallbacks {fallbacks} not-served {not_served} | gate held-frames "
              f"{held} applies {applies} applied-absent {absent} uncovered {uncovered} | deferred_draws {deferred} -> skipped {skipped} "
              f"(warnings {warned})")
        if expect == "fail":
            met = bool(misses or not_served or (skipped or 0) > 0 or warned or absent or uncovered)
            print(f"R7-RUN {tag} {'FAILS-AS-REQUIRED' if met else 'DID-NOT-FAIL'}")
            return 0 if met else 1
        if misses or holds or fallbacks or not_served: red.append(f"misses {misses} holds {holds} fallbacks {fallbacks} not-served {not_served}")
        if skipped != 0 or warned: red.append(f"skipped draws {skipped} (warnings {warned})")
        if absent or uncovered: red.append(f"applied-absent {absent} uncovered {uncovered}")
        if expect == "pass" and held < 1: red.append(f"the BLEND add was not held (held-frames {held})")
        if (rc, exit_line) != (1, "EXIT 1"): red.append(f"forced-overflow exit {rc} / {exit_line}")
        if fail_lines: red.append("OVERFLOW-SKIP FAIL lines")
        if any(r.startswith("overflow skip") for r in reasons): red.append("overflow-skip fallback uses")
    else:
        print(f"R7-RUN {tag} RED: unknown kind {kind}")
        return 1
    if problems: red.append(f"{len(problems)} problem lines")
    print(f"R7-RUN {tag} {'GREEN' if not red else 'RED: ' + '; '.join(red)}")
    return 0 if not red else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
