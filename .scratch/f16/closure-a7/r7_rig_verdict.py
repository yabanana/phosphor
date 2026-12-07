#!/usr/bin/env python3
"""R7 (closure attempt 7): the judge of one run of the R7 rigs (.scratch/f16/closure-a7/r7-rigs.sh).  Stdlib only, CPU only.

  python3 -I r7_rig_verdict.py KIND TAG EXPECT RC LOG REPORT_JSON [MIN_HELD]

KIND solo: route-toggle/blend=1/solo=1 (first toggle measured).  TAG VN = no forced overflow, any other tag = forced overflow
           (--debug-meshlets-corrupt count, exit 1 from the MESHLETS control by design).
  EXPECT pass: verdict PASS on the PIPELINES line and in report.overflow_skip (none without forced overflow); measured misses, drawn
               holds and fallbacks 0 in all three owners; no OVERFLOW-SKIP FAIL line; measured fallbackDraws 0; GPU-SCENE PASS; no
               validation / error line.
  EXPECT fail: the control -- verdict FAIL with an OVERFLOW-SKIP FAIL line and a measured miss, hold or fallback.
KIND blendonly: route-toggle/solo=1 (third closing review, item 4: a BLEND-only load -- slab and sphere blended, never routed -- whose
           toggles at updates 30, 90, 150 route the pane through a new BLEND edit; 60, 120, 180 un-route it), forced overflow.
  EXPECT pass: as solo's pass, plus TRANSPARENCY-GATE applies == 1 and held-frames >= MIN_HELD (default 1; the delay rig passes 3: the
               first routing edit is held by the routed half of the gate until the routed value's pipelines are final, the later ones
               find them final), no skipped transparent draw (transparency.deferred_draws - held-frames == 0) and no "transparent
               candidate list deferred" fallback use in the whole run.
  EXPECT fail: the control -- a measured fallback draw, a measured miss, a skipped draw or a list-deferred fallback use.
KIND late: route-toggle/late=1 (routed-only load, BLEND add at update N, the routed instances destroyed once the add is APPLIED:
           the bench's "ROUTE-LATE add-frame A applied-frame P unroute-frame U held-observed H" line, or "ROUTE-LATE FAIL" when the add
           is still held 400 updates later), forced overflow, --warmup 0.
  EXPECT pass: no miss / hold / fallback in any owner, no "overflow skip not served", no skipped transparent draw
               (transparency.deferred_draws - TRANSPARENCY-GATE held-frames == 0, no "Transparent draw skipped", applied-absent and
               uncovered-blend frames 0), TRANSPARENCY-GATE applies == 1 (the add was held by at least one sync and applied once), one
               ROUTE-LATE line with U == P + 1 > A and H >= 1, no ROUTE-LATE FAIL, exit 1 with EXIT 1, no validation / error line.
  EXPECT ref:  the declared reference (/declared=1): as pass, with applies 0 and its "ROUTE-LATE declared unroute-frame U" line.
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
    min_held = int(argv[7]) if len(argv) > 7 else 1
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
    gate = re.search(r"^TRANSPARENCY-GATE held-frames (\d+) \| applies (\d+) \| applied-absent-frames (\d+) \| uncovered-blend-frames (\d+)",
                     text, re.M)
    held, applies, absent, uncovered = (int(g) for g in gate.groups()) if gate else (0, 0, 0, 0)
    deferred = (report.get("transparency") or {}).get("deferred_draws")
    skipped = deferred - held if deferred is not None else None
    if kind == "blendonly":
        listed = sum(n for r, n in reasons.items() if r.startswith("transparent candidate list deferred"))
        print(f"  gate held-frames {held} applies {applies} applied-absent {absent} uncovered {uncovered} | deferred_draws {deferred} -> "
              f"skipped {skipped} | list-deferred fallback uses {listed} (min held {min_held})")
        if expect == "fail":
            measured = sum(owner(skip, o, "measured_misses") for o in OWNERS)
            met = bool((fallback_draws or 0) > 0 or measured or (skipped or 0) > 0 or listed)
            print(f"R7-RUN {tag} {'FAILS-AS-REQUIRED' if met else 'DID-NOT-FAIL'}")
            return 0 if met else 1
        if applies != 1 or held < min_held: red.append(f"applies {applies} held-frames {held} (expected 1 and >= {min_held})")
        if skipped != 0: red.append(f"skipped draws {skipped}")
        if absent or uncovered: red.append(f"applied-absent {absent} uncovered {uncovered}")
        if listed: red.append(f"{listed} list-deferred fallback uses")
        kind = "solo"  # then every solo pass check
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
        late = re.findall(r"^ROUTE-LATE add-frame (\d+) applied-frame (\d+) unroute-frame (\d+) held-observed (\d+)$", text, re.M)
        declared = re.findall(r"^ROUTE-LATE declared unroute-frame (\d+)$", text, re.M)
        late_fail = [l for l in lines if l.startswith("ROUTE-LATE FAIL")]
        print(f"  ROUTE-LATE {late or declared or 'none'} | ROUTE-LATE FAIL {late_fail or 'none'}")
        if late_fail: red.append("ROUTE-LATE FAIL (the add was not applied within the bound)")
        if expect == "pass":
            if applies != 1: red.append(f"applies {applies} (the add must be held, then applied once)")
            if len(late) != 1: red.append(f"{len(late)} ROUTE-LATE lines")
            else:
                a, p, u, h = (int(g) for g in late[0])
                if not (u == p + 1 and p >= a and h >= 1): red.append(f"ROUTE-LATE add {a} applied {p} unroute {u} held-observed {h}")
        if expect == "ref" and (applies != 0 or len(declared) != 1): red.append(f"reference: applies {applies}, {len(declared)} declared lines")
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
