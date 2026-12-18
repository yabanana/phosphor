#!/usr/bin/env python3
"""R7 (closure attempt 7): the judge of one run of the R7 rigs (.scratch/f16/closure-a7/r7-rigs.sh).  Stdlib only, CPU only.

  python3 -I r7_rig_verdict.py KIND TAG EXPECT RC LOG REPORT_JSON [MIN_HELD [DELAYED]]

DELAYED 1 (the --debug-pipeline-delay rigs, pass and fail alike; R7 residual review): the run must print "PIPELINE-DELAY frames N | delayed D
| ..." with D > 0 (the delay acted), else the run is RED / INVALID.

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
  EXPECT fail: the control -- a miss, a not-served warning, a skipped draw, or an applied-absent / uncovered frame; and the schedule ran
               (a ROUTE-LATE line: R7 residual review -- a run without one, e.g. a bench re-entry that never re-ran the add, is never a
               pass and never a met control).
KIND hold: route-toggle/hold=K (R7 residual review: one routed delta at update N on a BLEND-only load), forced overflow.
  EXPECT pass: blendonly's pass checks (applies 1, held-frames >= MIN_HELD, no skipped draw, no applied-absent / uncovered frame, no
               list-deferred fallback use, the solo checks), exactly one "ROUTE-HOLD K add-frame A applied-frame P held-observed H" line
               with P >= A and H >= 1, no ROUTE-HOLD FAIL, and a TRANSPARENCY-ROUTE-HOLD line counting the hold (edits + placements >= 1).
  EXPECT fail: the control -- blendonly's failure evidence, and the delta was made (a "ROUTE-HOLD K edit at frame F" line).
  SPLIT 1 (argv 9; R7 residual review 1, --debug-blend-gate-lag): the run must print "BLEND-GATE-LAG frames N | lagged L | split S" with
           S >= 1 (a sync with the BLEND gate closed while the routed half was open and the delta held), else RED.
  R7 residual review N1 (pass, hold and glass): exactly one "ROUTE-HOLD K routed-at-edit E held-checks H moved 0" line with H >= 1 (the
           routed instances observed on every held frame equal those before the edit: no part of the held delta moved the route).
KIND glass: route-toggle/hold=nb-glass (R7 residual review N1: a liquid-only load, the drawn liquid edited into blended glass -- a new BLEND
           bit that adds no routed form, held whole by the BLEND gate), forced overflow.
  EXPECT pass: hold's pass checks, except the count: the routed rule never starts this hold (no TRANSPARENCY-ROUTE-HOLD line, or edits +
               placements == 0); and the route line's E >= 1 (the liquid was drawn routed when edited).
  EXPECT fail: the control (blend-gate-off) -- as hold's.
  EXPECT fail-route: the control (held-unroute) -- the delta made and a "ROUTE-HOLD FAIL K the route moved while held" line.
KIND rebuild: route-toggle/hold=nb-liquid-rebuild (R7 final review 2: the drawn liquid edited into a plain blended material, held whole by
           N1, then a run-time rebuild while held).
  EXPECT pass: glass's pass checks plus one "ROUTE-HOLD K rebuild at frame F" line and one "ROUTE-HOLD K rebuild-frame F
               checks-after-rebuild C" line with the same F and C >= 1 (the hold survived the rebuild and its route was checked after it).
  EXPECT fail-route: the control (rebuild-unroute) -- as glass's, and the route-moved FAIL line after the rebuild (its frame > F).
KIND drawn: route-toggle/hold=nb-spawn|nb-rebuild (R7 residual review 2: a load without any blended material, one delta that adds no
           form to what is drawn routed), forced overflow.
  EXPECT pass: the delta made (one "ROUTE-HOLD K edit at frame F" line) and never held: one "ROUTE-HOLD K add-frame A applied-frame P
               held-observed 0" line with P == A, TRANSPARENCY-GATE held-frames 0 and applies 0 (or no line), no TRANSPARENCY-ROUTE-HOLD
               count, no ROUTE-HOLD FAIL; no skipped draw, no applied-absent / uncovered frame, no list-deferred fallback use, and every
               solo pass check.
  EXPECT fail: the control (drawn-held) -- the delta made and held: held-frames > 0 or a ROUTE-HOLD line with held-observed > 0 or a
               ROUTE-HOLD FAIL.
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
    delayed_required = len(argv) > 8 and argv[8] == "1"
    split_required = len(argv) > 9 and argv[9] == "1"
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
    # R7 residual review: the delay's evidence on the delay rigs (pass and fail alike).
    delay = re.search(r"^PIPELINE-DELAY frames (\d+) \| delayed (\d+) \| pending (\d+) \| abandoned-twins (\d+)$", text, re.M)
    if delayed_required:
        print(f"  PIPELINE-DELAY {delay.groups() if delay else 'missing'}")
        if not delay or int(delay.group(2)) == 0:
            if expect in ("fail", "fail-route"):
                print(f"R7-RUN {tag} DID-NOT-FAIL: INVALID (the delay did not act: {delay.group(0) if delay else 'no PIPELINE-DELAY line'})")
                return 1
            red.append("the delay did not act (PIPELINE-DELAY delayed 0 or missing)")
    if split_required:  # R7 residual review 1: the state "BLEND gate closed, routed half open" occurred
        lag = re.search(r"^BLEND-GATE-LAG frames (\d+) \| lagged (\d+) \| split (\d+)$", text, re.M)
        print(f"  BLEND-GATE-LAG {lag.groups() if lag else 'missing'}")
        if not lag or int(lag.group(3)) == 0: red.append("the split state never occurred (BLEND-GATE-LAG split 0 or missing)")
    if kind == "drawn":
        edits = re.findall(r"^ROUTE-HOLD ([\w-]+) edit at frame (\d+)$", text, re.M)
        lines_ = re.findall(r"^ROUTE-HOLD ([\w-]+) add-frame (\d+) applied-frame (\d+) held-observed (\d+)$", text, re.M)
        hold_fail = [l for l in lines if l.startswith("ROUTE-HOLD FAIL")]
        counted = re.search(r"^TRANSPARENCY-ROUTE-HOLD edits (\d+) \| placements (\d+) \| held-last (\d+)$", text, re.M)
        listed = sum(n for r, n in reasons.items() if r.startswith("transparent candidate list deferred"))
        print(f"  ROUTE-HOLD edits {edits or 'none'} | applied {lines_ or 'none'} | FAIL {hold_fail or 'none'} | counted "
              f"{counted.groups() if counted else 'none'} | gate held-frames {held} applies {applies} applied-absent {absent} uncovered "
              f"{uncovered} | deferred_draws {deferred} -> skipped {skipped} | list-deferred fallback uses {listed}")
        if not edits:
            print(f"R7-RUN {tag} {'DID-NOT-FAIL' if expect == 'fail' else 'RED'}: INVALID (no ROUTE-HOLD edit line: the delta was never made)")
            return 1
        if expect == "fail":
            met = held > 0 or bool(hold_fail) or any(int(h) > 0 for _, _, _, h in lines_)
            print(f"R7-RUN {tag} {'FAILS-AS-REQUIRED' if met else 'DID-NOT-FAIL'}")
            return 0 if met else 1
        if len(edits) != 1: red.append(f"{len(edits)} ROUTE-HOLD edit lines")
        if hold_fail: red.append("ROUTE-HOLD FAIL")
        if len(lines_) != 1: red.append(f"{len(lines_)} ROUTE-HOLD applied lines")
        else:
            _, a, p, h = lines_[0]
            if not (int(p) == int(a) and int(h) == 0): red.append(f"ROUTE-HOLD add {a} applied {p} held-observed {h} (held)")
        if held or applies: red.append(f"held-frames {held} applies {applies} (nothing may be held)")
        if counted and int(counted.group(1)) + int(counted.group(2)) > 0: red.append("a routed hold was counted (TRANSPARENCY-ROUTE-HOLD)")
        if skipped not in (0, None): red.append(f"skipped draws {skipped}")
        if absent or uncovered: red.append(f"applied-absent {absent} uncovered {uncovered}")
        if listed: red.append(f"{listed} list-deferred fallback uses")
        kind = "solo"  # then every solo pass check
    if kind in ("hold", "glass", "rebuild"):
        edits = re.findall(r"^ROUTE-HOLD ([\w-]+) edit at frame (\d+)$", text, re.M)
        lines_ = re.findall(r"^ROUTE-HOLD ([\w-]+) add-frame (\d+) applied-frame (\d+) held-observed (\d+)$", text, re.M)
        hold_fail = [l for l in lines if l.startswith("ROUTE-HOLD FAIL")]
        counted = re.search(r"^TRANSPARENCY-ROUTE-HOLD edits (\d+) \| placements (\d+) \| held-last (\d+)$", text, re.M)
        route = re.findall(r"^ROUTE-HOLD ([\w-]+) routed-at-edit (\d+) held-checks (\d+) moved (\d+)$", text, re.M)  # R7 residual review N1
        moved = [l for l in hold_fail if " the route moved while held" in l]
        print(f"  ROUTE-HOLD edits {edits or 'none'} | applied {lines_ or 'none'} | FAIL {hold_fail or 'none'} | counted "
              f"{counted.groups() if counted else 'none'} | route {route or 'none'}")
        if expect in ("fail", "fail-route") and not edits:
            print(f"R7-RUN {tag} DID-NOT-FAIL: INVALID (no ROUTE-HOLD edit line: the delta was never made)")
            return 1
        rebuilt = re.findall(r"^ROUTE-HOLD ([\w-]+) rebuild at frame (\d+)$", text, re.M)  # R7 final review 2
        after = re.findall(r"^ROUTE-HOLD ([\w-]+) rebuild-frame (\d+) checks-after-rebuild (\d+)$", text, re.M)
        if kind == "rebuild": print(f"  rebuild {rebuilt or 'none'} | after {after or 'none'}")
        if expect == "fail-route":  # R7 residual review N1's control (held-unroute): the held delta moved the route
            if kind == "rebuild":  # final review 2's control (rebuild-unroute): the move comes after the rebuild
                at = [int(m.group(1)) for l in moved for m in [re.search(r" at frame (\d+) ", l)] if m]
                moved = moved if len(rebuilt) == 1 and at and at[0] > int(rebuilt[0][1]) else []
            print(f"R7-RUN {tag} {'FAILS-AS-REQUIRED' if moved else 'DID-NOT-FAIL'}")
            return 0 if moved else 1
        if expect != "fail":
            if len(edits) != 1: red.append(f"{len(edits)} ROUTE-HOLD edit lines")
            if hold_fail: red.append("ROUTE-HOLD FAIL (" + ("the route moved while held" if moved else "the delta was not applied within the bound") + ")")
            if len(lines_) != 1: red.append(f"{len(lines_)} ROUTE-HOLD applied lines (missing: the delta was never applied or observed)")
            else:
                _, a, p, h = lines_[0]
                if not (int(p) >= int(a) and int(h) >= 1): red.append(f"ROUTE-HOLD add {a} applied {p} held-observed {h}")
            if len(route) != 1: red.append(f"{len(route)} ROUTE-HOLD route lines")
            else:
                _, e, c, m = route[0]
                if int(m) != 0 or int(c) < 1: red.append(f"ROUTE-HOLD route: held-checks {c} moved {m}")
                if kind in ("glass", "rebuild") and int(e) < 1: red.append(f"ROUTE-HOLD routed-at-edit {e} (the liquid was not drawn routed)")
            if kind == "rebuild":
                if len(rebuilt) != 1 or len(after) != 1: red.append(f"{len(rebuilt)} rebuild lines, {len(after)} after-rebuild lines")
                elif after[0][1] != rebuilt[0][1] or int(after[0][2]) < 1:
                    red.append(f"rebuild at {rebuilt[0][1]}, after-rebuild line {after[0][1:]} (the hold did not survive the rebuild)")
            routed_rule = int(counted.group(1)) + int(counted.group(2)) if counted else 0
            if kind == "hold" and routed_rule < 1: red.append("the hold is not counted (TRANSPARENCY-ROUTE-HOLD)")
            if kind in ("glass", "rebuild") and routed_rule != 0: red.append(f"the routed rule started {routed_rule} holds (TRANSPARENCY-ROUTE-HOLD)")
        kind = "blendonly"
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
        late_any = re.findall(r"^ROUTE-LATE (add-frame|FAIL|declared)", text, re.M)
        if expect == "fail":
            if not late_any:  # R7 residual review: the schedule never ran (e.g. a bench re-entry): not a met control
                print(f"R7-RUN {tag} DID-NOT-FAIL: INVALID (no ROUTE-LATE line: the schedule never ran)")
                return 1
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
        if not late_any: red.append("no ROUTE-LATE line (the schedule never ran)")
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
