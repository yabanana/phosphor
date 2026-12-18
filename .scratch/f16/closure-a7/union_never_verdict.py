#!/usr/bin/env python3
"""F16.46 (WP UNION) review round 3: the judge of the never-blend and flexible-gate union rigs (.scratch/f16/closure-a7/union-rigs.sh).
Stdlib only, CPU only.

  python3 -I union_never_verdict.py KIND TAG EXPECT RC LOG REPORT_JSON [ADDED]

KIND never (L1: no Transparency module -- --transparency off, or the legacy forward path; the store's setBlendNeverArrives): one
  route-toggle/hold=K delta whose BLEND bit never arrives.
  EXPECT pass: exactly one "ROUTE-HOLD K edit at frame F" line and one "ROUTE-HOLD K add-frame A applied-frame P held-observed 0" line
               with P == A (the non-BLEND part applied on the edit frame, nothing held); one "ROUTE-HOLD K union-at-edit 0xE
               union-at-apply 0xU" line with U == E | ADDED and U & ~E == ADDED (ADDED, hex, default 0: the pipeline bits the edit brings);
               no ROUTE-HOLD FAIL; the report's transparency object not effective (reason "off" or "forward path"),
               blended_instances_last 0 and held_blend_materials_last > 0 (ticket 06: the stripped BLEND counted); the opaque-blend
               warning once; no "SceneStore holds" error; no validation / error line; rc 0 and last line EXIT 0.
  EXPECT fail: the state before the round (the failing-first run on an older binary): the delta made and still held -- a "ROUTE-HOLD FAIL
               K add-frame A still held" line, or an add/apply line with held-observed > 0.
KIND lit (LIT: --debug-flexible-pipelines, the gate's terms final, failed or usable): one route-toggle/hold=K delta held by the BLEND gate.
  EXPECT pass: one edit line and one add/apply line with P >= A, no ROUTE-HOLD FAIL, the transparency object effective, a
               TRANSPARENCY-GATE line with applies 1, no "Transparent draw skipped" warning, no validation / error line, rc 0 and EXIT 0.
  EXPECT fail: as never's fail.
Last line "UNION-RUN <TAG> GREEN | RED: ... | FAILS-AS-REQUIRED | DID-NOT-FAIL"; exit 0 when the run met EXPECT.
"""
import json
import re
import sys

NOISE = re.compile(r"^BENCH |MESHLETS|blend state set to disabled|Validation Enabled|Descriptor.*Validation|Specialization Validation|"
                   r"^GPU-SCENE|^PIPELINES")


def main(argv):
    kind, tag, expect, rc, log_path, json_path = argv[1], argv[2], argv[3], int(argv[4]), argv[5], argv[6]
    added = int(argv[7], 16) if len(argv) > 7 else 0
    text = open(log_path, errors="replace").read()
    lines = [l for l in text.splitlines() if l.strip()]
    try:
        report = json.load(open(json_path))
    except Exception:  # a crash leaves no report
        report = {}
    t = report.get("transparency") or {}
    exit_line = lines[-1].strip() if lines else "no output"
    edits = re.findall(r"^ROUTE-HOLD ([\w-]+) edit at frame (\d+)$", text, re.M)
    applies = re.findall(r"^ROUTE-HOLD ([\w-]+) add-frame (\d+) applied-frame (\d+) held-observed (\d+)$", text, re.M)
    unions = re.findall(r"^ROUTE-HOLD ([\w-]+) union-at-edit 0x([0-9a-f]+) union-at-apply 0x([0-9a-f]+)$", text, re.M)
    hold_fail = [l for l in lines if l.startswith("ROUTE-HOLD FAIL")]
    gate = re.search(r"^TRANSPARENCY-GATE held-frames (\d+) \| applies (\d+)", text, re.M)
    warnings = [l for l in lines if "blended materials rendered opaque" in l]
    skipped = [l for l in lines if "Transparent draw skipped" in l]
    holds_error = [l for l in lines if "SceneStore holds" in l]
    problems = [l for l in lines if not l.startswith("[INFO]") and re.search(r"error|fault|assert|abort|exception|validation", l, re.I)
                and not NOISE.search(l)]
    print(f"{tag}: rc {rc} | {exit_line} | edits {edits} | applies {applies} | unions {unions} | ROUTE-HOLD FAIL {hold_fail[:1] or 'none'}")
    print(f"  transparency effective {t.get('effective')} reason {t.get('reason')!r} blended_instances_last {t.get('blended_instances_last')}"
          f" held_blend_materials_last {t.get('held_blend_materials_last')} | gate {gate.groups() if gate else None}"
          f" | opaque warnings {len(warnings)} | skipped-draw warnings {len(skipped)} | problems {len(problems)} {problems[:3]}")
    if kind not in ("never", "lit"):
        print(f"UNION-RUN {tag} {'DID-NOT-FAIL' if expect == 'fail' else 'RED'}: INVALID (KIND {kind}: never or lit)")
        return 1
    if expect == "fail":
        held = bool(hold_fail) or any(int(h) > 0 for _, _, _, h in applies)
        met = len(edits) == 1 and held
        print(f"UNION-RUN {tag} {'FAILS-AS-REQUIRED' if met else 'DID-NOT-FAIL'}")
        return 0 if met else 1
    red = []
    if rc != 0 or exit_line != "EXIT 0": red.append(f"rc {rc}, last line {exit_line[:40]!r}")
    if len(edits) != 1: red.append(f"{len(edits)} edit lines (one required)")
    if len(applies) != 1: red.append(f"{len(applies)} add/apply lines (one required)")
    if hold_fail: red.append(f"ROUTE-HOLD FAIL: {hold_fail[0][:80]}")
    if problems: red.append(f"{len(problems)} validation / error line(s): {problems[0][:80]}")
    if skipped: red.append("a Transparent draw skipped warning")
    if kind == "never":
        if applies:
            _, a, p, h = applies[0]
            if int(p) != int(a) or int(h) != 0: red.append(f"held: add-frame {a} applied-frame {p} held-observed {h} (applied on the edit frame, 0 held)")
        if len(unions) != 1: red.append(f"{len(unions)} union lines (one required)")
        else:
            e, u = int(unions[0][1], 16), int(unions[0][2], 16)
            if u != (e | added) or (u & ~e) != added: red.append(f"union 0x{e:08x} -> 0x{u:08x}, required + 0x{added:x}")
        if t.get("effective") is not False or t.get("reason") not in ("off", "forward path"):
            red.append(f"transparency effective {t.get('effective')} reason {t.get('reason')!r} (off or forward path required)")
        if t.get("blended_instances_last") != 0: red.append(f"blended_instances_last {t.get('blended_instances_last')} != 0")
        if not isinstance(t.get("held_blend_materials_last"), int) or t.get("held_blend_materials_last") <= 0:
            red.append(f"held_blend_materials_last {t.get('held_blend_materials_last')} (the stripped BLEND, > 0 required)")
        if len(warnings) != 1: red.append(f"{len(warnings)} opaque-blend warnings (one required)")
        if holds_error: red.append(f"SceneStore holds without the module: {holds_error[0][:80]}")
    else:
        if applies:
            _, a, p, _ = applies[0]
            if int(p) < int(a): red.append(f"applied-frame {p} < add-frame {a}")
        if t.get("effective") is not True: red.append(f"transparency effective {t.get('effective')} (the module required)")
        if not gate or int(gate.group(2)) != 1: red.append(f"TRANSPARENCY-GATE {gate.groups() if gate else 'missing'} (applies 1 required)")
    print(f"UNION-RUN {tag} {'GREEN' if not red else 'RED: ' + '; '.join(red)}")
    return 0 if not red else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
