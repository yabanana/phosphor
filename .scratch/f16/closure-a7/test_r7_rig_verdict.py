#!/usr/bin/env python3
"""R7 residual review: synthetic logs for r7_rig_verdict.py (python3 -I test_r7_rig_verdict.py).

Proves the judge's negative controls: a late rig without a ROUTE-LATE line (the schedule never ran: a bench re-entry) is never GREEN and
never a met control; a delay rig whose PIPELINE-DELAY line shows nothing delayed is never GREEN and never a met control; a hold rig needs
its ROUTE-HOLD edit / applied lines and the TRANSPARENCY-ROUTE-HOLD count; R7 residual review N1: hold and glass need the route line
with held checks and no move, glass needs no routed-rule count and a routed liquid at the edit, and the held-unroute control (fail-route)
is met only by the route-moved FAIL line.
"""
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r7_rig_verdict as judge  # noqa: E402

OWNERS_ZERO = {"misses": 0, "holds": 0, "fallbacks": 0, "neutral_holds": 0, "measured_misses": 0, "measured_holds": 0,
               "measured_fallbacks": 0, "measured_neutral_holds": 0}


def report(deferred=0, fallback_draws=0, verdict="PASS"):
    skip = {"verdict": verdict}
    for o in judge.OWNERS:
        skip[o] = dict(OWNERS_ZERO)
    return {"overflow_skip": skip, "pipelines": {"measured": {"fallbackDraws": fallback_draws}}, "transparency": {"deferred_draws": deferred},
            "gpu_allocations": 0, "meshlets": {"overflow_frames": 10}}


GATE = "TRANSPARENCY-GATE held-frames {h} | applies {a} | applied-absent-frames 0 | uncovered-blend-frames 0 | activation-allocations 0"
SOLO_TAIL = ["GPU-SCENE checks 20 | failures 0 | PASS", "PIPELINES x | overflow-skip PASS", "EXIT 1"]


class Judge(unittest.TestCase):
    def run_judge(self, kind, expect, lines, rep, rc=1, min_held="1", delayed="0", split="0"):
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "r.log")
            js = os.path.join(d, "r.json")
            with open(log, "w") as f:
                f.write("\n".join(lines) + "\n")
            with open(js, "w") as f:
                json.dump(rep, f)
            out = io.StringIO()
            with redirect_stdout(out):
                code = judge.main(["j", kind, "T", expect, str(rc), log, js, min_held, delayed, split])
            return code, out.getvalue()

    # late: the schedule's line is required
    def test_late_pass_needs_route_late(self):
        base = [GATE.format(h=3, a=1), "EXIT 1"]
        code, out = self.run_judge("late", "pass", base + ["ROUTE-LATE add-frame 30 applied-frame 33 unroute-frame 34 held-observed 3"],
                                   report(deferred=3))
        self.assertEqual(code, 0, out)
        code, out = self.run_judge("late", "pass", base, report(deferred=3))
        self.assertEqual(code, 1, out)
        self.assertIn("no ROUTE-LATE line", out)

    def test_late_control_without_schedule_is_invalid(self):
        lines = [GATE.format(h=0, a=0), "Transparent draw skipped", "EXIT 1"]
        code, out = self.run_judge("late", "fail", lines, report())
        self.assertEqual(code, 1, out)
        self.assertIn("INVALID", out)
        code, out = self.run_judge("late", "fail", lines + ["ROUTE-LATE add-frame 30 applied-frame 30 unroute-frame 31 held-observed 0"], report())
        self.assertEqual(code, 0, out)
        self.assertIn("FAILS-AS-REQUIRED", out)

    def test_late_ref_needs_declared(self):
        code, out = self.run_judge("late", "ref", [GATE.format(h=0, a=0), "EXIT 1"], report())
        self.assertEqual(code, 1, out)
        code, out = self.run_judge("late", "ref", [GATE.format(h=0, a=0), "ROUTE-LATE declared unroute-frame 31", "EXIT 1"], report())
        self.assertEqual(code, 0, out)

    # the delay's evidence
    def test_delay_required(self):
        base = [GATE.format(h=3, a=1), "ROUTE-LATE add-frame 30 applied-frame 33 unroute-frame 34 held-observed 3", "EXIT 1"]
        acted = "PIPELINE-DELAY frames 3 | delayed 12 | pending 0 | abandoned-twins 0"
        idle = "PIPELINE-DELAY frames 3 | delayed 0 | pending 0 | abandoned-twins 0"
        self.assertEqual(self.run_judge("late", "pass", base + [acted], report(deferred=3), delayed="1")[0], 0)
        code, out = self.run_judge("late", "pass", base + [idle], report(deferred=3), delayed="1")
        self.assertEqual(code, 1, out)
        self.assertIn("the delay did not act", out)
        code, out = self.run_judge("late", "pass", base, report(deferred=3), delayed="1")
        self.assertEqual(code, 1, out)
        # not required: no line is fine
        self.assertEqual(self.run_judge("late", "pass", base, report(deferred=3))[0], 0)
        # a control whose delay did not act is invalid, even with failure evidence
        ctl = [GATE.format(h=0, a=0), "ROUTE-LATE add-frame 30 applied-frame 30 unroute-frame 31 held-observed 0", "Transparent draw skipped", idle]
        code, out = self.run_judge("late", "fail", ctl, report(), delayed="1")
        self.assertEqual(code, 1, out)
        self.assertIn("INVALID", out)

    # hold
    HOLD_OK = ["ROUTE-HOLD trans edit at frame 30", "ROUTE-HOLD trans add-frame 30 applied-frame 33 held-observed 3",
               "TRANSPARENCY-ROUTE-HOLD edits 1 | placements 0 | held-last 0", "ROUTE-HOLD trans routed-at-edit 0 held-checks 3 moved 0"]

    def test_hold_pass(self):
        code, out = self.run_judge("hold", "pass", [GATE.format(h=3, a=1)] + self.HOLD_OK + SOLO_TAIL, report(deferred=3), min_held="3")
        self.assertEqual(code, 0, out)
        self.assertIn("GREEN", out)

    def test_hold_pass_needs_every_line(self):
        for drop in range(4):
            lines = [GATE.format(h=3, a=1)] + [l for i, l in enumerate(self.HOLD_OK) if i != drop] + SOLO_TAIL
            code, out = self.run_judge("hold", "pass", lines, report(deferred=3))
            self.assertEqual(code, 1, (drop, out))
        lines = [GATE.format(h=3, a=1)] + self.HOLD_OK + ["ROUTE-HOLD FAIL trans add-frame 30 still held at frame 220 (bound 189 frames)"] + SOLO_TAIL
        self.assertEqual(self.run_judge("hold", "pass", lines, report(deferred=3))[0], 1)
        # held fewer frames than required, a skipped draw, a list-deferred fallback use
        self.assertEqual(self.run_judge("hold", "pass", [GATE.format(h=1, a=1)] + self.HOLD_OK + SOLO_TAIL, report(deferred=1), min_held="3")[0], 1)
        self.assertEqual(self.run_judge("hold", "pass", [GATE.format(h=3, a=1)] + self.HOLD_OK + SOLO_TAIL, report(deferred=4))[0], 1)
        listed = ["Pipeline fallback use 1: transparent candidate list deferred (kernels not final)"]
        self.assertEqual(self.run_judge("hold", "pass", [GATE.format(h=3, a=1)] + self.HOLD_OK + listed + SOLO_TAIL, report(deferred=3))[0], 1)

    def test_hold_control(self):
        listed = ["Pipeline fallback use 1: transparent candidate list deferred (kernels not final)"]
        made = ["ROUTE-HOLD trans edit at frame 30", "ROUTE-HOLD trans add-frame 30 applied-frame 29 held-observed 0"]
        code, out = self.run_judge("hold", "fail", [GATE.format(h=0, a=0)] + made + listed + SOLO_TAIL, report())
        self.assertEqual(code, 0, out)
        self.assertIn("FAILS-AS-REQUIRED", out)
        # no evidence: not met; the delta never made: invalid
        self.assertEqual(self.run_judge("hold", "fail", [GATE.format(h=0, a=0)] + made + SOLO_TAIL, report())[0], 1)
        code, out = self.run_judge("hold", "fail", [GATE.format(h=0, a=0)] + listed + SOLO_TAIL, report())
        self.assertEqual(code, 1, out)
        self.assertIn("INVALID", out)

    # R7 residual review: hyphenated kinds, the split requirement, the drawn kind
    def test_hold_hyphenated_kind(self):
        ok = ["ROUTE-HOLD sheen-new edit at frame 30", "ROUTE-HOLD sheen-new add-frame 30 applied-frame 33 held-observed 3",
              "TRANSPARENCY-ROUTE-HOLD edits 1 | placements 0 | held-last 0", "ROUTE-HOLD sheen-new routed-at-edit 0 held-checks 3 moved 0"]
        self.assertEqual(self.run_judge("hold", "pass", [GATE.format(h=3, a=1)] + ok + SOLO_TAIL, report(deferred=3))[0], 0)

    def test_split_required(self):
        base = [GATE.format(h=40, a=1)] + self.HOLD_OK + SOLO_TAIL
        code, out = self.run_judge("hold", "pass", base + ["BLEND-GATE-LAG frames 40 | lagged 37 | split 37"], report(deferred=40), split="1")
        self.assertEqual(code, 0, out)
        code, out = self.run_judge("hold", "pass", base + ["BLEND-GATE-LAG frames 40 | lagged 37 | split 0"], report(deferred=40), split="1")
        self.assertEqual(code, 1, out)
        self.assertIn("split state never occurred", out)
        self.assertEqual(self.run_judge("hold", "pass", base, report(deferred=40), split="1")[0], 1)

    # R7 residual review N1: the route line, the glass kind, the held-unroute control
    def test_hold_route_moved(self):
        moved = [GATE.format(h=3, a=1), "ROUTE-HOLD trans edit at frame 30",
                 "ROUTE-HOLD FAIL trans the route moved while held: routed instances 0 at frame 31 (1 before the edit)",
                 "ROUTE-HOLD trans add-frame 30 applied-frame 33 held-observed 3", "TRANSPARENCY-ROUTE-HOLD edits 1 | placements 0 | held-last 0",
                 "ROUTE-HOLD trans routed-at-edit 1 held-checks 3 moved 1"] + SOLO_TAIL
        code, out = self.run_judge("hold", "pass", moved, report(deferred=3))
        self.assertEqual(code, 1, out)
        self.assertIn("the route moved while held", out)
        unchecked = [GATE.format(h=3, a=1)] + self.HOLD_OK[:3] + ["ROUTE-HOLD trans routed-at-edit 0 held-checks 0 moved 0"] + SOLO_TAIL
        self.assertEqual(self.run_judge("hold", "pass", unchecked, report(deferred=3))[0], 1)

    GLASS_OK = ["ROUTE-HOLD nb-glass edit at frame 30", "ROUTE-HOLD nb-glass add-frame 30 applied-frame 33 held-observed 3",
                "ROUTE-HOLD nb-glass routed-at-edit 1 held-checks 3 moved 0"]

    def test_glass_pass(self):
        code, out = self.run_judge("glass", "pass", [GATE.format(h=3, a=1)] + self.GLASS_OK + SOLO_TAIL, report(deferred=3), min_held="3")
        self.assertEqual(code, 0, out)
        self.assertIn("GREEN", out)
        # a routed-rule count, no liquid drawn routed at the edit, a moved route, a missing line, a skipped draw: never GREEN
        counted = self.GLASS_OK + ["TRANSPARENCY-ROUTE-HOLD edits 1 | placements 0 | held-last 0"]
        self.assertEqual(self.run_judge("glass", "pass", [GATE.format(h=3, a=1)] + counted + SOLO_TAIL, report(deferred=3))[0], 1)
        unrouted = self.GLASS_OK[:2] + ["ROUTE-HOLD nb-glass routed-at-edit 0 held-checks 3 moved 0"]
        self.assertEqual(self.run_judge("glass", "pass", [GATE.format(h=3, a=1)] + unrouted + SOLO_TAIL, report(deferred=3))[0], 1)
        moved = self.GLASS_OK[:2] + ["ROUTE-HOLD nb-glass routed-at-edit 1 held-checks 3 moved 1"]
        self.assertEqual(self.run_judge("glass", "pass", [GATE.format(h=3, a=1)] + moved + SOLO_TAIL, report(deferred=3))[0], 1)
        for drop in range(3):
            lines = [GATE.format(h=3, a=1)] + [l for i, l in enumerate(self.GLASS_OK) if i != drop] + SOLO_TAIL
            self.assertEqual(self.run_judge("glass", "pass", lines, report(deferred=3))[0], 1, drop)
        self.assertEqual(self.run_judge("glass", "pass", [GATE.format(h=3, a=1)] + self.GLASS_OK + SOLO_TAIL, report(deferred=4))[0], 1)

    def test_glass_controls(self):
        listed = ["Pipeline fallback use 1: transparent candidate list deferred (kernels not final)"]
        made = ["ROUTE-HOLD nb-glass edit at frame 30", "ROUTE-HOLD nb-glass add-frame 30 applied-frame 29 held-observed 0"]
        self.assertEqual(self.run_judge("glass", "fail", [GATE.format(h=0, a=0)] + made + listed + SOLO_TAIL, report())[0], 0)
        self.assertEqual(self.run_judge("glass", "fail", [GATE.format(h=0, a=0)] + made + SOLO_TAIL, report())[0], 1)
        moved = ["ROUTE-HOLD nb-glass edit at frame 30",
                 "ROUTE-HOLD FAIL nb-glass the route moved while held: routed instances 0 at frame 31 (1 before the edit)"]
        code, out = self.run_judge("glass", "fail-route", [GATE.format(h=3, a=1)] + moved + SOLO_TAIL, report(deferred=3))
        self.assertEqual(code, 0, out)
        self.assertIn("FAILS-AS-REQUIRED", out)
        # a bound FAIL or misses are not the route evidence; the delta never made: invalid
        bound = ["ROUTE-HOLD nb-glass edit at frame 30", "ROUTE-HOLD FAIL nb-glass add-frame 30 still held at frame 220 (bound 189 frames)"]
        self.assertEqual(self.run_judge("glass", "fail-route", [GATE.format(h=3, a=1)] + bound + listed + SOLO_TAIL, report(deferred=3))[0], 1)
        self.assertEqual(self.run_judge("glass", "fail-route", [GATE.format(h=3, a=1)] + self.GLASS_OK + SOLO_TAIL, report(deferred=3))[0], 1)
        code, out = self.run_judge("glass", "fail-route", [GATE.format(h=3, a=1)] + moved[1:] + SOLO_TAIL, report(deferred=3))
        self.assertEqual(code, 1, out)
        self.assertIn("INVALID", out)
        # the delay control (hold-nb-glass-control): met only when the delay acted
        acted = ["PIPELINE-DELAY frames 3 | delayed 11 | pending 0 | abandoned-twins 0"]
        self.assertEqual(self.run_judge("glass", "fail-route", [GATE.format(h=4, a=1)] + moved + acted + SOLO_TAIL, report(deferred=4), delayed="1")[0], 0)
        idle = ["PIPELINE-DELAY frames 3 | delayed 0 | pending 0 | abandoned-twins 0"]
        code, out = self.run_judge("glass", "fail-route", [GATE.format(h=4, a=1)] + moved + idle + SOLO_TAIL, report(deferred=4), delayed="1")
        self.assertEqual(code, 1, out)
        self.assertIn("INVALID", out)

    # R7 final review 2: the rebuild kind
    REBUILD_OK = ["ROUTE-HOLD nb-liquid-rebuild edit at frame 29", "ROUTE-HOLD nb-liquid-rebuild rebuild at frame 30",
                  "ROUTE-HOLD nb-liquid-rebuild add-frame 29 applied-frame 41 held-observed 12",
                  "ROUTE-HOLD nb-liquid-rebuild routed-at-edit 1 held-checks 12 moved 0",
                  "ROUTE-HOLD nb-liquid-rebuild rebuild-frame 30 checks-after-rebuild 11"]

    def test_rebuild_pass(self):
        code, out = self.run_judge("rebuild", "pass", [GATE.format(h=12, a=1)] + self.REBUILD_OK + SOLO_TAIL, report(deferred=12), min_held="3")
        self.assertEqual(code, 0, out)
        self.assertIn("GREEN", out)
        for drop in (1, 4):  # no rebuild line, no after-rebuild line
            lines = [GATE.format(h=12, a=1)] + [l for i, l in enumerate(self.REBUILD_OK) if i != drop] + SOLO_TAIL
            self.assertEqual(self.run_judge("rebuild", "pass", lines, report(deferred=12))[0], 1, drop)
        survived0 = self.REBUILD_OK[:4] + ["ROUTE-HOLD nb-liquid-rebuild rebuild-frame 30 checks-after-rebuild 0"]
        self.assertEqual(self.run_judge("rebuild", "pass", [GATE.format(h=12, a=1)] + survived0 + SOLO_TAIL, report(deferred=12))[0], 1)
        # the same lines judged as glass would pass: the rebuild requirement is the kind's own
        self.assertEqual(self.run_judge("glass", "pass", [GATE.format(h=12, a=1)] + survived0 + SOLO_TAIL, report(deferred=12))[0], 0)

    def test_rebuild_control(self):
        made = ["ROUTE-HOLD nb-liquid-rebuild edit at frame 29", "ROUTE-HOLD nb-liquid-rebuild rebuild at frame 30"]
        after = ["ROUTE-HOLD FAIL nb-liquid-rebuild the route moved while held: routed instances 0 at frame 31 (1 before the edit)"]
        code, out = self.run_judge("rebuild", "fail-route", [GATE.format(h=12, a=1)] + made + after + SOLO_TAIL, report(deferred=12))
        self.assertEqual(code, 0, out)
        self.assertIn("FAILS-AS-REQUIRED", out)
        # a move before the rebuild (N1's own control) is not this control's evidence; no rebuild line: not met
        before = ["ROUTE-HOLD FAIL nb-liquid-rebuild the route moved while held: routed instances 0 at frame 30 (1 before the edit)"]
        self.assertEqual(self.run_judge("rebuild", "fail-route", [GATE.format(h=12, a=1)] + made + before + SOLO_TAIL, report(deferred=12))[0], 1)
        self.assertEqual(self.run_judge("rebuild", "fail-route", [GATE.format(h=12, a=1)] + made[:1] + after + SOLO_TAIL, report(deferred=12))[0], 1)

    DRAWN_OK = ["ROUTE-HOLD nb-spawn edit at frame 29", "ROUTE-HOLD nb-spawn add-frame 29 applied-frame 29 held-observed 0"]

    def test_drawn_pass(self):
        code, out = self.run_judge("drawn", "pass", self.DRAWN_OK + SOLO_TAIL, report())
        self.assertEqual(code, 0, out)
        self.assertIn("GREEN", out)
        # a held frame, a held-observed count, a counted hold, a missing line: never GREEN
        self.assertEqual(self.run_judge("drawn", "pass", [GATE.format(h=2, a=1)] + self.DRAWN_OK + SOLO_TAIL, report(deferred=2))[0], 1)
        held = ["ROUTE-HOLD nb-spawn edit at frame 29", "ROUTE-HOLD nb-spawn add-frame 29 applied-frame 33 held-observed 4"]
        self.assertEqual(self.run_judge("drawn", "pass", held + SOLO_TAIL, report())[0], 1)
        counted = self.DRAWN_OK + ["TRANSPARENCY-ROUTE-HOLD edits 0 | placements 1 | held-last 0"]
        self.assertEqual(self.run_judge("drawn", "pass", counted + SOLO_TAIL, report())[0], 1)
        self.assertEqual(self.run_judge("drawn", "pass", self.DRAWN_OK[:1] + SOLO_TAIL, report())[0], 1)
        self.assertEqual(self.run_judge("drawn", "pass", self.DRAWN_OK + SOLO_TAIL, report(fallback_draws=3))[0], 1)

    def test_drawn_control(self):
        held = ["ROUTE-HOLD nb-spawn edit at frame 29", "ROUTE-HOLD FAIL nb-spawn add-frame 29 still held at frame 220 (bound 189 frames)"]
        code, out = self.run_judge("drawn", "fail", [GATE.format(h=190, a=0)] + held + SOLO_TAIL, report(deferred=190))
        self.assertEqual(code, 0, out)
        self.assertIn("FAILS-AS-REQUIRED", out)
        self.assertEqual(self.run_judge("drawn", "fail", self.DRAWN_OK + SOLO_TAIL, report())[0], 1)
        code, out = self.run_judge("drawn", "fail", [GATE.format(h=5, a=1)] + SOLO_TAIL, report())
        self.assertEqual(code, 1, out)
        self.assertIn("INVALID", out)


HERE = os.path.dirname(os.path.abspath(__file__))
RIGS_SH = os.path.join(HERE, "r7-rigs.sh")
NON_SV = {"solo-ao", "late-identity", "late-identity-d3", "late-control"}
FAKE = """#!/bin/sh
# A fake renderer: records its shader-validation state and its argv, draws nothing.
{ printf 'SV=%s ARGS:' "${MTL_SHADER_VALIDATION:-}"; for a in "$@"; do printf ' %s' "$a"; done; echo; } >> "$R7_FAKE_LOG"
exit 0
"""


def manifest_rigs():
    """The rig of every r7-rigs.sh step of steps/R7.json, with whether its step declares shader validation."""
    with open(os.path.join(HERE, "steps", "R7.json")) as f:
        steps = json.load(f)
    rigs = []
    for s in steps:
        cmd = s["argv"][-1]
        if "r7-rigs.sh" not in cmd:
            continue
        words = cmd.split()
        i = words.index(".scratch/f16/closure-a7/r7-rigs.sh")
        rigs.append((words[i + 3], s))
    return rigs


class RigLaunches(unittest.TestCase):
    """Decision D1 refined (R7 final review 2): every shader-validated launch of r7-rigs.sh carries --no-pipeline-archive, the script
    refuses one without it (exit 3), and the steps declare it (MTL_SHADER_VALIDATION=1 and the 4th argument) exactly for the SV rigs."""

    def run_rig(self, rig, sv, decl, extra_env=None):
        d = tempfile.mkdtemp()
        fake, log = os.path.join(d, "phosphor"), os.path.join(d, "launches.txt")
        with open(fake, "w") as f:
            f.write(FAKE)
        os.chmod(fake, 0o755)
        env = {k: v for k, v in os.environ.items() if k != "MTL_SHADER_VALIDATION"}
        env["R7_FAKE_LOG"] = log
        if sv:
            env["MTL_SHADER_VALIDATION"] = "1"
        env.update(extra_env or {})
        import subprocess
        argv = ["zsh", RIGS_SH, fake, os.path.join(d, "out"), rig] + (["--no-pipeline-archive"] if decl else [])
        r = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=120)
        launches = open(log).read().splitlines() if os.path.exists(log) else []
        return r.returncode, r.stdout, launches

    def test_manifest_declares_d1(self):
        rigs = manifest_rigs()
        self.assertEqual(len(rigs), 60)
        for rig, step in rigs:
            cmd = step["argv"][-1]
            sv = rig not in NON_SV
            self.assertEqual(cmd.startswith("MTL_SHADER_VALIDATION=1 "), sv, rig)
            self.assertEqual(cmd.endswith(" --no-pipeline-archive"), sv, rig)
            self.assertEqual(bool(step.get("async")), sv, rig)
            self.assertNotIn("--pipeline-sync", cmd, rig)

    def test_every_validated_launch_carries_no_pipeline_archive(self):
        for rig, _ in manifest_rigs():
            sv = rig not in NON_SV
            code, out, launches = self.run_rig(rig, sv, sv)
            self.assertNotEqual(code, 3, f"{rig}: {out}")
            self.assertGreaterEqual(len(launches), 2, f"{rig}: {out}")  # a warm pass and the judged run at least
            for line in launches:
                validated = line.startswith("SV=1 ")
                self.assertEqual(validated, sv, f"{rig}: {line[:120]}")
                if validated:
                    self.assertIn(" --no-pipeline-archive", line, f"{rig}: {line[:200]}")
                    self.assertNotIn(" --pipeline-sync", line, rig)

    def test_every_launch_records_its_command(self):
        """F16.46 23.1 (attempt 7b): 18.46c.R7-a7r7-late-identity / -d3 / solo-ao wrote NL.json, ND-warm.json, AO.json ... (10 engine reports
        with allocations) with no command record, so 23.2 had no twin for them.  Each launch now writes `<log>.status.json` with its words
        and the env assignments before the binary; tools/f16_battery.py indexes it."""
        sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
        import f16_battery as fb
        for rig, sv in (("solo-ao", False), ("late-identity", False), ("solo-vo", True)):
            d = tempfile.mkdtemp()
            fake = os.path.join(d, "phosphor")
            with open(fake, "w") as f:
                f.write(FAKE)
            os.chmod(fake, 0o755)
            env = {k: v for k, v in os.environ.items() if k != "MTL_SHADER_VALIDATION"}
            env["R7_FAKE_LOG"] = os.path.join(d, "launches.txt")
            if sv:
                env["MTL_SHADER_VALIDATION"] = "1"
            import subprocess
            out = os.path.join(d, "out")
            subprocess.run(["zsh", RIGS_SH, fake, out, rig] + (["--no-pipeline-archive"] if sv else []), env=env, capture_output=True, text=True,
                           timeout=120)
            launches = open(env["R7_FAKE_LOG"]).read().splitlines()
            statuses = sorted(n for n in os.listdir(out) if n.endswith(".log.status.json"))
            self.assertEqual(len(statuses), len(launches), rig)
            for name in statuses:
                doc = json.load(open(os.path.join(out, name)))
                at = doc["command"].index(fake)
                self.assertEqual(doc["command"][doc["command"].index("--report") + 1], os.path.join(out, name[:-len(".log.status.json")] + ".json"))
                self.assertIn(" ".join(doc["command"][at + 1:]), "\n".join(launches), rig)   # the words the binary received
                self.assertEqual(doc["env"].get("PHOSPHOR_TRACE_FALLBACK_USE"), "1", rig)
                self.assertEqual(doc["env"].get("MTL_SHADER_VALIDATION") == "1", sv, rig)
            # the battery's index finds the judged report's command and exports only the non-MTL env to the twin
            commands = fb.o7_command_index([out])
            judged = os.path.join(out, statuses[-1][:-len(".log.status.json")] + ".json")
            entry = commands[fb.o7_path_key(pathlib.Path(judged))]
            self.assertEqual(entry[0][0], fake)
            self.assertEqual(entry[2], ("export PHOSPHOR_TRACE_FALLBACK_USE=1", False))

    def test_refuses_a_validated_launch_without_the_flag(self):
        for rig in ("solo-vo", "hold-trans-d3", "drawn-nb-spawn-control", "late-lit"):
            code, out, launches = self.run_rig(rig, True, True, {"R7_RIGS_SELFTEST_DROP_NPA": "1"})
            self.assertEqual(code, 3, f"{rig}: {out}")
            self.assertIn(f"R7-RIG REFUSED {rig}: a shader-validated launch without --no-pipeline-archive", out)
            self.assertEqual(launches, [], rig)  # refused before any launch

    def test_declaration_must_match_the_rig(self):
        cases = [("solo-vo", True, False), ("solo-vo", False, True), ("hold-nb-glass", False, False), ("solo-ao", True, False),
                 ("solo-ao", False, True), ("late-identity", True, True)]
        for rig, sv, decl in cases:
            code, out, launches = self.run_rig(rig, sv, decl)
            self.assertEqual(code, 3, f"{rig} sv={sv} decl={decl}: {out}")
            self.assertIn(f"R7-RIG REFUSED {rig}:", out)
            self.assertEqual(launches, [], rig)


if __name__ == "__main__":
    unittest.main()
