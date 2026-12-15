#!/usr/bin/env python3
"""F16.46 (WP UNION): CPU tests of union_rig_verdict.py, union_never_verdict.py (review round 3), union-rigs.sh's decision-D1 refusals and
the UNION step fragment.
Stdlib only:  python3 -I .scratch/f16/closure-a7/test_union_rig_verdict.py

The verdict runs against a stub r7_rig_verdict.py (copied beside it in a temporary folder) whose exit code the test chooses, so only the
union evidence is judged here (the hold judge has its own tests in test_r7_rig_verdict.py)."""
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
STUB = "import sys, os\nprint('R7-RUN stub')\nsys.exit(int(os.environ.get('STUB_RC', '0')))\n"


def log_text(gate=(1, 0, 0), owners=((30, "ready"),), edit=29, applied=30, scope=False, unions=(0x44, 0x04), waiting=None, twaits=None,
             held=()):
    # waiting: {frame: mask} for the per-sync "| transmission-waiting 0xW" suffix (review round 2, D2; absent: no suffix, the older line);
    # twaits: (N, M) for the end-of-run "UNION-GATE transmission-waits N | kernels 0xM" line.
    lines = [f"[INFO] PIPELINE-DELAY held '{n}' until frame drain 44" for n in held]  # held: the debug delay's labels
    if edit is not None: lines.append(f"ROUTE-HOLD sheen-new edit at frame {edit}")
    suffix = lambda f: "" if waiting is None else f" | transmission-waiting 0x{waiting.get(f, 0):x}"
    lines += [f"[INFO] UNION-GATE frame {f}: target 0x{unions[0]:08x} current 0x{unions[1]:08x} owners {o}{suffix(f)}" for f, o in owners]
    if applied is not None: lines.append(f"ROUTE-HOLD sheen-new add-frame {edit} applied-frame {applied} held-observed 1")
    if gate is not None: lines.append("UNION-GATE moving-syncs %d | waited %d | control %d" % gate)
    if twaits is not None: lines.append("UNION-GATE transmission-waits %d | kernels 0x%x" % twaits)
    if scope: lines.append("PIPELINE-DELAY-SCOPE union")
    lines.append("EXIT 0")
    return "\n".join(lines) + "\n"


# The owner-delay rigs (--debug-pipeline-delay 12 --debug-pipeline-delay-scope union): the owners wait 12 syncs (frames 30-41), the
# apply follows at 42 with the owners ready; the control applies at 30 (unwaited) and binds fallbacks after the edit.
OD = 12
OD_OWNERS = tuple((f, "waiting") for f in range(30, 42)) + ((42, "ready"),)


def od_text(gate=(13, 12, 0), owners=OD_OWNERS, applied=42, scope=True, waiting=None, twaits=None, held=("shadow_temporal", "shadow_sun_rt")):
    return log_text(gate=gate, owners=owners, applied=applied, scope=scope, waiting=waiting, twaits=twaits, held=held)


# Review round 2 (D2): trans-new-owner-delay -- shadow_temporal (1) waits frames 30-41, shadow_sun_rt (2) frames 31-41 (asked one sync later).
TW = {f: (1 if f == 30 else 3) for f in range(30, 42)}


class Verdict(unittest.TestCase):
    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp())
        shutil.copy(HERE / "union_rig_verdict.py", self.dir / "union_rig_verdict.py")
        (self.dir / "r7_rig_verdict.py").write_text(STUB)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def judge(self, expect, text, last=0, stub_rc=0, owner_delay=None, draws=0, move="grow", transmission=None):
        (self.dir / "run.log").write_text(text)
        (self.dir / "run.json").write_text(json.dumps({"pipelines": {"lastFallbackFrame": last, "fallbackDraws": draws}}))
        extra = [] if owner_delay is None else [str(owner_delay)]
        if transmission is not None: extra.append(str(transmission))
        p = subprocess.run([sys.executable, "-I", str(self.dir / "union_rig_verdict.py"), "U-x", expect, move, "0",
                            str(self.dir / "run.log"), str(self.dir / "run.json"), "1", "0", *extra],
                           capture_output=True, text=True, env=dict(os.environ, STUB_RC=str(stub_rc)))
        return p.returncode, p.stdout.strip().splitlines()[-1]

    def test_pass(self):
        self.assertEqual(self.judge("pass", log_text()), (0, "UNION-RUN U-x GREEN"))

    def test_pass_red_cases(self):
        cases = {
            "the hold judge is RED": dict(stub_rc=1),
            "no UNION-GATE line": dict(text=log_text(gate=None)),
            "the union never moved": dict(text=log_text(gate=(0, 0, 0))),
            "control set": dict(text=log_text(gate=(1, 0, 1))),
            "without the owners ready (waiting)": dict(text=log_text(owners=((30, "waiting"),))),
            "without the owners ready (None)": dict(text=log_text(owners=((29, "ready"),))),
            "a fallback use at frame 29 >= the edit frame 29": dict(last=29),
        }
        for reason, kw in cases.items():
            with self.subTest(reason=reason):
                rc, line = self.judge("pass", kw.get("text", log_text()), kw.get("last", 0), kw.get("stub_rc", 0))
                self.assertEqual(rc, 1)
                self.assertTrue(line.startswith("UNION-RUN U-x RED: ") and reason in line, line)

    def test_control(self):
        unwaited = ((30, "unwaited"),)
        self.assertEqual(self.judge("fail", log_text(gate=(1, 0, 1), owners=unwaited), last=31), (0, "UNION-RUN U-x FAILS-AS-REQUIRED"))
        for kw in (dict(last=0), dict(last=31, stub_rc=1), dict(last=31, text=log_text(gate=(1, 0, 0), owners=unwaited)),
                   dict(last=31, text=log_text(gate=None, owners=unwaited))):
            with self.subTest(**{k: v for k, v in kw.items() if k != "text"}):
                rc, line = self.judge("fail", kw.get("text", log_text(gate=(1, 0, 1), owners=unwaited)), kw["last"], kw.get("stub_rc", 0))
                self.assertEqual((rc, line), (1, "UNION-RUN U-x DID-NOT-FAIL"))

    def test_owner_delay_pass(self):
        self.assertEqual(self.judge("pass", od_text(), owner_delay=OD), (0, "UNION-RUN U-x GREEN"))
        self.assertEqual(self.judge("pass", log_text(), owner_delay=0), (0, "UNION-RUN U-x GREEN"))   # 0: the plain rigs

    def test_owner_delay_red_cases(self):
        cases = {
            "no PIPELINE-DELAY-SCOPE union line": dict(text=od_text(scope=False)),
            "the owners' term waited 11 < 12 syncs": dict(text=od_text(gate=(12, 11, 0), owners=OD_OWNERS[1:])),
            "the apply at frame 40 < the edit 29 + the delay 12": dict(text=od_text(applied=40, owners=OD_OWNERS[:10] + ((40, "ready"),))),
            "without the owners ready (waiting)": dict(text=od_text(applied=41)),
            "a fallback use at frame 35 >= the edit frame 29": dict(last=35),
        }
        for reason, kw in cases.items():
            with self.subTest(reason=reason):
                rc, line = self.judge("pass", kw.get("text", od_text()), kw.get("last", 0), owner_delay=OD)
                self.assertEqual(rc, 1)
                self.assertTrue(line.startswith("UNION-RUN U-x RED: ") and reason in line, line)

    def test_owner_delay_control(self):
        unwaited = ((30, "unwaited"),)
        ctl = lambda **kw: log_text(gate=(1, 0, 1), owners=unwaited, scope=kw.get("scope", True))
        self.assertEqual(self.judge("fail", ctl(), last=46, owner_delay=OD, draws=43), (0, "UNION-RUN U-x FAILS-AS-REQUIRED"))
        for kw in (dict(draws=0), dict(text=ctl(scope=False)), dict(last=0)):
            with self.subTest(**{k: v for k, v in kw.items() if k != "text"}):
                rc, line = self.judge("fail", kw.get("text", ctl()), kw.get("last", 46), owner_delay=OD, draws=kw.get("draws", 43))
                self.assertEqual((rc, line), (1, "UNION-RUN U-x DID-NOT-FAIL"))

    def test_transmission_waits(self):
        # Review round 2 (D2): TRANSMISSION 3 needs both kernels waited for on episode syncs before the apply, none at the apply, and the
        # end-of-run line with both bits; 0 (or absent) reports only (tt-new-owner-delay: TRANSMISSION is in the union from the load).
        good = od_text(waiting=TW, twaits=(12, 3))
        self.assertEqual(self.judge("pass", good, owner_delay=OD, transmission=3), (0, "UNION-RUN U-x GREEN"))
        self.assertEqual(self.judge("pass", od_text(waiting={}, twaits=(0, 0)), owner_delay=OD, transmission=0), (0, "UNION-RUN U-x GREEN"))
        self.assertEqual(self.judge("pass", od_text(), owner_delay=OD), (0, "UNION-RUN U-x GREEN"))  # the older lines still parse
        cases = {
            "no UNION-GATE transmission-waits line": od_text(waiting=TW),
            "the transmission-dependent waits 0x3 not exercised (waits 12, kernels 0x1)": od_text(waiting=TW, twaits=(12, 1)),
            "the transmission-dependent waits 0x3 not exercised (waits 0, kernels 0x3)": od_text(waiting=TW, twaits=(0, 3)),
            "no episode sync before the apply waited for the transmission kernels 0x2": od_text(waiting={f: 1 for f in range(30, 42)}, twaits=(12, 3)),
            "no episode sync before the apply waited for the transmission kernels 0x3": od_text(waiting={}, twaits=(12, 3)),
            "transmission kernels 0x2 waiting at the apply": od_text(waiting={**TW, 42: 2}, twaits=(13, 3)),
            # the waits did not come from the delay (a slow compile; the union scope did not select the kernel)
            "the delay never held shadow_sun_rt (no PIPELINE-DELAY held line)": od_text(waiting=TW, twaits=(12, 3), held=("shadow_temporal",)),
            "the delay never held shadow_temporal (no PIPELINE-DELAY held line)": od_text(waiting=TW, twaits=(12, 3), held=("visibility_resolve",)),
        }
        for reason, text in cases.items():
            with self.subTest(reason=reason):
                rc, line = self.judge("pass", text, owner_delay=OD, transmission=3)
                self.assertEqual(rc, 1)
                self.assertTrue(line.startswith("UNION-RUN U-x RED: ") and reason in line, line)

    def test_episode_and_move(self):
        # Review round 1 (T2): every sync of the episode (edit + 1 .. the applied frame) logs a UNION-GATE line, each "waiting" or "ready"
        # (never "unwaited" in a pass), and each target gains bits over its current union (the held delta grows it; for MOVE shrink the held
        # release grows back the union the unheld edit shrank).  MOVE is grow or shrink.
        three = ((30, "waiting"), (31, "waiting"), (32, "ready"))
        self.assertEqual(self.judge("pass", log_text(gate=(3, 2, 0), owners=three, applied=32)), (0, "UNION-RUN U-x GREEN"))
        self.assertEqual(self.judge("pass", log_text(), move="shrink"), (0, "UNION-RUN U-x GREEN"))
        cases = {
            "the episode sync 31 owners unwaited": log_text(gate=(3, 2, 0), owners=((30, "waiting"), (31, "unwaited"), (32, "ready")), applied=32),
            "no UNION-GATE line for the episode sync 31": log_text(gate=(3, 2, 0), owners=((30, "waiting"), (32, "ready")), applied=32),
            "the target 0x00000004 does not grow the current union 0x00000044": log_text(unions=(0x04, 0x44)),
            "the target 0x00000044 does not grow the current union 0x00000044": log_text(unions=(0x44, 0x44)),
        }
        for reason, text in cases.items():
            with self.subTest(reason=reason):
                rc, line = self.judge("pass", text)
                self.assertEqual(rc, 1)
                self.assertTrue(line.startswith("UNION-RUN U-x RED: ") and reason in line, line)
        rc, line = self.judge("pass", log_text(), move="sideways")
        self.assertEqual(rc, 1)
        self.assertIn("INVALID (MOVE sideways: grow or shrink)", line)

    def test_no_edit_line_is_invalid(self):
        for expect in ("pass", "fail"):
            rc, line = self.judge(expect, log_text(edit=None, applied=None))
            self.assertEqual(rc, 1)
            self.assertIn("INVALID (no ROUTE-HOLD edit line)", line)


class Script(unittest.TestCase):
    """union-rigs.sh refuses a call whose decision-D1 declarations do not match its rig (before any launch: a missing binary is fine)."""

    def call(self, rig, sv, decl):
        out = tempfile.mkdtemp()
        env = {k: v for k, v in os.environ.items() if k != "MTL_SHADER_VALIDATION"}
        if sv: env["MTL_SHADER_VALIDATION"] = "1"
        p = subprocess.run(["zsh", str(HERE / "union-rigs.sh"), "/nonexistent/phosphor", out, rig, *([decl] if decl else [])],
                           capture_output=True, text=True, env=env)
        shutil.rmtree(out)
        return p.returncode, p.stdout

    def test_refusals(self):
        for rig in ("sheen-new", "sheen-new-d3", "sheen-new-control", "tt-new", "tt-new-d3", "tt-new-control", "sheen-new-owner-delay",
                    "sheen-new-owner-delay-control", "tt-new-owner-delay", "tt-new-owner-delay-control", "trans-new", "trans-new-owner-delay",
                    "trans-new-owner-delay-control"):
            for sv, decl in ((0, None), (1, None), (0, "--no-pipeline-archive")):
                rc, out = self.call(rig, sv, decl)
                self.assertEqual(rc, 3, (rig, sv, decl, out))
                self.assertIn(f"UNION-RIG REFUSED {rig}: a shader-validated rig", out)
        for rig in ("shrink", "shrink-control", "never-sheen-new", "never-own", "never-fwd-sheen-new", "flex-csm"):  # review round 3
            for sv, decl in ((1, None), (1, "--no-pipeline-archive"), (0, "--no-pipeline-archive")):
                rc, out = self.call(rig, sv, decl)
                self.assertEqual(rc, 3, (rig, sv, decl, out))
                self.assertIn(f"UNION-RIG REFUSED {rig}: runs without shader validation", out)
        self.assertEqual(self.call("sheen-new", 1, "--bogus")[0], 2)
        self.assertEqual(self.call("nope", 0, None)[0], 3)   # an unknown rig is a shader-validated name first: refused, never launched

    def test_every_launch_line_carries_the_archive_rule(self):
        text = (HERE / "union-rigs.sh").read_text()
        launches = [l for l in text.splitlines() if re.match(r"\s+[\w-]+\) .*run U", l)]
        self.assertEqual(len(launches), 15)
        for line in launches:
            sv = "$VAL" in line
            rig = line.split(")")[0].strip()
            self.assertEqual(sv, "$NPA" in line, line)          # shader validation <=> --no-pipeline-archive
            self.assertEqual(not sv, "$API" in line, line)      # the shrink rigs: API validation with the archive
            self.assertEqual("control" in rig, "$CTRL" in line, line)
            owner = "owner-delay" in rig                        # the owner-delay rigs: the union scope, the judge told the delay
            self.assertEqual(owner, "$ODA" in line, line)
            self.assertEqual(owner, "OWNER_DELAY=$OD" in line, line)
            self.assertEqual(owner and "control" not in rig, "MIN_HELD=$OD" in line, line)
            # Review round 2 (D2): the transmission-dependent waits judged on trans-new-owner-delay alone (both kernels).
            self.assertEqual(rig == "trans-new-owner-delay", "TRANSMISSION=3" in line, line)
        self.assertIn("ODA=(--debug-pipeline-delay $OD --debug-pipeline-delay-scope union)", text)
        # Review round 3: the never-blend and flexible-gate rigs -- API validation with the archive, no control, judged by union_never_verdict.
        never = [l for l in text.splitlines() if re.match(r"\s+[\w-]+\) run_never U", l)]
        self.assertEqual(len(never), 4)
        for line in never:
            rig = line.split(")")[0].strip()
            self.assertIn("$API", line)
            for word in ("$VAL", "$NPA", "$CTRL", "$ODA"): self.assertNotIn(word, line)
            self.assertEqual(rig.startswith("never-"), " never pass " in line, line)
            self.assertEqual(rig == "flex-csm", " lit pass " in line and "--debug-flexible-pipelines" in line, line)
            self.assertEqual(rig != "never-fwd-sheen-new" and rig.startswith("never-"), "$HB0 --transparency off" in line, line)
            self.assertEqual(rig == "never-fwd-sheen-new", "$FW " in line, line)


def never_text(kind="sheen-new", edit=29, applied=29, held=0, unions=(0x60, 0x64), fail=False, warn=1, skipped=False, gate=None,
               extra=(), exit_line="EXIT 0"):
    lines = [f"ROUTE-HOLD {kind} edit at frame {edit}"] if edit is not None else []
    if fail: lines.append(f"ROUTE-HOLD FAIL {kind} add-frame {edit} still held at frame 218 (bound 189 frames)")
    elif applied is not None: lines.append(f"ROUTE-HOLD {kind} add-frame {edit} applied-frame {applied} held-observed {held}")
    if unions is not None: lines.append(f"ROUTE-HOLD {kind} union-at-edit 0x{unions[0]:08x} union-at-apply 0x{unions[1]:08x}")
    lines += ["[WARN] blended materials rendered opaque: 2 instance(s) (--transparency off)"] * warn
    if skipped: lines.append("[WARN] Transparent draw skipped: the Transparency pass or its draw is not ready; blended instances are not drawn")
    if gate is not None: lines.append("TRANSPARENCY-GATE held-frames %d | applies %d | applied-absent-frames 0 | uncovered-blend-frames 0" % gate)
    lines += list(extra)
    lines.append(exit_line)
    return "\n".join(lines) + "\n"


class NeverVerdict(unittest.TestCase):
    """Review round 3: union_never_verdict.py (KIND never: nothing held without the module; KIND lit: the flexible gate applies)."""

    def setUp(self):
        self.dir = pathlib.Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.dir)

    def judge(self, kind, expect, text, report, rc=0, added="0x4"):
        (self.dir / "run.log").write_text(text)
        (self.dir / "run.json").write_text(json.dumps(report))
        p = subprocess.run([sys.executable, "-I", str(HERE / "union_never_verdict.py"), kind, "T", expect, str(rc), str(self.dir / "run.log"),
                            str(self.dir / "run.json"), added], capture_output=True, text=True)
        return p.returncode, p.stdout.strip().splitlines()[-1]

    OFF = {"transparency": {"effective": False, "reason": "off", "blended_instances_last": 0, "held_blend_materials_last": 4}}
    LIT = {"transparency": {"effective": True, "reason": "", "blended_instances_last": 3, "held_blend_materials_last": 0}}

    def test_never_pass_and_red_cases(self):
        self.assertEqual(self.judge("never", "pass", never_text(), self.OFF), (0, "UNION-RUN T GREEN"))
        fwd = {"transparency": dict(self.OFF["transparency"], reason="forward path")}
        self.assertEqual(self.judge("never", "pass", never_text(), fwd)[0], 0)
        self.assertEqual(self.judge("never", "pass", never_text(unions=(0x60, 0x60)), self.OFF, added="0x0")[0], 0)
        red = [
            (never_text(applied=30, held=1), self.OFF),                       # held one frame
            (never_text(fail=True), self.OFF),                                # held for the run (the state before the round)
            (never_text(unions=(0x60, 0x60)), self.OFF),                      # SHEEN not applied
            (never_text(unions=(0x60, 0x6c)), self.OFF),                      # another bit too
            (never_text(unions=None), self.OFF),
            (never_text(warn=0), self.OFF),
            (never_text(extra=("[ERROR] SceneStore holds 1 delta(s) without the Transparency module",)), self.OFF),
            (never_text(extra=("-[MTLDebugRenderCommandEncoder validate]: failed assertion",)), self.OFF),
            (never_text(exit_line="EXIT 1"), self.OFF),
            (never_text(), {"transparency": dict(self.OFF["transparency"], blended_instances_last=1)}),
            (never_text(), {"transparency": dict(self.OFF["transparency"], held_blend_materials_last=0)}),
            (never_text(), self.LIT),                                         # the module present: not a never rig
            (never_text(edit=None), self.OFF),
        ]
        for text, report in red:
            rc, last = self.judge("never", "pass", text, report)
            self.assertEqual(rc, 1, text)
            self.assertTrue(last.startswith("UNION-RUN T RED: "), last)
        self.assertEqual(self.judge("never", "pass", never_text(), self.OFF, rc=1)[0], 1)

    def test_lit_pass_and_red_cases(self):
        ok = never_text(kind="sheen", applied=31, held=2, unions=(0x64, 0x64), warn=0, gate=(2, 1))
        self.assertEqual(self.judge("lit", "pass", ok, self.LIT, added="0x0"), (0, "UNION-RUN T GREEN"))
        for text, report in ((never_text(kind="sheen", fail=True, warn=0, gate=(171, 0)), self.LIT),
                             (never_text(kind="sheen", applied=31, held=2, warn=0, gate=(2, 1), skipped=True), self.LIT),
                             (never_text(kind="sheen", applied=31, held=2, warn=0, gate=None), self.LIT),
                             (ok, self.OFF)):
            self.assertEqual(self.judge("lit", "pass", text, report, added="0x0")[0], 1, text)

    def test_fail_expectation_and_invalid_kind(self):
        self.assertEqual(self.judge("never", "fail", never_text(fail=True), self.OFF), (0, "UNION-RUN T FAILS-AS-REQUIRED"))
        self.assertEqual(self.judge("never", "fail", never_text(applied=40, held=11), self.OFF)[0], 0)
        self.assertEqual(self.judge("never", "fail", never_text(), self.OFF), (1, "UNION-RUN T DID-NOT-FAIL"))
        self.assertEqual(self.judge("never", "fail", never_text(edit=None, fail=False), self.OFF)[0], 1)
        self.assertEqual(self.judge("bogus", "pass", never_text(), self.OFF)[0], 1)


class Fragment(unittest.TestCase):
    def test_steps_match_the_script_and_the_procedure(self):
        steps = json.loads((HERE / "steps" / "UNION.json").read_text())
        text = (HERE / "steps" / "UNION.md").read_text()
        script = (HERE / "union-rigs.sh").read_text()
        self.assertEqual(len(steps), 19)
        for s in steps:
            rig = s["id"].split(".", 1)[1]
            cmd = s["argv"][3]
            sv = not (rig.startswith("shrink") or rig.startswith("never-") or rig == "flex-csm")
            self.assertIn(s["anchor"], text)
            self.assertEqual(s["argv"][:3], ["{LOCK}", "zsh", "-c"])
            self.assertIn(f" {rig}) ", script)
            self.assertEqual(cmd.startswith("MTL_SHADER_VALIDATION=1 "), sv, cmd)
            self.assertEqual(cmd.endswith(" --no-pipeline-archive"), sv, cmd)
            self.assertEqual("async" in s and "async_why" in s, sv, s["id"])
            self.assertNotIn("--pipeline-sync", cmd)
            verdict = "FAILS-AS-REQUIRED" if rig.endswith("-control") else "GREEN"
            self.assertEqual(s["expect_regex"], [f"^UNION-RIG {rig} {verdict}$"])


if __name__ == "__main__":
    unittest.main()
