#!/usr/bin/env python3
"""F16 ticket 22 (brief 22b): tests of tools/f16_absence.py (the backend of the absence keys of tools/f16_keys/22.py, its CPU-only
`--f13-f14` mode) and of the band scene-arguments file.  Stdlib only.  The backend's `main` runs in process against two `fake-renderer`
scripts of a temporary folder (the new binary and the base binary); no GPU process, no lock, no wrapper through zsh.  Every expected value
is typed from the ticket, the decisions or the brief."""
import contextlib
import io
import json
import os
import pathlib
import shutil
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f16_absence as absence  # noqa: E402
import test_f16_activation_gate as shared  # noqa: E402

MIB = 1024 * 1024
GOOD_DOT = 'digraph g {\n  p0 [shape=box, label="Forward\\nraster, 3 attachments"];\n  p1 [shape=box, label="Tonemap\\ncompute"];\n}\n'
PASS_DOT = GOOD_DOT.replace("}\n", '  p2 [shape=box, label="Transparency\\nraster, 2 attachments"];\n}\n')
COMPOSITE_DOT = GOOD_DOT.replace("}\n", '  p3 [shape=box, label="Transparency composite\\ncompute"];\n}\n')
BOTH_DOT = GOOD_DOT.replace("}\n", '  p2 [shape=box, label="Transparency\\nraster"];\n  p3 [shape=box, label="Transparency composite\\ncompute"];\n}\n')
SIX_CAPTURE_OPTIONS = ["--capture-linear", "--capture-linear-frame", "--capture-linear-signal", "--capture-linear-accumulate",
                       "--export-reference", "--export-reference-frame"]

FAKE_RENDERER = """#!{python} -I
import json, os, pathlib, shutil, sys, time
here = pathlib.Path(__file__).resolve().parent
argv = sys.argv[1:]
with (here / "argv.jsonl").open("a") as record:
    record.write(json.dumps(argv) + "\\n")
case = json.loads((here / "case.json").read_text())

def after(option):
    return argv[argv.index(option) + 1] if option in argv else None

report = after("--report")
key = pathlib.Path(report).stem if report else "main"
run = dict(case.get("default", {}), **case.get("runs", {}).get(key, {}))
time.sleep(run.get("sleep", 0))
if report and run.get("report") is not None:
    pathlib.Path(report).write_text(json.dumps(run["report"]))
dot = after("--dump-graph")
if dot and run.get("dot") is not None:
    pathlib.Path(dot).write_text(run["dot"])
capture = after("--capture")
if capture and run.get("png"):
    shutil.copyfile(here / "images" / (run["png"] + ".png"), capture)
linear = after("--capture-linear")
if linear and run.get("pfm") is not None:
    pathlib.Path(linear).write_text(run["pfm"])
for line in run.get("log", []):
    print(line)
exit_line = run.get("exit_line", run.get("exit", 0))
if exit_line is not None:
    print("EXIT " + str(exit_line))
sys.stdout.flush()
if run.get("abort"):
    os.abort()
sys.exit(run.get("exit", 0))
"""


def categories(**values):
    return {name: {"count_last": count, "bytes_max": size} for name, (count, size) in values.items()}


def good_report(requests=119, present=False, cats=None, **extra):
    document = {"transparency": {"pass_present": present}, "pipelines": {"requests": requests, "measured": {"fallbackDraws": 0}},
                "memory": {"categories": cats if cats is not None else categories(textures=(4, 1000), buffers=(7, 2000))}}
    document.update(extra)
    return document


def good_run(requests=119, dot=GOOD_DOT, **over):
    run = {"report": good_report(requests), "dot": dot}
    run.update(over)
    return run


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-absence-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.new, self.base = self.tmp / "new", self.tmp / "base"
        for folder in (self.new, self.base):
            (folder / "images").mkdir(parents=True)
            (folder / "phosphor").write_text(FAKE_RENDERER.replace("{python}", sys.executable))
            os.chmod(folder / "phosphor", 0o755)
        self.out = self.tmp / "out"
        self.sponza = self.tmp / "Sponza.gltf"
        self.sponza.write_text("{}")
        self.images = {"same": shared.solid((10, 20, 30)), "other": shared.solid((10, 20, 31))}

    def run_rig(self, rig, new_case=None, base_case=None, control=None, env=None, base_exists=True):
        for folder, case in ((self.new, new_case), (self.base, base_case)):
            (folder / "case.json").write_text(json.dumps(case or {}))
            for name, data in self.images.items():
                (folder / "images" / f"{name}.png").write_bytes(data)
        environment = {"F16_BASE_BINARY": str(self.base / "phosphor") if base_exists else str(self.tmp / "missing" / "phosphor"),
                       "F16_SPONZA": str(self.sponza)}
        environment.update(env or {})
        argv = [str(self.new / "phosphor"), str(self.out), rig] + (["--control", control] if control else [])
        return self.main(argv, environment)

    def main(self, argv, environment=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr), mock.patch.dict(os.environ, environment or {}):
            code = absence.main(argv)
        self.stdout, self.stderr = stdout.getvalue(), stderr.getvalue()
        summary_path = self.out / "summary.json"
        return code, (json.loads(summary_path.read_text()) if summary_path.is_file() else None)

    def records(self, folder):
        path = folder / "argv.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []

    def fresh(self):
        shutil.rmtree(self.out, ignore_errors=True)
        for folder in (self.new, self.base):
            (folder / "argv.jsonl").unlink(missing_ok=True)

    def assert_verdict(self, code, summary, expected, text=None):
        self.assertEqual(code, expected, summary and summary.get("reasons"))
        self.assertEqual(summary["verdict"], expected)
        if text is not None:
            self.assertIn(text, " | ".join(summary["reasons"]))


def option_value(argv, option):
    return argv[argv.index(option) + 1]


# --- (g) structural -------------------------------------------------------------------------------------------------------------------
class Structural(Env):
    CASES = {"structural": ["sponza-d2-short", "sponza-d2"],
             "structural-exact": ["cornell-restir", "cornell-clustered-ssr", "manylights-restir", "grid-sky"],
             "structural-f15-sun": ["base-grid-sun", "specular-grid-sun"],
             "structural-f15-rt": ["specular-grid-env@rt", "transmission-thin-volume"]}

    def test_every_rig_runs_its_cases_on_both_binaries_and_is_met(self):
        for rig, names in self.CASES.items():
            with self.subTest(rig=rig):
                self.fresh()
                code, summary = self.run_rig(rig, {"default": good_run()}, {"default": good_run()})
                self.assert_verdict(code, summary, 0)
                self.assertEqual(len(self.records(self.new)), len(names))
                self.assertEqual(len(self.records(self.base)), len(names))
                reports = sorted(pathlib.Path(option_value(r, "--report")).name for r in self.records(self.new))
                self.assertEqual(reports, sorted(f"{name}-new.json" for name in names))

    def test_the_sponza_case_is_the_d2_scene_with_eight_frames(self):
        self.run_rig("structural", {"default": good_run()}, {"default": good_run()})
        short = next(r for r in self.records(self.new) if option_value(r, "--report").endswith("sponza-d2-short-new.json"))
        self.assertEqual(option_value(short, "--scene"), str(self.sponza))
        self.assertEqual((option_value(short, "--frames"), option_value(short, "--warmup")), ("8", "0"))
        self.assertEqual(option_value(short, "--dump-graph"), str(self.out / "sponza-d2-short-new.dot"))
        self.assertEqual(option_value(short, "--resolution"), "1920x1080")
        exact = next(r for r in self.records(self.base) if option_value(r, "--report").endswith("sponza-d2-base.json"))
        self.assertEqual(option_value(exact, "--scene"), str(self.sponza))
        self.assertEqual(option_value(exact, "--resolution"), "1280x720")
        self.assertEqual(option_value(exact, "--frames"), "1")
        self.assertIn("--offscreen", exact)

    def test_the_capture_options_of_the_f15_commands_are_removed(self):
        self.run_rig("structural-f15-rt", {"default": good_run()}, {"default": good_run()})
        for folder in (self.new, self.base):
            for argv in self.records(folder):
                for option in SIX_CAPTURE_OPTIONS:
                    self.assertNotIn(option, argv)
                self.assertFalse([t for t in argv if t.endswith("engine.pfm") or t.endswith("/snapshot")], argv)
                self.assertTrue(option_value(argv, "--report").startswith(str(self.out)))
                self.assertEqual(argv.count("--report"), 1)

    def test_each_defect_fails_the_gate(self):
        defects = {"composite in the dump": good_run(dot=COMPOSITE_DOT), "pass in the dump": good_run(dot=PASS_DOT),
                   "pass_present true": good_run(report=good_report(present=True)), "requests differ": good_run(requests=120)}
        for name, new_run in defects.items():
            with self.subTest(defect=name):
                self.fresh()
                code, summary = self.run_rig("structural", {"default": new_run}, {"default": good_run()})
                self.assert_verdict(code, summary, 1)

    def test_invalid_runs_exit_three(self):
        no_object = good_run()
        no_object["report"] = {"pipelines": {"requests": 119}}
        no_requests = good_run()
        no_requests["report"] = {"transparency": {"pass_present": False}}
        no_dot = good_run()
        no_dot["dot"] = None
        no_report = good_run()
        no_report["report"] = None
        cases = {"new: missing transparency object": ({"default": no_object}, {"default": good_run()}),
                 "new: missing requests": ({"default": no_requests}, {"default": good_run()}),
                 "new: missing dump": ({"default": no_dot}, {"default": good_run()}),
                 "new: missing report": ({"default": no_report}, {"default": good_run()}),
                 "base crashes": ({"default": good_run()}, {"default": good_run(abort=True)}),
                 "base exits 1": ({"default": good_run()}, {"default": good_run(exit=1, exit_line=1)}),
                 "new: no EXIT line": ({"default": good_run(exit_line=None)}, {"default": good_run()}),
                 "new: wrong EXIT": ({"default": good_run(exit_line=2)}, {"default": good_run()})}
        for name, (new_case, base_case) in cases.items():
            with self.subTest(case=name):
                self.fresh()
                code, summary = self.run_rig("structural", new_case, base_case)
                self.assert_verdict(code, summary, 3)

    def test_a_missing_base_binary_or_sponza_is_invalid(self):
        code, summary = self.run_rig("structural", {"default": good_run()}, {"default": good_run()}, base_exists=False)
        self.assert_verdict(code, summary, 3, "base")
        self.fresh()
        code, summary = self.run_rig("structural", {"default": good_run()}, {"default": good_run()}, env={"F16_SPONZA": str(self.tmp / "no.gltf")})
        self.assert_verdict(code, summary, 3, "Sponza")

    def test_a_timeout_is_invalid(self):
        with mock.patch.object(absence, "RUN_TIMEOUT_SECONDS", 1):
            code, summary = self.run_rig("structural", {"default": good_run(sleep=6)}, {"default": good_run()})
        self.assert_verdict(code, summary, 3, "timed out")

    def test_an_exhausted_budget_is_invalid(self):
        with mock.patch.object(absence, "BUDGET_SECONDS", 0):
            code, summary = self.run_rig("structural", {"default": good_run()}, {"default": good_run()})
        self.assert_verdict(code, summary, 3, "budget")
        self.assertEqual(self.records(self.new), [])

    def test_runs_that_exceed_the_budget_are_invalid(self):
        with mock.patch.object(absence, "BUDGET_SECONDS", 1):
            code, summary = self.run_rig("structural", {"default": good_run(sleep=3)}, {"default": good_run()})
        self.assert_verdict(code, summary, 3)

    def test_the_always_present_control(self):
        control = good_run(requests=122, dot=BOTH_DOT, report=good_report(requests=122, present=True), pfm="PFM-1")
        plain = good_run(requests=119, pfm="PFM-1")
        code, summary = self.run_rig("structural", {"runs": {"control": control, "plain": plain}}, control="always-present")
        self.assert_verdict(code, summary, 1)
        self.assertEqual(summary["published"]["requests_difference"], 3)
        argv = next(r for r in self.records(self.new) if option_value(r, "--report").endswith("control.json"))
        index = argv.index("--capture-linear")
        self.assertEqual(argv[index:index + 6], ["--capture-linear", str(self.out / "control.pfm"), "--capture-linear-frame", "127",
                                                 "--capture-linear-signal", "hdr"])
        self.assertEqual(option_value(argv, "--debug-transparency-corrupt"), "always-present")
        self.assertEqual(option_value(argv, "--material-scenario"), "base-grid-sun")
        plain_argv = next(r for r in self.records(self.new) if option_value(r, "--report").endswith("plain.json"))
        self.assertNotIn("--debug-transparency-corrupt", plain_argv)
        self.assertEqual(option_value(plain_argv, "--capture-linear"), str(self.out / "plain.pfm"))
        self.assertEqual(len(self.records(self.new)), 2)
        # the control passes (exit 0) when the requests are equal: it does not discriminate
        self.fresh()
        flat = good_run(requests=119, dot=BOTH_DOT, report=good_report(requests=119, present=True), pfm="PFM-1")
        code, summary = self.run_rig("structural", {"runs": {"control": flat, "plain": plain}}, control="always-present")
        self.assert_verdict(code, summary, 0)
        # a dump with one pass only, or pass_present false, does not fail the gate either
        self.fresh()
        single = good_run(requests=122, dot=PASS_DOT, report=good_report(requests=122, present=True), pfm="PFM-1")
        code, summary = self.run_rig("structural", {"runs": {"control": single, "plain": plain}}, control="always-present")
        self.assert_verdict(code, summary, 0)

    def test_the_control_is_invalid_when_the_pfms_differ_or_a_run_crashes(self):
        control = good_run(requests=122, dot=BOTH_DOT, report=good_report(requests=122, present=True), pfm="PFM-1")
        code, summary = self.run_rig("structural", {"runs": {"control": control, "plain": good_run(pfm="PFM-2")}}, control="always-present")
        self.assert_verdict(code, summary, 3)
        self.fresh()
        code, summary = self.run_rig("structural", {"runs": {"control": dict(control, abort=True), "plain": good_run(pfm="PFM-1")}},
                                     control="always-present")
        self.assert_verdict(code, summary, 3)
        self.fresh()
        missing = dict(control)
        missing["pfm"] = None
        code, summary = self.run_rig("structural", {"runs": {"control": missing, "plain": good_run(pfm="PFM-1")}}, control="always-present")
        self.assert_verdict(code, summary, 3)


# --- (h) allocation ---------------------------------------------------------------------------------------------------------------------
class Allocation(Env):
    def test_equal_categories_are_met(self):
        code, summary = self.run_rig("allocation", {"default": good_run()})
        self.assert_verdict(code, summary, 0)
        argvs = self.records(self.new)
        self.assertEqual(len(argvs), 4)
        off = [a for a in argvs if "--transparency" in a]
        self.assertEqual(len(off), 2)
        self.assertTrue(all(option_value(a, "--transparency") == "off" for a in off))
        self.assertEqual(sorted(pathlib.Path(option_value(a, "--report")).name for a in argvs),
                         ["base-grid-sun-off.json", "base-grid-sun-on.json", "sponza-d2-short-off.json", "sponza-d2-short-on.json"])
        self.assertEqual(self.records(self.base), [])

    def test_a_differing_category_fails(self):
        changed = good_run(report=good_report(cats=categories(textures=(5, 1000), buffers=(7, 2000))))
        code, summary = self.run_rig("allocation", {"runs": {"base-grid-sun-on": changed}, "default": good_run()})
        self.assert_verdict(code, summary, 1, "textures")
        self.fresh()
        bytes_changed = good_run(report=good_report(cats=categories(textures=(4, 1001), buffers=(7, 2000))))
        code, summary = self.run_rig("allocation", {"runs": {"sponza-d2-short-off": bytes_changed}, "default": good_run()})
        self.assert_verdict(code, summary, 1)
        self.fresh()
        extra = good_run(report=good_report(cats=categories(textures=(4, 1000), buffers=(7, 2000), extra=(1, 8))))
        code, summary = self.run_rig("allocation", {"runs": {"base-grid-sun-on": extra}, "default": good_run()})
        self.assert_verdict(code, summary, 1, "extra")

    def test_a_missing_categories_object_is_invalid(self):
        broken = good_run()
        broken["report"] = {"transparency": {"pass_present": False}}
        code, summary = self.run_rig("allocation", {"runs": {"base-grid-sun-on": broken}, "default": good_run()})
        self.assert_verdict(code, summary, 3)

    def test_the_always_present_control(self):
        differing = good_run(report=good_report(cats=categories(textures=(4, 1000), buffers=(7, 2000), accumulation=(1, 4096))))
        code, summary = self.run_rig("allocation", {"runs": {"control": differing, "transparency-off": good_run()}}, control="always-present")
        self.assert_verdict(code, summary, 1)
        control = next(r for r in self.records(self.new) if option_value(r, "--report").endswith("control.json"))
        self.assertEqual(option_value(control, "--debug-transparency-corrupt"), "always-present")
        self.assertEqual(option_value(control, "--material-scenario"), "base-grid-sun")
        off = next(r for r in self.records(self.new) if option_value(r, "--report").endswith("transparency-off.json"))
        self.assertEqual(option_value(off, "--transparency"), "off")
        self.fresh()
        code, summary = self.run_rig("allocation", {"default": good_run()}, control="always-present")
        self.assert_verdict(code, summary, 0)


# --- backdrop and tiny-quad ------------------------------------------------------------------------------------------------------------
class Backdrop(Env):
    def test_met_when_the_pngs_are_equal_and_no_pass_is_listed(self):
        case = {"default": good_run(png="same")}
        code, summary = self.run_rig("backdrop", case)
        self.assert_verdict(code, summary, 0)
        argvs = self.records(self.new)
        self.assertEqual(len(argvs), 2)
        self.assertEqual(self.records(self.base), [])
        on = next(a for a in argvs if option_value(a, "--report").endswith("backdrop-on.json"))
        off = next(a for a in argvs if option_value(a, "--report").endswith("backdrop-off.json"))
        self.assertEqual(option_value(on, "--material-scenario"), "oit-backdrop")
        self.assertEqual(option_value(on, "--capture"), str(self.out / "on.png"))
        self.assertNotIn("--transparency", on)
        self.assertEqual(option_value(off, "--transparency"), "off")
        self.assertEqual(option_value(off, "--capture"), str(self.out / "off.png"))
        self.assertEqual(option_value(on, "--resolution"), "1280x720")

    def test_each_defect_fails_the_gate(self):
        code, summary = self.run_rig("backdrop", {"runs": {"backdrop-on": good_run(png="same"), "backdrop-off": good_run(png="other")}})
        self.assert_verdict(code, summary, 1)
        self.fresh()
        code, summary = self.run_rig("backdrop", {"runs": {"backdrop-on": good_run(png="same", dot=PASS_DOT),
                                                          "backdrop-off": good_run(png="same")}})
        self.assert_verdict(code, summary, 1)
        self.fresh()
        code, summary = self.run_rig("backdrop", {"runs": {"backdrop-on": good_run(png="same"),
                                                          "backdrop-off": good_run(png="same", dot=COMPOSITE_DOT)}})
        self.assert_verdict(code, summary, 1)

    def test_a_missing_png_is_invalid(self):
        code, summary = self.run_rig("backdrop", {"runs": {"backdrop-on": good_run(png="same"), "backdrop-off": good_run()}})
        self.assert_verdict(code, summary, 3)


class TinyQuadMemory(Env):
    def pair(self, delta, quad_dot=BOTH_DOT, bg_dot=GOOD_DOT):
        bg = categories(textures=(4, 100), buffers=(7, 50))
        half = delta // 2
        quad = categories(textures=(4, 100 + half), buffers=(7, 50 + delta - half))
        return {"runs": {"tiny-quad": good_run(report=good_report(cats=quad), dot=quad_dot),
                         "tiny-quad-bg": good_run(report=good_report(cats=bg), dot=bg_dot)}}

    def test_the_budget_is_twenty_mib(self):
        code, summary = self.run_rig("tiny-quad-memory", self.pair(20 * MIB))
        self.assert_verdict(code, summary, 0)
        self.assertEqual(summary["published"]["bytes_max_delta"], 20 * MIB)
        self.fresh()
        code, summary = self.run_rig("tiny-quad-memory", self.pair(20 * MIB + 1))
        self.assert_verdict(code, summary, 1)
        self.assertEqual(summary["published"]["bytes_max_delta"], 20 * MIB + 1)

    def test_the_passes_must_be_present_with_the_quad_and_absent_without(self):
        code, summary = self.run_rig("tiny-quad-memory", self.pair(1, quad_dot=PASS_DOT))
        self.assert_verdict(code, summary, 1)
        self.fresh()
        code, summary = self.run_rig("tiny-quad-memory", self.pair(1, bg_dot=BOTH_DOT))
        self.assert_verdict(code, summary, 1)

    def test_argv(self):
        self.run_rig("tiny-quad-memory", self.pair(1))
        argvs = self.records(self.new)
        self.assertEqual(len(argvs), 2)
        scenarios = sorted(option_value(a, "--material-scenario") for a in argvs)
        self.assertEqual(scenarios, ["tiny-quad", "tiny-quad/bg=1"])
        for argv in argvs:
            self.assertEqual((option_value(argv, "--frames"), option_value(argv, "--warmup"), option_value(argv, "--resolution")),
                             ("8", "0", "1920x1080"))
            self.assertIn("--pipeline-sync", argv)

    def test_the_band_scene_arguments_file(self):
        path = REPO / "tools" / "testdata" / "f16_tiny_quad_scene_args.txt"
        # --offscreen (closure round, directive R27): a windowed band run is paced by the display and loads WindowServer (24.22.a8 VOID x3)
        expected = ("--scene procedural --bench 2 --render-path visibility --geometry-path mesh --resolution 1920x1080 --fixed-timestep "
                    "--lighting-seed 1 --offscreen --no-ui --no-vsync --frames 256 --warmup 128 --gpu-timing-serial").split()
        self.assertEqual(path.read_text().split("\n")[:-1], expected)


# --- the CPU-only F13 / F14 mode ----------------------------------------------------------------------------------------------------------
class F13F14(Env):
    CASES = ("mirror-ssr", "probe-box-t0", "fog-homogeneous-oracle", "fog-slicing", "atmo-night")

    def write(self, root, case, document):
        folder = root / case
        folder.mkdir(parents=True, exist_ok=True)
        if document is not None:
            (folder / "renderer.json").write_text(json.dumps(document))

    def populate(self, requests_new=119, requests_base=119, present=False, skip=None):
        new, base = self.tmp / "f13-new", self.tmp / "f13-base"
        for case in self.CASES:
            self.write(new, case, {"transparency": {"pass_present": present}, "pipelines": {"requests": requests_new}})
            self.write(base, case, {"pipelines": {"requests": requests_base}})
        return new, base

    def run_mode(self, new, base):
        return self.main(["--f13-f14", str(new), str(base), str(self.out)])

    def test_met(self):
        new, base = self.populate()
        code, summary = self.run_mode(new, base)
        self.assert_verdict(code, summary, 0)
        self.assertEqual(sorted(summary["published"]["cases"]), sorted(self.CASES))

    def test_a_present_pass_or_a_request_difference_fails(self):
        new, base = self.populate(present=True)
        code, summary = self.run_mode(new, base)
        self.assert_verdict(code, summary, 1)
        new, base = self.populate(requests_new=120)
        code, summary = self.run_mode(new, base)
        self.assert_verdict(code, summary, 1, "requests")

    def test_a_missing_case_or_object_is_invalid(self):
        new, base = self.populate()
        (new / "fog-slicing" / "renderer.json").unlink()
        code, summary = self.run_mode(new, base)
        self.assert_verdict(code, summary, 3)
        new, base = self.populate()
        (base / "atmo-night" / "renderer.json").unlink()
        code, summary = self.run_mode(new, base)
        self.assert_verdict(code, summary, 3)
        new, base = self.populate()
        self.write(new, "mirror-ssr", {"pipelines": {"requests": 119}})
        code, summary = self.run_mode(new, base)
        self.assert_verdict(code, summary, 3)


class Usage(Env):
    def test_usage_errors_exit_two(self):
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(absence.main([str(self.new / "phosphor"), str(self.out), "nope"]), 2)
            self.assertEqual(absence.main([str(self.new / "phosphor"), str(self.out), "structural", "--control", "box"]), 2)
            self.assertEqual(absence.main([str(self.new / "phosphor"), str(self.out), "backdrop", "--control", "always-present"]), 2)
            self.assertEqual(absence.main(["--f13-f14", "a", "b"]), 2)

    def test_a_crash_of_the_backend_is_an_invalid_run_with_a_summary(self):
        with mock.patch.object(absence, "judge_backdrop", side_effect=RuntimeError("boom")):
            code, summary = self.run_rig("backdrop", {"default": good_run(png="same")})
        self.assert_verdict(code, summary, 3, "boom")


if __name__ == "__main__":
    unittest.main()
