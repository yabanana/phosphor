#!/usr/bin/env python3
"""F16 ticket 12 (runner side, brief 12b): tests of tools/f16_keys/12.py, the module that activates PR-1 (`oit-partial-render`,
tools/f16_keys/04.py) and adds the captures and the acceptance keys of the partial-render fixture at the 4 M-triangle cap (no GPU
process: the registry, the plan mode and synthetic captures in temporary folders).

Every expected value below is typed from the ticket, from brief 12's report ("Frozen for brief 12b"), from the geometry of the synthetic
scenes or from brief 12b, never produced by the code under test.

Run offline (also `ctest -R f16_keys_12_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_12.py [Class ...]
"""
from __future__ import annotations

import ast
import builtins
import contextlib
import importlib.util
import io
import json
import pathlib
import re
import shutil
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import numpy as np  # noqa: E402
import f16_check  # noqa: E402
import f16_reference as ref  # noqa: E402
import test_f16_reference as reftests  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
BIN = "/b/phosphor"
UV = "uv run --offline"
BURST_T = ("--meshlet-cull", "frustum", "--debug-oit-burst")

OWN = ["oit-partial-render@cap", "oit-partial-render/bursts=0", "oit-partial-render/bg=1", "oit-partial-render/no-far=1",
       "oit-partial-render/over=1", "oit-partial-render/over=1@counts-apple9", "oit-partial-render@n0",
       "oit-partial-render/over=1@capped", "oit-partial-render@ovf", "oit-partial-render/over=1@ovf",
       "oit-partial-render/over=1@meshlets"]
ACTIVE = ["oit-partial-render", "oit-partial-render/over=1@counts-apple9", "oit-partial-render@n0", "oit-partial-render/over=1@capped",
          "oit-partial-render@ovf", "oit-partial-render/over=1@ovf", "oit-partial-render/over=1@meshlets"]
SUPPORT = ["oit-partial-render@cap", "oit-partial-render/bursts=0", "oit-partial-render/bg=1", "oit-partial-render/no-far=1",
           "oit-partial-render/over=1"]

CAP, N0, BG_KEY, NOFAR_KEY, OVER = SUPPORT
APPLE9 = "oit-partial-render/over=1@counts-apple9"
SELF_CHECK = "oit-partial-render/over=1@meshlets"

GOOD_LOG = ("[INFO] [2026-11-27 12:00:00] /x/src/platform/metal/pipeline_cache.cpp:261: Pipeline Transparency burst: imageblock "
            "sample length declared 56, reported 56\nEXIT 0\n")
WARN_LINE = ("[WARN] [2026-11-27 12:00:00] /x/src/platform/metal/mesh_renderer_transparent.cpp:210: Transparent order kernel "
             "transparent_order_prefix runs at most 896 threads per threadgroup, needs 1024: the transparent list stays off, blended "
             "instances stay in the opaque list (F16 ticket 11)\n")
NOT_SERVED_LINE = "[WARN] Transparency: overflow skip not served (fallback)\n"

BG = (0.75, 0.75, 0.75)
AT = (1.09375, 0.84375, 1.125)
NOFAR = (0.625, 0.9375, 1.3125)
ULP_RED = float(np.nextafter(np.float32(1.09375), np.float32(2)))
AT_ULP = (ULP_RED, AT[1], AT[2])

ROW_CAP = (4194304, 0, 0)
ROW_N0 = (4, 0, 0)
ROW_BG = (0, 0, 0)
ROW_NOFAR = (4194302, 0, 0)
ROW_OVER = (4194302, 1048577, 2)
PIXELS = 3072  # 64 x 48

# short name -> (key, image, counter row, capped_frames_total)
DEFAULTS = {"cap": (CAP, AT, ROW_CAP, 0), "n0": (N0, AT, ROW_N0, 0), "bg": (BG_KEY, BG, ROW_BG, 0),
            "nofar": (NOFAR_KEY, NOFAR, ROW_NOFAR, 0), "over": (OVER, NOFAR, ROW_OVER, 8)}


def sanitize(name):
    return re.sub(r"[/:=]", "_", name)


def literal(scene, folder, *, before_capture=(), export=True):
    """The capture command of the ticket for a bench-2 scene, typed out; `before_capture` = options the key adds (after --transparency)."""
    argv = [BIN, "--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "8",
            "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync"]
    argv += ["--transparency", "on", *before_capture, "--capture-linear", f"{folder}/engine.pfm", "--capture-linear-frame", "7",
             "--capture-linear-signal", "hdr"]
    if export:
        argv += ["--export-reference", f"{folder}/snapshot", "--export-reference-frame", "7"]
    argv += ["--report", f"{folder}/report.json"]
    return argv


def load_module_12(path=None):
    spec = importlib.util.spec_from_file_location("f16_keys_12_under_test", path or KEYS_DIR / "12.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def active_gates(registry):
    return {gate for gate, row in f16_check.gate_table(registry).items() if row["active"]}


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-12-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.registry = f16_check.load_registry()
        self.counter = 0

    def fresh(self):
        self.counter += 1
        return self.tmp / f"out{self.counter}"

    def keys_folder(self, include_12):
        self.counter += 1
        folder = self.tmp / f"keys{self.counter}"
        folder.mkdir()
        for path in sorted(KEYS_DIR.glob("*.py")):
            if path.name != "12.py" or include_12:
                shutil.copy(path, folder / path.name)
        return folder

    def plan(self, *keys):
        """Plan mode of the runner on the real registry; returns (exit code, stdout lines, plan.json, resolved out folder)."""
        out = self.fresh()
        argv = ["--out", str(out), "--binary", BIN]
        for key in keys:
            argv += ["--only", key]
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = f16_check.main(argv)
            except SystemExit as exit_:
                code = exit_.code
        self.stderr = stderr.getvalue()
        document = json.loads((out / "plan.json").read_text()) if (out / "plan.json").is_file() else None
        return code, stdout.getvalue().splitlines(), document, out.resolve()


class Registry(Env):
    def test_a_the_keys_are_activated_by_module_12(self):
        for name in ACTIVE:
            self.assertIn(name, self.registry.activated, name)
            self.assertEqual(self.registry.keys[name]["owner"], "12", name)
            self.assertEqual(f16_check.key_state(self.registry, name), "active", name)
        for name in OWN:
            self.assertEqual(self.registry.keys[name]["module"], "12", name)
            self.assertEqual(self.registry.keys[name]["owner"], "12", name)
            self.assertEqual(f16_check._numbers(self.registry.keys[name]), [], name)
        self.assertEqual(self.registry.keys["oit-partial-render"]["module"], "04")
        for name in SUPPORT:
            self.assertEqual(f16_check.key_state(self.registry, name), "support", name)
        for kind in ("pr-exact", "pr-n0", "pr-capped", "pr-capped-apple9", "pr-ovf-pair", "oit-order-self-check"):
            self.assertIn(kind, self.registry.kinds)
        self.assertEqual(self.registry.keys[SELF_CHECK]["kind"], "oit-order-self-check")
        for name in (CAP, N0, BG_KEY, NOFAR_KEY, OVER, APPLE9):
            self.assertIs(self.registry.keys[name]["preset_dependent"], False, name)
        for name in ("oit-partial-render@n0", "oit-partial-render/over=1@capped", "oit-partial-render@ovf",
                     "oit-partial-render/over=1@ovf", SELF_CHECK):
            self.assertNotIn("preset_dependent", self.registry.keys[name], name)
        owned = {n for n, s in self.registry.keys.items() if s["owner"] == "12"}
        self.assertEqual(owned, set(OWN) | {"oit-partial-render"})

    def test_a_the_gate_table_shows_pr_1_active_with_its_one_key(self):
        self.assertEqual(f16_check.gate_table(self.registry)["PR-1"], {"keys": ["oit-partial-render"], "active": True})

    def test_b_the_activation_comes_from_this_module(self):
        without = f16_check.load_registry(self.keys_folder(include_12=False))
        self.assertNotIn("PR-1", active_gates(without))
        self.assertEqual(f16_check.key_state(without, "oit-partial-render"), "pending")
        with self.assertRaises(f16_check.RegistryError):
            f16_check.select(without, ["oit-partial-render@n0"])
        with_module = f16_check.load_registry(self.keys_folder(include_12=True))
        self.assertEqual(active_gates(with_module), active_gates(self.registry))

    def test_c_a_module_named_12b_may_not_activate_keys_owned_by_twelve(self):
        folder = self.tmp / "keys-owner"
        folder.mkdir()
        for name in ("04.py", "05.py", "11.py"):
            shutil.copy(KEYS_DIR / name, folder / name)
        (folder / "12b.py").write_text((KEYS_DIR / "12.py").read_text())
        with self.assertRaises(f16_check.RegistryError) as caught:
            f16_check.load_registry(folder)
        self.assertIn("owned by ticket 12", str(caught.exception))


class PlanMode(Env):
    def test_d_pr_1_is_active_and_has_no_capture_of_its_own(self):
        code, lines, document, out = self.plan("oit-partial-render")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# oit-partial-render: active (ticket 12, gate PR-1)", lines)
        self.assertNotIn("capture", document["plan"]["oit-partial-render"])

    def test_d_the_support_captures_are_planned_as_typed(self):
        expected = {CAP: ("oit-partial-render", BURST_T, False), N0: ("oit-partial-render/bursts=0", BURST_T, True),
                    BG_KEY: ("oit-partial-render/bg=1", BURST_T, True), NOFAR_KEY: ("oit-partial-render/no-far=1", BURST_T, False),
                    OVER: ("oit-partial-render/over=1", BURST_T, False)}
        for key, (scene, before, export) in expected.items():
            code, lines, document, out = self.plan(key)
            self.assertEqual(code, 0, self.stderr)
            self.assertIn(f"# {key}: support (ticket 12, gate None)", lines)
            folder = out / sanitize(key)
            self.assertEqual(document["plan"][key]["capture"], literal(scene, folder, before_capture=before, export=export), key)

    def test_d_the_forced_apple9_counts_run_without_the_burst_pipeline(self):
        code, lines, document, out = self.plan(APPLE9)
        self.assertEqual(code, 0, self.stderr)
        self.assertIn(f"# {APPLE9}: active (ticket 12, gate None)", lines)
        folder = out / sanitize(APPLE9)
        expected = literal("oit-partial-render/over=1", folder, before_capture=("--meshlet-cull", "frustum", "--force-family", "apple9"),
                           export=False)
        self.assertEqual(document["plan"][APPLE9]["capture"], expected)
        self.assertNotIn("--debug-oit-burst", document["plan"][APPLE9]["capture"])
        self.assertIn("capture", document["plan"][OVER])

    def test_d_n0_plans_its_four_needs(self):
        code, lines, document, out = self.plan("oit-partial-render@n0")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# oit-partial-render@n0: active (ticket 12, gate None)", lines)
        self.assertNotIn("capture", document["plan"]["oit-partial-render@n0"])
        for key in (CAP, N0, BG_KEY, NOFAR_KEY):
            self.assertIn("capture", document["plan"][key], key)

    def test_d_the_keys_without_a_capture_of_their_own(self):
        for key in ("oit-partial-render/over=1@capped", "oit-partial-render@ovf", "oit-partial-render/over=1@ovf", SELF_CHECK):
            code, lines, document, out = self.plan(key)
            self.assertEqual(code, 0, self.stderr)
            self.assertIn(f"# {key}: active (ticket 12, gate None)", lines)
            self.assertNotIn("capture", document["plan"][key], key)


class ModuleText(unittest.TestCase):
    def test_e_eleven_key_lines_and_stdlib_imports(self):
        text = (KEYS_DIR / "12.py").read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 11)
        for line in lines:
            self.assertLess(line.index('"kind"'), line.index('"scene"'), line)
        # the regex of tests/test_transparency_validation.cpp:752, re-typed
        pattern = re.compile(r'^\s*"([^"]+)": \{.*"kind": "([a-z0-9-]+)".*"scene": (None|"([^"]*)")', re.M)
        matches = pattern.findall(block)
        self.assertEqual(len(matches), 11)
        self.assertEqual(sum(1 for m in matches if m[3]), 6)
        imported = set()
        for node in ast.parse(text).body:
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module)
        self.assertEqual(imported, {"json", "pathlib", "re", "sys"})

    def test_e_the_self_check_spec(self):
        spec = f16_check.load_registry().keys[SELF_CHECK]["self_check"]
        self.assertEqual(spec["args"], [
            "--scene", "procedural", "--bench", "2", "--material-scenario", "oit-partial-render/over=1", "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "8",
            "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--transparency", "on",
            "--meshlet-cull", "frustum", "--debug-oit-burst", "--debug-meshlets", "1"])
        self.assertEqual(spec["line"], "MESHLETS checks")
        self.assertEqual(spec["control_args"], {"id": ["--debug-meshlets-corrupt", "id"]})


class SelfCheck(Env):
    FRAME = ("MESHLETS frame {i} | history valid (generation 1, last reset: none) | candidates 0 | transparent 7 | ambiguous A 0 B 0 | "
             "occluded B 0 | PASS")
    SUMMARY = "MESHLETS checks 8 | failures 0 | PASS"
    CONTROL_BAD = ("MESHLETS frame 0 | history invalid (generation 0, last reset: none) | candidates 6 | transparent 7 | ambiguous A 0 B 0 | "
                   "occluded B 0 | FAIL | candidates: entry 0 GPU {1,0} CPU {0,0}; transparent: entry 0 GPU {5,1} CPU {5,0}; "
                   "\nMESHLETS checks 8 | failures 8 | FAIL\n")

    def folder(self, last_without_transparent=False):
        folder = f16_check.key_dir(self.fresh(), SELF_CHECK)
        (folder / "control-id").mkdir(parents=True)
        lines = [self.FRAME.format(i=i) for i in range(8)]
        if last_without_transparent:
            lines[-1] = lines[-1].replace(" | transparent 7", "")
        (folder / "engine.log").write_text("\n".join(lines + [self.SUMMARY]) + "\n")
        (folder / "control-id" / "engine.log").write_text(self.CONTROL_BAD)
        (folder / "script-result.json").write_text(json.dumps({"exit": 0, "controls": {"id": 1}}))
        return folder

    def evaluate(self, folder):
        return self.registry.kinds["oit-order-self-check"](None, SELF_CHECK, self.registry.keys[SELF_CHECK], folder)

    def test_e_the_kind_judges_the_gate_run_and_the_control(self):
        result = self.evaluate(self.folder())
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["controls"]["id"]["fails_gate"])

    def test_e_a_frame_line_without_the_transparent_field_fails(self):
        result = self.evaluate(self.folder(last_without_transparent=True))
        self.assertFalse(result["pass"])


class Evaluators(Env):
    def setUp(self):
        super().setUp()
        self.mod = load_module_12()

    # --- fixtures -----------------------------------------------------------------------------------------------------------------
    def write_capture(self, out, key, rgb, row, frames, *, suffix="", size=(64, 48), px00=None, effective="Apple10"):
        folder = f16_check.key_dir(out, key, suffix)
        folder.mkdir(parents=True, exist_ok=True)
        image = np.empty((size[1], size[0], 3), dtype=np.float32)
        image[:] = rgb
        if px00 is not None:
            image[0, 0] = px00
        reftests.write_pfm_bytes(folder / "engine.pfm", image)
        (folder / "engine.log").write_text(GOOD_LOG)
        report = {"transparency": {"pass_present": True, "deferred_draws": 0, "triangles_last": row[0], "capped_triangles": row[1],
                                   "capped_instances": row[2], "capped_frames_total": frames},
                  "meshlets": {"overflow_frames": 0}, "hardware": {"effective_capabilities": effective}}
        (folder / "report.json").write_text(json.dumps(report))
        return folder

    def snapshot(self, out, lit_near=False):
        scene = reftests.Scene(reftests.SMALL)
        scene.rect(reftests.blended((2.0, 0.5, 0.25), 0.5), 0, 0, 64, 48, 4.0)  # P_far
        near = reftests.material((0.0, 0.0, 0.0, 0.25), (0.25, 1.5, 3.0), 17) if lit_near else reftests.blended((0.25, 1.5, 3.0), 0.25)
        scene.rect(near, 0, 0, 64, 48, 2.0)  # P_near
        scene.write(f16_check.key_dir(out, N0) / "snapshot")

    def fixture(self, *, suffix="", snapshot=True, lit_near=False, **changes):
        """The five captures (+ the /bursts=0 snapshot) in a fresh out folder; `changes` = {short name: write_capture overrides}."""
        out = self.fresh()
        for short, (key, rgb, row, frames) in DEFAULTS.items():
            args = {"rgb": rgb, "row": row, "frames": frames}
            args.update(changes.get(short, {}))
            self.write_capture(out, key, args.pop("rgb"), args.pop("row"), args.pop("frames"), suffix=suffix, **args)
        if snapshot:
            self.snapshot(out, lit_near)
        return out

    def edit_report(self, out, key, edit, suffix=""):
        path = f16_check.key_dir(out, key, suffix) / "report.json"
        data = json.loads(path.read_text())
        edit(data)
        path.write_text(json.dumps(data))

    def set_log(self, out, key, text, suffix=""):
        (f16_check.key_dir(out, key, suffix) / "engine.log").write_text(text)

    def drop(self, out, key, name, suffix=""):
        target = f16_check.key_dir(out, key, suffix) / name
        shutil.rmtree(target) if target.is_dir() else target.unlink()

    def evaluate(self, kind, key, out, context=None, suffix=""):
        spec = self.registry.keys[key]
        return getattr(self.mod, kind)(context, key, spec, f16_check.key_dir(out, key, suffix))

    def check_failures(self, kind, key, cases, empty_controls=False):
        for label, build, needle in cases:
            with self.subTest(label):
                result = self.evaluate(kind, key, build())
                self.assertFalse(result["pass"], result)
                self.assertIn(needle, result["reason"])
                if empty_controls:
                    self.assertEqual(result["controls"], {})

    @staticmethod
    def blocked(result, control):
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        return f16_check.verdict([entry], "green") == ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3) and not result["controls"][control]["fails_gate"]

    # --- (f) pr-exact ---------------------------------------------------------------------------------------------------------------
    def exact(self, out):
        return self.evaluate("evaluate_pr_exact", "oit-partial-render", out)

    def test_f_the_good_fixture_passes_pr_1_and_the_control_differs_on_every_pixel(self):
        out = self.fixture()
        result = self.exact(out)
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["pair"]["equal"])
        self.assertEqual(result["pair"]["differing_pixels"], 0)
        self.assertEqual(result["pair"]["pixels"], PIXELS)
        self.assertTrue(result["pair"]["files_identical"])
        self.assertEqual(result["controls"]["no-far"], {"fails_gate": True, "differing_pixels": PIXELS})
        folder = f16_check.key_dir(out, "oit-partial-render")
        self.assertTrue((folder / "evaluation.json").is_file())
        reference = folder / "reference" / "reference.pfm"
        self.assertTrue(reference.is_file())
        self.assertEqual(tuple(float(v) for v in ref.read_pfm(reference)[0, 0]), AT)

    def test_f_one_ulp_in_the_at_cap_image_fails_pr_1(self):
        result = self.exact(self.fixture(cap={"px00": AT_ULP}))
        self.assertFalse(result["pass"])
        self.assertEqual(result["pair"]["differing_pixels"], 1)
        self.assertIn("PR-1", result["reason"])

    def test_f_each_defect_fails_closed(self):
        def broken_pfm():
            out = self.fixture()
            path = f16_check.key_dir(out, CAP) / "engine.pfm"
            payload = path.read_bytes()[-PIXELS * 12:]
            path.write_bytes(b"PF\n64 48\n1.0\n" + payload)
            return out

        def drop(key, name):
            def build():
                out = self.fixture()
                self.drop(out, key, name)
                return out
            return build

        def patch(key, edit, **kw):
            def build():
                out = self.fixture(**kw)
                self.edit_report(out, key, edit)
                return out
            return build

        def log(text):
            def build():
                out = self.fixture()
                self.set_log(out, CAP, text)
                return out
            return build

        def tr(**fields):
            return lambda r: r["transparency"].update(fields)

        cases = [
            ("no cap image", drop(CAP, "engine.pfm"), "select oit-partial-render@cap"),
            ("no snapshot", drop(N0, "snapshot"), "select oit-partial-render/bursts=0"),
            ("no backdrop image", drop(BG_KEY, "engine.pfm"), "select oit-partial-render/bg=1"),
            ("no no-far log", drop(NOFAR_KEY, "engine.log"), "select oit-partial-render/no-far=1"),
            ("triangles_last", patch(CAP, tr(triangles_last=4194303)), "counters"),
            ("capped_triangles", patch(CAP, tr(capped_triangles=1)), "counters"),
            ("capped_frames_total", patch(CAP, tr(capped_frames_total=1)), "counters"),
            ("deferred_draws 1", patch(CAP, tr(deferred_draws=1)), "deferred_draws"),
            ("deferred_draws false", patch(CAP, tr(deferred_draws=False)), "deferred_draws"),
            ("pass_present false", patch(CAP, tr(pass_present=False)), "pass_present"),
            ("overflow frame", patch(CAP, lambda r: r["meshlets"].update(overflow_frames=1)), "meshlets.overflow_frames"),
            ("no burst line", log("EXIT 0\n"), "Transparency burst"),
            ("order kernel warning", log(GOOD_LOG + WARN_LINE), "1024 threads"),
            ("size mismatch", lambda: self.fixture(nofar={"size": (64, 47)}), "is 64x47"),
            ("big-endian header", broken_pfm, "little-endian"),
            ("refused reference", lambda: self.fixture(lit_near=True), "reference refused"),
        ]
        self.check_failures("evaluate_pr_exact", "oit-partial-render", [(a, b, c) for a, b, c in cases])
        for label in ("no cap image", "no snapshot", "no backdrop image", "no no-far log", "size mismatch"):
            case = next(c for c in cases if c[0] == label)
            with self.subTest("controls " + label):
                self.assertEqual(self.exact(case[1]())["controls"], {})
        refused = self.exact(self.fixture(lit_near=True))
        self.assertTrue(refused["reason"].startswith("reference refused"))

    def test_f_a_control_that_matches_on_one_pixel_blocks_the_run(self):
        result = self.exact(self.fixture(nofar={"px00": AT}))
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["controls"]["no-far"], {"fails_gate": False, "differing_pixels": PIXELS - 1})
        self.assertTrue(self.blocked(result, "no-far"))

    def test_f_a_threshold_other_than_zero_ulp_raises(self):
        path = self.tmp / "thresholds.json"
        path.write_text(json.dumps({"gates": {"pr1": {"ulp": 1}}}))
        with mock.patch.object(self.mod, "THRESHOLDS", path):
            with self.assertRaisesRegex(ValueError, "pr1.ulp"):
                self.exact(self.fixture())

    # --- (g) pr-n0 ------------------------------------------------------------------------------------------------------------------
    def n0(self, out):
        return self.evaluate("evaluate_pr_n0", "oit-partial-render@n0", out)

    def test_g_the_good_fixture_passes_the_n0_equality(self):
        result = self.n0(self.fixture())
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["at_cap_vs_n0"]["files_identical"])
        self.assertTrue(result["n0_vs_reference"]["equal"])
        self.assertTrue(result["controls"]["no-far"]["fails_gate"])

    def test_g_each_defect_fails(self):
        def drop_report():
            out = self.fixture()
            self.drop(out, N0, "report.json")
            return out

        cases = [
            ("cap one ULP off", lambda: self.fixture(cap={"px00": AT_ULP}), "/bursts=0 capture (cmp"),
            ("both one ULP off", lambda: self.fixture(cap={"px00": AT_ULP}, n0={"px00": AT_ULP}), "differs from the reference"),
            ("n0 counters", lambda: self.fixture(n0={"row": (2, 0, 0)}), "counters"),
            ("no n0 report", drop_report, "select oit-partial-render/bursts=0"),
        ]
        self.check_failures("evaluate_pr_n0", "oit-partial-render@n0", cases)

    # --- (h) pr-capped --------------------------------------------------------------------------------------------------------------
    def capped(self, out):
        return self.evaluate("evaluate_pr_capped", "oit-partial-render/over=1@capped", out)

    def test_h_the_good_fixture_passes_and_the_at_cap_control_differs_everywhere(self):
        result = self.capped(self.fixture())
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["controls"]["at-cap"], {"fails_gate": True, "differing_pixels": PIXELS})

    def test_h_each_defect_fails(self):
        def no_far_report():
            out = self.fixture()
            self.edit_report(out, NOFAR_KEY, lambda r: r["transparency"].update(capped_triangles=1))
            return out

        def no_folder():
            out = self.fixture()
            shutil.rmtree(f16_check.key_dir(out, NOFAR_KEY))
            return out

        cases = [
            ("capped_instances", lambda: self.fixture(over={"row": (4194302, 1048577, 1)}), "counters"),
            ("capped_frames_total", lambda: self.fixture(over={"frames": 7}), "counters"),
            ("capped_triangles", lambda: self.fixture(over={"row": (4194302, 1048576, 2)}), "counters"),
            ("over image = at-cap image", lambda: self.fixture(over={"rgb": AT}), "/no-far=1 capture (cmp"),
            ("no-far counters", no_far_report, "counters"),
            ("no no-far folder", no_folder, "select oit-partial-render/no-far=1"),
        ]
        self.check_failures("evaluate_pr_capped", "oit-partial-render/over=1@capped", cases)
        self.assertEqual(self.capped(no_folder())["controls"], {})

    def test_h_a_control_that_does_not_differ_blocks_the_run(self):
        result = self.capped(self.fixture(cap={"rgb": NOFAR}))
        self.assertTrue(result["pass"], result)
        self.assertFalse(result["controls"]["at-cap"]["fails_gate"])
        self.assertTrue(self.blocked(result, "at-cap"))

    # --- (i) pr-capped-apple9 -------------------------------------------------------------------------------------------------------
    def apple9_fixture(self, *, effective="Apple9", **changes):
        out = self.fixture(over=changes.pop("over", {}))
        args = {"rgb": NOFAR, "row": ROW_OVER, "frames": 8, "effective": effective}
        args.update(changes)
        self.write_capture(out, APPLE9, args.pop("rgb"), args.pop("row"), args.pop("frames"), **args)
        return out

    def apple9(self, out):
        return self.evaluate("evaluate_pr_capped_apple9", APPLE9, out)

    def test_i_the_counts_match_the_native_capture(self):
        result = self.apple9(self.apple9_fixture())
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["controls"], {})
        self.assertTrue(result["image_equals_native"])

    def test_i_each_defect_fails(self):
        def own(edit):
            def build():
                out = self.apple9_fixture()
                self.edit_report(out, APPLE9, edit)
                return out
            return build

        def own_log(text):
            def build():
                out = self.apple9_fixture()
                self.set_log(out, APPLE9, text)
                return out
            return build

        def no_native():
            out = self.apple9_fixture()
            shutil.rmtree(f16_check.key_dir(out, OVER))
            return out

        def no_own_image():
            out = self.apple9_fixture()
            self.drop(out, APPLE9, "engine.pfm")
            return out

        cases = [
            ("apple10", lambda: self.apple9_fixture(effective="Apple10"), "apple9"),
            ("native frames", lambda: self.apple9_fixture(over={"frames": 7}), "native"),
            ("warning", own_log(GOOD_LOG + WARN_LINE), "1024 threads"),
            ("overflow frame", own(lambda r: r["meshlets"].update(overflow_frames=1)), "meshlets.overflow_frames"),
            ("no native", no_native, "select oit-partial-render/over=1"),
            ("no own image", no_own_image, "select oit-partial-render/over=1@counts-apple9"),
        ]
        self.check_failures("evaluate_pr_capped_apple9", APPLE9, cases)
        self.assertEqual(self.apple9(no_own_image())["controls"], {})

    def test_i_the_image_is_published_not_judged_and_the_burst_line_is_not_required(self):
        result = self.apple9(self.apple9_fixture(px00=NOFAR_ULP()))
        self.assertTrue(result["pass"], result)
        self.assertFalse(result["image_equals_native"])
        out = self.apple9_fixture()
        self.set_log(out, APPLE9, "EXIT 0\n")
        self.assertTrue(self.apple9(out)["pass"])

    # --- (j) pr-ovf-pair ------------------------------------------------------------------------------------------------------------
    def pair_fixture(self, forced=None, plain=None):
        """The plain captures and their `@overflow` twins; `forced` / `plain` = {short name: write_capture overrides}."""
        out = self.fresh()
        for short in ("cap", "over"):
            key, rgb, row, frames = DEFAULTS[short]
            for suffix, changes in (("", plain or {}), ("@overflow", forced or {})):
                args = {"rgb": rgb, "row": row, "frames": frames}
                args.update(changes.get(short, {}))
                self.write_capture(out, key, args.pop("rgb"), args.pop("row"), args.pop("frames"), suffix=suffix, **args)
        return out

    def pair(self, out, key, context=None):
        context = {"variant": "overflow"} if context is None else context
        return self.evaluate("evaluate_pr_ovf_pair", key, out, context, suffix="@overflow")

    def test_j_the_pair_passes_for_both_rigs(self):
        out = self.pair_fixture()
        for key in ("oit-partial-render@ovf", "oit-partial-render/over=1@ovf"):
            result = self.pair(out, key)
            self.assertTrue(result["pass"], result)
            self.assertEqual(result["controls"], {})

    def test_j_each_defect_fails(self):
        def forced_edit(short, edit):
            def build():
                out = self.pair_fixture()
                self.edit_report(out, DEFAULTS[short][0], edit, suffix="@overflow")
                return out
            return build

        def plain_edit(short, edit):
            def build():
                out = self.pair_fixture()
                self.edit_report(out, DEFAULTS[short][0], edit)
                return out
            return build

        def forced_log():
            out = self.pair_fixture()
            self.set_log(out, CAP, GOOD_LOG + NOT_SERVED_LINE, suffix="@overflow")
            return out

        def no_plain():
            out = self.pair_fixture()
            shutil.rmtree(f16_check.key_dir(out, CAP))
            return out

        cap_key, over_key = "oit-partial-render@ovf", "oit-partial-render/over=1@ovf"
        self.assertIn("--variant overflow", self.pair(self.pair_fixture(), cap_key, {"variant": None})["reason"])
        self.assertFalse(self.pair(self.pair_fixture(), cap_key, {"variant": None})["pass"])
        cases = [
            ("not served", forced_log, cap_key, "overflow skip not served"),
            ("forced image off", lambda: self.pair_fixture(forced={"cap": {"px00": AT_ULP}}), cap_key, "meshlet capture"),
            ("no plain capture", no_plain, cap_key, "select oit-partial-render@cap in a run without --variant overflow"),
            ("forced over frames", forced_edit("over", lambda r: r["transparency"].update(capped_frames_total=7)), over_key, "counters"),
            ("meshlet capture overflowed", plain_edit("cap", lambda r: r["meshlets"].update(overflow_frames=1)), cap_key,
             "meshlets.overflow_frames"),
        ]
        for label, build, key, needle in cases:
            with self.subTest(label):
                result = self.pair(build(), key)
                self.assertFalse(result["pass"], result)
                self.assertIn(needle, result["reason"])

    def test_j_a_forced_run_reports_its_own_overflow_frames_without_failing_the_kind(self):
        out = self.pair_fixture()
        self.edit_report(out, CAP, lambda r: r["meshlets"].update(overflow_frames=8), suffix="@overflow")
        result = self.pair(out, "oit-partial-render@ovf")
        self.assertTrue(result["pass"], result)

    # --- (k) numpy refusal ----------------------------------------------------------------------------------------------------------
    def test_k_the_reference_names_the_uv_command_without_numpy(self):
        out = self.fixture()
        real_import = builtins.__import__

        def refuse(name, *args, **kwargs):
            if name == "numpy" or name.startswith("numpy."):
                raise ImportError("no numpy")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=refuse):
            with self.assertRaisesRegex(RuntimeError, UV):
                self.mod.build_reference(f16_check.key_dir(out, N0), f16_check.key_dir(out, BG_KEY), self.tmp / "ref")


def NOFAR_ULP():
    """NOFAR with pixel (0, 0) red one ULP up (the forced-Apple9 image, published not judged)."""
    return (float(np.nextafter(np.float32(0.625), np.float32(1))), NOFAR[1], NOFAR[2])


if __name__ == "__main__":
    unittest.main(verbosity=1)
