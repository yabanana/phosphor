#!/usr/bin/env python3
"""F16 ticket 10 (runner side, brief 10b): tests of tools/f16_keys/10.py, the module that activates the OIT-3 / OIT-4 / OIT-5 keys of
tools/f16_keys/04.py owned by ticket 10 and adds the overflow-view and counter keys (no GPU process: the registry, the plan mode and
synthetic captures in temporary folders).

Every expected value below is typed from the ticket, from the lines of tools/f16_keys/04.py, from the geometry of the synthetic scenes
(32 x 32 = 1024, 16 x 16 = 256, 64 x 48 = 3072 pixels) or from the brief, never produced by the code under test.

Run offline (also `ctest -R f16_keys_10_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_10.py [Class ...]
"""
from __future__ import annotations

import ast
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
import test_f16_reference as reftests  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
BIN = "/b/phosphor"

FROM_04 = ["oit-quads@count", "oit-absorbers", "oit-absorbers/order=sorted", "oit-absorbers/order=front", "oit-quads/order=sorted"]
OWN = ["oit-quads@overflow-view", "oit-planes-6@overflow-view", "oit-planes-8@overflow-view", "oit-planes@counters"]
NINE = FROM_04 + OWN
VIEWS = OWN[:3]
PLANES = ["oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4"]

# The quad rig of the ticket in miniature: four 32 x 32 layers and one 16 x 16 layer on top of them (count 5 on 256 pixels).
FIVE = [((8, 8, 40, 40), 3.0 + 0.5 * k) for k in range(4)] + [((16, 16, 32, 32), 5.0)]
SAME = [((16, 16, 32, 32), 3.0 + 0.5 * k) for k in range(5)]
FULL = [((0, 0, 64, 48), 3.0 + 0.5 * k) for k in range(5)]
UV = "uv run --offline"


def literal(scene, folder, *, before_capture=()):
    """The capture command of the ticket for a bench-2 scene, typed out; `before_capture` = options the key adds (after --transparency)."""
    argv = [BIN, "--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "8",
            "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync"]
    argv += ["--transparency", "on", *before_capture, "--capture-linear", f"{folder}/engine.pfm", "--capture-linear-frame", "7",
             "--capture-linear-signal", "hdr", "--export-reference", f"{folder}/snapshot", "--export-reference-frame", "7",
             "--report", f"{folder}/report.json"]
    return argv


def sanitize(name):
    return re.sub(r"[/:=]", "_", name)


def load_module_10(path=None):
    spec = importlib.util.spec_from_file_location("f16_keys_10_under_test", path or KEYS_DIR / "10.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def active_gates(registry):
    return {gate for gate, row in f16_check.gate_table(registry).items() if row["active"]}


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-10-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.registry = f16_check.load_registry()
        self.counter = 0

    def fresh(self):
        self.counter += 1
        return self.tmp / f"out{self.counter}"

    def keys_folder(self, include_10, extra=()):
        self.counter += 1
        folder = self.tmp / f"keys{self.counter}"
        folder.mkdir()
        for path in sorted(KEYS_DIR.glob("*.py")):
            if path.name != "10.py" or include_10:
                shutil.copy(path, folder / path.name)
        for source, name in extra:
            shutil.copy(source, folder / name)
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
    def test_a_the_nine_keys_are_activated_by_module_10(self):
        for name in NINE:
            self.assertIn(name, self.registry.activated, name)
            self.assertEqual(self.registry.keys[name]["owner"], "10", name)
            self.assertEqual(self.registry.keys[name]["module"], "04" if name in FROM_04 else "10", name)
            self.assertEqual(f16_check.key_state(self.registry, name), "active", name)
        self.assertIn("10", self.registry.modules)
        self.assertIn("oit-overflow-view", self.registry.kinds)
        self.assertIn("oit-counters", self.registry.kinds)
        for name in OWN:
            self.assertEqual(f16_check._numbers(self.registry.keys[name]), [], name)
        for name in VIEWS:
            self.assertIs(self.registry.keys[name]["preset_dependent"], False, name)
        self.assertNotIn("preset_dependent", self.registry.keys["oit-planes@counters"])
        owned = {n for n, s in self.registry.keys.items() if s["owner"] == "10"}
        self.assertEqual(owned, set(NINE))

    def test_b_the_gate_table_shows_oit_3_and_oit_4_active_and_oit_5_active_with_ticket_11(self):
        table = f16_check.gate_table(self.registry)
        self.assertTrue(table["OIT-3"]["active"])
        self.assertEqual(set(table["OIT-3"]["keys"]), {"oit-quads@count", "oit-quads@overflow-view"})
        self.assertTrue(table["OIT-4"]["active"])
        self.assertEqual(set(table["OIT-4"]["keys"]), {"oit-absorbers", "oit-absorbers/order=sorted", "oit-absorbers/order=front"})
        self.assertTrue(table["OIT-5"]["active"])  # F16 ticket 11 (brief 11b) activates oit-quads and adds its control
        self.assertEqual(set(table["OIT-5"]["keys"]), {"oit-quads/order=sorted", "oit-quads", "oit-quads@unsorted", "cull-mixed-overflow"})  # F16 ticket 19 (brief 19b)
        self.assertEqual(f16_check.key_state(self.registry, "oit-quads"), "active")
        self.assertEqual(self.registry.keys["oit-quads"]["owner"], "11")
        self.assertEqual(f16_check.key_state(self.registry, "oit-quads/order=sorted"), "active")

    def test_c_the_activation_comes_from_this_module_and_from_nothing_else(self):
        without = f16_check.load_registry(self.keys_folder(include_10=False))
        gates_without = active_gates(without)
        self.assertNotIn("OIT-3", gates_without)
        self.assertNotIn("OIT-4", gates_without)
        self.assertNotIn("OIT-5", gates_without)  # F16 ticket 11: oit-quads/order=sorted (owner 10) is pending without 10.py
        real = active_gates(self.registry)
        self.assertEqual(gates_without | {"OIT-3", "OIT-4", "OIT-5"}, real)
        self.assertFalse(without.activated & set(NINE))
        with self.assertRaises(f16_check.RegistryError):
            f16_check.select(without, ["oit-quads@overflow-view"])
        with_module = f16_check.load_registry(self.keys_folder(include_10=True))
        self.assertEqual(active_gates(with_module), real)

    def test_d_a_module_named_10b_may_not_activate_keys_owned_by_ten(self):
        folder = self.tmp / "keys-owner"
        folder.mkdir()
        for name in ("04.py", "05.py"):
            shutil.copy(KEYS_DIR / name, folder / name)
        shutil.copy(KEYS_DIR / "10.py", folder / "10b.py")
        with self.assertRaises(f16_check.RegistryError) as caught:
            f16_check.load_registry(folder)
        self.assertIn("owned by ticket 10", str(caught.exception))


class PlanMode(Env):
    def test_e_the_overflow_view_keys_are_planned_with_the_debug_option(self):
        for name, gate in (("oit-quads@overflow-view", "OIT-3"), ("oit-planes-6@overflow-view", None), ("oit-planes-8@overflow-view", None)):
            code, lines, document, out = self.plan(name)
            self.assertEqual(code, 0, self.stderr)
            self.assertIn(f"# {name}: active (ticket 10, gate {gate})", lines)
            scene = name.split("@")[0]
            expected = literal(scene, out / name, before_capture=("--oit-debug", "overflow"))
            self.assertEqual(document["plan"][name]["capture"], expected, name)

    def test_e_the_counters_key_has_no_capture_and_plans_its_four_needs(self):
        code, lines, document, out = self.plan("oit-planes@counters")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# oit-planes@counters: active (ticket 10, gate None)", lines)
        plan = document["plan"]
        self.assertNotIn("capture", plan["oit-planes@counters"])
        for need in PLANES:
            self.assertEqual(plan[need]["capture"], literal(need, out / need), need)

    def test_e_the_count_key_is_active_and_its_need_is_active_with_ticket_11(self):
        code, lines, document, out = self.plan("oit-quads@count")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# oit-quads@count: active (ticket 10, gate OIT-3)", lines)
        self.assertIn("# oit-quads: active (ticket 11, gate OIT-5)", lines)
        self.assertEqual(document["plan"]["oit-quads"]["state"], "active")


class ModuleText(unittest.TestCase):
    def test_f_four_key_lines_and_stdlib_imports(self):
        text = (KEYS_DIR / "10.py").read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 4)
        for line in lines:
            self.assertLess(line.index('"kind"'), line.index('"scene"'), line)
        imported = set()
        for node in ast.parse(text).body:
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module)
        self.assertEqual(imported, {"json", "pathlib", "re", "sys"})


class Evaluators(Env):
    def setUp(self):
        super().setUp()
        self.mod = load_module_10()

    @staticmethod
    def scene(rects):
        scene = reftests.Scene(reftests.SMALL)
        for k, ((x0, y0, x1, y1), depth) in enumerate(rects):
            colour = (0.25, 0.5, 1.0) if k == 4 else (1.0, 0.5, 0.25)
            scene.rect(reftests.blended(colour, 0.25), x0, y0, x1, y1, depth)
        return scene

    @staticmethod
    def mask(region):
        image = np.zeros((48, 64, 3), dtype=np.float32)
        if region:
            x0, y0, x1, y1 = region
            image[y0:y1, x0:x1] = (1.0, 0.0, 1.0)
        return image

    def capture(self, out, key, rects, region, covered, overflow, rows=4, pfm=True, snapshot=True, edit=None):
        folder = f16_check.key_dir(out, key)
        folder.mkdir(parents=True, exist_ok=True)
        if snapshot:
            self.scene(rects).write(folder / "snapshot")
        image = self.mask(region)
        if edit:
            edit(image)
        if pfm:
            reftests.write_pfm_bytes(folder / "engine.pfm", image)
        transparency = {"rows": rows, "covered_pixels_last": covered, "overflow_pixels_last": overflow}
        (folder / "report.json").write_text(json.dumps({"transparency": transparency}))
        return folder

    def view(self, key, rects, region, covered, overflow, **kw):
        out = self.fresh()
        folder = self.capture(out, key, rects, region, covered, overflow, **kw)
        return self.mod.evaluate_overflow_view(None, key, self.registry.keys[key], folder), folder

    def test_g_the_oit_3_view_passes_on_the_five_rect_scene(self):
        key = "oit-quads@overflow-view"
        result, folder = self.view(key, FIVE, (16, 16, 32, 32), 1024, 256)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["magenta_pixels"], 256)
        self.assertEqual(result["reference_overflow"], 256)
        self.assertEqual(result["reference_covered"], 1024)
        self.assertEqual(result["controls"]["rows-minus-one"], {"fails_gate": True, "overflow_pixels": 1024})
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_g_each_defect_fails_the_view(self):
        key = "oit-quads@overflow-view"
        region = (16, 16, 32, 32)

        def clear(image):
            image[16, 16] = 0.0

        def half(image):
            image[0, 0] = (0.5, 0.0, 0.5)

        self.assertFalse(self.view(key, FIVE, region, 1024, 256, edit=clear)[0]["pass"])
        self.assertFalse(self.view(key, FIVE, region, 1024, 255)[0]["pass"])
        result = self.view(key, FIVE, region, 1024, 256, edit=half)[0]
        self.assertFalse(result["pass"])
        self.assertEqual(result["other_pixels"], 1)
        self.assertEqual(self.view(key, FIVE, region, 1024, 256, rows=2)[0]["reason"], "rows")
        self.assertTrue(self.view(key, FIVE, region, 1024, 256, pfm=False)[0]["reason"].startswith("missing"))
        self.assertIn("integer", self.view(key, FIVE, region, 1024, 256.0)[0]["reason"])

    def test_g_a_control_that_does_not_fail_blocks_the_run(self):
        result, _ = self.view("oit-quads@overflow-view", SAME, (16, 16, 32, 32), 256, 256)
        self.assertFalse(result["controls"]["rows-minus-one"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "green"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))

    def test_h_the_acceptance_view_wants_every_pixel_magenta(self):
        key = "oit-planes-6@overflow-view"
        result, _ = self.view(key, FULL, (0, 0, 64, 48), 3072, 3072)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["reference_above_rows"], 3072)

        def clear(image):
            image[10, 10] = 0.0

        self.assertFalse(self.view(key, FULL, (0, 0, 64, 48), 3072, 3072, edit=clear)[0]["pass"])
        self.assertFalse(self.view(key, FULL, (0, 0, 64, 48), 3072, 3071)[0]["pass"])
        wrong = self.view(key, FIVE, (16, 16, 32, 32), 1024, 256)[0]
        self.assertFalse(wrong["pass"])
        self.assertEqual(wrong["reason"], "the reference does not overflow every pixel (256 of 3072)")

    def counters(self, edits=None):
        """Four sibling captures oit-planes-1..4 (k layers each); `edits` = {index: kwargs of capture()}."""
        out = self.fresh()
        for k, key in enumerate(PLANES, start=1):
            kw = dict(rects=[((8, 8, 40, 40), 3.0 + 0.5 * j) for j in range(k)], region=None, covered=1024, overflow=0)
            kw.update((edits or {}).get(k, {}))
            self.capture(out, key, kw.pop("rects"), kw.pop("region"), kw.pop("covered"), kw.pop("overflow"), **kw)
        key = "oit-planes@counters"
        folder = f16_check.key_dir(out, key)
        return self.mod.evaluate_counters(None, key, self.registry.keys[key], folder)

    def test_i_the_counters_of_the_four_plain_captures(self):
        result = self.counters()
        self.assertTrue(result["pass"], result)
        self.assertEqual(len(result["captures"]), 4)
        for entry in result["captures"].values():
            self.assertEqual(entry["reference_covered"], 1024)
        self.assertFalse(self.counters({3: {"covered": 1023}})["pass"])
        self.assertFalse(self.counters({2: {"overflow": 1}})["pass"])
        wrong = self.counters({4: {"rects": FIVE}})
        self.assertFalse(wrong["pass"])
        self.assertIn("pixels above 4", wrong["reason"])
        self.assertIn("select oit-planes-1", self.counters({1: {"snapshot": False}})["reason"])

    def test_j_the_kinds_name_the_uv_command_without_numpy(self):
        real_import = __import__

        def refuse(name, *args, **kwargs):
            if name == "numpy" or name.startswith("numpy."):
                raise ImportError("no numpy")
            return real_import(name, *args, **kwargs)

        spec = self.registry.keys["oit-quads@overflow-view"]
        with mock.patch("builtins.__import__", side_effect=refuse):
            with self.assertRaisesRegex(RuntimeError, UV):
                self.mod.evaluate_overflow_view(None, "oit-quads@overflow-view", spec, self.tmp / "none")
            with self.assertRaisesRegex(RuntimeError, UV):
                self.mod.evaluate_counters(None, "oit-planes@counters", self.registry.keys["oit-planes@counters"], self.tmp / "none")


if __name__ == "__main__":
    unittest.main(verbosity=1)
