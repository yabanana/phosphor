#!/usr/bin/env python3
"""F16 ticket 13b (runner side, brief 13b1): tests of tools/f16_keys/13b.py, the module that activates the OVF-1 keys of
tools/f16_keys/04.py owned by ticket 13b and adds the `ovf-pair` kind, the R9 raster-order key and the support captures (no GPU
process: the registry, the plan mode and synthetic captures in temporary folders).

Every expected value below is typed from the ticket, from the lines of tools/f16_keys/04.py or from the brief, never produced by the
code under test.

Run offline (also `ctest -R f16_keys_13b_python`):
  python3 -I tools/test_f16_keys_13b.py [Class ...]
"""
import ast
import contextlib
import importlib.util
import io
import json
import pathlib
import re
import shutil
import struct
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f16_check  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
BIN = "/b/phosphor"

OVF_KEYS = ["oit-planes-1@ovf", "oit-planes-2@ovf", "oit-planes-3@ovf", "oit-planes-4@ovf", "oit-occluded@ovf"]
R9_KEY = "oit-quads/order=sorted@ovf"
SIX = OVF_KEYS + [R9_KEY]
SUPPORT = ["oit-planes-1@overflow-opaque", "oit-planes-2@overflow-opaque", "oit-planes-3@overflow-opaque",
           "oit-planes-4@overflow-opaque", "oit-occluded@overflow-opaque", "oit-quads@generated", "oit-planes-4/bg=1",
           "oit-quads/bg=1", "oit-planes-4/light=1", "oit-planes-4/light=1/bg=1"]
LIT = ["oit-planes-4/light=1", "oit-planes-4/light=1/bg=1"]
OVERFLOW_TOKENS = ["--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"]

CONTROL_LOG = ("[WARN] [2026-11-27 00:00:00] src/renderer/overflow_skip.cpp:117: Visibility overflow fallback: overflow skip not "
               "served (--debug-transparency-corrupt overflow-opaque); transparent instances are drawn opaque by this pass if the "
               "frame overflows\n")
SKIP_LOG = ("[WARN] [2026-11-27 00:00:00] x.cpp:1: Visibility overflow fallback: overflow skip not served (skip pipeline not "
            "final); transparent instances are drawn opaque by this pass if the frame overflows\n")

A = [(0.1, 0.2, 0.3), (0.4, 0.5, 0.6), (0.7, 0.8, 0.9), (1.0, 1.0, 1.0)]
A_CHANGED = [(0.1, 0.2, 0.3), (0.4, 0.5, 0.6), (0.7, 0.8, 0.9), (1.0, 1.0, 0.5)]
B = [(0.5, 0.5, 0.5), (0.25, 0.25, 0.25), (0.125, 0.125, 0.125), (0.0625, 0.0625, 0.0625)]
B_CHANGED = [(0.5, 0.5, 0.5), (0.25, 0.25, 0.25), (0.125, 0.125, 0.125), (0.0625, 0.0625, 0.5)]
C = A_CHANGED


def literal(scene, folder, *, before_capture=(), lit=False):
    """The capture command of the ticket for a bench-2 scene, typed out; `before_capture` = options the key adds (after --transparency)."""
    rt, shadows, lighting = ("on", "rt", "clustered") if lit else ("off", "off", "legacy")
    argv = [BIN, "--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", rt, "--shadows", shadows, "--lighting", lighting, "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "8",
            "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync"]
    argv += ["--transparency", "on", *before_capture, "--capture-linear", f"{folder}/engine.pfm", "--capture-linear-frame", "7",
             "--capture-linear-signal", "hdr", "--export-reference", f"{folder}/snapshot", "--export-reference-frame", "7",
             "--report", f"{folder}/report.json"]
    return argv


def sanitize(name):
    return re.sub(r"[/:=]", "_", name)


def write_pfm(path, width, height, pixels):
    flat = [channel for pixel in pixels for channel in pixel]
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_bytes(b"PF\n%d %d\n-1.0\n" % (width, height) + struct.pack(f"<{len(flat)}f", *flat))


def load_module_13b(path=None):
    spec = importlib.util.spec_from_file_location("f16_keys_13b_under_test", path or KEYS_DIR / "13b.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def active_gates(registry):
    return {gate for gate, row in f16_check.gate_table(registry).items() if row["active"]}


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-13b-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.registry = f16_check.load_registry()
        self.counter = 0

    def fresh(self):
        self.counter += 1
        return self.tmp / f"out{self.counter}"

    def keys_folder(self, include_13b):
        self.counter += 1
        folder = self.tmp / f"keys{self.counter}"
        folder.mkdir()
        for path in sorted(KEYS_DIR.glob("*.py")):
            if path.name != "13b.py" or include_13b:
                shutil.copy(path, folder / path.name)
        return folder

    def plan(self, *keys, variant=None):
        """Plan mode of the runner on the real registry; returns (exit code, stdout lines, plan.json, resolved out folder)."""
        out = self.fresh()
        argv = ["--out", str(out), "--binary", BIN]
        if variant:
            argv += ["--variant", variant]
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
    def test_a_the_six_keys_are_activated_by_module_13b(self):
        for name in SIX:
            self.assertIn(name, self.registry.activated, name)
            self.assertEqual(self.registry.keys[name]["owner"], "13b", name)
            self.assertEqual(f16_check.key_state(self.registry, name), "active", name)
        self.assertIn("pending:OVF-1:13b", self.registry.retired)
        for name in SUPPORT:
            self.assertEqual(f16_check.key_state(self.registry, name), "support", name)
            self.assertEqual(self.registry.keys[name]["owner"], "13b", name)
        self.assertIn("ovf-pair", self.registry.kinds)
        for name in SIX + SUPPORT:
            self.assertEqual(f16_check._numbers(self.registry.keys[name]), [], name)
        for name in SIX + SUPPORT:
            if name in LIT:
                self.assertNotIn("preset_dependent", self.registry.keys[name], name)
            else:
                self.assertIs(self.registry.keys[name]["preset_dependent"], False, name)

    def test_a_the_gate_table_has_ovf_1_active_once_19c_retires_its_placeholder(self):
        row = f16_check.gate_table(self.registry)["OVF-1"]
        self.assertTrue(row["active"])  # brief 19c: tools/f16_keys/19c.py retires pending:OVF-1:19c
        self.assertEqual(set(row["keys"]), set(OVF_KEYS) | {"cull-classes@ovf", "vc-unlit-blend/alpha=0.5@ovf", "lit-grid-half@ovf",
                                                            "lit-shadow-half@rt@ovf", "lit-shadow-half@csm@ovf", "gi-room-half@gi@ovf",
                                                            "fog-pane@fog@ovf"})
        self.assertEqual(f16_check.key_state(self.registry, "pending:OVF-1:19"), "retired")

    def test_a_the_r9_key_selects_its_three_needs_and_no_pending_key(self):
        names = f16_check.select(self.registry, [R9_KEY])
        self.assertEqual(names, [R9_KEY, "oit-quads/order=sorted", "oit-quads@generated", "oit-quads/bg=1"])
        for name in names:
            self.assertNotEqual(f16_check.key_state(self.registry, name), "pending", name)
        # control: the count key of ticket 10 pulls 11's oit-quads, whose state follows the existence of 11.py
        pulled = f16_check.select(self.registry, ["oit-quads@count"])
        self.assertIn("oit-quads", pulled)
        expected = "active" if (KEYS_DIR / "11.py").is_file() else "pending"
        self.assertEqual(f16_check.key_state(self.registry, "oit-quads"), expected)

    def test_b_the_activation_comes_from_this_module_and_from_nothing_else(self):
        without = f16_check.load_registry(self.keys_folder(include_13b=False))
        self.assertNotIn("pending:OVF-1:13b", without.retired)
        with self.assertRaises(f16_check.RegistryError):
            f16_check.select(without, ["oit-planes-1@ovf"])
        with_module = f16_check.load_registry(self.keys_folder(include_13b=True))
        self.assertIn("pending:OVF-1:13b", with_module.retired)
        self.assertEqual(f16_check.key_state(with_module, "oit-planes-1@ovf"), "active")
        self.assertEqual(active_gates(with_module), active_gates(self.registry))
        self.assertEqual(set(with_module.activated), set(self.registry.activated))

    def test_c_a_module_named_13b1_may_not_activate_keys_owned_by_13b(self):
        folder = self.tmp / "keys-owner"
        folder.mkdir()
        for name in ("04.py", "05.py"):
            shutil.copy(KEYS_DIR / name, folder / name)
        (folder / "13b1.py").write_text((KEYS_DIR / "13b.py").read_text())
        with self.assertRaises(f16_check.RegistryError) as caught:
            f16_check.load_registry(folder)
        self.assertIn("owned by ticket 13b", str(caught.exception))


class PlanMode(Env):
    def test_d_the_ovf_key_is_planned_with_the_overflow_variant(self):
        code, lines, document, out = self.plan("oit-planes-1@ovf", variant="overflow")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# oit-planes-1@ovf: active (ticket 13b, gate OVF-1)", lines)
        plan = document["plan"]
        self.assertNotIn("capture", plan["oit-planes-1@ovf"])
        self.assertEqual(plan["oit-planes-1@ovf"]["needs"], ["oit-planes-1", "oit-planes-1@overflow-opaque", "oit-planes-4/bg=1"])
        for name in ("oit-planes-1", "oit-planes-4/bg=1"):
            expected = literal(name, out / (sanitize(name) + "@overflow")) + OVERFLOW_TOKENS
            self.assertEqual(plan[name]["capture"], expected, name)
        control = "oit-planes-1@overflow-opaque"
        expected = literal("oit-planes-1", out / (sanitize(control) + "@overflow"),
                           before_capture=("--debug-transparency-corrupt", "overflow-opaque")) + OVERFLOW_TOKENS
        self.assertEqual(plan[control]["capture"], expected)
        self.assertEqual(plan[control]["capture"][-4:], OVERFLOW_TOKENS)

    def test_d_the_lit_support_capture_carries_the_lighting_fields(self):
        code, lines, document, out = self.plan("oit-planes-4/light=1")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# oit-planes-4/light=1: support (ticket 13b, gate None)", lines)
        command = document["plan"]["oit-planes-4/light=1"]["capture"]
        self.assertEqual(command, literal("oit-planes-4/light=1", out / "oit-planes-4_light_1", lit=True))
        for option, value in (("--rt", "on"), ("--shadows", "rt"), ("--lighting", "clustered")):
            self.assertEqual(command[command.index(option) + 1], value, option)


class Evaluators(Env):
    def setUp(self):
        super().setUp()
        self.mod = load_module_13b()

    def path(self, out, key, suffix, file="engine.pfm"):
        return f16_check.key_dir(out, key, suffix) / file

    def build(self, name="oit-planes-1@ovf", over="@overflow", plain="", control=C, control_log=CONTROL_LOG):
        """Synthetic captures of one ovf-pair key: (out, folder, spec).  Rig overflow = meshlet = A, background B both ways."""
        out = self.fresh()
        spec = self.registry.keys[name]
        rig, control_key, background = spec["needs"]
        for key, suffix, pixels in ((rig, plain, A), (rig, over, A), (background, plain, B), (background, over, B),
                                    (control_key, over, control)):
            write_pfm(self.path(out, key, suffix), 2, 2, pixels)
        self.path(out, rig, over, "engine.log").write_text("")
        self.path(out, background, over, "engine.log").write_text("")
        self.path(out, control_key, over, "engine.log").write_text(control_log)
        return out, f16_check.key_dir(out, name, over), spec

    def evaluate(self, name, out, folder, spec, context=None):
        return self.mod.evaluate_ovf_pair(context or {"variant": "overflow"}, name, spec, folder)

    def test_e_equal_captures_with_the_control_logged_pass(self):
        out, folder, spec = self.build()
        result = self.evaluate("oit-planes-1@ovf", out, folder, spec)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["pair"]["differing_pixels"], 0)
        self.assertEqual(result["precondition"]["differing_pixels"], 0)
        self.assertTrue(result["controls"]["overflow-opaque"]["fails_gate"])
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_e_a_changed_rig_overflow_capture_fails_the_pair(self):
        out, folder, spec = self.build()
        write_pfm(self.path(out, "oit-planes-1", "@overflow"), 2, 2, A_CHANGED)
        result = self.evaluate("oit-planes-1@ovf", out, folder, spec)
        self.assertFalse(result["pass"])
        self.assertEqual(result["pair"]["differing_pixels"], 1)
        self.assertIn("1 pixels", result["reason"])

    def test_e_a_changed_background_fails_the_precondition(self):
        out, folder, spec = self.build()
        write_pfm(self.path(out, "oit-planes-4/bg=1", "@overflow"), 2, 2, B_CHANGED)
        result = self.evaluate("oit-planes-1@ovf", out, folder, spec)
        self.assertFalse(result["pass"])
        self.assertTrue(result["reason"].startswith("precondition:"), result["reason"])

    def test_e_size_mismatches(self):
        out, folder, spec = self.build()
        write_pfm(self.path(out, "oit-planes-1", "@overflow"), 2, 1, A[:2])
        result = self.evaluate("oit-planes-1@ovf", out, folder, spec)
        self.assertFalse(result["pass"])
        self.assertIsNone(result["pair"]["differing_pixels"])
        out, folder, spec = self.build()
        write_pfm(self.path(out, "oit-planes-1@overflow-opaque", "@overflow"), 2, 1, A[:2])
        with self.assertRaises(ValueError):
            self.evaluate("oit-planes-1@ovf", out, folder, spec)

    def test_e_log_checks(self):
        out, folder, spec = self.build(control_log="")
        result = self.evaluate("oit-planes-1@ovf", out, folder, spec)
        self.assertFalse(result["pass"])
        self.assertTrue(result["reason"].startswith("control:"), result["reason"])
        self.assertFalse(result["controls"]["overflow-opaque"]["fails_gate"])
        out, folder, spec = self.build()
        self.path(out, "oit-planes-1", "@overflow", "engine.log").write_text(SKIP_LOG)
        result = self.evaluate("oit-planes-1@ovf", out, folder, spec)
        self.assertFalse(result["pass"])
        self.assertIn("of the rig logs", result["reason"])
        out, folder, spec = self.build()
        self.path(out, "oit-planes-4/bg=1", "@overflow", "engine.log").write_text(SKIP_LOG)
        result = self.evaluate("oit-planes-1@ovf", out, folder, spec)
        self.assertFalse(result["pass"])
        self.assertIn("of the background logs", result["reason"])

    def test_e_missing_files_and_wrong_context(self):
        out, folder, spec = self.build()
        self.path(out, "oit-planes-1@overflow-opaque", "@overflow").unlink()
        result = self.evaluate("oit-planes-1@ovf", out, folder, spec)
        self.assertFalse(result["pass"])
        self.assertTrue(result["reason"].startswith("missing"), result["reason"])
        self.assertIn("oit-planes-1@overflow-opaque", result["reason"])
        out, folder, spec = self.build()
        self.path(out, "oit-planes-1@overflow-opaque", "@overflow", "engine.log").unlink()
        result = self.evaluate("oit-planes-1@ovf", out, folder, spec)
        self.assertTrue(result["reason"].startswith("missing"), result["reason"])
        out, folder, spec = self.build()
        self.path(out, "oit-planes-1", "").unlink()
        result = self.evaluate("oit-planes-1@ovf", out, folder, spec)
        self.assertIn("in a run without --variant overflow", result["reason"])
        out, folder, spec = self.build()
        result = self.evaluate("oit-planes-1@ovf", out, folder, spec, context={"variant": None})
        self.assertFalse(result["pass"])
        self.assertIn("--variant overflow", result["reason"])

    def test_e_a_file_that_is_not_a_pfm_is_a_value_error(self):
        out, folder, spec = self.build()
        self.path(out, "oit-planes-1", "@overflow").write_bytes(b"not a pfm")
        with self.assertRaises(ValueError):
            self.evaluate("oit-planes-1@ovf", out, folder, spec)

    def test_e_a_control_equal_to_the_rig_does_not_discriminate(self):
        out, folder, spec = self.build(control=A)
        result = self.evaluate("oit-planes-1@ovf", out, folder, spec)
        self.assertFalse(result["controls"]["overflow-opaque"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "green"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))

    def test_f_the_apple9_suffix(self):
        out, folder, spec = self.build(over="@overflow@apple9", plain="@apple9")
        self.assertEqual(folder.name, "oit-planes-1@ovf@overflow@apple9")
        result = self.evaluate("oit-planes-1@ovf", out, folder, spec)
        self.assertTrue(result["pass"], result)
        out, folder, spec = self.build(over="@overflow@apple9", plain="")
        result = self.evaluate("oit-planes-1@ovf", out, folder, spec)
        self.assertFalse(result["pass"])
        self.assertTrue(result["reason"].startswith("missing"), result["reason"])

    def test_g_the_threshold_guard(self):
        out, folder, spec = self.build()
        document = json.loads(self.mod.THRESHOLDS.read_text())
        document["gates"]["ovf1"]["unlit_ulp"] = 1
        copy = self.tmp / "thresholds.json"
        copy.write_text(json.dumps(document))
        self.mod.THRESHOLDS = copy
        with self.assertRaises(ValueError):
            self.evaluate("oit-planes-1@ovf", out, folder, spec)

    def test_h_the_r9_key_and_its_generated_order_control(self):
        spec = self.registry.keys[R9_KEY]
        self.assertEqual(spec["needs"], ["oit-quads/order=sorted", "oit-quads@generated", "oit-quads/bg=1"])
        self.assertEqual(spec["controls"], ["generated-order"])
        generated = self.registry.keys["oit-quads@generated"]
        self.assertEqual((generated["kind"], generated["owner"], generated["scene"], generated["gated"]),
                         ("support", "13b", "oit-quads", False))
        # F16 closure (attempt 7): the overflow draw sorts the generated quads too; the control keeps creation order by the switch.
        self.assertEqual(generated["extra"], ["--debug-transparency-corrupt", "unsorted"])
        out, folder, spec = self.build(name=R9_KEY, control_log="")
        self.assertEqual(self.path(out, "oit-quads@generated", "@overflow").parent.name, "oit-quads@generated@overflow")
        self.assertEqual(self.path(out, "oit-quads/order=sorted", "").parent.name, "oit-quads_order_sorted")
        result = self.evaluate(R9_KEY, out, folder, spec)
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["controls"]["generated-order"]["fails_gate"])


class ModuleText(unittest.TestCase):
    def test_i_sixteen_key_lines_and_stdlib_imports(self):
        text = (KEYS_DIR / "13b.py").read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 16)
        for line in lines:
            self.assertLess(line.index('"kind"'), line.index('"scene"'), line)
        imported = set()
        for node in ast.parse(text).body:
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module)
        self.assertEqual(imported, {"json", "pathlib", "pfm", "re"})


if __name__ == "__main__":
    unittest.main(verbosity=1)
