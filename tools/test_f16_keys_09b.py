#!/usr/bin/env python3
"""F16 ticket 09b (runner side, brief 09c): tests of tools/f16_keys/09b.py, the module that activates the six OIT-1 / OIT-2 keys of
tools/f16_keys/04.py (no GPU process: the registry and the plan mode only, temporary folders).

Every expected value below is typed from the ticket, from the lines of tools/f16_keys/04.py or from the brief, never produced by the
code under test.
"""
import contextlib
import io
import json
import pathlib
import shutil
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f16_check  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
BIN = "/b/phosphor"

OIT1_KEYS = ["oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4", "oit-occluded"]
ORDERS_KEY = "oit-planes-4@orders"
SIX = OIT1_KEYS + [ORDERS_KEY]
CONTROLS = {"oit-planes-1": ["not-premultiplied"], "oit-planes-2": ["submission-order"], "oit-planes-3": ["submission-order"],
            "oit-planes-4": ["submission-order"], "oit-occluded": ["submission-order"], ORDERS_KEY: ["dup"]}
ORDER_NEEDS = {"oit-planes-4@order-reversed": "reversed", "oit-planes-4@order-shuffle-1": "shuffle:1", "oit-planes-4@order-shuffle-2": "shuffle:2",
               "oit-planes-4@order-shuffle-3": "shuffle:3", "oit-planes-4@order-shuffle-4": "shuffle:4", "oit-planes-4@order-shuffle-5": "shuffle:5"}
ORDERS_NEEDS = ["oit-planes-4", *ORDER_NEEDS, "oit-planes-4/dup=1"]


def sanitize(name):
    return name.replace("/", "_").replace(":", "_").replace("=", "_")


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


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-09b-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.registry = f16_check.load_registry()
        self.counter = 0

    def keys_folder(self, include_09b, extra=()):
        self.counter += 1
        folder = self.tmp / f"keys{self.counter}"
        folder.mkdir()
        for path in sorted(KEYS_DIR.glob("*.py")):
            if path.name != "09b.py" or include_09b:
                shutil.copy(path, folder / path.name)
        for source, name in extra:
            shutil.copy(source, folder / name)
        return folder

    def plan(self, *keys):
        """Plan mode of the runner on the real registry; returns (exit code, stdout lines, plan.json)."""
        self.counter += 1
        out = self.tmp / f"plan{self.counter}"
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


def active_gates(registry):
    return {gate for gate, row in f16_check.gate_table(registry).items() if row["active"]}


class Registry(Env):
    def test_a_the_six_keys_are_activated_by_module_09b(self):
        for name in SIX:
            self.assertIn(name, self.registry.activated, name)
            self.assertEqual(self.registry.keys[name]["module"], "04", name)
            self.assertEqual(self.registry.keys[name]["owner"], "09b", name)
            self.assertEqual(f16_check.key_state(self.registry, name), "active", name)
        self.assertIn("09b", self.registry.modules)
        owned = {n for n, s in self.registry.keys.items() if s["owner"] == "09b"}
        self.assertEqual(owned, set(SIX))

    def test_b_the_gate_table_shows_oit_1_and_oit_2_active_with_the_typed_keys_and_controls(self):
        table = f16_check.gate_table(self.registry)
        self.assertTrue(table["OIT-1"]["active"])
        self.assertTrue(table["OIT-2"]["active"])
        self.assertEqual(set(table["OIT-1"]["keys"]), set(OIT1_KEYS) | {"cull-classes"})  # F16 ticket 19 (brief 19b)
        self.assertEqual(set(table["OIT-2"]["keys"]), {ORDERS_KEY})
        for name in OIT1_KEYS:
            self.assertEqual(self.registry.keys[name]["threshold"], "oit1", name)
            self.assertEqual(self.registry.keys[name]["gate"], "OIT-1", name)
        self.assertEqual(self.registry.keys[ORDERS_KEY]["threshold"], "oit2")
        self.assertEqual(self.registry.keys[ORDERS_KEY]["gate"], "OIT-2")
        for name in SIX:
            self.assertEqual(self.registry.keys[name]["controls"], CONTROLS[name], name)
            self.assertEqual(f16_check._numbers(self.registry.keys[name]), [], name)

    def test_c_the_activation_comes_from_this_module_and_from_nothing_else(self):
        without = f16_check.load_registry(self.keys_folder(include_09b=False))
        gates_without = active_gates(without)
        self.assertNotIn("OIT-1", gates_without)
        self.assertNotIn("OIT-2", gates_without)
        real = active_gates(self.registry)
        self.assertEqual(gates_without | {"OIT-1", "OIT-2"}, real)
        self.assertFalse(without.activated & set(SIX))
        with_module = f16_check.load_registry(self.keys_folder(include_09b=True))
        self.assertEqual(active_gates(with_module), real)

    def test_d_a_module_named_09c_may_not_activate_keys_owned_by_09b(self):
        folder = self.tmp / "keys-owner"
        folder.mkdir()
        for name in ("04.py", "05.py"):
            shutil.copy(KEYS_DIR / name, folder / name)
        shutil.copy(KEYS_DIR / "09b.py", folder / "09c.py")
        with self.assertRaises(f16_check.RegistryError) as caught:
            f16_check.load_registry(folder)
        self.assertIn("owned by ticket 09b", str(caught.exception))


class PlanMode(Env):
    def test_e_each_oit_1_key_is_planned_active_with_its_typed_capture_command(self):
        for name in OIT1_KEYS:
            code, lines, document, out = self.plan(name)
            self.assertEqual(code, 0, self.stderr)
            self.assertIn(f"# {name}: active (ticket 09b, gate OIT-1)", lines)
            folder = out / sanitize(name)
            self.assertEqual(document["plan"][name]["capture"], literal(name, folder), name)
            self.assertEqual(document["plan"][name]["state"], "active", name)

    def test_e_the_orders_key_has_no_capture_of_its_own_and_plans_its_eight_needs(self):
        code, lines, document, out = self.plan(ORDERS_KEY)
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# oit-planes-4@orders: active (ticket 09b, gate OIT-2)", lines)
        plan = document["plan"]
        self.assertNotIn("capture", plan[ORDERS_KEY])
        self.assertEqual(plan[ORDERS_KEY]["needs"], ORDERS_NEEDS)
        self.assertEqual(list(plan), [ORDERS_KEY, *ORDERS_NEEDS])
        self.assertEqual(plan["oit-planes-4"]["capture"], literal("oit-planes-4", out / "oit-planes-4"))
        for name, order in ORDER_NEEDS.items():
            expected = literal("oit-planes-4", out / sanitize(name), before_capture=["--debug-oit-order", order])
            self.assertEqual(plan[name]["capture"], expected, name)
        dup = "oit-planes-4/dup=1"
        self.assertEqual(plan[dup]["capture"], literal(dup, out / sanitize(dup)))

    def test_f_the_two_background_captures_are_support_keys_that_must_be_selected_with_only(self):
        code, lines, document, out = self.plan("oit-backdrop", "oit-occluded/bg=1")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# oit-backdrop: support (ticket 04, gate None)", lines)
        self.assertIn("# oit-occluded/bg=1: support (ticket 04, gate None)", lines)
        self.assertEqual(document["plan"]["oit-backdrop"]["capture"], literal("oit-backdrop", out / "oit-backdrop"))
        self.assertEqual(document["plan"]["oit-occluded/bg=1"]["capture"], literal("oit-occluded/bg=1", out / "oit-occluded_bg_1"))


if __name__ == "__main__":
    unittest.main(verbosity=1)
