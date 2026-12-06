#!/usr/bin/env python3
"""F16 ticket 11 (runner side, brief 11b): tests of tools/f16_keys/11.py, the module that activates OIT-5's generated-order key
(`oit-quads`, tools/f16_keys/04.py) and adds the control and the acceptance keys of the back-to-front order of the transparent list
(no GPU process: the registry, the plan mode and synthetic captures / logs in temporary folders).

Every expected value below is typed from the ticket, from the lines of tools/f16_keys/04.py, from the geometry of the synthetic scenes
or from the brief, never produced by the code under test.

Run offline (also `ctest -R f16_keys_11_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_11.py [Class ...]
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
import f16_reference as ref  # noqa: E402
import test_f16_reference as reftests  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
BIN = "/b/phosphor"
UV = "uv run --offline"

EIGHT = ["oit-quads@unsorted", "oit-quads@same-sequence", "oit-quads/n=2048@limit", "oit-quads/n=3000@limit", "oit-quads@meshlets",
         "oit-planes-4@meshlets", "oit-quads@meshlets-apple9", "oit-quads@meshlets-temporal"]
NINE = ["oit-quads"] + EIGHT
MESHLET_KEYS = ["oit-quads@meshlets", "oit-planes-4@meshlets", "oit-quads@meshlets-apple9", "oit-quads@meshlets-temporal"]
LIMITS = ["oit-quads/n=2048@limit", "oit-quads/n=3000@limit"]
# F16 closure (attempt 7): box "OIT-2 still varies the submission" -- the seven OIT-2 orders of tools/f16_keys/04.py:45 and :61-66
# (generated, reversed, shuffle:1..5) on oit-planes-4, then the control's two oit-quads orders.
LISTS_KEY = "oit-planes-4@lists"
LIST_ORDERS = [("generated", None), ("reversed", "reversed"), ("shuffle-1", "shuffle:1"), ("shuffle-2", "shuffle:2"),
               ("shuffle-3", "shuffle:3"), ("shuffle-4", "shuffle:4"), ("shuffle-5", "shuffle:5")]
LIST_KEYS = [f"oit-planes-4@list-{label}" for label, _ in LIST_ORDERS]
LIST_CONTROL_KEYS = ["oit-quads@list-generated", "oit-quads@list-reversed"]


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


def typed_args(rig, upscaler):
    """L(rig, up) of the brief: the self-check arguments of a `@meshlets` key."""
    return ["--scene", "procedural", "--bench", "2", "--material-scenario", rig, "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections",
            "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", upscaler, "--resolution", "1280x720", "--frames",
            "8", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--transparency",
            "on", "--debug-meshlets", "1"]


def load_module_11(path=None):
    spec = importlib.util.spec_from_file_location("f16_keys_11_under_test", path or KEYS_DIR / "11.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def active_gates(registry):
    return {gate for gate, row in f16_check.gate_table(registry).items() if row["active"]}


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-11-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.registry = f16_check.load_registry()
        self.counter = 0

    def fresh(self):
        self.counter += 1
        return self.tmp / f"out{self.counter}"

    def keys_folder(self, include_11):
        self.counter += 1
        folder = self.tmp / f"keys{self.counter}"
        folder.mkdir()
        for path in sorted(KEYS_DIR.glob("*.py")):
            if path.name != "11.py" or include_11:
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
    def test_a_the_nine_keys_are_activated_by_module_11(self):
        for name in NINE:
            self.assertIn(name, self.registry.activated, name)
            self.assertEqual(self.registry.keys[name]["owner"], "11", name)
            self.assertEqual(self.registry.keys[name]["module"], "04" if name == "oit-quads" else "11", name)
            self.assertEqual(f16_check.key_state(self.registry, name), "active", name)
        self.assertIn("11", self.registry.modules)
        for kind in ("oit-unsorted-arm", "oit-same-sequence", "oit-sort-limit", "oit-order-self-check"):
            self.assertIn(kind, self.registry.kinds)
        for name in EIGHT:
            self.assertEqual(f16_check._numbers(self.registry.keys[name]), [], name)
        for name in ["oit-quads@unsorted", *LIMITS]:
            self.assertIs(self.registry.keys[name]["preset_dependent"], False, name)
        for name in ["oit-quads@same-sequence", *MESHLET_KEYS]:
            self.assertNotIn("preset_dependent", self.registry.keys[name], name)
        for name in MESHLET_KEYS:
            self.assertEqual(self.registry.keys[name]["kind"], "oit-order-self-check", name)
        owned = {n for n, s in self.registry.keys.items() if s["owner"] == "11"}
        self.assertEqual(owned, set(NINE) | {LISTS_KEY, *LIST_KEYS, *LIST_CONTROL_KEYS})

    def test_a_the_lists_key_and_its_support_captures(self):
        spec = self.registry.keys[LISTS_KEY]
        self.assertEqual((spec["gate"], spec["kind"], spec["controls"], spec["scene"], spec["gated"], spec["own_capture"]),
                         (None, "oit-lists-differ", ["sorted-keys"], None, True, False))
        self.assertEqual(spec["needs"], LIST_KEYS + LIST_CONTROL_KEYS)
        self.assertIn("oit-lists-differ", self.registry.kinds)
        self.assertEqual(f16_check.key_state(self.registry, LISTS_KEY), "active")
        orders = dict(LIST_ORDERS)
        for key in LIST_KEYS + LIST_CONTROL_KEYS:
            entry = self.registry.keys[key]
            self.assertEqual((entry["kind"], entry["owner"], entry["gated"], entry["controls"]), ("support", "11", False, []), key)
            self.assertEqual(entry["scene"], "oit-planes-4" if key.startswith("oit-planes-4") else "oit-quads", key)
            self.assertEqual(entry.get("order"), orders[key.split("@list-", 1)[1]], key)
            self.assertEqual(entry["extra"], ["--debug-meshlets", "1"], key)
            self.assertEqual(entry["omit"], ["--export-reference", "--export-reference-frame"], key)
            self.assertEqual(f16_check._numbers(entry), [], key)
            self.assertEqual(f16_check.key_state(self.registry, key), "support", key)
        # The seven orders are those of OIT-2's key (tools/f16_keys/04.py:45 and its seven order captures).
        orders_04 = [self.registry.keys[n].get("order") for n in self.registry.keys["oit-planes-4@orders"]["needs"][:7]]
        self.assertEqual(orders_04, [order for _, order in LIST_ORDERS])

    def test_b_the_gate_table_shows_oit_5_active_with_three_keys(self):
        table = f16_check.gate_table(self.registry)
        self.assertTrue(table["OIT-5"]["active"])
        self.assertEqual(set(table["OIT-5"]["keys"]), {"oit-quads/order=sorted", "oit-quads", "oit-quads@unsorted", "cull-mixed-overflow"})  # F16 ticket 19 (brief 19b)

    def test_c_the_activation_comes_from_this_module(self):
        without = f16_check.load_registry(self.keys_folder(include_11=False))
        self.assertNotIn("OIT-5", active_gates(without))
        self.assertEqual(f16_check.key_state(without, "oit-quads"), "pending")
        self.assertFalse(without.activated & set(NINE))
        with self.assertRaises(f16_check.RegistryError):
            f16_check.select(without, ["oit-quads@unsorted"])
        with_module = f16_check.load_registry(self.keys_folder(include_11=True))
        self.assertEqual(active_gates(with_module), active_gates(self.registry))

    def test_d_a_module_named_11b_may_not_activate_keys_owned_by_eleven(self):
        folder = self.tmp / "keys-owner"
        folder.mkdir()
        for name in ("04.py", "05.py", "10.py"):
            shutil.copy(KEYS_DIR / name, folder / name)
        (folder / "11b.py").write_text((KEYS_DIR / "11.py").read_text())
        with self.assertRaises(f16_check.RegistryError) as caught:
            f16_check.load_registry(folder)
        self.assertIn("owned by ticket 11", str(caught.exception))


class PlanMode(Env):
    def test_e_oit_quads_is_active_and_planned_as_typed(self):
        code, lines, document, out = self.plan("oit-quads")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# oit-quads: active (ticket 11, gate OIT-5)", lines)
        self.assertEqual(document["plan"]["oit-quads"]["capture"], literal("oit-quads", out / "oit-quads"))

    def test_e_the_unsorted_arm_adds_the_switch_and_plans_its_needs(self):
        code, lines, document, out = self.plan("oit-quads@unsorted")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# oit-quads@unsorted: active (ticket 11, gate OIT-5)", lines)
        folder = out / "oit-quads@unsorted"
        self.assertEqual(document["plan"]["oit-quads@unsorted"]["capture"],
                         literal("oit-quads", folder, before_capture=("--debug-transparency-corrupt", "unsorted")))
        plan = document["plan"]
        self.assertEqual(plan["oit-quads"]["capture"], literal("oit-quads", out / "oit-quads"))
        self.assertEqual(plan["oit-backdrop"]["state"], "support")
        self.assertIn("capture", plan["oit-backdrop"])

    def test_e_the_limit_keys_run_the_meshlet_check_without_the_snapshot(self):
        code, lines, document, out = self.plan("oit-quads/n=3000@limit")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# oit-quads/n=3000@limit: active (ticket 11, gate None)", lines)
        plan = document["plan"]
        for key, scene in (("oit-quads/n=3000@limit", "oit-quads/n=3000"), ("oit-quads/n=2048@limit", "oit-quads/n=2048")):
            folder = out / sanitize(key)
            expected = literal(scene, folder, before_capture=("--debug-meshlets", "1"), export=False)
            self.assertEqual(plan[key]["capture"], expected, key)
            self.assertNotIn("--export-reference", plan[key]["capture"])
            self.assertNotIn("--export-reference-frame", plan[key]["capture"])

    def test_e_the_list_captures_run_the_meshlet_check_with_their_order_without_the_snapshot(self):
        code, lines, document, out = self.plan(LISTS_KEY)
        self.assertEqual(code, 0, self.stderr)
        self.assertIn(f"# {LISTS_KEY}: active (ticket 11, gate None)", lines)
        plan = document["plan"]
        self.assertNotIn("capture", plan[LISTS_KEY])
        orders = dict(LIST_ORDERS)
        for key in LIST_KEYS + LIST_CONTROL_KEYS:
            order = orders[key.split("@list-", 1)[1]]
            scene = key.split("@", 1)[0]
            before = (("--debug-oit-order", order) if order else ()) + ("--debug-meshlets", "1")
            self.assertEqual(plan[key]["capture"], literal(scene, out / sanitize(key), before_capture=before, export=False), key)

    def test_e_the_keys_without_a_capture_of_their_own(self):
        for key in ["oit-quads@same-sequence", *MESHLET_KEYS]:
            code, lines, document, out = self.plan(key)
            self.assertEqual(code, 0, self.stderr)
            self.assertIn(f"# {key}: active (ticket 11, gate None)", lines)
            self.assertNotIn("capture", document["plan"][key], key)


class ModuleText(unittest.TestCase):
    def test_f_eight_key_lines_and_stdlib_imports(self):
        text = (KEYS_DIR / "11.py").read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 8 + 1 + len(LIST_KEYS) + len(LIST_CONTROL_KEYS))  # F16 closure: the lists key and its captures
        for line in lines:
            self.assertLess(line.index('"kind"'), line.index('"scene"'), line)
        imported = set()
        for node in ast.parse(text).body:
            if isinstance(node, ast.Import):
                imported |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module)
        self.assertEqual(imported, {"importlib.util", "json", "pathlib", "re", "sys"})


class SelfCheck(Env):
    KEY = "oit-quads@meshlets"
    FRAME = ("MESHLETS frame {i} | history valid (generation 1, last reset: none) | candidates 0 | transparent 64 | ambiguous A 0 B 0 | "
             "occluded B 0 | PASS")
    SUMMARY = "MESHLETS checks 8 | failures 0 | PASS"
    MISMATCH = "transparent: entry 0 GPU {5,1} CPU {5,0}; "
    CONTROL_BAD = ("MESHLETS frame 0 | history invalid (generation 0, last reset: none) | candidates 6 | transparent 64 | ambiguous A 0 B 0 | "
                   "occluded B 0 | FAIL | candidates: entry 0 GPU {1,0} CPU {0,0}; " + MISMATCH + "\nMESHLETS checks 8 | failures 8 | FAIL\n")

    def setUp(self):
        super().setUp()
        self.mod = load_module_11()

    def gate_log(self, last_without_transparent=False, frames=True):
        lines = [self.FRAME.format(i=i) for i in range(8)] if frames else []
        if frames and last_without_transparent:
            lines[-1] = lines[-1].replace(" | transparent 64", "")
        return "\n".join(lines + [self.SUMMARY]) + "\n"

    def folder(self, gate_log, control_log, result):
        folder = f16_check.key_dir(self.fresh(), self.KEY)
        (folder / "control-id").mkdir(parents=True)
        (folder / "engine.log").write_text(gate_log)
        if control_log is not None:
            (folder / "control-id" / "engine.log").write_text(control_log)
        if result is not None:
            (folder / "script-result.json").write_text(json.dumps(result))
        return folder

    def evaluate(self, folder):
        return self.mod.evaluate_order_self_check(None, self.KEY, self.registry.keys[self.KEY], folder)

    def test_f_the_four_self_check_argument_lists_and_the_runner_outcomes(self):
        expected = {"oit-quads@meshlets": typed_args("oit-quads", "native"), "oit-planes-4@meshlets": typed_args("oit-planes-4", "native"),
                    "oit-quads@meshlets-apple9": typed_args("oit-quads", "native") + ["--force-family", "apple9"],
                    "oit-quads@meshlets-temporal": typed_args("oit-quads", "temporal")}
        for key, args in expected.items():
            check = self.registry.keys[key]["self_check"]
            self.assertEqual(check["args"], args, key)
            self.assertEqual(check["line"], "MESHLETS checks", key)
            self.assertEqual(check["control_args"], {"id": ["--debug-meshlets-corrupt", "id"]}, key)
        line = "MESHLETS checks"
        self.assertEqual(f16_check.self_check_outcome(0, "MESHLETS checks 8 | failures 0 | PASS\n", line), 0)
        self.assertEqual(f16_check.self_check_outcome(1, "MESHLETS checks 8 | failures 8 | FAIL\n", line), 1)
        self.assertIsNone(f16_check.self_check_outcome(0, "MESHLETS checks 8 | failures 8 | FAIL\n", line))

    def test_f_the_gate_run_and_a_failing_control_naming_the_transparent_entry_pass(self):
        folder = self.folder(self.gate_log(), self.CONTROL_BAD, {"exit": 0, "controls": {"id": 1}})
        result = self.evaluate(folder)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["frames"], 8)
        self.assertTrue(result["controls"]["id"]["fails_gate"])
        self.assertTrue(result["controls"]["id"]["transparent_mismatch"])
        self.assertTrue((folder / "evaluation.json").is_file())
        wrapped = f16_check.eval_backend(None, self.KEY, self.registry.keys[self.KEY], folder)
        self.assertEqual(wrapped["exit"], 0)
        self.assertTrue(wrapped["controls"]["id"]["fails_gate"])

    def test_f_a_frame_line_without_the_transparent_field_fails(self):
        folder = self.folder(self.gate_log(last_without_transparent=True), self.CONTROL_BAD, {"exit": 0, "controls": {"id": 1}})
        result = self.evaluate(folder)
        self.assertFalse(result["pass"])
        self.assertIn("| transparent N", result["reason"])

    def test_f_no_frame_line_at_all_fails(self):
        folder = self.folder(self.gate_log(frames=False), self.CONTROL_BAD, {"exit": 0, "controls": {"id": 1}})
        self.assertFalse(self.evaluate(folder)["pass"])

    def test_f_a_control_without_the_transparent_entry_does_not_fail_its_gate(self):
        control = self.CONTROL_BAD.replace(self.MISMATCH, "")
        self.assertNotIn("transparent: entry 0 GPU", control)
        folder = self.folder(self.gate_log(), control, {"exit": 0, "controls": {"id": 1}})
        result = self.evaluate(folder)
        self.assertTrue(result["pass"], result)
        self.assertFalse(result["controls"]["id"]["fails_gate"])
        self.assertFalse(result["controls"]["id"]["transparent_mismatch"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "green"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))

    def test_f_the_recorded_exits_are_honoured(self):
        failed = self.evaluate(self.folder(self.gate_log(), self.CONTROL_BAD, {"exit": 1, "controls": {"id": 1}}))
        self.assertFalse(failed["pass"])
        self.assertEqual(failed["exit"], 1)
        passed = self.evaluate(self.folder(self.gate_log(), self.CONTROL_BAD, {"exit": 0, "controls": {"id": 0}}))
        self.assertFalse(passed["controls"]["id"]["fails_gate"])
        missing = self.evaluate(self.folder(self.gate_log(), self.CONTROL_BAD, None))
        self.assertFalse(missing["pass"])
        self.assertEqual(missing["controls"], {})


class Evaluators(Env):
    def setUp(self):
        super().setUp()
        self.mod = load_module_11()

    # --- (g) the unsorted arm -----------------------------------------------------------------------------------------------------
    def arm(self, unsorted_scale=np.float32(1.05), unsorted_image=None, unsorted_frames=0, rows=4, generated=True, backdrop=True):
        out = self.fresh()
        key = "oit-quads@unsorted"
        folder = f16_check.key_dir(out, key)
        generated_folder = f16_check.key_dir(out, "oit-quads")
        background = reftests.gradient(reftests.SMALL)
        scene = reftests.EvaluatorEnv.five_rects()
        for capture in (folder, generated_folder):
            capture.mkdir(parents=True, exist_ok=True)
            scene.write(capture / "snapshot")
            (capture / "report.json").write_text(json.dumps({"transparency": {"rows": rows, "unsorted_frames_total": unsorted_frames}}))
        if backdrop:
            backdrop_folder = f16_check.key_dir(out, "oit-backdrop")
            backdrop_folder.mkdir(parents=True)
            reftests.write_pfm_bytes(backdrop_folder / "engine.pfm", background)
        reference = ref.blend(folder / "snapshot", background, controls=()).image
        if generated:
            reftests.write_pfm_bytes(generated_folder / "engine.pfm", reference)
        reftests.write_pfm_bytes(folder / "engine.pfm", reference * unsorted_scale if unsorted_image is None else unsorted_image(reference))
        spec = self.registry.keys[key]
        return self.mod.evaluate_unsorted_arm(None, key, spec, folder), folder

    def test_g_the_unsorted_arm_fails_the_gate_and_is_published_under_its_own_names(self):
        result, folder = self.arm()
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["controls"]["unsorted"]["fails_gate"])
        self.assertGreater(result["controls"]["unsorted"]["p99"], 0.005)
        self.assertEqual(result["unsorted_p99"], result["controls"]["unsorted"]["p99"])
        self.assertEqual(result["unsorted_max"], result["controls"]["unsorted"]["max"])
        self.assertNotIn("p99", result)
        self.assertNotIn("max", result)
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_g_each_defect_fails_the_arm(self):
        result, _ = self.arm(unsorted_image=lambda image: image.copy())
        self.assertFalse(result["pass"])
        self.assertIn("equals the generated one", result["reason"])
        result, _ = self.arm(unsorted_frames=8)
        self.assertFalse(result["pass"])
        self.assertIn("unsorted_frames_total", result["reason"])
        result, _ = self.arm(generated=False)
        self.assertFalse(result["pass"])
        self.assertIn("select oit-quads", result["reason"])
        self.assertIn("controls", result)
        result, _ = self.arm(rows=2)
        self.assertFalse(result["pass"])
        self.assertIn("rows", result["reason"])
        result, _ = self.arm(backdrop=False)
        self.assertFalse(result["pass"])
        self.assertIn("select oit-backdrop", result["reason"])
        self.assertEqual(result["controls"], {})

    def test_g_a_control_that_does_not_exceed_the_gate_blocks_the_run(self):
        result, _ = self.arm(unsorted_scale=np.float32(1.001))
        self.assertTrue(result["pass"], result)
        self.assertFalse(result["controls"]["unsorted"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "green"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))

    # --- (h) the same sequence ----------------------------------------------------------------------------------------------------
    def sequence(self, sorted_edit=None, unsorted_scale=np.float32(2.0), front=True):
        out = self.fresh()
        key = "oit-quads@same-sequence"
        image = reftests.gradient(reftests.SMALL)
        captures = {"oit-quads": image, "oit-quads/order=sorted": image, "oit-quads/order=front": image,
                    "oit-quads@unsorted": image * unsorted_scale}
        if sorted_edit:
            captures["oit-quads/order=sorted"] = sorted_edit(image.copy())
        for name, data in captures.items():
            if name == "oit-quads/order=front" and not front:
                continue
            folder = f16_check.key_dir(out, name)
            folder.mkdir(parents=True)
            reftests.write_pfm_bytes(folder / "engine.pfm", data)
        folder = f16_check.key_dir(out, key)
        return self.mod.evaluate_same_sequence(None, key, self.registry.keys[key], folder)

    def test_h_three_identical_captures_and_a_different_unsorted_one_pass(self):
        result = self.sequence()
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["differing"], [])
        self.assertTrue(result["controls"]["unsorted"]["fails_gate"])

    def test_h_one_ulp_and_the_other_defects_fail(self):
        def one_ulp(image):
            image[0, 0, 0] = np.nextafter(image[0, 0, 0], np.float32(np.inf))
            return image

        result = self.sequence(sorted_edit=one_ulp)
        self.assertFalse(result["pass"])
        self.assertEqual(result["differing"], ["oit-quads/order=sorted"])
        self.assertFalse(self.sequence(unsorted_scale=np.float32(1.0))["controls"]["unsorted"]["fails_gate"])
        missing = self.sequence(front=False)
        self.assertFalse(missing["pass"])
        self.assertIn("select oit-quads/order=front", missing["reason"])

    # --- (i) the sort limit -------------------------------------------------------------------------------------------------------
    def limits(self, u2048=0, u3000=8, summary_2048="MESHLETS checks 8 | failures 0 | PASS", log_2048=True):
        out = self.fresh()
        for key, unsorted, summary in (("oit-quads/n=2048@limit", u2048, summary_2048),
                                       ("oit-quads/n=3000@limit", u3000, "MESHLETS checks 8 | failures 0 | PASS")):
            folder = f16_check.key_dir(out, key)
            folder.mkdir(parents=True)
            if key != "oit-quads/n=2048@limit" or log_2048:
                (folder / "engine.log").write_text("MESHLETS frame 0 | x | PASS\n" + summary + "\nEXIT 0\n")
            (folder / "report.json").write_text(json.dumps({"transparency": {"unsorted_frames_total": unsorted}}))
        return {key: self.mod.evaluate_sort_limit(None, key, self.registry.keys[key], f16_check.key_dir(out, key)) for key in LIMITS}

    def test_i_the_two_rigs_follow_the_limit_rule(self):
        results = self.limits()
        low, high = results["oit-quads/n=2048@limit"], results["oit-quads/n=3000@limit"]
        self.assertTrue(low["pass"], low)
        self.assertTrue(high["pass"], high)
        self.assertEqual(low["expected"], 0)
        self.assertEqual(high["expected"], 8)
        self.assertTrue(low["controls"]["above-limit"]["fails_gate"])
        self.assertTrue(high["controls"]["below-limit"]["fails_gate"])

    def test_i_each_defect_fails_a_rig(self):
        self.assertFalse(self.limits(u3000=7)["oit-quads/n=3000@limit"]["pass"])
        self.assertFalse(self.limits(summary_2048="MESHLETS checks 8 | failures 1 | FAIL")["oit-quads/n=2048@limit"]["pass"])
        swapped = self.limits(u2048=8, u3000=0)
        for key, control in (("oit-quads/n=2048@limit", "above-limit"), ("oit-quads/n=3000@limit", "below-limit")):
            self.assertFalse(swapped[key]["pass"], key)
            self.assertFalse(swapped[key]["controls"][control]["fails_gate"], key)
        self.assertTrue(self.limits(log_2048=False)["oit-quads/n=2048@limit"]["reason"].startswith("missing"))
        self.assertIn("integer", self.limits(u2048=8.0)["oit-quads/n=2048@limit"]["reason"])

    # --- (k) the seven transparent lists of oit-planes-4 (F16 closure) ------------------------------------------------------------
    # Permutations of the four planes typed from creationOrder (src/testbench/transparency_validation.cpp:1483, Fisher-Yates over the
    # LCG s = s * 1664525 + 1013904223, r(n) = (s >> 16) % n): generated, reversed, shuffle:1..5.
    PLANE_LISTS = [(0, 1, 2, 3), (3, 2, 1, 0), (1, 3, 2, 0), (2, 3, 0, 1), (1, 0, 2, 3), (2, 1, 3, 0), (2, 0, 3, 1)]
    QUAD_LIST = (5, 1, 4, 0, 3, 2)

    @staticmethod
    def dump(materials, truncated=False):
        tokens = ",".join(f"{slot + 1}:{material}" for slot, material in enumerate(materials)) + (",..." if truncated else "")
        return f"MESHLET transparent list | instances {len(materials)} | materials fnv1a 0000abcd | {tokens}"

    def lists(self, plane_lists=None, quad_lists=None, summary="MESHLETS checks 8 | failures 0 | PASS", second_dump=None, skip=None):
        out = self.fresh()
        plane_lists = self.PLANE_LISTS if plane_lists is None else plane_lists
        quad_lists = [self.QUAD_LIST, self.QUAD_LIST] if quad_lists is None else quad_lists
        for key, materials in zip(LIST_KEYS + LIST_CONTROL_KEYS, list(plane_lists) + list(quad_lists)):
            folder = f16_check.key_dir(out, key)
            folder.mkdir(parents=True)
            if key == skip:
                continue
            lines = [self.dump(materials), "MESHLETS frame 0 | x | transparent 4 | PASS", self.dump(materials)]
            if second_dump is not None and key == LIST_KEYS[0]:
                lines.append(second_dump)
            (folder / "engine.log").write_text("\n".join(lines + [summary, "EXIT 0"]) + "\n")
        folder = f16_check.key_dir(out, LISTS_KEY)
        return self.mod.evaluate_lists_differ(None, LISTS_KEY, self.registry.keys[LISTS_KEY], folder)

    def test_k_seven_distinct_lists_pass_and_the_sorted_control_fails_its_gate(self):
        result = self.lists()
        self.assertTrue(result["pass"], result)
        self.assertEqual((result["distinct"], result["expected"]), (7, 7))
        self.assertEqual(result["lists"][LIST_KEYS[1]], [3, 2, 1, 0])
        self.assertEqual(result["controls"]["sorted-keys"], {"fails_gate": True, "distinct": 1})

    def test_k_each_defect_fails_the_key_or_its_control(self):
        repeated = list(self.PLANE_LISTS)
        repeated[6] = repeated[2]  # shuffle:5 submits the list of shuffle:1
        result = self.lists(plane_lists=repeated)
        self.assertFalse(result["pass"])
        self.assertEqual(result["distinct"], 6)
        self.assertFalse(self.lists(quad_lists=[self.QUAD_LIST, tuple(reversed(self.QUAD_LIST))])["controls"]["sorted-keys"]["fails_gate"])
        self.assertIn("failures 0 | PASS", self.lists(summary="MESHLETS checks 8 | failures 1 | FAIL")["reason"])
        self.assertIn("2 distinct transparent list dumps", self.lists(second_dump=self.dump((3, 2, 1, 0)))["reason"])
        self.assertIn(f"select {LIST_KEYS[3]}", self.lists(skip=LIST_KEYS[3])["reason"])
        single = self.lists(plane_lists=[(0,)] * 7)
        self.assertIn("no order to vary", single["reason"])

    def test_k_a_truncated_dump_compares_its_hash(self):
        mod = self.mod
        folder = self.fresh()
        folder.mkdir(parents=True)
        (folder / "engine.log").write_text(self.dump((0, 1), truncated=True) + "\nMESHLETS checks 8 | failures 0 | PASS\n")
        self.assertEqual(mod._list_of(folder, "k"), (("hash", "0000abcd"), None))

    # --- (j) numpy ----------------------------------------------------------------------------------------------------------------
    def test_j_the_arm_names_the_uv_command_without_numpy(self):
        real_import = __import__

        def refuse(name, *args, **kwargs):
            if name == "numpy" or name.startswith("numpy."):
                raise ImportError("no numpy")
            return real_import(name, *args, **kwargs)

        spec = self.registry.keys["oit-quads@unsorted"]
        with mock.patch("builtins.__import__", side_effect=refuse):
            with self.assertRaisesRegex(RuntimeError, UV):
                self.mod.evaluate_unsorted_arm(None, "oit-quads@unsorted", spec, self.tmp / "none")


if __name__ == "__main__":
    unittest.main(verbosity=1)
