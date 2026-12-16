#!/usr/bin/env python3
"""F16 ticket 04: tests of tools/f16_check.py (no GPU process: a fake `capture`, a fake backend, a temporary key registry).

The second literal copy of the 39 frozen thresholds below is typed from decision 12 (.scratch/f16/decisions/12-references-metrics-
thresholds.md; percent -> fraction, 2^-10 = 0.0009765625, 2^-14 = 0.00006103515625), NOT copied from tools/f16_thresholds.json.
"""
import contextlib
import copy
import fcntl
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import subprocess
import tempfile
import types
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f16_check  # noqa: E402

IDS = [
    "OIT-1", "OIT-2", "OIT-3", "OIT-4", "OIT-5",
    "OVF-1",
    "PR-1",
    "LIT-1", "LIT-2", "LIT-3",
    "SHD-1", "SHD-2", "SHD-3",
    "FOG-1", "FOG-2",
    "RAS-1", "RAS-2", "RAS-3", "RAS-4", "RAS-5", "RAS-6",
    "PYR-1",
    "PAR-1", "PAR-2", "PAR-3", "PAR-4", "PAR-4b", "PAR-5", "PAR-6", "PAR-7",
    "DEC-1", "DEC-2", "DEC-3", "DEC-4", "DEC-5", "DEC-6", "DEC-7", "DEC-8", "DEC-9",
]
COMMON = {"floor_fraction": 0.05, "tie_band_relative": 1e-5, "roi_min_fraction": 0.9}
GATES = {
    "oit1": {"p99": 0.003, "max": 0.005},
    "oit2": {"ulp": 0},
    "oit3": {"count": "exact"},
    "oit4": {"max": 0.005},
    "oit5": {"p99": 0.005},
    "ovf1": {"unlit_ulp": 0, "lit_mean_abs": 0.002},
    "pr1": {"ulp": 0},
    "lit1": {"p99": 0.01, "max": 0.03},
    "lit2": {"p99": 0.01, "max": 0.03},
    "lit3": {"mean": 0.05},
    "shd1": {"mean": 0.05, "p95": 0.15},
    "shd2": {"mean": 0.05, "p95": 0.15},
    "shd3": {"ulp": 0},
    "fog1": {"p99": 0.01},
    "fog2": {"mean": 0.05},
    "ras1": {"mean": 0.005, "p99": 0.02},
    "ras2": {"mean": 0.05, "p95": 0.15},
    "ras3": {"mean_per_pane": 0.01},
    "ras4": {"mean": 0.02, "p95": 0.05},
    "ras5": {"p99": 0.02},
    "ras6": {"mean": 0.005, "p99": 0.02},
    "pyr1": {"level0_ulp": 0, "relative": 0.0009765625, "floor": 0.00006103515625},
    "par1": {"ulp": 0},
    # decision 12: "within the analytic O(dt) bound stated in the ticket" (ticket 30): compared by a rule, see par2_bound_ok
    "par2": {"bound": "within the analytic O(dt) bound stated in the ticket"},
    "par3": {"max_fraction_of_fall_height": 0.01},
    "par4": {"p99": 0.01},
    "par4b": {"count": "exact"},
    "par5": {"mean": 0.05},
    "par6": {"p99": 0.01},
    "par7": {"p99": 0.01},
    "dec1": {"px": 0},
    "dec2": {"max_abs": 0.0009765625},
    "dec3": {"ulp": 0},
    "dec4": {"degrees": 0.2},
    "dec5": {"p99": 0.02},
    "dec6": {"constant_max_abs": 0.002, "textured_mean_abs": 0.002, "normal_degrees": 0.2},
    "dec7": {"max_abs": 0.00001, "max_abs_ssr": 0.0001, "outside_ulp": 0, "guide_emission_ulp": 0},
    "dec8": {"ulp": 0},
    "dec9": {"ulp": 0},
}

# The ticket's capture command (Fixtures, "Capture"), typed here a second time (tests/test_f16_bench_options.cpp has the first).
BIN, DIR = "/b/phosphor", "/o/key"


def literal_capture(scene, order=(), lit=False, tail_signal="hdr"):
    lighting = ["--rt", "on", "--shadows", "rt", "--lighting", "clustered"] if lit else ["--rt", "off", "--shadows", "off", "--lighting", "legacy"]
    return [BIN, "--scene", "procedural", "--bench", "2", "--material-scenario", scene, "--render-path", "visibility", "--geometry-path", "mesh",
            *lighting, "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native",
            "--resolution", "1280x720", "--frames", "8", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing",
            "--pipeline-sync", "--transparency", "on", *order, "--capture-linear", DIR + "/engine.pfm", "--capture-linear-frame", "7",
            "--capture-linear-signal", tail_signal, "--export-reference", DIR + "/snapshot", "--export-reference-frame", "7",
            "--report", DIR + "/report.json"]


def ids_ok(ids):
    """The id check: the literal list of the 39 ids and the count 39."""
    return list(ids) == IDS and len(ids) == 39


# decision 12, common rules: `e = |a - b| / max(b, 0.05 * mean_ROI(b))` on linear luminance (typed from its wording)
RELATIVE_ERROR_TEXT = "e = |a − b| / max(b, 0.05 · mean_ROI(b))"


def normalised(text):
    """Spaces dropped, the minus sign and the middle dot as ASCII, the floor number as its name, `|a-b|` as abs(a-b)."""
    text = text.replace("−", "-").replace("·", "*").replace(" ", "")
    return text.replace("|a-b|", "abs(a-b)").replace("0.05", "floor_fraction")


def relative_error_ok(json_text):
    """The JSON text is the decision's formula (normalised) followed by `on linear luminance`."""
    expected = normalised(RELATIVE_ERROR_TEXT).replace("e=", "", 1)
    return normalised(json_text).replace("onlinearluminance", "") == expected


def par2_bound_ok(json_text):
    """The ticket number is the one the decision defers to (30) and the phrase `analytic O(dt) bound` is present."""
    import re
    return "analytic O(dt) bound" in json_text and re.search(r"ticket (\d+)", json_text) is not None and re.search(r"ticket (\d+)", json_text).group(1) == "30"


def threshold_differences(actual, expected):
    return [k for k in sorted(set(actual) | set(expected)) if k != "par2" and actual.get(k) != expected.get(k)]


class Env(unittest.TestCase):
    """A temporary output folder, key registry folder and GPU lock; the machine's own lock and process table never matter."""

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-check-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.keys = self.tmp / "keys"
        self.keys.mkdir()
        shutil.copy(REPO / "tools/f16_keys/04.py", self.keys / "04.py")
        (self.tmp / "ps.txt").write_text("")
        self.binary = self.tmp / "phosphor"
        self.binary.write_text("#!/bin/sh\n")
        env = mock.patch.dict(os.environ, {"F16_GPU_LOCK_FILE": str(self.tmp / "gpu.lock"), "F16_GPU_LOCK_PS_FILE": str(self.tmp / "ps.txt"),
                                           "F16_GPU_LOCK_POLL": "0.01"})
        env.start()
        self.addCleanup(env.stop)
        self.calls = []
        self.out_counter = 0

    def module(self, ticket, body):
        (self.keys / f"{ticket}.py").write_text(body)

    def out(self):
        self.out_counter += 1
        return self.tmp / f"out{self.out_counter}"

    def main(self, *args, capture=None, backend=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        patches = [mock.patch.object(f16_check, "capture", capture or self.fake_capture())]
        if backend is not None:
            patches.append(mock.patch.object(f16_check, "run_backend", backend))
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                try:
                    code = f16_check.main(["--binary", str(self.binary), "--keys-dir", str(self.keys), *args])
                except SystemExit as exit_:
                    code = exit_.code
        self.stdout, self.stderr = stdout.getvalue(), stderr.getvalue()
        return code

    def fake_capture(self, draws=0, returncode=None, report=None, extra_log="", log=None, pfm=None):
        def fake(command, log_path, timeout, expected=0, env=None):
            self.calls.append((list(command), expected))
            self.envs = getattr(self, "envs", [])
            self.envs.append(env)
            folder = pathlib.Path(log_path).parent
            folder.mkdir(parents=True, exist_ok=True)
            code = expected if returncode is None else returncode
            text = log if log is not None else f"PIPELINES requests 3 | fallbacks 0 (draws {draws})\n"
            pathlib.Path(log_path).write_text(text + extra_log + f"EXIT {code}\n")
            default = {"transparency": {"pass_present": False, "order_shortfall_frames": 0}, "meshlets": {"overflow_frames": 8}}
            if "--force-family" in command:
                default["hardware"] = {"effective_capabilities": "apple9"}
            (folder / "report.json").write_text(json.dumps(report if report is not None else default))
            (folder / "engine.pfm").write_bytes(pfm(command) if pfm else b"native")
            return {"passed": code == expected, "returncode": code, "failures": [] if code == expected else [f"process exit {code}, expected {expected}"]}
        return fake


class Thresholds(unittest.TestCase):
    def test_thresholds_equal_the_literal_copy_of_decision_12(self):
        t = f16_check.THRESHOLDS
        self.assertEqual({k: v for k, v in t["gates"].items() if k != "par2"}, {k: v for k, v in GATES.items() if k != "par2"})
        self.assertTrue(par2_bound_ok(t["gates"]["par2"]["bound"]), t["gates"]["par2"])
        self.assertTrue(relative_error_ok(t["common"]["relative_error"]), t["common"]["relative_error"])
        self.assertFalse(par2_bound_ok("analytic O(dt) bound of ticket 31"))  # controls of the two rules
        self.assertFalse(relative_error_ok("abs(a - b) / max(b, 0.5 * mean_ROI(b)) on linear luminance"))
        self.assertEqual({k: t["common"][k] for k in COMMON}, COMMON)
        self.assertEqual(set(t["common"]), {"relative_error", *COMMON})
        self.assertEqual(t["ids"], IDS)
        self.assertEqual(threshold_differences(t["gates"], GATES), [])

    def test_ids_are_the_literal_39(self):
        self.assertEqual(len(IDS), 39)
        self.assertTrue(ids_ok(f16_check.THRESHOLDS["ids"]))
        self.assertEqual(sorted(f16_check.GATE_IDS), sorted(IDS))
        self.assertEqual(len(f16_check.GATE_IDS), 39)

    def test_control_threshold_edit_is_detected(self):
        edited = copy.deepcopy(f16_check.THRESHOLDS["gates"])
        edited["oit1"]["p99"] = 0.004
        self.assertEqual(threshold_differences(edited, GATES), ["oit1"])

    def test_control_id_missing_is_detected(self):
        ids = list(f16_check.THRESHOLDS["ids"])
        for missing in ("PYR-1", "PR-1"):
            self.assertFalse(ids_ok([i for i in ids if i != missing]), missing)

    def test_every_id_has_a_key_and_a_control_and_the_temporal_row_has_a_key(self):
        registry = f16_check.load_registry()
        table = f16_check.gate_table(registry)
        for gate_id in IDS:
            keys = [n for n, s in registry.keys.items() if s["gate"] == gate_id]
            self.assertTrue(keys, gate_id)
            self.assertTrue(any(registry.keys[n]["controls"] for n in keys), gate_id)
            self.assertIn(gate_id, table)
        self.assertTrue([n for n, s in registry.keys.items() if s["gate"] == "temporal"])

    def test_temporal_thresholds_are_the_object_of_f13_f14_check(self):
        import f13_f14_check
        self.assertIs(f16_check.temporal_thresholds(), f13_f14_check.THRESHOLDS)

    def test_the_registry_holds_no_number(self):
        registry = f16_check.load_registry()
        for name, spec in registry.keys.items():
            self.assertEqual(f16_check._numbers(spec), [], name)
            self.assertIsInstance(spec["threshold"] if spec["threshold"] is None else spec["threshold"], (str, type(None)))
        for spec in registry.keys.values():
            if spec["threshold"] is not None:
                self.assertIn(spec["threshold"], f16_check.THRESHOLDS["gates"])


class Registry(Env):
    def test_on_this_tree_every_gate_is_pending_and_green_exits_1(self):
        registry = f16_check.load_registry(self.keys)
        self.assertEqual(registry.activated, set())
        table = f16_check.gate_table(registry)
        self.assertFalse(any(row["active"] for row in table.values()))
        self.assertEqual(set(table), {*IDS, "temporal"})

    def test_the_owners_of_the_oit_keys_and_the_per_owner_placeholders(self):
        registry = f16_check.load_registry(self.keys)
        k = registry.keys
        self.assertEqual({n: k[n]["owner"] for n in ("oit-planes-1", "oit-planes-4@orders", "oit-occluded")}, {"oit-planes-1": "09b", "oit-planes-4@orders": "09b", "oit-occluded": "09b"})
        self.assertEqual(k["oit-quads/order=sorted"]["owner"], "10")
        self.assertEqual(k["oit-quads"]["owner"], "11")
        self.assertEqual(k["oit-quads@count"]["owner"], "10")
        self.assertEqual(k["pending:LIT-2:15b"]["scene"], None)
        for owner in ("20b", "26b", "35b", "42"):
            self.assertIn(f"pending:temporal:{owner}", k)
        for name in ("oit-partial-render", "ras-dispersion@model", "ras-dispersion@overflow", "particles-fog", "particles-soft", "dec-overflow",
                     "dec-overflow-textured", "dec-overflow-normal", "lit-grid-half/bg=1", "vc-unlit-blend/bg=1", "fog-pane@csm",
                     "cull-lit/normal-tex=1", "activation-sequence", "absence", "clip-blend-orbit/lag=1", "blend-fog"):
            self.assertIn(name, k)
        for name, spec in k.items():
            self.assertEqual(len(spec["owner"].split()), 1, name)

    def test_a_module_activating_one_key_activates_that_key_and_not_its_gate(self):
        self.module("10", 'KEYS = {}\nACTIVATES = ["oit-quads/order=sorted"]\n')
        registry = f16_check.load_registry(self.keys)
        self.assertEqual(f16_check.key_state(registry, "oit-quads/order=sorted"), "active")
        self.assertEqual(f16_check.key_state(registry, "oit-quads"), "pending")
        table = f16_check.gate_table(registry)
        self.assertFalse(table["OIT-5"]["active"])

    def test_a_module_activating_every_oit1_and_oit2_key_activates_exactly_those_two_ids(self):
        keys = ["oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4", "oit-occluded", "oit-planes-4@orders"]
        self.module("09b", f"KEYS = {{}}\nACTIVATES = {keys!r}\n")
        registry = f16_check.load_registry(self.keys)
        table = f16_check.gate_table(registry)
        self.assertEqual(sorted(g for g, row in table.items() if row["active"]), ["OIT-1", "OIT-2"])

    def test_an_unknown_key_and_a_key_of_another_owner_are_errors(self):
        self.module("10", 'KEYS = {}\nACTIVATES = ["no-such-key"]\n')
        with self.assertRaises(f16_check.RegistryError):
            f16_check.load_registry(self.keys)
        self.assertEqual(self.main("--out", str(self.out())), 2)
        self.module("10", 'KEYS = {}\nACTIVATES = ["oit-planes-1"]\n')  # owned by 09b
        with self.assertRaises(f16_check.RegistryError):
            f16_check.load_registry(self.keys)
        self.assertEqual(self.main("--out", str(self.out())), 2)

    def test_a_placeholder_is_retired_by_its_owner(self):
        self.module("15b", 'KEYS = {"lit-real": {"gate": "LIT-2", "kind": "capture", "owner": "15b", "threshold": "lit2", "controls": ["visibility"], '
                           '"scene": None, "gated": True}}\nACTIVATES = ["lit-real", "pending:LIT-2:15b"]\n')
        registry = f16_check.load_registry(self.keys)
        self.assertEqual(f16_check.key_state(registry, "pending:LIT-2:15b"), "retired")
        self.assertEqual(f16_check.key_state(registry, "lit-real"), "active")
        self.assertNotIn("pending:LIT-2:15b", f16_check.gate_table(registry)["LIT-2"]["keys"])
        self.assertFalse(f16_check.gate_table(registry)["LIT-2"]["active"])  # 15a is still pending

    def test_a_number_in_a_module_and_a_duplicate_key_are_errors(self):
        self.module("15b", 'KEYS = {"lit-real": {"gate": "LIT-2", "kind": "capture", "owner": "15b", "threshold": "lit2", "controls": [], '
                           '"scene": None, "gated": True, "tolerance": 0.01}}\n')
        with self.assertRaises(f16_check.RegistryError):
            f16_check.load_registry(self.keys)
        self.module("15b", 'KEYS = {"oit-planes-1": {"gate": "OIT-1", "kind": "capture", "owner": "15b", "threshold": "oit1", "controls": [], '
                           '"scene": None, "gated": True}}\n')
        with self.assertRaises(f16_check.RegistryError):
            f16_check.load_registry(self.keys)

    def test_a_threshold_that_is_not_a_json_key_is_an_error(self):
        self.module("15b", 'KEYS = {"lit-real": {"gate": "LIT-2", "kind": "capture", "owner": "15b", "threshold": "0.01", "controls": [], '
                           '"scene": None, "gated": True}}\n')
        with self.assertRaises(f16_check.RegistryError):
            f16_check.load_registry(self.keys)

    def test_modules_load_in_name_order(self):
        self.module("09b", "KEYS = {}\n")
        self.module("13b", "KEYS = {}\n")
        self.module("10", "KEYS = {}\n")
        self.assertEqual(f16_check.load_registry(self.keys).modules, ["04", "09b", "10", "13b"])

    def test_the_bench_scenes_of_the_registry_are_the_ten_names(self):
        registry = f16_check.load_registry(self.keys)
        scenes = {s["scene"].split("/")[0] for s in registry.keys.values() if s["scene"]}
        self.assertEqual(scenes, {"oit-backdrop", "oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4", "oit-planes-6", "oit-planes-8",
                                  "oit-quads", "oit-absorbers", "oit-occluded"})
        captures = [n for n, s in registry.keys.items() if f16_check.has_capture(s)]
        self.assertEqual(len(captures), 23)  # the 23 OIT captures of the ticket


class Commands(Env):
    def spec(self, name):
        return f16_check.load_registry(self.keys).keys[name]

    def test_capture_command_equals_the_literal_of_the_ticket(self):
        self.assertEqual(f16_check.capture_command(BIN, self.spec("oit-planes-4"), DIR), literal_capture("oit-planes-4"))
        self.assertEqual(f16_check.capture_command(BIN, self.spec("oit-quads/order=sorted"), DIR), literal_capture("oit-quads/order=sorted"))
        self.assertEqual(f16_check.capture_command(BIN, self.spec("oit-planes-4@order-shuffle-3"), DIR),
                         literal_capture("oit-planes-4", order=["--debug-oit-order", "shuffle:3"]))
        self.assertEqual(f16_check.capture_command(BIN, self.spec("oit-planes-4@order-reversed"), DIR),
                         literal_capture("oit-planes-4", order=["--debug-oit-order", "reversed"]))

    def test_the_lit_variant_carries_its_lighting_fields(self):
        spec = dict(self.spec("oit-planes-4"), scene="oit-planes-4/light=1")
        self.assertEqual(f16_check.capture_command(BIN, spec, DIR), literal_capture("oit-planes-4/light=1", lit=True))

    def test_extra_replaces_an_option_already_present_and_never_duplicates_it(self):
        command = f16_check.capture_command(BIN, self.spec("oit-planes-4"), DIR, extras=["--transparency", "off"])
        self.assertEqual(command.count("--transparency"), 1)
        self.assertEqual(command[command.index("--transparency") + 1], "off")
        self.assertEqual(f16_check.capture_command(BIN, self.spec("oit-planes-4@transparency-off"), DIR), command)
        added = f16_check.capture_command(BIN, self.spec("oit-planes-4"), DIR, extras=["--debug-async-compute"])
        self.assertIn("--debug-async-compute", added)
        self.assertLess(added.index("--debug-async-compute"), added.index("--capture-linear"))

    def test_signal_family_and_overflow_options(self):
        spec = self.spec("oit-planes-4")
        command = f16_check.capture_command(BIN, spec, DIR, signal="opaque")
        self.assertEqual(command, literal_capture("oit-planes-4", tail_signal="opaque"))
        apple = f16_check.capture_command(BIN, spec, DIR, family="apple9")
        self.assertEqual(apple[-2:], ["--force-family", "apple9"])
        self.assertIn("--pipeline-sync", apple)
        overflow = f16_check.capture_command(BIN, spec, DIR, variant="overflow")
        self.assertEqual(overflow[-4:], ["--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"])
        self.assertEqual(overflow[:-4], literal_capture("oit-planes-4"))

    def test_plan_mode_lists_every_key_and_runs_nothing(self):
        out = self.out()
        self.assertEqual(self.main("--out", str(out)), 0)
        plan = json.loads((out / "plan.json").read_text())
        self.assertEqual(plan["state"], "NOT_EXECUTED")
        self.assertEqual(len([k for k, v in plan["plan"].items() if "capture" in v]), 23)
        self.assertEqual(self.calls, [])
        self.assertEqual(len(plan["gates"]), 40)
        self.assertTrue(all(row["active"] is False for row in plan["gates"].values()))
        self.assertEqual(plan["plan"]["particles-fog"]["state"], "pending")
        self.assertNotIn("capture", plan["plan"]["particles-fog"])  # no bench scene yet: listed, never captured


class Runs(Env):
    def setUp(self):
        super().setUp()
        # Closure attempt 7 (WP D1, device run of 10.10): these cases test a process that holds no GPU lock yet; the battery runs
        # f6_check's ctest inside its weight-2 GPU hold, whose F16_HEAVY_LOCK_WEIGHT=2 makes the tools (rightly) skip their own lock.
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("F16_HEAVY_LOCK_WEIGHT", None)

    def test_red_state_run_and_evaluate_confirm_red_and_green_exits_1(self):
        out = self.out()
        self.assertEqual(self.main("--run", "--expect", "red", "--out", str(out)), 0, self.stderr + self.stdout)
        self.assertEqual(len(self.calls), 23)  # one process per capture
        self.assertEqual(self.main("--evaluate", "--expect", "red", "--out", str(out)), 0)
        self.assertEqual(self.main("--evaluate", "--expect", "green", "--out", str(out)), 1)
        results = json.loads((out / "results.json").read_text())
        pending = [e for e in results["entries"] if e["state"] == "pending"]
        self.assertTrue(pending)
        self.assertTrue(all(e["result"]["pass"] is False for e in pending))

    def test_a_successful_run_prints_nothing_the_gate_log_rule_forbids(self):
        self.assertEqual(self.main("--run", "--out", str(self.out()), "--only", "oit-planes-2"), 0)
        for pattern in ("error:", "[ERROR]", "| FAIL", "failed assertion"):
            self.assertNotIn(pattern, self.stdout + self.stderr)

    def test_a_pending_key_that_passes_its_gate_is_an_unexpected_green(self):
        self.module("05", 'def passing(context, name, spec, folder):\n    return {"pass": True}\nKEYS = {}\nKINDS = {"oit-blend": passing}\n')
        self.assertEqual(self.main("--run", "--expect", "red", "--out", str(self.out()), "--only", "oit-planes-2"), 1)
        # control: without the evaluator the same pending key fails its gate and the red state is confirmed
        (self.keys / "05.py").unlink()
        self.assertEqual(self.main("--run", "--expect", "red", "--out", str(self.out()), "--only", "oit-planes-2"), 0)

    def test_a_refused_reference_is_a_failed_key_and_any_other_value_error_is_internal(self):
        # battery attempt 4 (2026-12-04): oit_exact refuses a jittered camera (--upscaler temporal) with f16_reference.ReferenceRefused
        refuse = ('class ReferenceRefused(ValueError):\n    pass\n'
                  'def refuse(context, name, spec, folder):\n    raise ReferenceRefused("m.json: a jittered camera is refused")\n'
                  'KEYS = {}\nKINDS = {"oit-blend": refuse}\n')
        self.module("05", refuse)
        self.assertEqual(self.main("--run", "--expect", "red", "--out", str(self.out()), "--only", "oit-planes-2"), 0)
        self.assertIn("refused oit-planes-2: reference refused: m.json: a jittered camera is refused", self.stdout)
        # control: another ValueError of an evaluator is still an internal error, never a gate result
        self.module("05", refuse.replace("raise ReferenceRefused(", "raise ValueError("))
        self.assertEqual(self.main("--run", "--expect", "red", "--out", str(self.out()), "--only", "oit-planes-2"), 5)
        self.assertNotIn("refused oit-planes-2", self.stdout)

    def test_an_invalid_key_run_does_not_hide_the_verdict_of_the_later_keys(self):
        # closure a7 (WP CSM): a void evaluator (RuntimeError) used to end the invocation: the keys after it got no verdict and no results.json
        self.module("05", 'def voids(context, name, spec, folder):\n    if name == "oit-planes-2":\n        raise RuntimeError("precondition: the signal is below 1")\n'
                          '    return {"pass": True}\nKEYS = {}\nKINDS = {"oit-blend": voids}\n')
        out = self.out()
        self.assertEqual(self.main("--run", "--expect", "red", "--out", str(out), "--only", "oit-planes-2", "--only", "oit-planes-3"), 5)
        entries = {e["key"]: e for e in json.loads((out / "results.json").read_text())["entries"]}
        self.assertEqual(set(entries), {"oit-planes-2", "oit-planes-3"})
        self.assertIs(entries["oit-planes-2"]["result"]["evaluator_error"], True)
        self.assertIn("precondition: the signal is below 1", entries["oit-planes-2"]["result"]["reason"])
        self.assertIs(entries["oit-planes-2"]["expectation"]["met"], False)
        self.assertIs(entries["oit-planes-3"]["result"]["pass"], True)   # the later key has its own verdict
        self.assertNotIn("evaluator_error", entries["oit-planes-3"]["result"])
        self.assertIn("invalid oit-planes-2: invalid run: precondition", self.stderr)
        self.assertIn("INVALID_RUN (exit 5)", self.stdout)
        # control: a key that REPORTS an invalid case through its result (`{"pass": False, "invalid": True}`, the decal / clip keys) is an ordinary failed key
        # (exit 1), not an evaluator error (exit 5)
        self.module("05", 'def reports(context, name, spec, folder):\n    return {"pass": False, "invalid": True, "reason": "a case is missing"}\n'
                          'KEYS = {}\nKINDS = {"oit-blend": reports}\n')
        self.assertEqual(self.main("--run", "--expect", "green", "--out", str(self.out()), "--only", "oit-planes-2", "--only", "oit-planes-3"), 1)
        # control: a registry error raised from an evaluator still ends the invocation as a usage error, it is not an invalid key run
        self.module("05", 'import f16_check\ndef bad(context, name, spec, folder):\n    raise f16_check.RegistryError("malformed")\n'
                          'KEYS = {}\nKINDS = {"oit-blend": bad}\n')
        self.assertEqual(self.main("--run", "--expect", "red", "--out", str(self.out()), "--only", "oit-planes-2", "--only", "oit-planes-3"), 2)

    def test_a_control_that_passes_its_gate_exits_3(self):
        self.module("05", 'def bad(context, name, spec, folder):\n    return {"pass": False, "controls": {"submission-order": {"fails_gate": False}}}\n'
                          'KEYS = {}\nKINDS = {"oit-blend": bad}\n')
        self.assertEqual(self.main("--run", "--out", str(self.out()), "--only", "oit-planes-2"), 3)
        self.module("05", 'def good(context, name, spec, folder):\n    return {"pass": False, "controls": {"submission-order": {"fails_gate": True}}}\n'
                          'KEYS = {}\nKINDS = {"oit-blend": good}\n')
        self.assertEqual(self.main("--run", "--out", str(self.out()), "--only", "oit-planes-2"), 0)

    def test_a_held_lock_exits_4(self):
        with open(self.tmp / "gpu.lock", "a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                self.assertEqual(self.main("--run", "--out", str(self.out()), "--only", "oit-backdrop"), 4)
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.main("--run", "--out", str(self.out()), "--only", "oit-backdrop"), 0)  # control: the lock is free again

    def test_wait_lock_waits_for_the_lock_instead_of_exiting_4(self):
        """Closure attempt 7 (WP EXCL): a held lock exits 4 without --wait-lock and is waited for with it."""
        import threading
        handle = open(self.tmp / "gpu.lock", "a+")
        fcntl.flock(handle, fcntl.LOCK_EX)
        self.assertEqual(self.main("--run", "--out", str(self.out()), "--only", "oit-backdrop"), 4)
        timer = threading.Timer(0.3, lambda: (fcntl.flock(handle, fcntl.LOCK_UN), handle.close()))
        timer.start()
        self.addCleanup(timer.cancel)
        self.assertEqual(self.main("--run", "--wait-lock", "--out", str(self.out()), "--only", "oit-backdrop"), 0, self.stderr)
        self.assertEqual(len(self.calls), 1)

    def test_a_running_gpu_process_exits_4(self):
        (self.tmp / "ps.txt").write_text("4242 1 /x/phosphor\n")
        self.assertEqual(self.main("--run", "--out", str(self.out()), "--only", "oit-backdrop"), 4)
        self.assertEqual(self.calls, [])

    def test_a_capture_with_fallback_draws_exits_6(self):
        self.assertEqual(self.main("--run", "--out", str(self.out()), "--only", "oit-backdrop", capture=self.fake_capture(draws=3)), 6)
        self.assertEqual(self.main("--run", "--out", str(self.out()), "--only", "oit-backdrop", capture=self.fake_capture(draws=0)), 0)

    def test_the_measured_fallback_draws_decide_when_the_capture_frame_is_measured(self):
        # battery attempt 4 (2026-12-04): the late / async-compile keys draw their first frame with the generic forward pipeline
        # (start-up total 8) and none after the warm-up; the capture frame 7 of the default command is not before --warmup 0
        def report(measured):
            pipelines = {"fallbackDraws": 8}
            if measured is not None:
                pipelines["measured"] = {"fallbackDraws": measured}
            return {"transparency": {"pass_present": False, "order_shortfall_frames": 0}, "meshlets": {"overflow_frames": 8}, "pipelines": pipelines}
        run = lambda r: self.main("--run", "--out", str(self.out()), "--only", "oit-backdrop", capture=self.fake_capture(draws=8, report=r))
        self.assertEqual(run(report(0)), 0)
        self.assertEqual(run(report(2)), 6)     # a draw in the measured window still invalidates the capture
        self.assertEqual(run(report(None)), 6)  # no measured counter: the start-up total of the log, as before
        self.assertEqual(run(report("0")), 6)   # not an integer: the log total

    def test_a_suffixed_folder_that_is_a_registered_keys_folder_is_named_in_the_usage_error(self):
        # battery attempt 4 (2026-12-04): ras-dispersion under --family apple9 landed in the folder of the registered ras-dispersion@apple9;
        # closure attempt 7 (WP EXCL): the family folders live in <out>/family-apple9/, so that collision is gone and the note stays for others
        registry = types.SimpleNamespace(keys={"ras-dispersion": {}, "ras-dispersion@apple9": {}, "oit-backdrop": {}, "k/rig=a": {}, "k_rig_a@x": {}})
        self.assertEqual(f16_check.suffix_collision(registry, "ras-dispersion", "@apple9"), "")
        self.assertEqual(f16_check.suffix_collision(registry, "ras-dispersion", ""), "")       # a plain run has no suffix to collide
        self.assertIn("registered key k_rig_a@x", f16_check.suffix_collision(registry, "k/rig=a", "@x"))  # sanitised names compare

    def test_family_folders_live_in_their_own_directory_and_keep_their_leaf_names(self):
        """Closure attempt 7 (WP EXCL, task 4): `ras-dispersion` under --family apple9 and the registered RAS-6 key `ras-dispersion@apple9`
        had the same folder (failing first: the old rule gave both `<out>/ras-dispersion@apple9`)."""
        out = self.tmp / "o"
        family = f16_check.key_dir(out, "ras-dispersion", "@apple9")
        self.assertNotEqual(family, f16_check.key_dir(out, "ras-dispersion@apple9"))
        self.assertEqual(family, out / "family-apple9" / "ras-dispersion@apple9")
        self.assertEqual(f16_check.key_dir(out, "a/b=c", "@overflow@apple9@validate"), out / "family-apple9" / "a_b_c@overflow@apple9@validate")
        self.assertEqual(f16_check.key_dir(out, "k", "@overflow@validate"), out / "k@overflow@validate")  # control: no family, no directory
        self.assertEqual(f16_check.key_dir(out, "k@apple9"), out / "k@apple9")  # a registered @apple9 key keeps its plain folder
        # a sibling a key module derives next to its folder (folder.parent / (other + suffix)) is the family folder of the other key
        self.assertEqual(family.parent / ("oit-backdrop" + family.name[len("ras-dispersion"):]), f16_check.key_dir(out, "oit-backdrop", "@apple9"))

    def test_the_f16_self_check_pass_lines_are_no_validation_messages_and_their_failures_are(self):
        # battery attempt 4 (2026-12-04): row 22 stopped at the warning oit-planes-1@overflow-opaque's control flag announces
        allowed = ["PARTICLES checks 255 | failures 0 | PASS",
                   "PARTICLES frame 1 step 1 | count ok | order ok | drops ok | state ok (1 skipped: depth collision) | sort ok (slices 1, control 0) | PASS",
                   "PARTICLES frame 9 step 9 | count ok | order ok | drops ok | state ok | sort ok (identity) | PASS",
                   "LIGHTING check frame 0 | PASS", "DECALS check frame 0 | PASS missing 0 outside-band 0 band 0 counter 2384 nonzero 2384",
                   "DECALS check frame 0 | absent", "DEPTHCOPY frame 3 | texels 1280 x 720 | mismatches 0 | PASS",
                   "METALFX-LIFETIME adopted 1 released 0 cycle-released 1 retained 0 unknown 0 wrapped 0 max-release-us 2519 framework 41.1 release on | PASS",
                   "[WARN] [2026-12-04 06:44:59] /x/src/renderer/overflow_skip.cpp:124: Visibility overflow fallback: overflow skip not served "
                   "(--debug-transparency-corrupt overflow-opaque); transparent instances are drawn opaque by this pass if the frame overflows",
                   "LOBE-GUIDE check frame 63 | pixels 43116 extended 41364 base 1752 unverified 0 | PASS",
                   # the framework notice of every flexible specialisation (docs/opt-log.md:186-192) and its headers
                   "2026-12-04 06:50:32.799 phosphor[31034:59738321] Render Pipeline with Descriptor Validation",
                   "2026-12-04 06:50:32.824 phosphor[31034:59738321] Render Pipeline Descriptor for Specialization Validation",
                   "2026-12-04 06:50:32.824 phosphor[31034:59738321] Render Pipeline by Specialization with Descriptor Validation",
                   "blend state set to disabled, but blending substate set to Unspecialized. Blending substate is ignored.",
                   "[INFO] anything", "EXIT 0"]
        folder = self.tmp / "validate-pass"
        folder.mkdir()
        (folder / "engine.log").write_text("\n".join(allowed) + "\n")
        self.assertEqual(f16_check.validation_problems(folder, None), [])
        # controls: the failing forms of the same checks stay messages
        for bad in ("PARTICLES checks 255 | failures 1 | FAIL", "LIGHTING check frame 0 | FAIL",
                    "DEPTHCOPY frame 3 | texels 1280 x 720 | mismatches 4 | FAIL",
                    "METALFX-LIFETIME adopted 1 released 0 cycle-released 0 retained 1 unknown 1 wrapped 0 max-release-us 1 framework 41.1 release off | FAIL",
                    "DECALS check frame 0 | FAIL missing 3 outside-band 0 band 0 counter 2384 nonzero 2381",
                    "[WARN] x: overflow skip not served (no skip pipeline); transparent instances are drawn opaque by this pass if the frame overflows",
                    "LOBE-GUIDE check frame 63 | FAIL (snapshot pass did not run)", "Redundant call to setRenderPipelineState."):
            folder = self.tmp / f"validate-bad-{abs(hash(bad))}"
            folder.mkdir()
            (folder / "engine.log").write_text("\n".join(allowed + [bad]) + "\n")
            self.assertEqual(len(f16_check.validation_problems(folder, None)), 1, bad)

    def test_a_capture_frame_inside_the_warm_up_is_not_measured(self):
        measured = f16_check.capture_frame_measured
        self.assertTrue(measured(["x", "--warmup", "0", "--capture-linear-frame", "7"]))
        self.assertTrue(measured(["x", "--capture-linear-frame", "7"]))
        self.assertTrue(measured(["x", "--warmup", "120", "--capture-linear-frame", "120"]))
        self.assertFalse(measured(["x", "--warmup", "120", "--capture-linear-frame", "119"]))
        self.assertFalse(measured(["x", "--warmup", "0"]))
        report = {"pipelines": {"fallbackDraws": 8, "measured": {"fallbackDraws": 0}}}
        log = "PIPELINES requests 3 | fallbacks 0 (draws 8)\n"
        self.assertEqual(f16_check.captured_fallback_draws(log, report, True), 0)
        self.assertEqual(f16_check.captured_fallback_draws(log, report, False), 8)  # control: outside the window the log total

    def test_a_fallback_draw_in_a_captured_frame_inside_the_warm_up_fails(self):
        """Closure attempt 7 (WP EXCL, task 2), failing first.  `particles-pool-late@async-compile` captures frame 7 inside a warm-up of 128 and
        omits --pipeline-sync.  The WP STEPS rule judged it on the measured window (frames >= 128), so a fallback draw IN frame 7 passed: the
        engine waits for the final pipelines only before a --capture frame and a linear capture of signal >= 6, not before an hdr capture.
        The report's pipelines.lastFallbackFrame (src/pipeline/pipeline_registry.h) judges the captured frames."""
        late = ["x", "--warmup", "128", "--capture-linear", "e.pfm", "--capture-linear-frame", "7", "--export-reference", "s",
                "--export-reference-frame", "7"]
        log = "PIPELINES requests 3 | fallbacks 0 (draws 8)\n"
        injected = {"pipelines": {"fallbackDraws": 8, "lastFallbackFrame": 7, "measured": {"fallbackDraws": 0}}}
        self.assertEqual(f16_check.captured_fallback_draws(log, injected, True), 0)  # the WP STEPS rule accepted the injected draw
        self.assertEqual(f16_check.process_fallback_draws(log, injected, late), 8)  # now it fails
        first_frame_only = {"pipelines": {"fallbackDraws": 8, "lastFallbackFrame": 0, "measured": {"fallbackDraws": 0}}}
        self.assertEqual(f16_check.process_fallback_draws(log, first_frame_only, late), 0)  # the F3 first-frame draws precede the capture
        self.assertEqual(f16_check.process_fallback_draws(log, {"pipelines": {"fallbackDraws": 8, "lastFallbackFrame": 6}}, late), 0)
        self.assertEqual(f16_check.process_fallback_draws(log, {"pipelines": {"fallbackDraws": 8, "measured": {"fallbackDraws": 0}}}, late), 8)  # no frame: start-up total
        self.assertEqual(f16_check.process_fallback_draws(log, {"pipelines": {"fallbackDraws": 9, "lastFallbackFrame": 0}}, late), 8)  # disagrees with the log
        self.assertEqual(f16_check.process_fallback_draws(log, {"pipelines": {"fallbackDraws": 8, "lastFallbackFrame": None}}, late), 8)
        self.assertEqual(f16_check.process_fallback_draws("PIPELINES requests 3 | fallbacks 0 (draws 0)\n",
                                                          {"pipelines": {"fallbackDraws": 0, "lastFallbackFrame": None}}, late), 0)
        export_first = late[:6] + ["--export-reference", "s", "--export-reference-frame", "5"]  # the earliest captured frame counts
        self.assertEqual(f16_check.process_fallback_draws(log, {"pipelines": {"fallbackDraws": 8, "lastFallbackFrame": 6}}, export_first), 8)
        spec, status = {"scene": "particles-pool-late"}, {"passed": True}
        for report, problems in ((first_frame_only, 0), (injected, 1)):
            folder = self.tmp / f"late-{problems}"
            folder.mkdir()
            (folder / "engine.log").write_text(log)
            (folder / "report.json").write_text(json.dumps(report))
            self.assertEqual(len(f16_check.capture_problems("k", spec, folder, status, command=late)), problems)

    def test_the_judged_start_is_the_first_judged_frame_or_the_warm_up(self):
        first = f16_check.first_judged_frame
        self.assertEqual(first(["x", "--capture-linear", "e", "--capture-linear-frame", "10", "--capture-linear-accumulate", "4"]), 7)
        self.assertEqual(first(["x", "--capture-linear", "e"]), 0)  # the engine's default capture frame
        self.assertEqual(first(["x", "--capture-linear-sequence", "d", "--capture-linear-frame", "9"]), 0)
        self.assertEqual(first(["x", "--warmup", "128"]), 0)  # nothing named: every frame
        particles = ["x", "--warmup", "128", "--debug-particles", "1", "--debug-particles-dump", "d"]
        self.assertEqual(first(particles, {"particles": {"first_step_frame": 60}}), 60)  # the checks and dumps start at the first step
        self.assertEqual(first(particles, {"particles": {}}), 0)
        log = "PIPELINES requests 3 | fallbacks 0 (draws 8)\n"
        step = lambda last: {"particles": {"first_step_frame": 60}, "pipelines": {"fallbackDraws": 8, "lastFallbackFrame": last}}
        self.assertEqual(f16_check.process_fallback_draws(log, step(59), particles), 0)
        self.assertEqual(f16_check.process_fallback_draws(log, step(60), particles), 8)  # a fallback draw in the first checked step
        # history: a key judged on its measured window before is never judged on fewer frames (warm-up 0, capture frame 7)
        plain = ["x", "--warmup", "0", "--capture-linear", "e", "--capture-linear-frame", "7"]
        self.assertEqual(f16_check.process_fallback_draws(log, {"pipelines": {"fallbackDraws": 8, "lastFallbackFrame": 3}}, plain), 8)
        self.assertTrue(f16_check.capture_window_measured(["x", "--warmup", "120", "--capture-linear-frame", "120"]))
        self.assertFalse(f16_check.capture_window_measured(["x", "--warmup", "120", "--capture-linear-frame", "119"]))

    def test_a_capture_without_a_pipeline_summary_exits_6(self):
        self.assertEqual(self.main("--run", "--out", str(self.out()), "--only", "oit-backdrop", capture=self.fake_capture(log="nothing\n")), 6)

    def test_a_non_empty_key_folder_and_an_unknown_key_are_usage_errors(self):
        out = self.out()
        (out / "oit-backdrop").mkdir(parents=True)
        (out / "oit-backdrop" / "old").write_text("x")
        self.assertEqual(self.main("--run", "--out", str(out), "--only", "oit-backdrop"), 2)
        self.assertEqual(self.main("--out", str(self.out()), "--only", "no-such-key"), 2)

    def test_a_scene_without_blended_surfaces_must_not_report_the_pass(self):
        bad = {"transparency": {"pass_present": True}, "meshlets": {"overflow_frames": 8}}
        self.assertEqual(self.main("--run", "--out", str(self.out()), "--only", "oit-backdrop", capture=self.fake_capture(report=bad)), 6)

    def test_report_only_selects_the_ungated_keys(self):
        registry = f16_check.load_registry(self.keys)
        names = f16_check.select(registry, (), report_only=True)
        self.assertTrue(names)
        self.assertTrue(all(not registry.keys[n]["gated"] and registry.keys[n]["kind"] != "support" for n in names))


OVERFLOW_LOG = ("MESHLETS frame 0 | history valid (generation 1, last reset: none) | candidates 0 | ambiguous A 0 B 0 | occluded B 0 | FAIL | overflow: overflow 1 gate 0 (capacity 4); \n"
                "MESHLETS checks 8 | failures 8 | FAIL\nGPU-SCENE checks 8 | failures 0 | PASS\n")


class Overflow(Env):
    def run_overflow(self, returncode=None, report=None, log=OVERFLOW_LOG, extra=""):
        return self.main("--run", "--variant", "overflow", "--out", str(self.out()), "--only", "oit-backdrop",
                         capture=self.fake_capture(returncode=returncode if returncode is not None else 1, report=report, extra_log=log + extra))

    def test_a_forced_overflow_run_is_accepted_and_its_argv_ends_with_the_two_options(self):
        self.assertEqual(self.run_overflow(), 0, self.stderr)
        command, expected = self.calls[-1]
        self.assertEqual(expected, 1)
        self.assertEqual(command[-4:], ["--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"])

    def test_exit_0_exit_2_seven_overflow_frames_and_another_failing_check_are_invalid(self):
        self.assertEqual(self.run_overflow(returncode=0), 6)  # overflow not forced
        self.assertEqual(self.run_overflow(returncode=2), 6)
        short = {"transparency": {"pass_present": False}, "meshlets": {"overflow_frames": 7}}
        self.assertEqual(self.run_overflow(report=short), 6)
        self.assertEqual(self.run_overflow(extra="LIGHTING check frame 3 | FAIL\n"), 6)
        reason = OVERFLOW_LOG.replace("overflow: overflow", "candidates: reference total exceeds the capacity")
        self.assertEqual(self.run_overflow(log=reason), 6)  # a meshlet failure that is not the forced overflow
        self.assertEqual(self.run_overflow(), 0)  # control: the valid run is still accepted

    def test_the_directory_carries_the_variant_suffix(self):
        out = self.out()
        self.assertEqual(self.main("--run", "--variant", "overflow", "--out", str(out), "--only", "oit-backdrop",
                                   capture=self.fake_capture(returncode=1, extra_log=OVERFLOW_LOG)), 0)
        self.assertTrue((out / "oit-backdrop@overflow" / "report.json").is_file())

    def test_a_short_transparent_order_icb_voids_every_capture_and_a_forced_overflow_must_report_the_count(self):
        # F16 closure (OIT5, second review: guard = detection, bound proven): a nonzero transparency.order_shortfall_frames is never
        # shipped, in a forced-overflow capture and in a plain one; f16_check's own forced-overflow captures must carry the key.
        short = {"transparency": {"pass_present": False, "order_shortfall_frames": 3, "order_shortfall_first_frame": 0},
                 "meshlets": {"overflow_frames": 8}}
        self.assertEqual(self.run_overflow(report=short), 6)
        missing = {"transparency": {"pass_present": False}, "meshlets": {"overflow_frames": 8}}
        self.assertEqual(self.run_overflow(report=missing), 6)
        bad_type = {"transparency": {"pass_present": False, "order_shortfall_frames": "0"}, "meshlets": {"overflow_frames": 8}}
        self.assertEqual(self.run_overflow(report=bad_type), 6)
        self.assertEqual(self.main("--run", "--out", str(self.out()), "--only", "oit-backdrop", capture=self.fake_capture(report=short)), 6)
        # Third review item 4: a forced-overflow report without the transparency object, and a PLAIN capture whose report shows overflow
        # frames but lacks the key (or the object), are rejected.
        self.assertEqual(self.run_overflow(report={"meshlets": {"overflow_frames": 8}}), 6)
        self.assertEqual(self.main("--run", "--out", str(self.out()), "--only", "oit-backdrop", capture=self.fake_capture(report=missing)), 6)
        self.assertEqual(self.main("--run", "--out", str(self.out()), "--only", "oit-backdrop",
                                   capture=self.fake_capture(report={"meshlets": {"overflow_frames": 3}})), 6)
        # Controls: the count 0 is accepted in both, and a plain capture without overflow frames needs no key (an older report).
        self.assertEqual(self.run_overflow(), 0, self.stderr)
        self.assertEqual(self.main("--run", "--out", str(self.out()), "--only", "oit-backdrop", capture=self.fake_capture()), 0, self.stderr)
        no_overflow = {"transparency": {"pass_present": False}, "meshlets": {"overflow_frames": 0}}
        self.assertEqual(self.main("--run", "--out", str(self.out()), "--only", "oit-backdrop", capture=self.fake_capture(report=no_overflow)),
                         0, self.stderr)

    def test_a_binary_built_before_the_shortfall_key_does_not_need_it(self):
        # Closure attempt 7b (18.13a.a1): a battery marker tree built before OIT5 (41b9ab6f) cannot write the key; its forced-overflow
        # captures must not fail for the missing key, while a value it does carry is still judged.
        with mock.patch.object(f16_check, "binary_reports_order_shortfall", return_value=False):
            missing = {"transparency": {"pass_present": False}, "meshlets": {"overflow_frames": 8}}
            self.assertEqual(self.run_overflow(report=missing), 0, self.stderr)
            short = {"transparency": {"pass_present": False, "order_shortfall_frames": 3, "order_shortfall_first_frame": 0},
                     "meshlets": {"overflow_frames": 8}}
            self.assertEqual(self.run_overflow(report=short), 6)
        missing = {"transparency": {"pass_present": False}, "meshlets": {"overflow_frames": 8}}
        self.assertEqual(self.run_overflow(report=missing), 6)   # control: the tree's own binary still needs it

    def test_binary_reports_order_shortfall_is_false_only_on_a_proven_older_checkout(self):
        rule = f16_check.binary_reports_order_shortfall
        loose = self.tmp / "loose" / "build" / "release"
        loose.mkdir(parents=True)
        self.assertTrue(rule(loose / "phosphor"))   # no checkout: strict
        tree = self.tmp / "tree"
        (tree / "build" / "release").mkdir(parents=True)
        (tree / ".git").write_text("gitdir: /nowhere\n")
        binary = tree / "build" / "release" / "phosphor"
        for code, expected in ((0, True), (1, False), (128, True)):
            with mock.patch.object(f16_check.subprocess, "run", return_value=subprocess.CompletedProcess([], code, b"", b"")) as run:
                self.assertEqual(rule(binary), expected, code)
                argv = run.call_args.args[0]
                self.assertEqual(argv, ["git", "-C", str(tree), "merge-base", "--is-ancestor", f16_check.ORDER_SHORTFALL_COMMIT, "HEAD"])
        with mock.patch.object(f16_check.subprocess, "run", side_effect=OSError("no git")):
            self.assertTrue(rule(binary))
        with mock.patch.object(f16_check.subprocess, "run", side_effect=subprocess.TimeoutExpired(["git"], 60)):
            self.assertTrue(rule(binary))

    def test_the_non_discriminating_controls_are_listed_exactly(self):
        # Closure attempt 7b (46c CTRL-27b-f1 / CTRL-29-e1): a patched build equals the control it restores; the steps pin this list.
        entries = [{"key": "b", "gate": "RAS-6", "state": "active", "gated": True, "result": {"pass": False}, "expectation": {"met": False},
                    "controls": {"single-ior": {"fails_gate": False}, "other": {"fails_gate": True}}},
                   {"key": "a", "gate": "RAS-1", "state": "active", "gated": True, "result": {"pass": False}, "expectation": {"met": False},
                    "controls": {"z": {"fails_gate": False}, "y": {}}},
                   {"key": "c", "gate": None, "state": "support", "gated": False, "result": {"pass": True}, "expectation": {"met": True},
                    "controls": {"x": {"fails_gate": False}}}]
        self.assertEqual(f16_check.non_discriminating_controls(entries), ["a:y", "a:z", "b:single-ior"])
        self.assertEqual(f16_check.verdict(entries, "green", complete=False), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))
        manifest = {"commit": "c", "dirty": False, "variant": None}
        text = f16_check.markdown(manifest, entries, "BLOCKED_NON_DISCRIMINATING_FIXTURE", {})
        self.assertIn("\nnon-discriminating controls: a:y, a:z, b:single-ior\n", text)
        for e in entries:
            for c in e["controls"].values():
                c["fails_gate"] = True
        self.assertEqual(f16_check.non_discriminating_controls(entries), [])
        self.assertNotIn("non-discriminating", f16_check.markdown(manifest, entries, "RED", {}))   # control: no line without one
        self.assertEqual(f16_check.verdict(entries, "green", complete=False), ("RED", 1))

    def test_order_shortfall_problems_rule(self):
        rule = f16_check.order_shortfall_problems
        self.assertEqual(rule({"transparency": {"order_shortfall_frames": 0}}), [])
        self.assertEqual(rule({"transparency": {}}), [])
        self.assertEqual(rule({}), [])
        self.assertEqual(rule(None), [])
        self.assertEqual(len(rule({"transparency": {}}, required=True)), 1)
        # Third review item 4: required and no transparency object at all is a problem too (it used to pass).
        self.assertEqual(rule({}, required=True), ["transparency.order_shortfall_frames is missing (the report has no transparency object)"])
        self.assertEqual(len(rule(None, required=True)), 1)
        self.assertEqual(len(rule({"transparency": None}, required=True)), 1)
        self.assertEqual(rule({"transparency": {"order_shortfall_frames": 0}}, required=True), [])  # control
        self.assertEqual(f16_check.reported_overflow_frames({"meshlets": {"overflow_frames": 5}}), 5)
        self.assertEqual(f16_check.reported_overflow_frames({"meshlets": {"overflow_frames": True}}), 0)
        self.assertEqual(f16_check.reported_overflow_frames(None), 0)
        self.assertIn("order_shortfall_frames is 1", rule({"transparency": {"order_shortfall_frames": 1, "order_shortfall_first_frame": 7}})[0])
        self.assertIn("first frame 7", rule({"transparency": {"order_shortfall_frames": 1, "order_shortfall_first_frame": 7}})[0])
        self.assertEqual(len(rule({"transparency": {"order_shortfall_frames": True}})), 1)  # a bool is not a count
        # The shared forced-overflow rule (tools/f16_blend_ray.py, f16_depth_copy_check.py, f16_decal_overflow.py) rejects a nonzero count.
        report = {"meshlets": {"overflow_frames": 8}, "transparency": {"order_shortfall_frames": 2}}
        self.assertTrue(any("order_shortfall_frames" in p for p in f16_check.overflow_problems(1, OVERFLOW_LOG, report)))
        report["transparency"]["order_shortfall_frames"] = 0
        self.assertEqual(f16_check.overflow_problems(1, OVERFLOW_LOG, report), [])  # control

    def test_control_a_rule_that_ignores_the_exit_code_accepts_the_exit_0_case(self):
        report = {"meshlets": {"overflow_frames": 8}}
        self.assertEqual(f16_check.overflow_problems(1, OVERFLOW_LOG, report), [])
        self.assertNotEqual(f16_check.overflow_problems(0, OVERFLOW_LOG, report), [])  # the real rule rejects exit 0
        # the lenient copy of the rule (the test's own): the exit-0 run would be accepted, which is what the control must expose
        lenient = lambda rc, log, rep: f16_check.overflow_problems(1, log, rep)  # noqa: E731
        self.assertEqual(lenient(0, OVERFLOW_LOG, report), [])


class BackendTimeout(unittest.TestCase):
    """run_backend kills the backend's whole process group on timeout (no orphan after the GPU lock is released)."""

    def test_timeout_kills_the_grandchild(self):
        with tempfile.TemporaryDirectory() as tmp:
            pidfile = pathlib.Path(tmp) / "grandchild.pid"
            # the direct child (sh) starts a grandchild that outlives it unless the group is killed
            script = f"sleep 60 & echo $! > {pidfile}; wait"
            with self.assertRaises(f16_check.CaptureFailed) as caught:
                f16_check.run_backend(["sh", "-c", script], pathlib.Path(tmp) / "backend.log", 1)
            self.assertIn("timeout", str(caught.exception))
            pid = int(pidfile.read_text())
            gone = False
            for _ in range(50):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    gone = True
                    break
                except PermissionError:
                    break
                import time
                time.sleep(0.05)
            if not gone:                       # never leave the sleep behind, even when the test fails
                with contextlib.suppress(OSError):
                    os.kill(pid, 9)
            self.assertTrue(gone, "the grandchild survived the backend timeout")

    def test_exit_status_is_returned(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(f16_check.run_backend(["sh", "-c", "exit 1"], pathlib.Path(tmp) / "b.log", 10), 1)


class Scripts(Env):
    def setUp(self):
        super().setUp()
        self.module("38c", 'KEYS = {}\nACTIVATES = ["dec-overflow"]\n')
        self.recorded = []

    def backend(self, gate, control, summary=True):
        def fake(command, log, timeout):
            self.recorded.append(list(command))
            if summary:  # the summary JSON the script writes in the directory it is given (item 18)
                pathlib.Path(command[3]).mkdir(parents=True, exist_ok=True)
                (pathlib.Path(command[3]) / "summary.json").write_text('{"ok": true}')
            return control if "--control" in command else gate
        return fake

    def test_a_backend_exiting_0_without_a_summary_is_invalid_and_with_one_green(self):
        self.assertEqual(self.main("--run", "--expect", "green", "--out", str(self.out()), "--only", "dec-overflow/rig=decal-attached",
                                   backend=self.backend(0, 1, summary=False)), 6)
        self.assertEqual(self.run_key(0, 1), 0)

    def run_key(self, gate, control, name="dec-overflow/rig=decal-attached", mode="green"):
        return self.main("--run", "--expect", mode, "--out", str(self.out()), "--only", name, backend=self.backend(gate, control))

    def test_a_backend_exiting_0_makes_the_key_green_and_receives_the_binary_dir_and_rig(self):
        self.assertEqual(self.run_key(0, 1), 0, self.stderr)
        first = self.recorded[0]
        self.assertEqual(first[0], "zsh")
        self.assertTrue(first[1].endswith("tools/f16_decal_overflow_check.sh"))
        self.assertEqual(first[2], str(self.binary.resolve()))
        self.assertTrue(first[3].endswith("dec-overflow_rig_decal-attached"))
        self.assertEqual(first[4], "decal-attached")  # /rig=decal-attached reaches the backend's third argument
        self.assertEqual(self.recorded[1][-2:], ["--control", "no-overflow"])

    def test_a_backend_exiting_1_makes_the_key_red(self):
        self.assertEqual(self.run_key(1, 1), 1)

    def test_a_backend_exiting_3_is_an_invalid_run(self):
        self.assertEqual(self.run_key(3, 1), 6)

    def test_a_backend_that_exits_0_for_the_control_run_exits_3(self):
        self.assertEqual(self.run_key(0, 0), 3)

    def test_a_script_key_without_a_rig_is_a_usage_error(self):
        self.assertEqual(self.run_key(0, 1, name="dec-overflow"), 2)

    def test_a_pending_script_key_is_never_run(self):
        (self.keys / "38c.py").unlink()
        self.assertEqual(self.main("--run", "--expect", "red", "--out", str(self.out()), "--only", "dec-overflow/rig=decal-attached",
                                   backend=self.backend(0, 1)), 0)
        self.assertEqual(self.recorded, [])


class Forwarding(Env):
    """Closure attempt 7 (WP EXCL, task 1): run_script dropped --family / --extra, so a --family apple9 run of a script key was the native
    run in an `@apple9` folder (row 19 never covered the script keys).  Failing first: the backend received the plain binary."""

    def setUp(self):
        super().setUp()
        self.module("38c", 'KEYS = {}\nACTIVATES = ["dec-overflow"]\n')
        self.binary.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@" > "$F16_FORWARD_ARGS"\n')
        self.binary.chmod(0o755)
        (self.tmp / "particle_resim_cli").write_text("cli")
        self.recorded = []

    def backend(self, start_renderer=True, effective="apple9"):
        def fake(command, log, timeout):
            self.recorded.append(list(command))
            folder = pathlib.Path(command[3])
            folder.mkdir(parents=True, exist_ok=True)
            if start_renderer:
                args = folder / "args.txt"
                subprocess.run([command[2], "--frames", "8"], env=dict(os.environ, F16_FORWARD_ARGS=str(args)), check=True)
                self.forwarded = args.read_text().splitlines()
                self.sibling = (pathlib.Path(command[2]).parent / "particle_resim_cli").read_text()
            (folder / "report.json").write_text(json.dumps({"hardware": {"effective_capabilities": effective}}))
            (folder / "summary.json").write_text("{}")
            return 1 if "--control" in command else 0
        return fake

    def run_key(self, *args, **kwargs):
        out = self.out()
        code = self.main("--run", "--expect", "green", "--out", str(out), "--only", "dec-overflow/rig=decal-attached", *args,
                         backend=self.backend(**kwargs))
        return code, out

    def test_the_tokens(self):
        self.assertEqual(f16_check.forwarded_tokens(), [])
        self.assertEqual(f16_check.forwarded_tokens("apple9", ["--no-pipeline-archive"]), ["--no-pipeline-archive", "--force-family", "apple9"])

    def test_a_family_run_gives_the_backend_a_wrapper_that_appends_the_tokens(self):
        code, out = self.run_key("--family", "apple9", "--extra=--no-pipeline-archive")
        self.assertEqual(code, 0, self.stderr)
        self.assertNotEqual(self.recorded[0][2], str(self.binary.resolve()))
        self.assertEqual(self.forwarded, ["--frames", "8", "--no-pipeline-archive", "--force-family", "apple9"])
        self.assertEqual(self.sibling, "cli")  # the binary's siblings are reachable next to the wrapper
        result = json.loads((out / "family-apple9" / "dec-overflow_rig_decal-attached@apple9" / "script-result.json").read_text())
        self.assertEqual(result["forward"], {"tokens": ["--no-pipeline-archive", "--force-family", "apple9"], "renderer_processes": 2})
        self.assertFalse(pathlib.Path(self.recorded[0][2]).exists())  # the wrapper directory is removed

    def test_a_family_run_without_a_renderer_process_or_with_a_native_report_is_invalid(self):
        self.assertEqual(self.run_key("--family", "apple9", start_renderer=False)[0], 6)
        self.assertEqual(self.run_key("--family", "apple9", effective="apple10")[0], 6)

    def test_control_a_plain_run_gives_the_backend_the_binary(self):
        self.assertEqual(self.run_key(effective="apple10")[0], 0, self.stderr)
        self.assertEqual(self.recorded[0][2], str(self.binary.resolve()))
        self.assertEqual(self.forwarded, ["--frames", "8"])

    def test_a_self_check_key_gets_the_tokens(self):
        self.module("31b", f"KEYS = {{{SELF_CHECK_KEY}}}\nACTIVATES = ['sc']\n")
        def fake(command, log_path, timeout, expected=0, env=None):
            self.calls.append(list(command))
            code = 1 if "--debug-x-corrupt" in command else 0
            pathlib.Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(log_path).write_text(f"PARTICLES checks 4 | {'FAIL' if code else 'PASS'}\nEXIT {code}\n")
            return {"passed": code == expected, "returncode": code, "failures": []}
        self.assertEqual(self.main("--run", "--expect", "green", "--out", str(self.out()), "--only", "sc", "--family", "apple9",
                                   "--extra=--no-pipeline-archive", capture=fake), 0, self.stderr)
        self.assertEqual(self.calls[0][-3:], ["--no-pipeline-archive", "--force-family", "apple9"])
        self.assertEqual(self.calls[1][-5:], ["--debug-x-corrupt", "seed", "--no-pipeline-archive", "--force-family", "apple9"])


FAKE_RENDERER = """#!/bin/sh
printf '%s\\n' "$@" > "$F16_FORWARD_ARGS"
printf 'debug=%s shader=%s\\n' "${MTL_DEBUG_LAYER:-}" "${MTL_SHADER_VALIDATION:-}" > "$F16_FORWARD_ARGS.env"
[ -n "${F16_FAKE_STDERR:-}" ] && printf '%s\\n' "$F16_FAKE_STDERR" >&2
exit 0
"""


class ValidateForwarding(Env):
    """Closure attempt 7 (WP EXCL, decision 2): --validate never reached the script keys (run_script ran the backend with the inherited
    environment, rows 19/22 did not select them), so no script key ran under the validation layers.  Failing first: before the change
    the backend got neither VALIDATE_ENV nor --no-pipeline-archive, and a validation message on a renderer's stderr passed."""

    def setUp(self):
        super().setUp()
        self.module("38c", 'KEYS = {}\nACTIVATES = ["dec-overflow"]\n')
        self.binary.write_text(FAKE_RENDERER)
        self.binary.chmod(0o755)
        self.envs, self.stderr_lines = [], {}

    def backend(self, args=("--frames", "8"), strip=False, stderr=""):
        def fake(command, log, timeout, env=None):
            self.envs.append(env)
            folder = pathlib.Path(command[3])
            folder.mkdir(parents=True, exist_ok=True)
            child = dict(os.environ, **(env or {}), F16_FORWARD_ARGS=str(folder / "args.txt"), F16_FAKE_STDERR=stderr)
            if strip:  # a timing backend: tools/f16_absence.py environment()
                child = {k: v for k, v in child.items() if k not in ("MTL_DEBUG_LAYER", "MTL_SHADER_VALIDATION")}
            done = subprocess.run([command[2], *args], env=child, capture_output=True, text=True, check=True)
            self.stderr_lines[str(folder)] = done.stderr  # the backend still sees the renderer's stderr
            (folder / "summary.json").write_text("{}")
            return 1 if "--control" in command else 0
        return fake

    def run_key(self, *args, **kwargs):
        out = self.out()
        code = self.main("--run", "--expect", "green", "--out", str(out), "--only", "dec-overflow/rig=decal-attached", *args,
                         backend=self.backend(**kwargs))
        return code, out / "dec-overflow_rig_decal-attached@validate"

    def test_the_tokens(self):
        self.assertEqual(f16_check.forwarded_tokens(validate=True), ["--no-pipeline-archive"])
        self.assertEqual(f16_check.forwarded_tokens("apple9", ["--x"], True), ["--x", "--no-pipeline-archive", "--force-family", "apple9"])

    def test_a_validate_run_gives_the_backend_the_layers_and_the_wrapper_shader_validation(self):
        code, folder = self.run_key("--validate")
        self.assertEqual(code, 0, self.stderr)
        sync = dict(f16_check.VALIDATE_ENV, **{f16_check.FORWARD_SYNC_ENV: "1"})
        self.assertEqual(self.envs, [sync] * 2)  # the gate run and the control run
        # decision D1: a shader-validated non-RT process gets --no-pipeline-archive and --pipeline-sync
        self.assertEqual((folder / "args.txt").read_text().splitlines(), ["--frames", "8", "--no-pipeline-archive", "--pipeline-sync"])
        self.assertEqual((folder / "args.txt.env").read_text(), "debug=1 shader=1\n")
        result = json.loads((folder / "script-result.json").read_text())
        self.assertEqual(result["validation"]["modes"], {"shader": 1})
        self.assertEqual(result["validation"]["controls"], {"no-overflow": {"modes": {"shader": 1}, "messages": 0}})

    def test_an_rt_renderer_keeps_shader_validation_with_pipeline_sync(self):
        # decision D1 (2026-12-06): the API-layer-only rule for `--rt on` is lifted; the RT process gets the same tokens as a non-RT one
        code, folder = self.run_key("--validate", args=("--rt", "off", "--rt", "on"))
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual((folder / "args.txt.env").read_text(), "debug=1 shader=1\n")
        self.assertEqual((folder / "args.txt").read_text().splitlines(), ["--rt", "off", "--rt", "on", "--no-pipeline-archive", "--pipeline-sync"])
        self.assertEqual(json.loads((folder / "script-result.json").read_text())["validation"]["modes"], {"shader": 1})

    def test_an_async_readiness_rig_gets_no_pipeline_sync_and_is_judged_on_validation_only(self):
        self.module("38c", 'KEYS = {"dec-nosync": {"gate": None, "kind": "script", "owner": "38c", "threshold": None, "controls": ["c"], '
                           '"scene": None, "gated": True, "script": "tools/f16_decal_overflow_check.sh", "rig": "late", "async": True, '
                           '"async_why": "the rig asserts deferred frames of a run without --pipeline-sync"}}\n'
                           'ACTIVATES = ["dec-overflow", "dec-nosync"]\n')
        out = self.out()
        gate = self.backend(args=("--rt", "on"))
        def failing(command, log, timeout, env=None):   # the backend's own verdict fails: set aside under --validate
            gate(command, log, timeout, env)
            return 1
        code = self.main("--run", "--expect", "green", "--out", str(out), "--only", "dec-nosync", "--validate", backend=failing)
        self.assertEqual(code, 0, self.stderr)
        folder = out / "dec-nosync@validate"
        self.assertEqual(self.envs[0][f16_check.FORWARD_SYNC_ENV], "0")
        self.assertEqual((folder / "args.txt").read_text().splitlines(), ["--rt", "on", "--no-pipeline-archive"])
        self.assertEqual((folder / "args.txt.env").read_text(), "debug=1 shader=1\n")
        self.assertEqual(json.loads((folder / "script-result.json").read_text())["judged"], "validation-only")
        # control: without --validate the same key is judged by its backend (exit 1 fails it)
        self.assertEqual(self.main("--run", "--expect", "green", "--out", str(self.out()), "--only", "dec-nosync", backend=failing), 1)
        # control: a validation message still fails the async key
        self.assertEqual(self.main("--run", "--expect", "green", "--out", str(self.out()), "--only", "dec-nosync", "--validate",
                                   backend=self.backend(stderr="Metal Validation Error: x")), 6)

    def test_async_needs_async_why_true_and_a_script_key(self):
        base = ('"x": {"gate": None, "kind": "script", "owner": "38c", "threshold": None, "controls": [], "scene": None, "gated": True, '
                '"script": "tools/a.sh", "rig": "r"')
        for extra in (', "async": True', ', "async_why": "w"', ', "async": "yes", "async_why": "w"', ', "async": True, "async_why": ""',
                      ', "async": True, "async_why": "a\\nb"'):
            self.module("38c", f"KEYS = {{{base}{extra}}}}}\n")
            with self.assertRaises(f16_check.RegistryError, msg=extra):
                f16_check.load_registry(self.keys)
        self.module("38c", 'KEYS = {"x": {"gate": None, "kind": "capture", "owner": "38c", "threshold": None, "controls": [], "scene": "s", '
                           '"gated": True, "async": True, "async_why": "w"}}\n')
        with self.assertRaises(f16_check.RegistryError):
            f16_check.load_registry(self.keys)
        self.module("38c", f'KEYS = {{{base}, "async": True, "async_why": "deferred frames"}}}}\n')
        self.assertTrue(f16_check.load_registry(self.keys).keys["x"]["async"])

    def test_a_validation_message_on_the_renderer_stderr_fails_the_key(self):
        code, folder = self.run_key("--validate", stderr="-[MTLDebugRenderCommandEncoder draw]: Metal Validation Error: x")
        self.assertEqual(code, 6)
        self.assertIn("Metal Validation Error", (folder / "validate-log.txt").read_text())
        # the copy does not take the stream from the backend
        self.assertTrue(any("Metal Validation Error" in text for text in self.stderr_lines.values()), self.stderr_lines)

    def test_a_backend_that_strips_the_layers_is_not_a_validated_run(self):
        code, folder = self.run_key("--validate", strip=True)
        self.assertEqual(code, 6)
        self.assertEqual(json.loads((folder / "script-result.json").read_text())["validation"]["modes"], {"none": 1})

    def test_control_without_validate_the_backend_gets_no_environment(self):
        out = self.out()
        code = self.main("--run", "--expect", "green", "--out", str(out), "--only", "dec-overflow/rig=decal-attached",
                         backend=self.backend(stderr="Metal Validation Error: x"))
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual(self.envs, [None, None])

    def test_a_self_check_gate_run_is_judged_and_an_rt_command_keeps_shader_validation(self):
        self.module("31b", f"KEYS = {{{SELF_CHECK_KEY}}}\nACTIVATES = ['sc']\n")
        envs = []
        def fake(command, log_path, timeout, expected=0, env=None):
            envs.append(env)
            code = 1 if "--debug-x-corrupt" in command else 0
            pathlib.Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            extra = "Metal Validation Error: y\n" if self.dirty and not code else ""
            pathlib.Path(log_path).write_text(f"{extra}PARTICLES checks 4 | failures {code} | {'FAIL' if code else 'PASS'}\nEXIT {code}\n")
            return {"passed": code == expected, "returncode": code, "failures": []}
        self.dirty = True
        self.assertEqual(self.main("--run", "--expect", "green", "--out", str(self.out()), "--only", "sc", "--validate", capture=fake), 6)
        self.dirty = False
        self.assertEqual(self.main("--run", "--expect", "green", "--out", str(self.out()), "--only", "sc", "--validate",
                                   "--extra=--rt", "--extra=on", capture=fake), 0, self.stderr)
        self.assertEqual(envs[0], f16_check.VALIDATE_ENV)
        self.assertEqual(envs[-1], f16_check.VALIDATE_ENV)   # decision D1: an RT command keeps shader validation


# WP EXCL decision 1: the message forms of one process of reactive-pane-denoised@validate on the device (MetalFX 41.1; the run of
# build/excl-device/dn, closure attempt 7), with the engine's encode markers.
MFX_PID, MFX_TID = "64598", "87027654"
MFX_INVALID_LOAD = "\n".join([
    "=" * 65,
    "Invalid Metal usage: Invalid load in 'device' or 'constant' address space at offset 12672, executing compute function: "
    '"Conv3x3Stride1U8" ',
    "MTLBuffer: <no label>, length:12672,  gpuAddress: 0x12a1010440c600, resident:Read Write",
    "",
    'pipeline: "(null)", pipeline UID: "94204E38DF53441728139A4A33D463DDE1B80648DE76C53FDF04993A36EBDAB8"',
    "",
    'Error detected in dispatchThreadgroups:threadsPerThreadgroup: in encoder with label "<no label>"',
    "GPU stack trace:",
    "The Metal library doesn't contain debug info. Please recompile with -gline-tables-only or -Zi, depending on your compiler, to obtain "
    "a GPU stack trace for this error",
    "",
    "MTLBuffer allocated here: ",
    "0   MetalFX                             0x000000026a899dd8 -[Conv3x3Stride1 createBuffers] + 836",
    "1   MetalFX                             0x000000026a899388 -[Conv3x3Stride1 initWithDescriptor:library:] + 188",
    "2   MetalFX                             0x000000026a831da0 -[UBFNet setupModelWithLibrary:] + 2096",
    "3   MetalFX                             0x000000026a83089c -[UBFNet initWithDevice:library:descriptor:residencySet:] + 232",
    "6   phosphor                            0x0000000100f9f700 phosphor::pipe::CompileQueue::workerMain(unsigned int) + 656",
    "=" * 65])


def mfx_nslog(message, tid=MFX_TID):
    return f"2026-12-07 02:44:58.462 phosphor[{MFX_PID}:{tid}] {message}"


MFX_REDUNDANT = mfx_nslog("Compute Command Encoder Set Compute Pipeline State Validation") + "\nRedundant call to setComputePipelineState."
MFX_PROCESS = "\n".join([
    mfx_nslog("Metal API Validation Enabled", "87027250"),
    mfx_nslog("[MetalFX] UBFNet fused-MXU path ACTIVE (Metal4; NHWC-native)", "87027669"),
    mfx_nslog("[MetalFX] dBFNet fused-MXU path ACTIVE (Metal4; NHWC-native)", "87027669"),
    f"METALFX-ENCODE begin denoised thread {MFX_TID}", MFX_REDUNDANT, MFX_REDUNDANT, MFX_REDUNDANT, f"METALFX-ENCODE end denoised thread {MFX_TID}",
    MFX_INVALID_LOAD, "",
    f"METALFX-ENCODE begin denoised thread {MFX_TID}", MFX_REDUNDANT, f"METALFX-ENCODE end denoised thread {MFX_TID}", MFX_INVALID_LOAD,
    "EXIT 0"])


class MetalfxDefectAllowlist(Env):
    """WP EXCL decision 1 (orchestrator, 2026-12-07): the MetalFX denoised scaler's framework-defect messages under shader validation
    are removed for ONE step (--metalfx-defect-allowlist, reactive-pane-denoised only), each form only with its MetalFX identifiers; any
    other message keeps the key red.  Failing first: without the option the same log fails the key (code 6)."""

    def problems(self, text, version=None):
        folder = self.tmp / f"v{self.out_counter}"
        self.out_counter += 1
        folder.mkdir(parents=True)
        defect = {}
        if version is None:   # the device's version (41.1); a host without MetalFX (Linux CI) reads "unknown"
            version = "41.1"
        with mock.patch.object(f16_check, "metalfx_framework_version", lambda: version):
            return f16_check.backend_validation_problems(folder, {"shader": 1}, text, 0, defect), defect

    def test_the_three_forms_with_their_identifiers_are_removed_and_counted(self):
        problems, defect = self.problems(MFX_PROCESS)
        self.assertEqual(problems, [])
        self.assertEqual(defect["counts"], {MFX_PID: {"invalid_load_conv3x3stride1u8": 2, "redundant_set_compute_pipeline_state": 4,
                                                      "metalfx_info": 2, "encode_brackets": 2}})
        self.assertRegex(defect["metalfx_version"], r"^(\d+(\.\d+)*|unknown)$")

    def problems_on(self, text, version="41.1"):
        return self.problems(text, version)

    def test_an_unverified_metalfx_version_keeps_the_step_red(self):
        # review 4: the allowlist applies only on the versions metalfx_lifetime verifies (40.9, 41.1)
        for version in ("40.9", "41.1"):
            self.assertEqual(self.problems_on(MFX_PROCESS, version)[0], [], version)
        problems, defect = self.problems_on(MFX_PROCESS, "42.0")
        self.assertIn("unverified MetalFX version 42.0", problems[0])
        self.assertEqual(len(problems), 2, problems)   # and every MetalFX message stays a message
        self.assertNotIn("counts", defect)

    def test_the_invalid_load_must_be_the_observed_buffer_and_offset(self):
        for name, old, new in (("another offset", "at offset 12672, executing", "at offset 4096, executing"),
                               ("another buffer", "length:12672,", "length:65536,")):
            problems, _ = self.problems_on(MFX_PROCESS.replace(old, new, 1))
            self.assertEqual(len(problems), 1, name)

    def test_interleaved_brackets_of_two_threads_are_not_an_error(self):
        other = "87029999"
        text = "\n".join([f"METALFX-ENCODE begin denoised thread {MFX_TID}", f"METALFX-ENCODE begin denoised thread {other}",
                          MFX_REDUNDANT, MFX_REDUNDANT.replace(MFX_TID, other), f"METALFX-ENCODE end denoised thread {MFX_TID}",
                          MFX_REDUNDANT.replace(MFX_TID, other), f"METALFX-ENCODE end denoised thread {other}", "EXIT 0"])
        problems, defect = self.problems_on(text)
        self.assertEqual(problems, [])
        self.assertEqual(defect["counts"][MFX_PID]["redundant_set_compute_pipeline_state"], 3)
        self.assertEqual(defect["counts"][MFX_PID]["encode_brackets"], 2)
        # control: the warning of the first thread after its end is a message
        problems, _ = self.problems_on(text.replace(
            f"{MFX_REDUNDANT.replace(MFX_TID, other)}\nMETALFX-ENCODE end denoised thread {other}",
            f"{MFX_REDUNDANT}\nMETALFX-ENCODE end denoised thread {other}"))
        self.assertEqual(len(problems), 1)

    def test_a_doctored_log_with_one_extra_non_metalfx_message_fails(self):
        extra = mfx_nslog("Compute Command Encoder Set Buffer Validation") + "\nbuffer index 3 out of range."
        problems, _ = self.problems(MFX_PROCESS.replace("EXIT 0", extra + "\nEXIT 0"))
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("2 Metal validation or unexpected log message(s)", problems[0])

    def test_a_form_without_its_metalfx_identifiers_stays_a_message(self):
        cases = {
            "the warning outside the encode markers": MFX_PROCESS.replace("EXIT 0", MFX_REDUNDANT + "\nEXIT 0"),
            "the warning on another thread inside the markers": MFX_PROCESS.replace(
                f"METALFX-ENCODE begin denoised thread {MFX_TID}\n{MFX_REDUNDANT}\nMETALFX",
                f"METALFX-ENCODE begin denoised thread {MFX_TID}\n{MFX_REDUNDANT.replace(MFX_TID, '1')}\nMETALFX"),
            "an invalid load in another function": MFX_PROCESS.replace('"Conv3x3Stride1U8" \nMTLBuffer', '"forward_lit" \nMTLBuffer', 1),
            "an invalid load on a buffer MetalFX did not allocate": MFX_PROCESS.replace(
                "0   MetalFX                             0x000000026a899dd8 -[Conv3x3Stride1 createBuffers] + 836",
                "0   phosphor                            0x000000026a899dd8 phosphor::GpuMemory::newBuffer + 836", 1),
            "an unbalanced encode marker": MFX_PROCESS.replace(f"METALFX-ENCODE end denoised thread {MFX_TID}\n{MFX_INVALID_LOAD}\nEXIT",
                                                               f"{MFX_INVALID_LOAD}\nEXIT"),
            "another MetalFX line": MFX_PROCESS.replace("EXIT 0", mfx_nslog("[MetalFX] fallback path ACTIVE") + "\nEXIT 0"),
        }
        for name, text in cases.items():
            problems, _ = self.problems(text)
            self.assertEqual(len(problems), 1, name)

    def run_key(self, *args, stderr=MFX_PROCESS):
        out = self.out()
        envs = []
        test = self

        def fake(command, log, timeout, env=None):
            envs.append(env)
            folder = pathlib.Path(command[3])
            folder.mkdir(parents=True, exist_ok=True)
            child = dict(os.environ, **(env or {}), F16_FORWARD_ARGS=str(folder / "args.txt"), F16_FAKE_STDERR=stderr)
            subprocess.run([command[2], "--frames", "8"], env=child, capture_output=True, text=True, check=True)
            (folder / "summary.json").write_text("{}")
            return 1 if "--control" in command else 0

        with mock.patch.object(f16_check, "METALFX_DEFECT_KEYS", ("dec-overflow/rig=decal-attached",)), \
                mock.patch.object(f16_check, "metalfx_framework_version", lambda: "41.1"):
            code = test.main("--run", "--expect", "green", "--out", str(out), "--only", "dec-overflow/rig=decal-attached", *args, backend=fake)
        return code, out / "dec-overflow_rig_decal-attached@validate", envs

    def setUp(self):
        super().setUp()
        self.module("38c", 'KEYS = {}\nACTIVATES = ["dec-overflow"]\n')
        self.binary.write_text(FAKE_RENDERER)
        self.binary.chmod(0o755)

    def test_the_step_is_green_with_the_option_and_red_without_it(self):
        code, folder, envs = self.run_key("--validate", "--metalfx-defect-allowlist")
        self.assertEqual(code, 0, self.stderr)
        self.assertTrue(envs and all(env.get("PHOSPHOR_METALFX_ENCODE_MARKERS") == "1" for env in envs), envs)
        result = json.loads((folder / "script-result.json").read_text())
        self.assertEqual(result["validation"]["metalfx_defect"]["counts"][MFX_PID]["redundant_set_compute_pipeline_state"], 4)
        self.assertEqual(result["validation"]["controls"]["no-overflow"]["messages"], 0)
        # failing first: the same log without the option fails the key, and the renderer gets no markers
        code, _, envs = self.run_key("--validate")
        self.assertEqual(code, 6)
        self.assertTrue(all("PHOSPHOR_METALFX_ENCODE_MARKERS" not in env for env in envs))
        # one extra non-MetalFX message keeps the step red with the option
        code, _, _ = self.run_key("--validate", "--metalfx-defect-allowlist",
                                  stderr=MFX_PROCESS.replace("EXIT 0", "-[MTLDebugComputeCommandEncoder x]: Metal Validation Error: y\nEXIT 0"))
        self.assertEqual(code, 6)

    def test_the_option_is_refused_outside_its_scope(self):
        self.assertEqual(self.main("--run", "--expect", "green", "--out", str(self.out()), "--only", "dec-overflow/rig=decal-attached",
                                   "--validate", "--metalfx-defect-allowlist"), 2)   # not a MetalFX defect key
        self.assertIn("--metalfx-defect-allowlist needs --validate", self.stderr)
        with mock.patch.object(f16_check, "METALFX_DEFECT_KEYS", ("dec-overflow/rig=decal-attached",)):
            self.assertEqual(self.main("--run", "--expect", "green", "--out", str(self.out()), "--only", "dec-overflow/rig=decal-attached",
                                       "--metalfx-defect-allowlist"), 2)   # without --validate
        self.assertEqual(f16_check.METALFX_DEFECT_KEYS, ("reactive-pane-denoised",))


def kind_module(kind, passes, extra=""):
    return f'def evaluator(context, name, spec, folder):\n    return {{"pass": {passes}}}\nKINDS = {{"{kind}": evaluator}}\n{extra}'


UNGATED = ('"ug": {"gate": None, "kind": "ugk", "owner": "05b", "threshold": None, "controls": ["c"], "scene": "oit-planes-2", "gated": False}')


class ScriptAlias(Env):
    """closure a7 (WP CSM): run as a script (`python3 -I tools/f16_check.py`) the file is `__main__`, and a key module that does `import f16_check` used to get a
    SECOND copy of it with its own RegistryError / CaptureFailed classes: an evaluator's CaptureFailed was then neither caught by `evaluate_key` nor by `main()`
    and ended as an invalid key run (exit 5) instead of exit 6.  These are subprocess tests: only a real `__main__` shows it."""

    SCRIPT = REPO / "tools" / "f16_check.py"
    ALIAS_LINE = 'sys.modules.setdefault("f16_check", sys.modules[__name__])  # f16-check-script-alias'
    WRAPPER = ('import sys; source, path = sys.argv[1:3]; sys.argv = [path] + sys.argv[3:]; '
               'exec(compile(source, path, "exec"), {"__name__": "__main__", "__file__": path})')

    def run_script(self, evaluator_body, alias=True):
        self.module("05", "import f16_check\ndef kind(context, name, spec, folder):\n    " + evaluator_body + "\nKEYS = {}\nKINDS = {\"oit-blend\": kind}\n")
        out = self.out()
        (out / "oit-planes-2").mkdir(parents=True)
        (out / "oit-planes-2" / "engine.log").write_text("PIPELINES requests 3 | fallbacks 0 (draws 0)\nEXIT 0\n")
        args = ["--binary", str(self.binary), "--keys-dir", str(self.keys), "--evaluate", "--expect", "red", "--out", str(out), "--only", "oit-planes-2"]
        if alias:
            command = [sys.executable, "-I", str(self.SCRIPT), *args]
        else:  # the control: the same file without the alias line, still `__main__`
            source = self.SCRIPT.read_text()
            self.assertEqual(source.count(self.ALIAS_LINE), 1)
            command = [sys.executable, "-I", "-c", self.WRAPPER, source.replace(self.ALIAS_LINE, "pass"), str(self.SCRIPT), *args]
        done = subprocess.run(command, capture_output=True, text=True, timeout=120)
        return done.returncode, done.stdout, done.stderr, out

    def test_a_capture_failure_raised_by_a_key_module_is_exit_6_when_run_as_a_script(self):
        code, stdout, stderr, out = self.run_script('raise f16_check.CaptureFailed("a control capture is invalid")')
        self.assertEqual(code, 6, stdout + stderr)
        self.assertIn("a control capture is invalid", stderr)
        self.assertFalse((out / "results.json").exists())
        # control: without the alias the key module's CaptureFailed is another class and the key becomes an invalid run (exit 5)
        code, stdout, stderr, out = self.run_script('raise f16_check.CaptureFailed("a control capture is invalid")', alias=False)
        self.assertEqual(code, 5, stdout + stderr)

    def test_a_registry_error_raised_by_a_key_module_is_exit_2_when_run_as_a_script(self):
        code, stdout, stderr, out = self.run_script('raise f16_check.RegistryError("malformed")')
        self.assertEqual(code, 2, stdout + stderr)
        self.assertIn("usage: malformed", stderr)
        code, stdout, stderr, out = self.run_script('raise f16_check.RegistryError("malformed")', alias=False)
        self.assertEqual(code, 5, stdout + stderr)

    def test_a_void_evaluator_is_still_an_invalid_key_run_when_run_as_a_script(self):
        code, stdout, stderr, out = self.run_script('raise RuntimeError("precondition: the signal is below 1")')
        self.assertEqual(code, 5, stdout + stderr)
        entry = json.loads((out / "results.json").read_text())["entries"][0]
        self.assertIs(entry["result"]["evaluator_error"], True)
        self.assertIn("invalid oit-planes-2: invalid run: precondition", stderr)


class ReportOnly(Env):
    """Item 13: a key with gated False is never asserted."""

    def ungated(self, passes, active):
        self.module("05b", f"KEYS = {{{UNGATED}}}\nACTIVATES = {['ug'] if active else []}\n" + kind_module("ugk", passes))

    def test_an_ungated_pending_key_that_passes_is_not_an_unexpected_green(self):
        self.ungated(True, active=False)
        self.assertEqual(self.main("--run", "--expect", "red", "--out", str(self.out()), "--only", "ug"), 0, self.stdout)

    def test_an_ungated_pending_key_is_not_pending_for_green(self):
        self.ungated(False, active=False)
        self.assertEqual(self.main("--run", "--expect", "green", "--out", str(self.out()), "--only", "ug"), 0)

    def test_a_failing_evaluator_on_an_ungated_key_never_changes_the_exit_code(self):
        self.ungated(False, active=True)
        self.assertEqual(self.main("--run", "--expect", "red", "--out", str(self.out()), "--only", "ug"), 0)
        self.assertEqual(self.main("--run", "--expect", "green", "--out", str(self.out()), "--only", "ug"), 0)

    def test_control_a_gated_pending_key_that_passes_is_still_an_unexpected_green(self):
        self.module("05b", f"KEYS = {{}}\n" + kind_module("oit-blend", True))
        self.assertEqual(self.main("--run", "--expect", "red", "--out", str(self.out()), "--only", "oit-planes-2"), 1)


class Selections(Env):
    """Item 14: filtered and unfiltered --expect green."""

    def test_a_filtered_run_is_partial_and_an_unfiltered_one_judges_every_gate(self):
        out = self.out()
        self.assertEqual(self.main("--run", "--expect", "red", "--out", str(out)), 0)
        self.assertEqual(self.main("--evaluate", "--expect", "green", "--out", str(out), "--only", "oit-backdrop"), 0)
        self.assertIn("partial selection: 39 of 39 gate ids not judged", self.stdout)
        results = json.loads((out / "results.json").read_text())
        self.assertIs(results["complete"], False)
        self.assertEqual(self.main("--evaluate", "--expect", "green", "--out", str(out)), 1)
        self.assertIs(json.loads((out / "results.json").read_text())["complete"], True)
        self.assertNotIn("partial selection", self.stdout)

    def test_a_selected_pending_gated_key_makes_a_filtered_green_run_exit_1(self):
        self.assertEqual(self.main("--run", "--expect", "green", "--out", str(self.out()), "--only", "oit-planes-2"), 1)
        self.assertIn("partial selection: 38 of 39 gate ids not judged", self.stdout)

    def test_an_unfiltered_green_run_consults_the_gate_table(self):
        # every selected entry is met (the pending gated keys fail, but only these two are active and pass) while 37 ids are pending
        self.module("09b", 'KEYS = {}\nACTIVATES = ["oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4", "oit-occluded", "oit-planes-4@orders"]\n'
                    + 'def only_active(context, name, spec, folder):\n    return {"pass": name in ACTIVATES}\nKINDS = {"oit-blend": only_active}\n')
        out = self.out()
        self.assertEqual(self.main("--run", "--expect", "red", "--out", str(out)), 0, self.stdout)  # the six active keys pass, the pending ones fail
        results = json.loads((out / "results.json").read_text())
        self.assertEqual(sum(1 for e in results["entries"] if e["state"] == "active"), 6)
        self.assertTrue(all(e["result"]["pass"] for e in results["entries"] if e["state"] == "active"))
        self.assertEqual(self.main("--evaluate", "--expect", "green", "--out", str(out)), 1)
        self.assertIn("RED", self.stdout)


SELF_CHECK_KEY = ('"sc": {"gate": None, "kind": "self-check", "owner": "31b", "threshold": None, "controls": ["bad"], "scene": None, "gated": True, '
                  '"self_check": {"args": ["--debug-x", "on"], "line": "PARTICLES checks", "control_args": {"bad": ["--debug-x-corrupt", "seed"]}}}')


class SelfCheck(Env):
    """Item 15: an engine run whose exit status and self-check line are the verdict."""

    def setUp(self):
        super().setUp()
        self.module("31b", f"KEYS = {{{SELF_CHECK_KEY}}}\nACTIVATES = ['sc']\n")

    def scripted(self, gate, control):
        """gate / control: (exit code, log text)."""
        def fake(command, log_path, timeout, expected=0, env=None):
            self.calls.append((list(command), expected))
            code, text = control if "--debug-x-corrupt" in command else gate
            pathlib.Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(log_path).write_text(text + f"EXIT {code}\n")
            return {"passed": code == expected, "returncode": code, "failures": []}
        return fake

    def run_key(self, gate, control):
        return self.main("--run", "--expect", "green", "--out", str(self.out()), "--only", "sc", capture=self.scripted(gate, control))

    GOOD = (0, "PARTICLES checks 4 | PASS\n")
    BAD = (1, "PARTICLES checks 4 | FAIL\n")

    def test_met_and_the_command_is_the_engine_run_without_a_linear_capture(self):
        self.assertEqual(self.run_key(self.GOOD, self.BAD), 0, self.stderr)
        command = self.calls[0][0]
        self.assertEqual(command[1:3], ["--debug-x", "on"])
        self.assertNotIn("--capture-linear", command)
        self.assertEqual(self.calls[1][0][-2:], ["--debug-x-corrupt", "seed"])

    def test_gate_failed(self):
        self.assertEqual(self.run_key(self.BAD, self.BAD), 1)

    def test_exit_0_without_the_pass_line_and_any_other_exit_are_invalid(self):
        self.assertEqual(self.run_key((0, "nothing\n"), self.BAD), 6)
        self.assertEqual(self.run_key((2, "PARTICLES checks 4 | FAIL\n"), self.BAD), 6)
        self.assertEqual(self.run_key((1, "nothing\n"), self.BAD), 6)

    def test_a_control_that_passes_exits_3(self):
        self.assertEqual(self.run_key(self.GOOD, self.GOOD), 3)

    def test_a_pending_self_check_without_a_command_runs_nothing(self):
        (self.keys / "31b.py").unlink()
        self.assertEqual(self.main("--run", "--expect", "red", "--out", str(self.out()), "--only", "activation-sequence"), 0)
        self.assertEqual(self.calls, [])


class OverflowScan(Env):
    def test_an_error_line_that_is_not_the_meshlet_checks_voids_a_forced_overflow_capture(self):
        for line in ("GPU timeout\n", "command buffers failed\n", "Metal Validation Error: x\n", "GPU feedback failure: x\n", "[ERROR] boom\n"):
            self.assertEqual(self.main("--run", "--variant", "overflow", "--out", str(self.out()), "--only", "oit-backdrop",
                                       capture=self.fake_capture(returncode=1, extra_log=OVERFLOW_LOG + line)), 6, line)
        self.assertEqual(self.main("--run", "--variant", "overflow", "--out", str(self.out()), "--only", "oit-backdrop",
                                   capture=self.fake_capture(returncode=1, extra_log=OVERFLOW_LOG)), 0)


class Validate(Env):
    def test_the_environment_the_argument_and_the_suffix(self):
        out = self.out()
        self.assertEqual(self.main("--run", "--validate", "--out", str(out), "--only", "oit-backdrop"), 0, self.stderr)
        env = self.envs[-1]
        for k, v in (("MTL_DEBUG_LAYER", "1"), ("MTL_SHADER_VALIDATION", "1"), ("MTL_DEBUG_LAYER_WARNING_MODE", "nslog"),
                     ("MTL_SHADER_VALIDATION_REPORT_TO_STDERR", "1")):
            self.assertEqual(env[k], v)
        self.assertIn("--no-pipeline-archive", self.calls[-1][0])
        self.assertTrue((out / "oit-backdrop@validate").is_dir())

    def test_without_validate_there_is_no_validation_environment_and_no_archive_flag(self):
        self.assertEqual(self.main("--run", "--out", str(self.out()), "--only", "oit-backdrop"), 0)
        self.assertNotIn("--no-pipeline-archive", self.calls[-1][0])
        self.assertFalse(any(k.startswith("MTL_") for k in (self.envs[-1] or {})))

    def test_a_validation_message_makes_the_capture_invalid(self):
        bad = "Invalid Metal usage: executing fragment function: \"f\" at offset 4 length: 2\n"
        self.assertEqual(self.main("--run", "--validate", "--out", str(self.out()), "--only", "oit-backdrop", capture=self.fake_capture(extra_log=bad)), 6)

    def test_the_forced_overflow_meshlet_lines_are_not_validation_messages(self):
        self.assertEqual(self.main("--run", "--validate", "--variant", "overflow", "--out", str(self.out()), "--only", "oit-backdrop",
                                   capture=self.fake_capture(returncode=1, extra_log=OVERFLOW_LOG)), 0)


class PendingNotEvaluated(Env):
    def test_a_pending_key_without_its_captures_never_reaches_its_evaluator(self):
        self.module("05", 'def boom(context, name, spec, folder):\n    raise RuntimeError("called")\nKEYS = {}\nKINDS = {"oit-blend": boom}\n')
        out = self.out()
        self.assertEqual(self.main("--evaluate", "--expect", "red", "--out", str(out), "--only", "oit-planes-2"), 0, self.stderr)
        results = json.loads((out / "results.json").read_text())
        self.assertEqual(results["entries"][0]["result"]["reason"], "pending: ticket 09b")


class Apple9(Env):
    def setUp(self):
        super().setUp()
        self.module("09b", 'KEYS = {"pd": {"gate": None, "kind": "oit-blend", "owner": "09b", "threshold": None, "controls": [], "scene": "oit-planes-2", '
                    '"gated": True, "preset_dependent": True}}\nACTIVATES = ["oit-planes-2", "pd"]\n' + kind_module("oit-blend", True))

    def run_pair(self, key, change):
        out = self.out()
        self.assertEqual(self.main("--run", "--expect", "red", "--out", str(out), "--only", key), 0, self.stderr)
        pfm = (lambda command: b"apple9-changed") if change else None
        code = self.main("--run", "--family", "apple9", "--expect", "red", "--out", str(out), "--only", key, capture=self.fake_capture(pfm=pfm))
        return code, json.loads((out / "results.json").read_text())["entries"][0]

    def test_equal_captures_are_met(self):
        code, entry = self.run_pair("oit-planes-2", change=False)
        self.assertEqual(code, 0)
        self.assertTrue(entry["result"]["apple9"]["equal"])

    def test_one_changed_byte_fails_the_key(self):
        code, entry = self.run_pair("oit-planes-2", change=True)
        self.assertEqual(code, 1)
        self.assertFalse(entry["result"]["apple9"]["equal"])

    def test_a_preset_dependent_key_asserts_nothing(self):
        code, entry = self.run_pair("pd", change=True)
        self.assertEqual(code, 0)
        self.assertIn("baseline comparison is the key kind's", entry["result"]["apple9"]["note"])


class BurstArchiveMissTests(unittest.TestCase):
    """Battery attempt 3: the never-archived burst pipeline's archive-miss line is the one allowed error line of a burst capture."""

    PREFIX = "[INFO] [2026-12-03 21:19:10] /Users/x/phase-f16/src/platform/metal/pipeline_cache.cpp:590: Pipeline archive miss: "
    BURST = PREFIX + ("Transparency burst (Failed with error: Failed to find fragment function transparency_burst_fs with key:Key:   "
                      "3A71 Function hash  0000 air-nt   0F13 air-nt plugin  1312 metal framework)")
    OTHER = PREFIX + "Transparency resolve (Failed with error: Failed to find fragment function transparency_resolve_fs with key:Key: 2DAB)"

    def scrub(self, text, command):
        from run_checked import scrub_allowed_error_lines
        return scrub_allowed_error_lines(text, f16_check.capture_allowed_error_lines(command))

    def test_only_the_burst_miss_of_a_burst_capture_is_allowed(self):
        burst_run = ["phosphor", "--debug-oit-burst"]
        scrubbed, matches = self.scrub(self.BURST + "\n" + self.OTHER + "\n", burst_run)
        self.assertEqual([m["line"] for m in matches], [1])
        self.assertNotIn("Transparency burst", scrubbed)
        self.assertIn("Transparency resolve", scrubbed)  # control: another pipeline's miss still reaches the error rule
        _, matches = self.scrub(self.BURST + "\n", ["phosphor"])  # control: not allowed without --debug-oit-burst
        self.assertEqual(matches, [])
        _, matches = self.scrub(self.BURST.replace("[INFO]", "[ERROR]") + "\n", burst_run)  # control: an error-level line
        self.assertEqual(matches, [])


if __name__ == "__main__":
    unittest.main(verbosity=1)
