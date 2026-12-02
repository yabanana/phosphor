#!/usr/bin/env python3
"""F16 ticket 19 (runner side, brief 19c): tests of the keys module tools/f16_keys/19c.py, the lit OVF-1 reruns of ticket 19 (R5) on the
rigs of 15b, 16 and 17 with 19's `ovf-lit` kind: the registry and the retirement of `pending:OVF-1:19c`, the flag sets against their
source modules, the capture lines (computed in process with f16_check.capture_command: no runner process, decision D1), the battery's
row-18 selectors (tools/f16_battery.py) and the kind on synthetic captures written under the three keys' folder names.

Every expected value below is typed from the brief or the tickets (key names, flag tokens, frame counts, fixture pixel counts, the 2e-3
bound), never produced by the code under test.  Synthetic snapshots use the helpers of tools/test_f16_reference.py; synthetic captures are
written with f16_reference.write_pfm; the fixture and the run helper are copies of tools/test_f16_keys_19.py's (never imported).

Run offline (also `ctest -R f16_keys_19c_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_19c.py [Class ...]
"""
from __future__ import annotations

import ast
import copy
import importlib.util
import pathlib
import shutil
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import numpy as np  # noqa: E402
import f16_battery  # noqa: E402
import f16_check  # noqa: E402
import f16_reference as ref  # noqa: E402
from test_f16_reference import SMALL, Scene, blended, constant  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
BIN = "/b/phosphor"
NOT_SERVED = "overflow skip not served"                                                     # src/renderer/overflow_skip.cpp:42-47 (13a)
CONTROL_LINE = "overflow skip not served (--debug-transparency-corrupt overflow-opaque)"   # the same warning under the control (13a)
OVERFLOW_ARGS = ["--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"]              # ticket 19 R5: 04's --variant overflow
CORRUPT = ["--debug-transparency-corrupt", "overflow-opaque"]                                # ticket 19: the control of 13a
LIT_MEAN_ABS = 0.002                                                                         # ticket 19 OVF-1, lit rigs: mean abs <= 2e-3
FOG_FOLDER = ["--volume-oracle", "oracle", "--export-fog", "fog"]                            # ticket 17 (brief 17b): per-capture folders

# The eight keys of the module (brief 19c B1), in module order.
KEYS_OF_19C = ["lit-shadow-half@csm@ovf", "lit-shadow-half@csm@overflow-opaque", "lit-shadow-half/bg=1@csm",
               "gi-room-half@gi@ovf", "gi-room-half@gi@overflow-opaque", "gi-room-half/bg=1@gi",
               "fog-pane@fog@ovf", "fog-pane@fog@overflow-opaque"]
OVF_KEYS = ["lit-shadow-half@csm@ovf", "gi-room-half@gi@ovf", "fog-pane@fog@ovf"]
NEEDS = {"lit-shadow-half@csm@ovf": ["lit-shadow-half@csm", "lit-shadow-half@csm@overflow-opaque", "lit-shadow-half/bg=1@csm"],
         "gi-room-half@gi@ovf": ["gi-room-half@gi", "gi-room-half@gi@overflow-opaque", "gi-room-half/bg=1@gi"],
         "fog-pane@fog@ovf": ["fog-pane@fog", "fog-pane@fog@overflow-opaque", "fog-pane-bg@fog"]}
SCENES = {"lit-shadow-half@csm@ovf": "lit-shadow-half", "lit-shadow-half@csm@overflow-opaque": "lit-shadow-half",
          "lit-shadow-half/bg=1@csm": "lit-shadow-half/bg=1", "gi-room-half@gi@ovf": "gi-room-half",
          "gi-room-half@gi@overflow-opaque": "gi-room-half", "gi-room-half/bg=1@gi": "gi-room-half/bg=1",
          "fog-pane@fog@ovf": "fog-pane", "fog-pane@fog@overflow-opaque": "fog-pane"}
# Each support key of 19c: (the rig whose flags it copies, True for the overflow-opaque control).
SUPPORT = {"lit-shadow-half@csm@overflow-opaque": ("lit-shadow-half@csm", True), "lit-shadow-half/bg=1@csm": ("lit-shadow-half@csm", False),
           "gi-room-half@gi@overflow-opaque": ("gi-room-half@gi", True), "gi-room-half/bg=1@gi": ("gi-room-half@gi", False),
           "fog-pane@fog@overflow-opaque": ("fog-pane@fog", True)}
# The rigs and the fog background are other tickets' keys: (module = owner, scene).
OWNERS = {"lit-shadow-half@csm": ("15b", "lit-shadow-half"), "gi-room-half@gi": ("16", "gi-room-half"),
          "fog-pane@fog": ("17", "fog-pane"), "fog-pane-bg@fog": ("17", "fog-pane-bg")}
# OVF-1 after this brief: 13b's five, 19's four, 19c's three (brief 19c R8).
OVF1_KEYS = ["oit-planes-1@ovf", "oit-planes-2@ovf", "oit-planes-3@ovf", "oit-planes-4@ovf", "oit-occluded@ovf", "cull-classes@ovf",
             "vc-unlit-blend/alpha=0.5@ovf", "lit-grid-half@ovf", "lit-shadow-half@rt@ovf", "lit-shadow-half@csm@ovf",
             "gi-room-half@gi@ovf", "fog-pane@fog@ovf"]


def load_keys_module(stem):
    spec = importlib.util.spec_from_file_location(f"f16_keys_{stem}_for_19c", KEYS_DIR / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ovf_fixture():
    """Copy of tools/test_f16_keys_19.py ovf_fixture (brief 19b item 8): coverage components of 300, 300 and 100 pixels (700 in all)."""
    scene = Scene(SMALL)
    scene.rect(blended((1.0, 0.5, 0.25), 0.5), 2, 2, 22, 17, 4.0)
    scene.rect(blended((0.25, 0.5, 1.0), 0.5), 30, 2, 50, 17, 4.0)
    scene.rect(blended((0.5, 1.0, 0.5), 0.5), 2, 30, 12, 40, 4.0)
    return scene


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-19c-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.registry = f16_check.load_registry()
        self.counter = 0

    def fresh(self):
        self.counter += 1
        return self.tmp / f"out{self.counter}"

    def put(self, out, key, image, log=None, suffix=""):
        folder = f16_check.key_dir(out, key, suffix)
        folder.mkdir(parents=True, exist_ok=True)
        ref.write_pfm(folder / "engine.pfm", image)
        if log is not None:
            (folder / "engine.log").write_text(log)
        return folder

    def keys_folder(self, with_19c):
        """A copy of tools/f16_keys with or without 19c.py (the activation control)."""
        self.counter += 1
        folder = self.tmp / f"keys{self.counter}"
        folder.mkdir()
        for path in sorted(KEYS_DIR.glob("*.py")):
            if path.name != "19c.py" or with_19c:
                shutil.copy(path, folder / path.name)
        return folder


class Registry(Env):
    def test_a_registry(self):
        keys = self.registry.keys
        listed = [name for name, spec in keys.items() if spec["module"] == "19c"]
        self.assertEqual(listed, KEYS_OF_19C)
        for name in listed:
            spec = keys[name]
            self.assertEqual(f16_check._numbers(spec), [], name)
            self.assertEqual(spec["owner"], "19c", name)
            self.assertEqual(spec["scene"], SCENES[name], name)
            self.assertNotIn("preset_dependent", spec, name)  # lit captures keep the default (as 19b's lit keys)
        for name in OVF_KEYS:
            spec = keys[name]
            self.assertEqual((spec["gate"], spec["kind"], spec["threshold"], spec["controls"], spec["gated"], spec["own_capture"]),
                             ("OVF-1", "ovf-lit", "ovf1", ["overflow-opaque"], True, False), name)
            self.assertEqual(spec["needs"], NEEDS[name], name)
            self.assertNotIn("extra", spec, name)
            self.assertEqual(f16_check.key_state(self.registry, name), "active", name)
        for name in SUPPORT:
            spec = keys[name]
            self.assertEqual((spec["gate"], spec["kind"], spec["threshold"], spec["controls"], spec["gated"]),
                             (None, "support", None, [], False), name)
            self.assertNotIn("needs", spec, name)
            self.assertEqual(f16_check.key_state(self.registry, name), "support", name)
        self.assertEqual(keys["pending:OVF-1:19c"]["module"], "19")
        self.assertEqual(f16_check.key_state(self.registry, "pending:OVF-1:19c"), "retired")
        table = f16_check.gate_table(self.registry)["OVF-1"]
        self.assertEqual(sorted(table["keys"]), sorted(OVF1_KEYS))
        self.assertTrue(table["active"])
        for name, (owner, scene) in OWNERS.items():
            spec = keys[name]
            self.assertEqual((spec["module"], spec["owner"], spec["kind"], spec["scene"]), (owner, owner, "support", scene), name)
        # 19's evaluator serves the three keys (tools/f16_check.py:190 names a module f16_keys_<stem>); this module registers no kind.
        self.assertEqual(self.registry.kinds["ovf-lit"].__module__, "f16_keys_19")
        module = load_keys_module("19c")
        self.assertFalse(hasattr(module, "KINDS"))
        self.assertEqual(module.ACTIVATES, ["pending:OVF-1:19c", *OVF_KEYS])

    def test_a_flag_sets_follow_the_rigs(self):
        keys = self.registry.keys
        module = load_keys_module("19c")
        self.assertEqual(module.CSM_EXTRA, load_keys_module("15b").CSM_EXTRA)
        self.assertEqual(module.GI_EXTRA, load_keys_module("16").GI_EXTRA)
        fog = load_keys_module("17")
        self.assertEqual(module.FOG_EXTRA, fog.FOG_EXTRA)
        self.assertEqual(module.FOG_FOLDER, fog.FOG_FOLDER)
        self.assertEqual(module.FOG_FOLDER, FOG_FOLDER)
        for name, (rig, control) in SUPPORT.items():
            self.assertEqual(keys[name]["extra"], keys[rig]["extra"] + (CORRUPT if control else []), name)
            self.assertEqual(keys[name].get("folder_extra"), keys[rig].get("folder_extra"), name)
        self.assertEqual(keys["fog-pane@fog"]["folder_extra"], FOG_FOLDER)

        def value(name, option):
            extra = keys[name]["extra"]
            self.assertEqual(extra.count(option), 1, (name, option))
            return extra[extra.index(option) + 1]

        # Ticket 15b: the 8192 shadow map; ticket 16 and ticket 19 R5: 256 frames, capture frame 255, no --debug-lighting; ticket 17: the
        # launcher requires --debug-lighting with --fog-homogeneous (src/core/launch_options.cpp:1355-1356).
        self.assertEqual(value("lit-shadow-half@csm@overflow-opaque", "--shadow-map-size"), "8192")
        self.assertEqual(value("gi-room-half@gi@overflow-opaque", "--frames"), "256")
        self.assertEqual(value("gi-room-half@gi@overflow-opaque", "--capture-linear-frame"), "255")
        self.assertNotIn("--debug-lighting", keys["gi-room-half@gi@overflow-opaque"]["extra"])
        self.assertEqual(value("fog-pane@fog@overflow-opaque", "--debug-lighting"), "1")
        self.assertIn("--fog-homogeneous", keys["fog-pane@fog@overflow-opaque"]["extra"])

    def test_a_module_text(self):
        text = (KEYS_DIR / "19c.py").read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 8)
        for line in lines:
            self.assertLess(line.index('"kind"'), line.index('"scene"'), line)
        imports = [node for node in ast.parse(text).body if isinstance(node, (ast.Import, ast.ImportFrom))]
        self.assertEqual(imports, [])  # the module imports nothing

    def test_a_without_the_module_the_placeholder_stays_pending(self):
        without = f16_check.load_registry(self.keys_folder(with_19c=False))
        self.assertEqual(f16_check.key_state(without, "pending:OVF-1:19c"), "pending")
        self.assertFalse(f16_check.gate_table(without)["OVF-1"]["active"])
        for name in KEYS_OF_19C:
            self.assertNotIn(name, without.keys)
        with_module = f16_check.load_registry(self.keys_folder(with_19c=True))
        self.assertEqual(f16_check.key_state(with_module, "pending:OVF-1:19c"), "retired")
        self.assertTrue(f16_check.gate_table(with_module)["OVF-1"]["active"])


class CaptureLines(Env):
    def command(self, name, variant=None):
        return f16_check.capture_command(BIN, self.registry.keys[name], "/o/k", variant)

    def option(self, command, name):
        self.assertEqual(command.count(name), 1, name)
        return command[command.index(name) + 1]

    def test_b_capture_lines(self):
        command = self.command("lit-shadow-half@csm@overflow-opaque", "overflow")
        for name, value in (("--material-scenario", "lit-shadow-half"), ("--rt", "off"), ("--shadows", "csm"), ("--shadow-map-size", "8192"),
                            ("--lighting", "legacy"), ("--frames", "128"), ("--capture-linear-frame", "127"),
                            ("--export-reference-frame", "127"), ("--lighting-seed", "1"),
                            ("--debug-transparency-corrupt", "overflow-opaque")):
            self.assertEqual(self.option(command, name), value, name)
        self.assertEqual(command[-4:], OVERFLOW_ARGS)
        self.assertEqual(f16_check.command_frames(command), 128)
        self.assertNotIn("--debug-meshlets", self.command("lit-shadow-half@csm@overflow-opaque"))

        command = self.command("lit-shadow-half/bg=1@csm", "overflow")
        self.assertEqual(self.option(command, "--material-scenario"), "lit-shadow-half/bg=1")
        self.assertNotIn("--debug-transparency-corrupt", command)

        command = self.command("gi-room-half@gi@overflow-opaque", "overflow")
        for name, value in (("--material-scenario", "gi-room-half"), ("--rt", "on"), ("--shadows", "off"), ("--lighting", "clustered"),
                            ("--gi", "ddgi"), ("--gi-grid", "16x8x16"), ("--gi-rays", "64"), ("--frames", "256"),
                            ("--capture-linear-frame", "255"), ("--export-reference-frame", "255"), ("--lighting-seed", "1"),
                            ("--debug-transparency-corrupt", "overflow-opaque")):
            self.assertEqual(self.option(command, name), value, name)
        self.assertNotIn("--debug-lighting", command)
        # The forced-overflow check compares meshlets.overflow_frames with the command's --frames (tools/f16_check.py:471-477, :480).
        self.assertEqual(f16_check.command_frames(command), 256)
        self.assertEqual(command[-4:], OVERFLOW_ARGS)

        command = self.command("gi-room-half/bg=1@gi", "overflow")
        self.assertEqual(self.option(command, "--material-scenario"), "gi-room-half/bg=1")

        command = self.command("fog-pane@fog@overflow-opaque", "overflow")
        for name, value in (("--material-scenario", "fog-pane"), ("--rt", "on"), ("--shadows", "rt"), ("--lighting", "brute"),
                            ("--fog", "on"), ("--debug-lighting", "1"), ("--volume-oracle", "/o/k/oracle"), ("--export-fog", "/o/k/fog"),
                            ("--frames", "128"), ("--capture-linear-frame", "127"),
                            ("--debug-transparency-corrupt", "overflow-opaque")):
            self.assertEqual(self.option(command, name), value, name)
        self.assertEqual(command.count("--fog-homogeneous"), 1)
        self.assertEqual(command[-4:], OVERFLOW_ARGS)

    def test_b_selection_and_folders(self):
        for name in OVF_KEYS:
            self.assertEqual(f16_check.select(self.registry, [name]), [name, *NEEDS[name]], name)
            self.assertFalse(f16_check.has_capture(self.registry.keys[name]), name)
        for name in SUPPORT:
            self.assertTrue(f16_check.has_capture(self.registry.keys[name]), name)
        self.assertEqual(f16_check.key_dir("/o", "lit-shadow-half/bg=1@csm", "@overflow").name, "lit-shadow-half_bg_1@csm@overflow")


class Battery(Env):
    def test_c_row_18_selectors(self):
        keys = self.registry.keys
        for name in OVF_KEYS:
            self.assertTrue(f16_battery.variant_only(keys[name], name), name)
        for name in SUPPORT:
            self.assertFalse(f16_battery.variant_only(keys[name], name), name)  # the control is a plain capture
        automatic = f16_battery.automatic_keys(self.registry)
        for name in OVF_KEYS:
            self.assertIn(name, automatic["18"], name)
        for name in KEYS_OF_19C:
            self.assertNotIn(name, automatic["19"], name)
            self.assertNotIn(name, automatic["22"], name)
        rest = f16_battery.rest(self.registry)
        for name in [*SUPPORT, *OWNERS]:
            self.assertIn(name, rest, name)
        for name in OVF_KEYS:
            self.assertNotIn(name, rest, name)
        capture_rest = f16_battery.capture_rest(self.registry)
        for name in SUPPORT:
            self.assertIn(name, capture_rest, name)
        # 46a's fallback partition (no rows.json): the three keys are variant-only, so they land in 18.2.
        registry = copy.deepcopy(self.registry)
        plain, variant = f16_battery.default_partition(registry)["18"]
        self.assertEqual((plain.step_id, variant.step_id, variant.variant), ("18.1", "18.2", "overflow"))
        for name in OVF_KEYS:
            self.assertIn(name, variant.only, name)
            self.assertNotIn(name, plain.only, name)
        f16_battery.check_partition(registry, [plain, variant])
        # The row-18 layout of the orchestrator's procedure (3 b): 18.4 holds the three keys in an invocation of their own.
        registry = copy.deepcopy(self.registry)
        plain, variant = f16_battery.default_partition(registry)["18"]

        def layout(extra=()):
            return [f16_battery.Invocation(step_id="18.1", only=[n for n in plain.only if "/rig=" not in n]),
                    f16_battery.Invocation(step_id="18.2", only=[n for n in variant.only if n not in OVF_KEYS], variant="overflow"),
                    f16_battery.Invocation(step_id="18.3", only=list(f16_battery.DEFAULT_DERIVED_RIG_KEYS)),
                    f16_battery.Invocation(step_id="18.4", only=[*OVF_KEYS, *extra], variant="overflow", timeout=900)]

        f16_battery.check_partition(registry, layout())
        self.assertEqual(f16_check.select(registry, OVF_KEYS),
                         [OVF_KEYS[0], *NEEDS[OVF_KEYS[0]], OVF_KEYS[1], *NEEDS[OVF_KEYS[1]], OVF_KEYS[2], *NEEDS[OVF_KEYS[2]]])
        # Control: 19b's lit-grid-half@ovf is in 18.2, so adding it to 18.4 is refused.
        with self.assertRaises(f16_battery.PlanError) as caught:
            f16_battery.check_partition(registry, layout(extra=["lit-grid-half@ovf"]))
        self.assertIn("18.4 and 18.2 both select lit-grid-half@ovf", str(caught.exception))


class OverflowLit(Env):
    def ovf_run(self, key, forced=None, control=None, forced_log="INFO plain\n", control_log=CONTROL_LINE + "\n", context=None,
                background_meshlet=True):
        """The folders of a --variant overflow run next to the meshlet folders of a plain run, then 19's ovf-lit kind on `key`."""
        spec = self.registry.keys[key]
        rig, control_key, background = spec["needs"]
        meshlet = constant(SMALL, 0.25)
        out = self.fresh()
        self.put(out, rig, meshlet)
        ovf_fixture().write(f16_check.key_dir(out, rig) / "snapshot")
        self.put(out, rig, meshlet + np.float32(0.001) if forced is None else forced, log=forced_log, suffix="@overflow")
        self.put(out, control_key, meshlet if control is None else control, log=control_log, suffix="@overflow")
        if background_meshlet:
            self.put(out, background, constant(SMALL, 0.0))
        self.put(out, background, constant(SMALL, 0.0), suffix="@overflow")
        folder = f16_check.key_dir(out, key, "@overflow")
        context = {"variant": "overflow"} if context is None else context
        return self.registry.kinds[spec["kind"]](context, key, spec, folder), folder

    def test_d_ovf_lit_on_the_three_rigs(self):
        for key in OVF_KEYS:
            with self.subTest(key=key):
                result, folder = self.ovf_run(key)
                self.assertTrue(result["pass"], result)
                self.assertEqual(result["cover_pixels"], 700)
                self.assertEqual(result["roi_count"], 2)
                self.assertEqual(result["roi_pixels"], [300, 300])
                self.assertAlmostEqual(result["frame_mean_abs"], 0.001, places=6)
                self.assertEqual(result["lit_mean_abs"], LIT_MEAN_ABS)
                self.assertFalse(result["controls"]["overflow-opaque"]["fails_gate"])  # the control equals the meshlet capture here
                self.assertEqual(result["background_frame_mean_abs"], 0.0)
                self.assertTrue((folder / "evaluation.json").is_file())

    def test_d_ovf_lit_failures_and_the_control_on_the_three_rigs(self):
        meshlet = constant(SMALL, 0.25)
        for key in OVF_KEYS:
            with self.subTest(key=key):
                # (i) one ROI + 0.01 fails (the frame mean stays below the bound: 300 x 0.01 / 3072 = 0.00098)
                forced = meshlet.copy()
                forced[2:17, 2:22] += np.float32(0.01)
                result, _ = self.ovf_run(key, forced=forced)
                self.assertFalse(result["pass"])
                self.assertAlmostEqual(result["roi_mean_abs"][0], 0.01, places=6)
                self.assertLess(result["frame_mean_abs"], LIT_MEAN_ABS)
                # (ii) the control's forced capture with one ROI + 1 fails the gate, as the control must
                control = meshlet.copy()
                control[2:17, 2:22] += np.float32(1.0)
                result, _ = self.ovf_run(key, control=control)
                self.assertTrue(result["pass"], result)
                self.assertTrue(result["controls"]["overflow-opaque"]["fails_gate"])
                self.assertAlmostEqual(result["control_roi_mean_abs"][0], 1.0, places=6)
                # (iii) 13a's skip not served in the rig's forced capture
                result, _ = self.ovf_run(key, forced_log=f"WARN Visibility fallback: {NOT_SERVED} (no skip pipeline)\n")
                self.assertFalse(result["pass"])
                self.assertIn(NOT_SERVED, result["reason"])
                # (iv) the control must log its line
                result, _ = self.ovf_run(key, control_log="INFO nothing\n")
                self.assertFalse(result["pass"])
                self.assertIn(CONTROL_LINE, result["reason"])
                # (v) a run without the variant is not evaluated
                result, _ = self.ovf_run(key, context={"variant": None})
                self.assertFalse(result["pass"])
                self.assertIn("--variant overflow", result["reason"])

    def test_d_the_background_meshlet_capture_is_named(self):
        for key in OVF_KEYS:
            with self.subTest(key=key):
                result, _ = self.ovf_run(key, background_meshlet=False)
                self.assertFalse(result["pass"])
                # For the fog key the background is 17's fog-pane-bg@fog (brief 19c R3).
                self.assertIn(f"select {NEEDS[key][2]} in a run without --variant overflow", result["reason"])


if __name__ == "__main__":
    unittest.main()
