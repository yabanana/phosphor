#!/usr/bin/env python3
"""F16 ticket 28 (brief 28a1): tests of tools/f16_keys/28.py (the keys of the liquid rigs and their four kinds `ras4-liquid`,
`ras4-mirrored`, `ras4-fog-report` and `ras4-route-report`).  No GPU process: the registry, the plan mode and synthetic captures in
temporary folders, the reference tool's `main` (`f16_raster_reference.main`, the `liquid` subcommand) replaced by a seam that writes
`render.pfm` / `roi.pfm` / `mask.pfm` / `report.json`.

Every expected value below is typed from the brief or the ticket (the key names, states and capture-line options, the thresholds mean 2 % /
p95 5 % of RAS-4, the routed count 1, the interface of the kinds), never produced by the code under test.

Run offline (also `ctest -R f16_keys_28_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_28.py [Class ...]
"""
from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import pathlib
import shutil
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import numpy as np  # noqa: E402
import f16_check  # noqa: E402
import f16_raster_reference as raster  # noqa: E402
import test_f16_reference as reftests  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
BIN = "/b/phosphor"
SW, SH = 8, 6  # the small images of the kinds
# The eleven keys of the brief's B3, in its order (key 11 has no scene: ticket 29's pending row).
ALL11 = ["ras-liquid-flat-bed", "ras-liquid-flat-bed/hint=0", "ras-liquid-flat-bed@rt", "ras-liquid-flat-bed/mirror=1@opaque",
         "ras-liquid-flat-bed@mirrored", "ras-liquid-flat-bed@async", "ras-liquid-flat-bed@transients", "ras-liquid-flat-bed@fog",
         "ras-liquid-flat-bed@transparency-off", "ras-budget-pane/liquid=1@load-raster", "ras-liquid-flat-bed/dispersion=20"]
SUPPORT = [ALL11[3], ALL11[9]]
ACTIVE = [ALL11[k] for k in (0, 1, 2, 4, 5, 6, 7, 8)]
PENDING = ALL11[10]
LIQUID, HINT0, RT, MIRRORED, FOG, ROUTE = ALL11[0], ALL11[1], ALL11[2], ALL11[4], ALL11[7], ALL11[8]
R11 = ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]
R11_AUTO = ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"]
RT_TOKENS = ["--rt", "on", "--shadows", "rt", "--lighting", "restir"]
MIRRORED_FLAG = 8  # INSTANCE_FLAG_MIRRORED, src/renderer/gpu_types.h:50
# B3's two ACTIVATES lines, byte for byte (nine names).
ACTIVATES_TEXT = (
    'ACTIVATES = ["pending:RAS-4:28", "pending:RAS-1:28", "ras-liquid-flat-bed", "ras-liquid-flat-bed/hint=0", "ras-liquid-flat-bed@rt", "ras-liquid-flat-bed@mirrored",\n'
    '             "ras-liquid-flat-bed@async", "ras-liquid-flat-bed@transients", "ras-liquid-flat-bed@fog", "ras-liquid-flat-bed@transparency-off"]')


def load_module(stem, directory=KEYS_DIR, label=""):
    spec = importlib.util.spec_from_file_location(f"f16_keys_{stem}_under_test{label}", pathlib.Path(directory) / f"{stem}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def literal(path, name):
    """The value of the module-level assignment `name = <literal>` of a source file, read by `ast` (the file is not executed)."""
    for node in ast.parse(pathlib.Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-28-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.registry = f16_check.load_registry()
        self.counter = 0

    def fresh(self):
        self.counter += 1
        return self.tmp / f"out{self.counter}"

    def plan(self, *keys, variant=None, family=None):
        out = self.fresh()
        argv = ["--out", str(out), "--binary", BIN]
        for key in keys:
            argv += ["--only", key]
        if variant:
            argv += ["--variant", variant]
        if family:
            argv += ["--family", family]
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = f16_check.main(argv)
            except SystemExit as exit_:
                code = exit_.code
        self.stderr = stderr.getvalue()
        document = json.loads((out / "plan.json").read_text()) if (out / "plan.json").is_file() else None
        return code, stdout.getvalue().splitlines(), document, out.resolve()


# --- (a) the registry ----------------------------------------------------------------------------------------------------------------
class Registry(Env):
    def test_a_states_owners_and_gates(self):
        self.assertEqual(len(ALL11), 11)
        self.assertEqual(len(set(ALL11)), 11)
        for name in SUPPORT:
            self.assertEqual(f16_check.key_state(self.registry, name), "support", name)
        for name in ACTIVE:
            self.assertEqual(f16_check.key_state(self.registry, name), "active", name)
            self.assertEqual(self.registry.keys[name]["owner"], "28", name)
        for name in SUPPORT:
            self.assertEqual(self.registry.keys[name]["owner"], "28", name)
        for name in ALL11:
            self.assertEqual(self.registry.keys[name]["module"], "28", name)
            self.assertEqual(f16_check._numbers(self.registry.keys[name]), [], name)
        # Key 11 is ticket 29's dispersive liquid row: listed here, captured and activated by tools/f16_keys/29.py (brief 29a1 B3).
        pending = self.registry.keys[PENDING]
        self.assertEqual(f16_check.key_state(self.registry, PENDING), "active")
        self.assertEqual((pending["owner"], pending["scene"], pending["kind"], pending["gate"], pending["gated"]),
                         ("29", "ras-liquid-flat-bed/dispersion=20", "ras4-liquid-dispersion", None, False))
        self.assertEqual(sum(1 for name in ALL11 if self.registry.keys[name]["scene"] is not None), 11)
        # The placeholder of ticket 28's RAS-4 row is retired by this module's activation.
        self.assertEqual(f16_check.key_state(self.registry, "pending:RAS-4:28"), "retired")
        self.assertIn("pending:RAS-4:28", self.registry.retired)
        table = f16_check.gate_table(self.registry)
        self.assertEqual(table["RAS-4"]["keys"], ALL11[:3])  # keys 1, 2, 3 in this order
        self.assertTrue(table["RAS-4"]["active"])
        self.assertNotIn("pending:RAS-4:28", table["RAS-4"]["keys"])
        for name in ("ras-thin-smooth@model", "ras-volume-slab@model", "ras-foreground@model"):  # 25b's, 27a1's, 27b1's keys stay in RAS-1
            self.assertIn(name, table["RAS-1"]["keys"], name)

    def test_a_ras1_placeholder_rb10(self):
        # Brief 28a1 RB10, confirmed by the owner: pending:RAS-1:28 is retired without a RAS-1 key of ticket 28.
        self.assertIn("pending:RAS-1:28", literal(KEYS_DIR / "28.py", "ACTIVATES"))
        self.assertEqual(f16_check.key_state(self.registry, "pending:RAS-1:28"), "retired")
        table = f16_check.gate_table(self.registry)
        self.assertNotIn("pending:RAS-1:28", table["RAS-1"]["keys"])
        self.assertTrue(table["RAS-1"]["active"])
        with self.assertRaisesRegex(f16_check.RegistryError, "unknown key 'pending:RAS-1:28'"):
            f16_check.select(self.registry, only=["pending:RAS-1:28"])

    def test_a_kinds_gates_needs_and_controls(self):
        for kind in ("ras4-liquid", "ras4-mirrored", "ras4-fog-report", "ras4-route-report"):
            self.assertIn(kind, self.registry.kinds)
            self.assertEqual(self.registry.kinds[kind].__module__, "f16_keys_28", kind)
        self.assertEqual(self.registry.kinds["ras4-liquid-dispersion"].__module__, "f16_keys_29")  # ticket 29 registers it (brief 29a1)
        self.assertEqual(self.registry.kinds["ras-identity"].__module__, "f16_keys_26")  # 26a1's kind, registered once
        keys = self.registry.keys
        for name in (LIQUID, HINT0):
            self.assertEqual((keys[name]["gate"], keys[name]["threshold"], keys[name]["kind"], keys[name]["controls"], keys[name]["gated"]),
                             ("RAS-4", "ras4", "ras4-liquid", ["thickness-from-hint"], True), name)
            self.assertNotIn("needs", keys[name])  # the closed form reads no opaque capture
        self.assertEqual((keys[LIQUID]["scene"], keys[HINT0]["scene"]), ("ras-liquid-flat-bed", "ras-liquid-flat-bed/hint=0"))
        self.assertEqual((keys[RT]["gate"], keys[RT]["threshold"], keys[RT]["kind"], keys[RT]["controls"], keys[RT]["scene"]),
                         ("RAS-4", "ras4", "ras4-liquid", [], "ras-liquid-flat-bed"))
        self.assertEqual((keys[MIRRORED]["gate"], keys[MIRRORED]["threshold"], keys[MIRRORED]["kind"], keys[MIRRORED]["scene"],
                          keys[MIRRORED]["needs"]), (None, "ras4", "ras4-mirrored", "ras-liquid-flat-bed/mirror=1", [LIQUID]))
        for name in (ALL11[5], ALL11[6]):
            self.assertEqual((keys[name]["kind"], keys[name]["needs"], keys[name]["scene"], keys[name]["gate"], keys[name]["threshold"]),
                             ("ras-identity", [LIQUID], "ras-liquid-flat-bed", None, None), name)
        self.assertEqual((keys[FOG]["kind"], keys[FOG]["needs"], keys[FOG]["gated"]), ("ras4-fog-report", [LIQUID], False))
        self.assertEqual(keys[FOG]["folder_extra"], ["--volume-oracle", "oracle"])
        self.assertNotIn("--volume-oracle", keys[FOG]["extra"])
        self.assertEqual((keys[ROUTE]["kind"], keys[ROUTE]["gated"], keys[ROUTE]["scene"]), ("ras4-route-report", False, "ras-liquid-flat-bed"))
        self.assertNotIn("needs", keys[ROUTE])
        for name in ALL11:
            if name != FOG:
                self.assertNotIn("folder_extra", keys[name], name)
        self.assertEqual(keys[ALL11[9]]["scene"], "ras-budget-pane/liquid=1")
        self.assertEqual(keys[ALL11[3]]["scene"], "ras-liquid-flat-bed/mirror=1")


# --- (b) plan mode -------------------------------------------------------------------------------------------------------------------
class PlanMode(Env):
    def test_b_the_capture_lines_and_states(self):
        code, lines, document, out = self.plan(*ALL11)
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# ras-liquid-flat-bed: active (ticket 28, gate RAS-4)", lines)
        self.assertIn("# ras-liquid-flat-bed/mirror=1@opaque: support (ticket 28, gate None)", lines)
        self.assertIn(f"# {PENDING}: active (ticket 29, gate None)", lines)
        plan = document["plan"]
        self.assertIn(" --material-scenario ras-liquid-flat-bed/dispersion=20 ", " ".join(plan[PENDING]["capture"]) + " ")  # brief 29a1: captured
        texts = {name: " ".join(plan[name]["capture"]) + " " for name in ALL11[:10]}
        self.assertEqual(len(texts), 10)
        for name, text in texts.items():
            self.assertEqual(plan[name]["capture"].count("--lighting-denoise"), 1, name)
            self.assertIn(" --lighting-denoise custom ", text, name)
        for name in ALL11[:9]:  # a liquid is routed in every mode: --transmission auto
            self.assertIn(" --transmission auto ", texts[name], name)
            self.assertNotIn(" --transmission raster ", texts[name], name)
        for name in ALL11[:9]:
            self.assertIn(" --resolution 1280x720 ", texts[name], name)
        for name, scene in ((LIQUID, "ras-liquid-flat-bed"), (HINT0, "ras-liquid-flat-bed/hint=0"), (RT, "ras-liquid-flat-bed"),
                            (ALL11[3], "ras-liquid-flat-bed/mirror=1"), (MIRRORED, "ras-liquid-flat-bed/mirror=1"),
                            (FOG, "ras-liquid-flat-bed"), (ROUTE, "ras-liquid-flat-bed"), (ALL11[9], "ras-budget-pane/liquid=1")):
            self.assertIn(f" --material-scenario {scene} ", texts[name], name)
        self.assertIn(" --capture-linear-signal hdr ", texts[LIQUID])
        self.assertIn(" --capture-linear-signal opaque ", texts[ALL11[3]])
        self.assertNotIn(" --capture-linear-signal hdr ", texts[ALL11[3]])
        self.assertIn(" --rt off ", texts[LIQUID])  # control: the rig keeps the common arguments
        self.assertNotIn(" --rt on ", texts[LIQUID])
        for part in (" --rt on ", " --shadows rt ", " --lighting restir "):
            self.assertIn(part, texts[RT], part)
        self.assertNotIn(" --rt off ", texts[RT])
        self.assertIn(" --debug-async-compute ", texts[ALL11[5]])
        self.assertIn(" --debug-graph-transients ", texts[ALL11[6]])
        fog = texts[FOG]
        self.assertIn(" --fog-homogeneous ", fog)
        self.assertIn(f" --debug-lighting 1 --volume-oracle {out}/ras-liquid-flat-bed@fog/oracle --capture-linear ", fog)
        self.assertEqual(fog.count(" --volume-oracle "), 1)
        for name in ALL11[:10]:
            if name != FOG:
                self.assertNotIn("--volume-oracle", texts[name], name)
        self.assertIn(" --transparency off ", texts[ROUTE])
        self.assertNotIn(" --transparency off ", texts[LIQUID])  # control
        budget = texts[ALL11[9]]
        self.assertIn(" --resolution 1920x1080 ", budget)
        self.assertIn(" --transmission raster ", budget)  # the cost variant keeps 25b's R11

    def test_b_the_overflow_and_apple9_runs(self):
        code, _, document, _ = self.plan(LIQUID, variant="overflow")
        self.assertEqual(code, 0, self.stderr)
        self.assertEqual(list(document["plan"]), [LIQUID])  # no need: the closed form reads no opaque capture
        text = " ".join(document["plan"][LIQUID]["capture"]) + " "
        self.assertIn(f"/{LIQUID}@overflow/engine.pfm ", text)
        self.assertTrue(text.endswith(" --debug-meshlets 1 --debug-meshlets-corrupt count "))
        code, _, document, _ = self.plan(HINT0, family="apple9")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn(" --force-family apple9", " ".join(document["plan"][HINT0]["capture"]))
        code, _, plain, _ = self.plan(LIQUID)  # control: without the variants there is no suffix and no forcing
        self.assertEqual(code, 0, self.stderr)
        text = " ".join(plain["plan"][LIQUID]["capture"])
        self.assertNotIn("@overflow", text)
        self.assertNotIn("--debug-meshlets-corrupt", text)
        self.assertNotIn("--force-family", text)


# --- (c) the module text -------------------------------------------------------------------------------------------------------------
class ModuleText(unittest.TestCase):
    def test_c_key_lines_imports_constants_and_activations(self):
        path = KEYS_DIR / "28.py"
        text = path.read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 11)
        for line in lines:
            self.assertLess(line.index('"kind"'), line.index('"scene"'), line)
            self.assertLess(line.index('"scene"'), line.index('"gated"'), line)
        imported = set()
        for node in ast.parse(text).body:
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module.split(".")[0])
        self.assertTrue(imported <= set(sys.stdlib_module_names), imported)
        self.assertNotIn("numpy", imported)
        for name in ("R11_EXTRA", "VARIANT_EXTRA", "FOG_EXTRA", "MIRROR_FIELD"):  # copied from 25b.py, not imported
            self.assertEqual(literal(path, name), literal(KEYS_DIR / "25b.py", name), name)
        self.assertEqual(literal(path, "R11_EXTRA"), R11)
        self.assertEqual(literal(path, "R11_AUTO"), R11_AUTO)
        self.assertEqual(literal(path, "RT_EXTRA"), RT_TOKENS)
        self.assertEqual(literal(path, "LIQUID_ROUTED"), 1)
        activates = literal(path, "ACTIVATES")
        self.assertEqual(activates[0], "pending:RAS-4:28")
        for name in (ALL11[0], ALL11[1], ALL11[2], ALL11[4], ALL11[5], ALL11[6], ALL11[7], ALL11[8]):
            self.assertIn(name, activates)
        self.assertEqual(activates[1], "pending:RAS-1:28")  # brief 28a1 RB10, retired on the owner's confirmation
        self.assertEqual(len(activates), 10)
        for name in (ALL11[3], ALL11[9], ALL11[10]):  # the support captures and ticket 29's row need no activation here
            self.assertNotIn(name, activates)
        self.assertIn(ACTIVATES_TEXT, text)  # the wrapping is binding


# --- (d) the kinds over synthetic sibling folders ------------------------------------------------------------------------------------------
class Kinds(Env):
    def setUp(self):
        super().setUp()
        self.mod = load_module("28")
        self.original = raster.main
        self.addCleanup(self.restore)
        self.candidate = np.linspace(0.4, 0.9, SH * SW * 3, dtype=np.float32).reshape(SH, SW, 3)
        self.calls = []
        self.printed = ""

    def restore(self):
        raster.main = self.original

    def kind(self, function, name, spec, folder, context=None):
        """The kind's result; its printed bookkeeping must not hold the words FAIL / ERROR."""
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            result = function(context, name, spec, folder)
        self.printed = stdout.getvalue()
        self.assertNotIn("FAIL", self.printed)
        self.assertNotIn("ERROR", self.printed)
        return result

    def seam(self, reference_scale=1.01, control_scale=1.6, roi=None, code=0):
        """A fake of the tool's main: it records its argument list and writes render.pfm (the candidate image times `reference_scale`, or
        `control_scale` for a `--control` run), mask.pfm (every pixel), roi.pfm (`roi`, default every pixel) and report.json into `--out`."""
        mask = np.ones((SH, SW), dtype=np.float32)
        roi_plane = mask if roi is None else np.asarray(roi, dtype=np.float32)
        test = self

        def fake(argv):
            test.calls.append(list(argv))
            if code:
                return code
            out = pathlib.Path(argv[argv.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            scale = control_scale if "--control" in argv else reference_scale
            reftests.write_pfm_bytes(out / "render.pfm", test.candidate * np.float32(scale))
            for name, plane in (("mask", mask), ("roi", roi_plane)):
                reftests.write_pfm_bytes(out / f"{name}.pfm", np.stack([plane, plane, plane], axis=-1))
            (out / "report.json").write_text(json.dumps({"path_mean": 0.6, "exit_margin_min": 0.15}))
            return 0

        raster.main = fake

    def write(self, out, key, image=None, report=None, snapshot=False, flags=None):
        folder = f16_check.key_dir(out, key)
        folder.mkdir(parents=True, exist_ok=True)
        if image is not None:
            reftests.write_pfm_bytes(folder / "engine.pfm", image)
        if report is not None:
            (folder / "report.json").write_text(json.dumps(report))
        if snapshot or flags is not None:
            (folder / "snapshot").mkdir(exist_ok=True)
        if flags is not None:
            (folder / "snapshot" / "scene.json").write_text(json.dumps({"instances": [{"flags": flag} for flag in flags]}))
        return folder

    # --- ras4-liquid ---
    def liquid_fixture(self, key=LIQUID, routed=1, materials=None, effective=None, skip_engine=False, **seam):
        out = self.fresh()
        spec = dict(self.registry.keys[key])
        transparency = {"raster_transport_instances": routed, "raster_transport_materials": routed if materials is None else materials}
        if effective is not None:
            transparency["transmission_effective"] = effective
        folder = self.write(out, key, None if skip_engine else self.candidate, report={"transparency": transparency}, snapshot=True)
        self.seam(**seam)
        return out, key, spec, folder

    def test_d_the_liquid_passes_and_its_control_fails_the_gate(self):
        _, key, spec, folder = self.liquid_fixture(effective="auto")
        result = self.kind(self.mod.ras4_liquid, key, spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertAlmostEqual(result["mean"], 0.01 / 1.01, delta=1e-5)  # |1 - 1.01| / 1.01 on every pixel
        self.assertAlmostEqual(result["p95"], 0.01 / 1.01, delta=1e-5)
        self.assertEqual(result["roi_pixels"], SH * SW)
        self.assertEqual(result["kept"], 1.0)
        self.assertEqual(result["routing"], "ok")
        self.assertEqual(result["raster_transport_instances"], 1)
        self.assertEqual(result["raster_transport_materials"], 1)
        self.assertEqual(result["transmission_effective"], "auto")
        self.assertEqual(result["path_mean"], 0.6)  # the tool's report, published
        self.assertEqual(result["exit_margin_min"], 0.15)
        self.assertNotIn("reason", result)
        self.assertEqual(set(result["controls"]), {"thickness-from-hint"})
        control = result["controls"]["thickness-from-hint"]
        self.assertTrue(control["fails_gate"])
        self.assertAlmostEqual(control["mean"], 0.375, delta=1e-5)  # |1 - 1.6| / 1.6
        self.assertAlmostEqual(control["p95"], 0.375, delta=1e-5)
        self.assertEqual(len(self.calls), 2)
        main, control_call = self.calls
        self.assertEqual(main[:4], ["liquid", str(folder / "snapshot"), "--specular-ms", "on"])
        self.assertEqual(main[4:], ["--out", str(folder / "reference")])
        self.assertEqual(control_call[4:], ["--out", str(folder / "control-thickness-from-hint"), "--control", "thickness-from-hint"])
        self.assertTrue((folder / "evaluation.json").is_file())
        self.assertIn(key, self.printed)
        self.assertIn("mean", self.printed)

    def test_d_the_hint_zero_key_runs_its_control_too_and_the_rt_key_has_none(self):
        _, key, spec, folder = self.liquid_fixture(key=HINT0)
        result = self.kind(self.mod.ras4_liquid, key, spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertEqual(set(result["controls"]), {"thickness-from-hint"})
        self.assertTrue(result["controls"]["thickness-from-hint"]["fails_gate"])
        _, key, spec, folder = self.liquid_fixture(key=RT, effective="rt")
        self.calls.clear()
        result = self.kind(self.mod.ras4_liquid, key, spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["controls"], {})
        self.assertEqual(len(self.calls), 1)  # the model run only
        self.assertNotIn("--control", self.calls[0])

    def test_d_routed_two_fails_naming_both_numbers(self):
        _, key, spec, folder = self.liquid_fixture(routed=2)
        result = self.kind(self.mod.ras4_liquid, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertEqual(result["routing"], "mismatch")
        self.assertIn("raster_transport_instances 2, expected 1", result["reason"])
        _, key, spec, folder = self.liquid_fixture(routed=1, materials=2)  # the materials count alone
        result = self.kind(self.mod.ras4_liquid, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertEqual(result["routing"], "mismatch")
        self.assertIn("raster_transport_materials 2, expected 1", result["reason"])
        self.assertNotIn("raster_transport_instances", result["reason"])

    def test_d_the_rt_key_needs_the_effective_transmission_rt(self):
        for effective in ("auto", None):
            _, key, spec, folder = self.liquid_fixture(key=RT, effective=effective)
            result = self.kind(self.mod.ras4_liquid, key, spec, folder)
            self.assertFalse(result["pass"], effective)
            self.assertEqual(result["routing"], "mismatch", effective)
            self.assertIn("transmission_effective", result["reason"], effective)
        _, key, spec, folder = self.liquid_fixture(key=RT, effective="rt")  # control: the same key with the effective transport rt passes
        self.assertTrue(self.kind(self.mod.ras4_liquid, key, spec, folder)["pass"])
        _, key, spec, folder = self.liquid_fixture(key=LIQUID, effective="auto")  # the evidence belongs to the @rt key only
        self.assertTrue(self.kind(self.mod.ras4_liquid, key, spec, folder)["pass"])

    def test_d_a_reference_out_of_the_gate_and_a_void_roi_fail(self):
        _, key, spec, folder = self.liquid_fixture(reference_scale=1.05)  # e = 0.05 / 1.05 = 4.8 %: above the 2 % mean
        result = self.kind(self.mod.ras4_liquid, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertIn("RAS-4", result["reason"])
        self.assertEqual(result["routing"], "ok")
        roi = np.ones((SH, SW), dtype=bool)
        roi[0, :] = False  # 40 of 48 pixels: 0.833 of the mask, below 0.9
        _, key, spec, folder = self.liquid_fixture(roi=roi)
        result = self.kind(self.mod.ras4_liquid, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertIn("void", result["reason"])
        self.assertEqual(result["roi_pixels"], 40)
        roi[0, 1:] = True  # control: 47 of 48 (0.979) is not void
        _, key, spec, folder = self.liquid_fixture(roi=roi)
        self.assertTrue(self.kind(self.mod.ras4_liquid, key, spec, folder)["pass"])

    def test_d_a_control_equal_to_the_candidate_blocks_the_run(self):
        _, key, spec, folder = self.liquid_fixture(control_scale=1.0)
        result = self.kind(self.mod.ras4_liquid, key, spec, folder)
        self.assertFalse(result["controls"]["thickness-from-hint"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "red"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))

    def test_d_a_missing_capture_names_the_key_to_select(self):
        _, key, spec, folder = self.liquid_fixture(skip_engine=True)
        result = self.kind(self.mod.ras4_liquid, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertIn(f"select {key}", result["reason"])
        self.assertIn("engine.pfm", result["reason"])
        self.assertEqual(result["controls"], {})
        self.assertEqual(self.calls, [])

    def test_d_a_refusal_of_the_tool_is_an_invalid_run_naming_its_code(self):
        _, key, spec, folder = self.liquid_fixture(code=17)
        with self.assertRaises(RuntimeError) as caught:
            self.kind(self.mod.ras4_liquid, key, spec, folder)
        self.assertIn("ras4-liquid: invalid run", str(caught.exception))
        self.assertIn("17", str(caught.exception))

    def scalar_module(self):
        folder = self.tmp / "scalar"
        folder.mkdir(exist_ok=True)
        shutil.copy(KEYS_DIR / "28.py", folder / "28.py")
        (folder / "26.py").write_text('OVERFLOW_MODEL = "scalar"\n')
        return load_module("28", folder, "_scalar")

    def test_d_under_the_scalar_overflow_model_the_column_is_not_applicable(self):
        scalar = self.scalar_module()
        _, key, spec, folder = self.liquid_fixture()
        result = self.kind(scalar.ras4_liquid, key, spec, folder, context={"variant": "overflow"})
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["report_only"])
        self.assertIn("F4 (ii)", result["not_applicable"])
        self.assertEqual(result["controls"], {})
        self.assertEqual(self.calls, [])  # the tool is not run
        _, key, spec, folder = self.liquid_fixture()
        result = self.kind(scalar.ras4_liquid, key, spec, folder)  # control: the plain run of the same module judges the liquid
        self.assertNotIn("not_applicable", result)
        self.assertNotEqual(self.calls, [])

    def test_d_under_the_pyramid_overflow_model_the_column_is_judged(self):
        _, key, spec, folder = self.liquid_fixture()
        result = self.kind(self.mod.ras4_liquid, key, spec, folder, context={"variant": "overflow"})
        self.assertNotIn("not_applicable", result)
        self.assertTrue(result["pass"], result)
        self.assertEqual(self.calls[0][0], "liquid")

    # --- ras4-mirrored ---
    def mirrored_fixture(self, own_flags=(0, MIRRORED_FLAG), plain_flags=(0, 0), differing=False, skip_plain_snapshot=False, **seam):
        out = self.fresh()
        spec = dict(self.registry.keys[MIRRORED])
        own = self.candidate.copy()
        if differing:
            own[2, 3, 1] = np.nextafter(own[2, 3, 1], np.float32(2.0))  # one channel of one pixel, one ULP
        report = {"transparency": {"raster_transport_instances": 1, "raster_transport_materials": 1}}
        folder = self.write(out, MIRRORED, own, report=report, flags=own_flags)
        self.write(out, LIQUID, self.candidate, flags=None if skip_plain_snapshot else plain_flags)
        self.seam(**seam)
        return out, MIRRORED, spec, folder

    def test_d_the_mirrored_run_passes_byte_identical_with_the_mirrored_evidence(self):
        _, key, spec, folder = self.mirrored_fixture()
        result = self.kind(self.mod.ras4_mirrored, key, spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["rule"], "0-byte")
        self.assertTrue(result["equal"])
        self.assertEqual(result["differing_pixels"], 0)
        self.assertEqual(result["evidence"], {"mirrored_instances": 1, "plain_capture_mirrored_instances": 0, "ok": True})
        self.assertEqual(result["controls"], {})
        self.assertNotIn("fallback", result)
        self.assertEqual(self.calls, [])  # byte identity first: the tool is not run
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_d_one_differing_pixel_falls_back_to_the_ras4_judgement_of_the_own_capture(self):
        _, key, spec, folder = self.mirrored_fixture(differing=True)
        result = self.kind(self.mod.ras4_mirrored, key, spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["rule"], "ras4-fallback")
        self.assertFalse(result["equal"])
        self.assertEqual(result["differing_pixels"], 1)
        self.assertTrue(result["fallback"]["pass"])
        self.assertAlmostEqual(result["fallback"]["mean"], 0.01 / 1.01, delta=1e-5)
        self.assertEqual(len(self.calls), 1)  # the model run only, no control
        self.assertNotIn("--control", self.calls[0])
        self.assertEqual(self.calls[0][:4], ["liquid", str(folder / "snapshot"), "--specular-ms", "on"])
        # The fallback judges against the closed form: a reference 5 % off fails it, and so the key.
        _, key, spec, folder = self.mirrored_fixture(differing=True, reference_scale=1.05)
        result = self.kind(self.mod.ras4_mirrored, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertFalse(result["fallback"]["pass"])
        self.assertIn("RAS-4", result["reason"])
        self.assertEqual(result["rule"], "ras4-fallback")

    def test_d_the_mirrored_evidence_fails_without_exactly_one_mirrored_instance(self):
        for own_flags, plain_flags, own_count, plain_count in (((0, 0), (0, 0), 0, 0), ((MIRRORED_FLAG, MIRRORED_FLAG), (0, 0), 2, 0),
                                                              ((0, MIRRORED_FLAG), (MIRRORED_FLAG, 0), 1, 1)):
            _, key, spec, folder = self.mirrored_fixture(own_flags=own_flags, plain_flags=plain_flags)
            result = self.kind(self.mod.ras4_mirrored, key, spec, folder)
            self.assertTrue(result["equal"])  # the images are byte-identical, the evidence alone fails the key
            self.assertFalse(result["pass"], (own_flags, plain_flags))
            self.assertEqual(result["evidence"], {"mirrored_instances": own_count, "plain_capture_mirrored_instances": plain_count, "ok": False})
            self.assertIn("mirrored instances", result["reason"])
        self.assertEqual(self.calls, [])

    def test_d_a_missing_sibling_capture_names_the_key_to_select(self):
        _, key, spec, folder = self.mirrored_fixture(skip_plain_snapshot=True)
        result = self.kind(self.mod.ras4_mirrored, key, spec, folder)
        self.assertFalse(result["pass"])
        self.assertIn(f"select {LIQUID}", result["reason"])
        self.assertEqual(result["controls"], {})

    # --- ras4-fog-report ---
    def fog_fixture(self, fog_image, with_roi=True):
        out = self.fresh()
        spec = dict(self.registry.keys[FOG])
        folder = self.write(out, FOG, fog_image, report={"transparency": {"raster_transport_instances": 1}})
        need = self.write(out, LIQUID, np.full((SH, SW, 3), 0.8, dtype=np.float32))
        if with_roi:
            (need / "reference").mkdir()
            plane = np.zeros((SH, SW), dtype=np.float32)
            plane[1:5, 1:7] = 1.0
            reftests.write_pfm_bytes(need / "reference" / "roi.pfm", np.stack([plane, plane, plane], axis=-1))
        return spec, folder

    def test_d_the_fog_report_publishes_the_roi_statistics_and_two_8_bit_images(self):
        spec, folder = self.fog_fixture(np.full((SH, SW, 3), 0.88, dtype=np.float32))
        result = self.kind(self.mod.ras4_fog_report, FOG, spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["report_only"])
        self.assertTrue(result["finite"])
        self.assertTrue(result["non_negative"])
        self.assertEqual(result["controls"], {})
        roi = result["roi"]
        self.assertEqual(roi["pixels"], 4 * 6)
        self.assertAlmostEqual(roi["fog"]["mean"], 0.88, delta=1e-5)  # Rec. 709 weights sum to 1
        self.assertAlmostEqual(roi["fog"]["p99"], 0.88, delta=1e-5)
        self.assertAlmostEqual(roi["unfogged"]["mean"], 0.8, delta=1e-5)
        self.assertAlmostEqual(roi["unfogged"]["p99"], 0.8, delta=1e-5)
        header = f"P6\n{SW} {SH}\n255\n".encode()
        fogged, unfogged = (folder / "fog-8bit.ppm").read_bytes(), (folder / "unfogged-8bit.ppm").read_bytes()
        for data in (fogged, unfogged):
            self.assertTrue(data.startswith(header))
            self.assertEqual(len(data), len(header) + SW * SH * 3)
        self.assertGreater(fogged[len(header)], unfogged[len(header)])  # 0.88 encodes above 0.8
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_d_one_nan_pixel_fails_the_fog_report(self):
        image = np.full((SH, SW, 3), 0.88, dtype=np.float32)
        image[2, 2, 1] = np.nan
        spec, folder = self.fog_fixture(image)
        result = self.kind(self.mod.ras4_fog_report, FOG, spec, folder)
        self.assertFalse(result["pass"])
        self.assertFalse(result["finite"])
        self.assertEqual(result["nonfinite_pixels"], 1)
        self.assertIn("non-finite", result["reason"])
        image = np.full((SH, SW, 3), 0.88, dtype=np.float32)
        image[3, 3, 0] = -0.25
        spec, folder = self.fog_fixture(image)
        result = self.kind(self.mod.ras4_fog_report, FOG, spec, folder)
        self.assertFalse(result["pass"])
        self.assertFalse(result["non_negative"])
        self.assertTrue(result["finite"])

    def test_d_without_the_rigs_roi_only_the_image_checks_run(self):
        spec, folder = self.fog_fixture(np.full((SH, SW, 3), 0.88, dtype=np.float32), with_roi=False)
        result = self.kind(self.mod.ras4_fog_report, FOG, spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["roi"], "not available")
        self.assertTrue((folder / "fog-8bit.ppm").is_file())
        spec, folder = self.fog_fixture(np.full((SH, SW, 3), np.inf, dtype=np.float32), with_roi=False)  # control: finiteness still judges
        self.assertFalse(self.kind(self.mod.ras4_fog_report, FOG, spec, folder)["pass"])

    def test_d_a_missing_need_names_the_key_to_select(self):
        spec, folder = self.fog_fixture(np.full((SH, SW, 3), 0.88, dtype=np.float32))
        (f16_check.key_dir(folder.parent, LIQUID) / "engine.pfm").unlink()
        result = self.kind(self.mod.ras4_fog_report, FOG, spec, folder)
        self.assertFalse(result["pass"])
        self.assertIn(f"select {LIQUID}", result["reason"])

    # --- ras4-route-report ---
    def route_fixture(self, image, effective=False, routed=0, with_report=True):
        out = self.fresh()
        spec = dict(self.registry.keys[ROUTE])
        report = {"transparency": {"effective": effective, "raster_transport_instances": routed}} if with_report else None
        return spec, self.write(out, ROUTE, image, report=report)

    def test_d_the_route_report_publishes_effective_false_and_the_routed_count(self):
        spec, folder = self.route_fixture(np.full((SH, SW, 3), 0.5, dtype=np.float32))
        result = self.kind(self.mod.ras4_route_report, ROUTE, spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["report_only"])
        self.assertIs(result["effective"], False)
        self.assertEqual(result["raster_transport_instances"], 0)
        self.assertTrue(result["finite"])
        self.assertEqual(result["controls"], {})
        self.assertTrue((folder / "evaluation.json").is_file())
        # Control: a run whose flag did not take effect publishes effective true (report-only: published, not judged).
        spec, folder = self.route_fixture(np.full((SH, SW, 3), 0.5, dtype=np.float32), effective=True, routed=1)
        result = self.kind(self.mod.ras4_route_report, ROUTE, spec, folder)
        self.assertIs(result["effective"], True)
        self.assertEqual(result["raster_transport_instances"], 1)
        self.assertTrue(result["pass"])

    def test_d_a_non_finite_image_fails_the_route_report(self):
        image = np.full((SH, SW, 3), 0.5, dtype=np.float32)
        image[1, 1, 2] = np.nan
        spec, folder = self.route_fixture(image)
        result = self.kind(self.mod.ras4_route_report, ROUTE, spec, folder)
        self.assertFalse(result["pass"])
        self.assertFalse(result["finite"])
        self.assertIs(result["effective"], False)

    def test_d_a_missing_report_names_the_key_to_select(self):
        spec, folder = self.route_fixture(np.full((SH, SW, 3), 0.5, dtype=np.float32), with_report=False)
        result = self.kind(self.mod.ras4_route_report, ROUTE, spec, folder)
        self.assertFalse(result["pass"])
        self.assertIn(f"select {ROUTE}", result["reason"])
        self.assertIn("report.json", result["reason"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
