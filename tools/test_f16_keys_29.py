#!/usr/bin/env python3
"""F16 ticket 29 (brief 29a1): tests of tools/f16_keys/29.py (the dispersion keys and their three kinds `ras6-dispersion`, `ras6-ignored`
and `ras4-liquid-dispersion`) and of the two RAS-6 rows of tools/f16_keys/04.py and the dispersive liquid row of tools/f16_keys/28.py that
this module judges.  No GPU process: the registry, the plan mode and synthetic captures in temporary folders, the reference tool's `main`
(`f16_raster_reference.main`, the `render` and `liquid` subcommands) replaced by a seam that writes `render.pfm` / `roi.pfm` / `mask.pfm` /
`report.json`.

Every expected value below is typed from the brief or the ticket (the key names, states and capture-line options, the thresholds mean 0.5 % /
p99 2 % of RAS-6 and the common floor 0.05 and ROI fraction 0.9, the routed count 2, the interface of the kinds, the metric of decision 12
taken per channel), never produced by the code under test.

Run offline (also `ctest -R f16_keys_29_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_29.py [Class ...]
"""
from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import pathlib
import shutil
import struct
import sys
import tempfile
import types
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
# The keys of the brief's B4 in its order (key 4b follows key 4), and the three rows of other modules this module judges.
K0, K1, K2, K3 = "ras-dispersion", "ras-dispersion@opaque", "ras-dispersion@rt-opaque", "ras-dispersion@rt"
K4, K4B, K5, K6 = "ras-dispersion@opaque-apple9", "ras-dispersion@apple9", "ras-dispersion/mirror=1@opaque", "ras-dispersion@mirrored"
K7, K8, K9 = "ras-dispersion@async", "ras-dispersion@transients", "ras-dispersion/dispersion=0"
K10, K11 = "ras-dispersion/dispersion=0@rt-transport", "ras-dispersion@rt-transport"
K12, K13 = "ras-dispersion/dispersion=0@probes", "ras-dispersion@probes"
K14 = "ras-budget-pane/thickness=0.05/dispersion=1@load-raster"
ALL16 = [K0, K1, K2, K3, K4, K4B, K5, K6, K7, K8, K9, K10, K11, K12, K13, K14]
SUPPORT = [K0, K1, K2, K4, K5, K9, K10, K12, K14]
JUDGED = [K3, K4B, K6, K7, K8, K11, K13]
MODEL, OVERFLOW, ROW11 = "ras-dispersion@model", "ras-dispersion@overflow", "ras-liquid-flat-bed/dispersion=20"
# B4's ACTIVATES: 04's two rows, the five judged keys that need no variant evidence of their own and the keys of the module, then 28's row 11.
ACTIVATED = [MODEL, OVERFLOW, K3, K4B, K6, K7, K8, K11, K13, ROW11]
R11 = ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "raster"]
RT = ["--rt", "on", "--shadows", "rt", "--lighting", "restir", "--reflections", "rt"]
RT_TRANSPORT = ["--transmission", "rt", "--rt", "on", "--reflections", "rt", "--lighting-seed", "1", "--frames", "128", "--capture-linear-frame", "127",
                "--export-reference-frame", "127", "--capture-linear-accumulate", "112"]
PROBES = ["--transmission", "probes", "--rt", "off", "--reflections", "probes", "--lighting-denoise", "off"]
MIRRORED_FLAG = 8  # INSTANCE_FLAG_MIRRORED, src/renderer/gpu_types.h:50
GATE = {"mean": 0.005, "p99": 0.02}  # gates.ras6 of tools/f16_thresholds.json
COMMON = {"common": {"floor_fraction": 0.05, "roi_min_fraction": 0.9}}  # the common rules of decision 12
# B4's ACTIVATES (ten names), byte for byte.
ACTIVATES_TEXT = (
    'ACTIVATES = ["ras-dispersion@model", "ras-dispersion@overflow", "ras-dispersion@rt", "ras-dispersion@apple9", "ras-dispersion@mirrored",\n'
    '             "ras-dispersion@async", "ras-dispersion@transients", "ras-dispersion@rt-transport", "ras-dispersion@probes",\n'
    '             "ras-liquid-flat-bed/dispersion=20"]')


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


def bits(value):
    return int.from_bytes(struct.pack("<f", float(value)), "little")


def roi_plane():
    """The ROI of the kinds' fixtures: rows 1-4 and columns 1-6 of the 8 x 6 image (24 pixels, 12 left and 12 right of the centre column
    4): every ray of those pixels meets the backdrop plane z = -3 inside the narrow checker (x within 4.8, y within -1.2 .. 5.2)."""
    plane = np.zeros((SH, SW), dtype=bool)
    plane[1:5, 1:7] = True
    return plane


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-29-")).resolve()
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
    def test_a_the_sixteen_keys_their_states_owners_and_the_support_captures(self):
        self.assertEqual(len(ALL16), 16)
        self.assertEqual(len(set(ALL16)), 16)
        self.assertEqual(sorted(SUPPORT + JUDGED), sorted(ALL16))
        for name in ALL16:
            spec = self.registry.keys[name]
            self.assertEqual(spec["owner"], "29", name)
            self.assertEqual(spec["module"], "29", name)
            self.assertEqual(f16_check._numbers(spec), [], name)
            self.assertNotIn("folder_extra", spec, name)
        for name in SUPPORT:
            self.assertEqual(f16_check.key_state(self.registry, name), "support", name)
            self.assertFalse(self.registry.keys[name]["gated"], name)
            self.assertEqual((self.registry.keys[name]["gate"], self.registry.keys[name]["threshold"]), (None, None), name)
        for name in JUDGED:
            self.assertEqual(f16_check.key_state(self.registry, name), "active", name)
            self.assertTrue(self.registry.keys[name]["gated"], name)
        # Key 0 is the support capture that 04's rows read by name: the rig's hdr capture.
        key0 = self.registry.keys[K0]
        self.assertEqual((key0["kind"], key0["scene"]), ("support", "ras-dispersion"))
        self.assertEqual(key0["extra"], R11)
        self.assertNotIn("needs", key0)
        self.assertEqual(self.registry.keys[K1]["scene"], "ras-dispersion")
        self.assertEqual(self.registry.keys[K9]["scene"], "ras-dispersion/dispersion=0")
        self.assertEqual(self.registry.keys[K14]["scene"], "ras-budget-pane/thickness=0.05/dispersion=1")

    def test_a_the_activation_covers_exactly_the_ten_names_and_ras6_becomes_active(self):
        self.assertEqual(literal(KEYS_DIR / "29.py", "ACTIVATES"), ACTIVATED)
        self.assertEqual(len(set(ACTIVATED)), 10)
        activated = {name for name in self.registry.activated if self.registry.keys[name]["owner"] == "29"}
        self.assertEqual(activated, set(ACTIVATED))
        table = f16_check.gate_table(self.registry)
        self.assertEqual(table["RAS-6"]["keys"], [MODEL, OVERFLOW, K3, K4B])  # 04's two rows first, then this module's two
        self.assertTrue(table["RAS-6"]["active"])
        self.assertEqual(f16_check.key_state(self.registry, MODEL), "active")
        self.assertEqual(f16_check.key_state(self.registry, OVERFLOW), "active")  # no longer pending (13b is merged)
        for name in (K3, K4B):
            self.assertEqual((self.registry.keys[name]["gate"], self.registry.keys[name]["threshold"],
                              self.registry.keys[name]["controls"]), ("RAS-6", "ras6", ["single-ior"]), name)
        # Row 11 of 28.py: active and not gated.
        row = self.registry.keys[ROW11]
        self.assertEqual(f16_check.key_state(self.registry, ROW11), "active")
        self.assertEqual((row["module"], row["owner"], row["kind"], row["gate"], row["threshold"], row["gated"], row["controls"]),
                         ("28", "29", "ras4-liquid-dispersion", None, None, False, []))
        self.assertEqual((row["scene"], row["needs"]), ("ras-liquid-flat-bed/dispersion=20", ["ras-liquid-flat-bed"]))
        self.assertEqual(row["extra"], ["--lighting-denoise", "custom", "--specular-ms", "on", "--lighting-seed", "1", "--transmission", "auto"])

    def test_a_the_two_ras6_rows_of_04_stay_self_contained(self):
        for name in (MODEL, OVERFLOW):  # RB11: scene None, no needs, no extra, re-kinded in place
            spec = self.registry.keys[name]
            self.assertEqual(spec["module"], "04", name)
            self.assertEqual((spec["gate"], spec["kind"], spec["owner"], spec["threshold"], spec["controls"], spec["gated"]),
                             ("RAS-6", "ras6-dispersion", "29", "ras6", ["single-ior"], True), name)
            self.assertIsNone(spec["scene"], name)
            self.assertNotIn("needs", spec, name)
            self.assertNotIn("extra", spec, name)
        # Control: the other keys of this module do have a scene (04's doctest counts them).
        for name in ALL16:
            self.assertIsNotNone(self.registry.keys[name]["scene"], name)

    def test_a_kinds_needs_and_controls(self):
        for kind in ("ras6-dispersion", "ras6-ignored", "ras4-liquid-dispersion"):
            self.assertIn(kind, self.registry.kinds)
            self.assertEqual(self.registry.kinds[kind].__module__, "f16_keys_29", kind)
        self.assertEqual(self.registry.kinds["ras-identity"].__module__, "f16_keys_26")  # 26a1's kind, registered once, evaluates K7 and K8
        keys = self.registry.keys
        self.assertEqual((keys[K3]["kind"], keys[K3]["needs"], keys[K3]["scene"]), ("ras6-dispersion", [K2], "ras-dispersion"))
        self.assertEqual((keys[K4B]["kind"], keys[K4B]["needs"], keys[K4B]["scene"]), ("ras6-dispersion", [K4], "ras-dispersion"))
        self.assertEqual((keys[K6]["kind"], keys[K6]["needs"], keys[K6]["scene"], keys[K6]["gate"], keys[K6]["threshold"], keys[K6]["controls"]),
                         ("ras6-dispersion", [K5, K0], "ras-dispersion/mirror=1", None, "ras6", []))
        for name in (K7, K8):
            self.assertEqual((keys[name]["kind"], keys[name]["needs"], keys[name]["scene"], keys[name]["gate"], keys[name]["threshold"]),
                             ("ras-identity", [K0], "ras-dispersion", None, None), name)
        self.assertEqual((keys[K11]["kind"], keys[K11]["needs"], keys[K11]["scene"]), ("ras6-ignored", [K10], "ras-dispersion"))
        self.assertEqual((keys[K13]["kind"], keys[K13]["needs"], keys[K13]["scene"]), ("ras6-ignored", [K12], "ras-dispersion"))
        self.assertEqual((keys[K10]["scene"], keys[K12]["scene"]), ("ras-dispersion/dispersion=0", "ras-dispersion/dispersion=0"))
        self.assertEqual(keys[K5]["scene"], "ras-dispersion/mirror=1")
        self.assertEqual(keys[K11]["extra"], keys[K10]["extra"])  # the same arguments: only the scene differs
        self.assertEqual(keys[K13]["extra"], keys[K12]["extra"])


# --- (b) plan mode -------------------------------------------------------------------------------------------------------------------
class PlanMode(Env):
    def test_b_the_capture_lines_and_states(self):
        code, lines, document, _ = self.plan(K0, K3, K4B, K9, K11, K13, K14)
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# ras-dispersion@rt: active (ticket 29, gate RAS-6)", lines)
        self.assertIn("# ras-dispersion: support (ticket 29, gate None)", lines)
        self.assertIn("# ras-dispersion@probes: active (ticket 29, gate None)", lines)
        plan = document["plan"]
        for name in (K0, K2, K3, K4, K4B, K9, K10, K11, K12, K13, K14):  # the needs of K3, K4B, K11 and K13 come with them
            self.assertIn(name, plan, name)
        texts = {name: " ".join(plan[name]["capture"]) + " " for name in plan}
        # Key 0: the rig's hdr capture with the common set.
        key0 = texts[K0]
        for part in (" --material-scenario ras-dispersion ", " --capture-linear-signal hdr ", " --transmission raster ", " --lighting-denoise custom ",
                     " --resolution 1280x720 ", " --rt off ", " --reflections off "):
            self.assertIn(part, key0, part)
        self.assertNotIn(" --capture-linear-signal opaque ", key0)  # control
        for name in (K0, K2, K3, K4, K4B, K9, K10, K11, K12, K13, K14):
            self.assertEqual(plan[name]["capture"].count("--lighting-denoise"), 1, name)
            self.assertEqual(plan[name]["capture"].count("--transmission"), 1, name)
        # Keys 4 and 4b: --force-family apple9 exactly once, in the key's own extra; key 4b needs key 4.
        for name in (K4, K4B):
            self.assertEqual(plan[name]["capture"].count("--force-family"), 1, name)
            self.assertIn(" --force-family apple9 ", texts[name], name)
        self.assertEqual(plan[K4B]["needs"], [K4])
        self.assertIn(" --capture-linear-signal opaque ", texts[K4])
        self.assertIn(" --capture-linear-signal hdr ", texts[K4B])
        self.assertNotIn("--force-family", texts[K0])  # control: the plain rig has no forced family
        # Key 3 (and its support key 2): the ticket's RT arguments.
        for name in (K2, K3):
            for part in (" --rt on ", " --shadows rt ", " --lighting restir ", " --reflections rt "):
                self.assertIn(part, texts[name], (name, part))
            self.assertNotIn(" --rt off ", texts[name], name)
        # Key 9: the rig with dispersion 0.
        self.assertIn(" --material-scenario ras-dispersion/dispersion=0 ", texts[K9])
        self.assertIn(" --transmission raster ", texts[K9])
        # Key 11 (and its support key 10): RT transport -- --transmission rt once and raster not at all, 128 frames, the accumulation.
        for name in (K10, K11):
            text = texts[name]
            self.assertIn(" --transmission rt ", text, name)
            self.assertNotIn(" --transmission raster ", text, name)
            for part in (" --frames 128 ", " --capture-linear-frame 127 ", " --capture-linear-accumulate 112 ", " --rt on ", " --reflections rt ",
                         " --export-reference-frame 127 "):
                self.assertIn(part, text, (name, part))
            self.assertNotIn(" --rt off ", text, name)
            self.assertEqual(plan[name]["capture"].count("--lighting-seed"), 1, name)
            self.assertEqual(plan[name]["capture"].count("--frames"), 1, name)
        self.assertNotIn(" --frames 128 ", key0)  # control: the plain rig keeps the runner's 8 frames
        self.assertIn(" --frames 8 ", key0)
        self.assertIn(" --material-scenario ras-dispersion/dispersion=0 ", texts[K10])
        self.assertIn(" --material-scenario ras-dispersion ", texts[K11])
        # Key 13 (and its support key 12): probes -- --lighting-denoise off once, --transmission probes once.
        for name in (K12, K13):
            text = texts[name]
            self.assertIn(" --lighting-denoise off ", text, name)
            self.assertNotIn(" --lighting-denoise custom ", text, name)
            self.assertIn(" --transmission probes ", text, name)
            self.assertNotIn(" --transmission raster ", text, name)
            self.assertIn(" --reflections probes ", text, name)
            self.assertIn(" --rt off ", text, name)
        self.assertIn(" --material-scenario ras-dispersion/dispersion=0 ", texts[K12])
        # Key 14: the cost variant at 1920 x 1080.
        budget = texts[K14]
        self.assertIn(" --resolution 1920x1080 ", budget)
        self.assertIn(" --material-scenario ras-budget-pane/thickness=0.05/dispersion=1 ", budget)
        self.assertIn(" --transmission raster ", budget)
        for name in plan:
            if name != K14:
                self.assertIn(" --resolution 1280x720 ", texts[name], name)

    def test_b_the_model_row_plans_no_capture_of_its_own(self):
        code, lines, document, _ = self.plan(MODEL)
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# ras-dispersion@model: active (ticket 29, gate RAS-6)", lines)
        self.assertEqual(list(document["plan"]), [MODEL])  # scene None and no needs: listed, never captured (RB11)
        self.assertNotIn("capture", document["plan"][MODEL])
        self.assertEqual(document["plan"][MODEL]["needs"], [])
        code, lines, document, _ = self.plan(OVERFLOW, variant="overflow")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# ras-dispersion@overflow: active (ticket 29, gate RAS-6)", lines)
        self.assertNotIn("capture", document["plan"][OVERFLOW])

    def test_b_the_overflow_variant_suffixes_the_selected_captures(self):
        code, _, document, _ = self.plan(K0, K1, variant="overflow")
        self.assertEqual(code, 0, self.stderr)
        for name in (K0, K1):
            text = " ".join(document["plan"][name]["capture"]) + " "
            self.assertIn(f"/{name}@overflow/engine.pfm ", text, name)
            self.assertTrue(text.endswith(" --debug-meshlets 1 --debug-meshlets-corrupt count "), name)
        code, _, plain, _ = self.plan(K0)  # control: without the variant there is no suffix and no forcing
        self.assertEqual(code, 0, self.stderr)
        text = " ".join(plain["plan"][K0]["capture"])
        self.assertNotIn("@overflow", text)
        self.assertNotIn("--debug-meshlets-corrupt", text)


# --- (c) the module text -------------------------------------------------------------------------------------------------------------
class ModuleText(unittest.TestCase):
    def test_c_key_lines_imports_constants_and_activations(self):
        path = KEYS_DIR / "29.py"
        text = path.read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 16)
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
        for name in ("UV_COMMAND", "R11_EXTRA", "VARIANT_EXTRA", "MIRROR_FIELD", "RT_EXTRA", "INSTANCE_FLAG_MIRRORED"):  # copied from 27.py
            self.assertEqual(literal(path, name), literal(KEYS_DIR / "27.py", name), name)
        self.assertEqual(literal(path, "R11_EXTRA"), R11)
        self.assertEqual(literal(path, "RT_EXTRA"), RT)
        self.assertEqual(literal(path, "INSTANCE_FLAG_MIRRORED"), MIRRORED_FLAG)
        self.assertEqual(literal(path, "DISPERSION_RIG"), {"ras-dispersion": 2})
        self.assertEqual(literal(path, "RT_TRANSPORT_EXTRA"), RT_TRANSPORT)
        self.assertEqual(literal(path, "PROBES_EXTRA"), PROBES)
        self.assertEqual(literal(path, "MODEL_CAPTURES"), ("ras-dispersion", "ras-dispersion@opaque"))
        self.assertEqual(literal(path, "TRANSPORTS"), {"rt-transport": "rt", "probes": "probes"})
        self.assertEqual(literal(path, "RIG_DISPERSIONS"), [20.0, 1.0])  # the ticket's two slabs
        self.assertEqual(literal(path, "LIQUID_ROUTED"), 1)
        self.assertEqual(literal(path, "VOLUME_BITS"), 96)  # TRANSMISSION 32 | VOLUME 64
        self.assertEqual(literal(path, "DISPERSION_WORD"), 17)  # GPUMaterialExt1::dispersion, offset 68 = word 17
        self.assertIn(ACTIVATES_TEXT, text)  # the wrapping is binding
        self.assertEqual(len(literal(path, "ACTIVATES")), 10)
        # The module's key lines carry the literal extras of the constants (the registry holds no references).
        by_name = {line.split('"')[1]: line for line in lines}
        self.assertEqual(sorted(by_name), sorted(ALL16))
        module = load_module("29")
        self.assertEqual(module.KEYS[K10]["extra"], R11[:6] + RT_TRANSPORT)  # R11 with --transmission raster replaced by RT_TRANSPORT_EXTRA
        self.assertEqual(module.KEYS[K12]["extra"], R11[:6] + PROBES)  # ... and by PROBES_EXTRA
        self.assertEqual(module.KEYS[K11]["extra"], module.KEYS[K10]["extra"])
        self.assertEqual(module.KEYS[K13]["extra"], module.KEYS[K12]["extra"])
        self.assertEqual(module.KEYS[K1]["extra"], R11 + ["--capture-linear-signal", "opaque"])
        self.assertEqual(module.KEYS[K2]["extra"], R11 + RT + ["--capture-linear-signal", "opaque"])
        self.assertEqual(module.KEYS[K3]["extra"], R11 + RT)
        self.assertEqual(module.KEYS[K4]["extra"], R11 + ["--force-family", "apple9", "--capture-linear-signal", "opaque"])
        self.assertEqual(module.KEYS[K4B]["extra"], R11 + ["--force-family", "apple9"])
        self.assertEqual(module.KEYS[K7]["extra"], R11 + ["--debug-async-compute"])
        self.assertEqual(module.KEYS[K8]["extra"], R11 + ["--debug-graph-transients"])
        self.assertEqual(module.KEYS[K14]["extra"], R11 + ["--resolution", "1920x1080"])


# --- (d) the metric and the helpers ----------------------------------------------------------------------------------------------------
class Metric(unittest.TestCase):
    def setUp(self):
        self.mod = load_module("29")

    def test_d_a_red_error_of_ten_percent_is_the_channel_maximum(self):
        reference = np.tile(np.array([0.5, 1.0, 2.0]), (4, 4, 1))
        candidate = reference.copy()
        candidate[..., 0] = 0.55  # (0.55 - 0.5) / 0.5 is 0.10000000000000009 in binary64
        everything = np.ones((4, 4), dtype=bool)
        result, e = self.mod.ras6_metric(np, COMMON, candidate, reference, everything, everything)
        self.assertEqual(e.shape, (16,))
        for value in e:
            self.assertAlmostEqual(float(value), 0.1, delta=1e-12)
        self.assertAlmostEqual(result["mean"], 0.1, delta=1e-12)
        self.assertAlmostEqual(result["p99"], 0.1, delta=1e-12)
        self.assertEqual((result["roi_pixels"], result["mask_pixels"], result["band_pixels"]), (16, 16, 0))
        self.assertEqual(result["kept_fraction"], 1.0)
        self.assertFalse(result["void"])
        # The maximum over channels, not the mean: red 10 % and blue 20 % give 20 % per pixel.
        candidate[..., 2] = 2.4
        _, e = self.mod.ras6_metric(np, COMMON, candidate, reference, everything, everything)
        for value in e:
            self.assertAlmostEqual(float(value), 0.2, delta=1e-12)
        # Control: the reference against itself is exactly zero.
        result, e = self.mod.ras6_metric(np, COMMON, reference, reference, everything, everything)
        self.assertEqual(float(e.max()), 0.0)
        self.assertEqual(result["mean"], 0.0)

    def test_d_the_floor_replaces_a_dark_reference_by_five_percent_of_the_roi_mean(self):
        reference = np.full((4, 4, 3), 1.0)
        reference[:2, :, 0] = 0.001  # eight dark pixels in the red channel ...
        reference[2:, :, 0] = 1.999  # ... and eight bright ones: the ROI mean of the red reference is 1.0
        candidate = reference.copy()
        candidate[:2, :, 0] += 0.01  # an absolute error of 0.01 on the dark pixels
        everything = np.ones((4, 4), dtype=bool)
        _, e = self.mod.ras6_metric(np, COMMON, candidate, reference, everything, everything)
        dark, bright = e[:8], e[8:]
        for value in dark:  # 0.01 / max(0.001, 0.05 x 1.0) = 0.2, not 10
            self.assertAlmostEqual(float(value), 0.2, delta=1e-9)
        self.assertEqual(float(bright.max()), 0.0)

    def test_d_the_roi_alone_is_judged_and_a_small_roi_is_void(self):
        reference = np.full((4, 4, 3), 0.5)
        candidate = reference.copy()
        candidate[0, 0] = 5.0  # outside the ROI: never counted
        roi = np.ones((4, 4), dtype=bool)
        roi[0, 0] = False
        mask = np.ones((4, 4), dtype=bool)
        result, e = self.mod.ras6_metric(np, COMMON, candidate, reference, roi, mask)
        self.assertEqual(e.shape, (15,))
        self.assertEqual(float(e.max()), 0.0)
        self.assertEqual((result["roi_pixels"], result["mask_pixels"], result["band_pixels"]), (15, 16, 1))
        self.assertAlmostEqual(result["kept_fraction"], 15 / 16, delta=1e-12)  # 0.9375: not void
        self.assertFalse(result["void"])
        roi[0, 1] = False
        result, _ = self.mod.ras6_metric(np, COMMON, candidate, reference, roi, mask)
        self.assertAlmostEqual(result["kept_fraction"], 14 / 16, delta=1e-12)  # 0.875 < 0.9
        self.assertTrue(result["void"])

    def test_d_the_single_ior_defect_fails_the_gate_by_a_wide_margin(self):
        reference = np.tile(np.array([0.5, 1.0, 2.0]), (10, 10, 1))
        candidate = reference.copy()
        candidate[:2, :, 0] *= 2.0  # red and blue differ by a factor of two on a fifth of the pixels (20 of 100)
        candidate[:2, :, 2] *= 2.0
        everything = np.ones((10, 10), dtype=bool)
        result, e = self.mod.ras6_metric(np, COMMON, candidate, reference, everything, everything)
        self.assertAlmostEqual(result["mean"], 0.2, delta=1e-12)
        self.assertAlmostEqual(result["p99"], 1.0, delta=1e-12)
        self.assertGreaterEqual(result["mean"], 0.05)  # the ticket's expectation: mean above 5 %, p99 above 50 %
        self.assertGreaterEqual(result["p99"], 0.5)
        self.assertTrue(result["mean"] > GATE["mean"] and result["p99"] > GATE["p99"])

    def test_d_the_halves_split_at_the_centre_column(self):
        halves = self.mod.halves_map(np, 1280, 720)
        self.assertEqual(halves.shape, (720, 1280))
        self.assertEqual(int(halves[0, 639]), 0)
        self.assertEqual(int(halves[0, 640]), 1)
        self.assertEqual(int(halves.sum()), 640 * 720)
        small = self.mod.halves_map(np, SW, SH)
        self.assertEqual([int(small[0, column]) for column in range(SW)], [0, 0, 0, 0, 1, 1, 1, 1])


# --- (e) the kinds over synthetic sibling folders ------------------------------------------------------------------------------------------
class Kinds(Env):
    def setUp(self):
        super().setUp()
        self.mod = load_module("29")
        self.original = raster.main
        self.addCleanup(self.restore)
        self.candidate = np.linspace(0.4, 0.9, SH * SW * 3, dtype=np.float32).reshape(SH, SW, 3)
        self.opaque = np.full((SH, SW, 3), 0.5, dtype=np.float32)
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

    def seam(self, reference_scale=1.001, control_scale=1.6, roi=None, mask=None, code=0):
        """A fake of the tool's main: it records its argument list and writes render.pfm (the candidate image times `reference_scale`, or
        `control_scale` for a `--control` run), mask.pfm (default: the ROI), roi.pfm (default: roi_plane()) and report.json into `--out`."""
        roi_plane_ = roi_plane() if roi is None else np.asarray(roi, dtype=bool)
        mask_plane = roi_plane_ if mask is None else np.asarray(mask, dtype=bool)
        test = self

        def fake(argv):
            test.calls.append(list(argv))
            if code:
                return code
            out = pathlib.Path(argv[argv.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            scale = control_scale if "--control" in argv else reference_scale
            reftests.write_pfm_bytes(out / "render.pfm", test.candidate * np.float32(scale))
            for name, plane in (("mask", mask_plane), ("roi", roi_plane_)):
                plane = plane.astype(np.float32)
                reftests.write_pfm_bytes(out / f"{name}.pfm", np.stack([plane, plane, plane], axis=-1))
            (out / "report.json").write_text(json.dumps({"dropped_pixels": 0, "unrefracted_pixels": 0, "path_mean": 0.6, "exit_margin_min": 0.15}))
            return 0

        raster.main = fake

    def write(self, out, key, image=None, report=None, snapshot=False, scene=None, suffix=""):
        folder = f16_check.key_dir(out, key, suffix)
        folder.mkdir(parents=True, exist_ok=True)
        if image is not None:
            reftests.write_pfm_bytes(folder / "engine.pfm", image)
        if report is not None:
            (folder / "report.json").write_text(json.dumps(report))
        if snapshot or scene is not None:
            (folder / "snapshot").mkdir(exist_ok=True)
        if scene is not None:
            (folder / "snapshot" / "scene.json").write_text(json.dumps(scene))
        return folder

    @staticmethod
    def flags_scene(*flags):
        return {"instances": [{"flags": flag} for flag in flags]}

    # --- ras6-dispersion by name (04's rows, scene None) ---
    def model_fixture(self, key=MODEL, variant=None, routed=2, drop=None, **seam):
        """The sibling folders `ras-dispersion/` (hdr capture, report, snapshot) and `ras-dispersion@opaque/` (opaque capture) of `out`,
        both with the run's suffix; the row's own folder is not created.  `drop` = "rig" | "opaque" leaves one of them out."""
        out = self.fresh()
        suffix = "@overflow" if variant == "overflow" else ""
        spec = dict(self.registry.keys[key])
        report = {"transparency": {"raster_transport_instances": routed}}
        rig = None if drop == "rig" else self.write(out, K0, self.candidate, report=report, snapshot=True, suffix=suffix)
        opaque = None if drop == "opaque" else self.write(out, K1, self.opaque, suffix=suffix)
        self.seam(**seam)
        return types.SimpleNamespace(out=out, key=key, spec=spec, folder=f16_check.key_dir(out, key, suffix), rig=rig, opaque=opaque)

    def test_e_the_model_row_reads_its_two_captures_by_name_and_its_control_fails_the_gate(self):
        f = self.model_fixture()
        result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)
        self.assertTrue(result["pass"], result)
        self.assertNotIn("reason", result)
        self.assertAlmostEqual(result["mean"], 0.001 / 1.001, delta=1e-5)  # |c - 1.001 c| / (1.001 c) on every pixel and channel
        self.assertAlmostEqual(result["p99"], 0.001 / 1.001, delta=1e-5)
        self.assertEqual(result["roi_pixels"], 24)
        self.assertEqual(result["mask_pixels"], 24)
        self.assertEqual(result["kept_fraction"], 1.0)
        self.assertFalse(result["void"])
        self.assertEqual(result["routing"], "ok")
        self.assertEqual(result["raster_transport_instances"], 2)
        self.assertEqual(result["backdrop_misses"], 0)
        self.assertEqual([part["pixels"] for part in result["per_slab"]], [12, 12])  # the two halves of the ROI
        self.assertEqual(set(result["controls"]), {"single-ior"})
        control = result["controls"]["single-ior"]
        self.assertTrue(control["fails_gate"])
        self.assertAlmostEqual(control["mean"], 0.375, delta=1e-5)  # |1 - 1.6| / 1.6
        self.assertAlmostEqual(control["p99"], 0.375, delta=1e-5)
        # The by-name read: the reference is fed with the sibling `ras-dispersion@opaque` capture and the sibling snapshot; nothing in the
        # row's own folder but its outputs.
        self.assertEqual(len(self.calls), 2)
        main, control_call = self.calls
        self.assertEqual(main, ["render", str(f.rig / "snapshot"), "--specular-ms", "on", "--dispersion", "--opaque", str(f.opaque / "engine.pfm"),
                                "--out", str(f.folder / "reference")])
        self.assertEqual(control_call, ["render", str(f.rig / "snapshot"), "--specular-ms", "on", "--dispersion", "--opaque",
                                        str(f.opaque / "engine.pfm"), "--out", str(f.folder / "control-single-ior"), "--control", "single-ior"])
        self.assertTrue((f.folder / "evaluation.json").is_file())
        self.assertEqual(json.loads((f.folder / "evaluation.json").read_text())["routing"], "ok")
        self.assertIn(f.key, self.printed)
        self.assertIn("mean", self.printed)

    def test_e_a_missing_sibling_names_the_key_to_select(self):
        f = self.model_fixture(drop="rig")
        result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)
        self.assertFalse(result["pass"])
        self.assertIn(f"select {K0}", result["reason"])
        self.assertTrue(result["reason"].startswith("missing "))
        self.assertEqual(result["controls"], {})
        self.assertEqual(self.calls, [])
        f = self.model_fixture(drop="opaque")
        result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)
        self.assertFalse(result["pass"])
        self.assertIn(f"select {K1}", result["reason"])
        self.assertEqual(self.calls, [])

    def test_e_a_routed_count_other_than_two_fails_naming_both_numbers(self):
        for routed in (1, 3):
            f = self.model_fixture(routed=routed)
            result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)
            self.assertFalse(result["pass"], routed)
            self.assertEqual(result["routing"], "mismatch")
            self.assertEqual(result["raster_transport_instances"], routed)
            self.assertIn(f"raster_transport_instances {routed}, expected 2", result["reason"])

    def test_e_a_reference_out_of_the_gate_a_void_roi_and_backdrop_misses_fail(self):
        f = self.model_fixture(reference_scale=1.05)  # e = 0.05 / 1.05 = 4.8 %: above the 0.5 % mean
        result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)
        self.assertFalse(result["pass"])
        self.assertIn("RAS-6", result["reason"])
        self.assertEqual(result["routing"], "ok")
        everything = np.ones((SH, SW), dtype=bool)  # mask = every pixel, ROI = 24 of 48: 0.5 of the mask, below 0.9
        f = self.model_fixture(mask=everything)
        result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)
        self.assertFalse(result["pass"])
        self.assertIn("void", result["reason"])
        self.assertEqual((result["roi_pixels"], result["mask_pixels"]), (24, 48))
        roi = roi_plane()  # the bottom row of pixels looks below the narrow checker (y = 1 - 7 x 0.481 = -2.4 m): six more ROI pixels with no backdrop
        roi[5, 1:7] = True
        f = self.model_fixture(roi=roi)
        result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)
        self.assertFalse(result["pass"])
        self.assertEqual(result["backdrop_misses"], 6)
        self.assertIn("6 ROI pixels see no backdrop", result["reason"])
        f = self.model_fixture()  # control: the fixture's own ROI has none
        self.assertEqual(self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)["backdrop_misses"], 0)

    def test_e_a_control_equal_to_the_candidate_blocks_the_run(self):
        f = self.model_fixture(control_scale=1.0)
        result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)
        self.assertFalse(result["controls"]["single-ior"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "red"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))

    def test_e_a_refusal_of_the_tool_is_an_invalid_run_naming_its_code(self):
        f = self.model_fixture(code=17)
        with self.assertRaises(RuntimeError) as caught:
            self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)
        self.assertIn("ras6-dispersion: invalid run", str(caught.exception))
        self.assertIn("17", str(caught.exception))
        out = self.fresh()  # a report without the transparency object is an invalid run too
        self.write(out, K0, self.candidate, report={}, snapshot=True)
        self.write(out, K1, self.opaque)
        self.seam()
        with self.assertRaises(RuntimeError) as caught:
            self.kind(self.mod.ras6_dispersion, MODEL, dict(self.registry.keys[MODEL]), f16_check.key_dir(out, MODEL))
        self.assertIn("ras6-dispersion: invalid run", str(caught.exception))

    # --- the overflow column ---
    def test_e_the_overflow_row_is_judged_only_in_an_overflow_run_and_reads_the_suffixed_siblings(self):
        f = self.model_fixture(key=OVERFLOW, variant="overflow")
        result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder, context={"variant": "overflow"})
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["routing"], "ok")
        self.assertEqual(self.calls[0][5:7], ["--opaque", str(f16_check.key_dir(f.out, K1, "@overflow") / "engine.pfm")])
        self.assertEqual(self.calls[0][1], str(f16_check.key_dir(f.out, K0, "@overflow") / "snapshot"))
        self.assertEqual(f.folder.name, "ras-dispersion@overflow@overflow")  # the row's folder carries the run's suffix, its siblings too
        # In a plain run the @overflow row is not judged: it fails and names the switch, and the tool is not run.
        self.calls.clear()
        f = self.model_fixture(key=OVERFLOW)
        result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder, context={"variant": None})
        self.assertFalse(result["pass"])
        self.assertIn("--variant overflow", result["reason"])
        self.assertEqual(self.calls, [])
        result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)  # no context at all
        self.assertFalse(result["pass"])
        # Control: the @model row in an overflow run is not subject to the rule (it is judged like any other).
        f = self.model_fixture(key=MODEL)
        self.assertTrue(self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder, context={"variant": "overflow"})["pass"])

    def scalar_module(self):
        folder = self.tmp / "scalar"
        folder.mkdir(exist_ok=True)
        shutil.copy(KEYS_DIR / "29.py", folder / "29.py")
        (folder / "26.py").write_text('OVERFLOW_MODEL = "scalar"\n')
        return load_module("29", folder, "_scalar")

    def test_e_under_the_scalar_overflow_model_the_overflow_row_is_not_applicable(self):
        scalar = self.scalar_module()
        f = self.model_fixture(key=OVERFLOW, variant="overflow")
        result = self.kind(scalar.ras6_dispersion, f.key, f.spec, f.folder, context={"variant": "overflow"})
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["report_only"])
        self.assertIn("F4 (ii)", result["not_applicable"])
        self.assertEqual(result["controls"], {})
        self.assertEqual(self.calls, [])  # the tool is not run
        # Control: under the pyramid model of 26.py the same row is judged.
        f = self.model_fixture(key=OVERFLOW, variant="overflow")
        result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder, context={"variant": "overflow"})
        self.assertNotIn("not_applicable", result)
        self.assertNotEqual(self.calls, [])

    # --- the keys with a scene of their own (@rt, @apple9, @mirrored) ---
    def scene_fixture(self, key, effective=("apple9", "apple9"), routed=2, own_flags=(0, MIRRORED_FLAG), plain_flags=(0, 0), differing=False,
                      drop_plain=False, **seam):
        out = self.fresh()
        spec = dict(self.registry.keys[key])
        need = spec["needs"][0]
        own = self.candidate.copy()
        if differing:
            own[2, 3, 1] = np.nextafter(own[2, 3, 1], np.float32(2.0))  # one channel of one pixel, one ULP
        report = {"transparency": {"raster_transport_instances": routed}, "hardware": {"effective_capabilities": effective[0]}}
        folder = self.write(out, key, own, report=report, scene=self.flags_scene(*own_flags))
        need_report = {"hardware": {"effective_capabilities": effective[1]}}
        self.write(out, need, self.opaque, report=need_report)
        if key == K6:
            self.write(out, K0, self.candidate, scene=None if drop_plain else self.flags_scene(*plain_flags))
        self.seam(**seam)
        return types.SimpleNamespace(out=out, key=key, spec=spec, folder=folder, need=f16_check.key_dir(out, need))

    def test_e_the_rt_key_judges_its_own_capture_against_its_own_opaque_need(self):
        f = self.scene_fixture(K3)
        result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)
        self.assertTrue(result["pass"], result)
        self.assertEqual(set(result["controls"]), {"single-ior"})
        self.assertEqual(self.calls[0][1:3], [str(f.folder / "snapshot"), "--specular-ms"])
        self.assertEqual(self.calls[0][5:9], ["--opaque", str(f.need / "engine.pfm"), "--out", str(f.folder / "reference")])
        self.assertNotIn("evidence", result)  # only the apple9 key carries variant evidence

    def test_e_the_apple9_key_needs_the_forced_family_in_both_reports(self):
        f = self.scene_fixture(K4B)
        result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["evidence"], {"field": "hardware.effective_capabilities", "own": "apple9", "need": "apple9"})
        for effective in (("apple10", "apple9"), ("apple9", "apple10"), ("apple10", "apple10")):
            self.calls.clear()
            f = self.scene_fixture(K4B, effective=effective)
            result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)
            self.assertFalse(result["pass"], effective)
            self.assertIn("apple9 flag did not take effect", result["reason"], effective)
            self.assertEqual(result["evidence"]["own"], effective[0])
            self.assertEqual(result["evidence"]["need"], effective[1])
            self.assertEqual(self.calls, [])  # no reference is run on a capture that is not the forced one
            self.assertEqual(result["controls"], {})
        f = self.scene_fixture(K3, effective=("apple10", "apple10"))  # control: the evidence belongs to the @apple9 key only
        self.assertTrue(self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)["pass"])

    def test_e_the_mirrored_key_reports_the_identity_and_gates_the_mirrored_evidence(self):
        f = self.scene_fixture(K6)
        result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["controls"], {})
        self.assertEqual(result["evidence"], {"mirrored_instances": 1, "unmirrored_capture_mirrored_instances": 0, "ok": True})
        identity = result["identity"]
        self.assertEqual(identity["of"], K0)
        self.assertFalse(identity["gated"])
        self.assertTrue(identity["equal"])  # the fixture's own capture and the rig's capture are the same image
        self.assertEqual(identity["differing_pixels"], 0)
        # The reference is fed with need 0 (the mirrored run's own opaque capture), never with the rig's capture.
        self.assertEqual(self.calls[0][5:7], ["--opaque", str(f.need / "engine.pfm")])

    def test_e_one_differing_pixel_is_reported_and_never_fails_the_mirrored_key(self):
        f = self.scene_fixture(K6, differing=True)
        result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)
        self.assertTrue(result["pass"], result)  # reported, not gated (27a1's RB5)
        self.assertFalse(result["identity"]["equal"])
        self.assertEqual(result["identity"]["differing_pixels"], 1)
        f = self.scene_fixture(K6)  # control: the byte-identical pair reports equal and zero
        result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)
        self.assertTrue(result["identity"]["equal"])
        self.assertEqual(result["identity"]["differing_pixels"], 0)

    def test_e_the_mirrored_evidence_fails_without_exactly_one_mirrored_instance(self):
        for own_flags, plain_flags, own_count, plain_count in (((0, 0), (0, 0), 0, 0), ((MIRRORED_FLAG, MIRRORED_FLAG), (0, 0), 2, 0),
                                                              ((0, MIRRORED_FLAG), (MIRRORED_FLAG, 0), 1, 1)):
            f = self.scene_fixture(K6, own_flags=own_flags, plain_flags=plain_flags)
            result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)
            self.assertFalse(result["pass"], (own_flags, plain_flags))
            self.assertEqual(result["evidence"], {"mirrored_instances": own_count, "unmirrored_capture_mirrored_instances": plain_count,
                                                  "ok": False})
            self.assertIn("mirrored instances", result["reason"])

    def test_e_a_missing_rig_capture_names_the_key_to_select_for_the_mirrored_key(self):
        f = self.scene_fixture(K6, drop_plain=True)
        result = self.kind(self.mod.ras6_dispersion, f.key, f.spec, f.folder)
        self.assertFalse(result["pass"])
        self.assertIn(f"select {K0}", result["reason"])

    # --- ras6-ignored ---
    def ignored_fixture(self, key=K11, effective=("rt", "rt"), own_words=(20.0, 1.0), need_words=(0.0, 0.0), differing=False, drop=None,
                        need_image=None):
        out = self.fresh()
        spec = dict(self.registry.keys[key])
        need = spec["needs"][0]
        own = self.candidate.copy()
        folder = self.write(out, key, own, report={"transparency": {"transmission_effective": effective[0]}},
                            scene=self.dispersive_scene(*own_words))
        need_image = self.candidate.copy() if need_image is None else need_image
        if differing:
            need_image[2, 3, 1] = np.nextafter(need_image[2, 3, 1], np.float32(2.0))
        if drop != "need":
            self.write(out, need, need_image, report={"transparency": {"transmission_effective": effective[1]}},
                       scene=self.dispersive_scene(*need_words))
        return types.SimpleNamespace(out=out, key=key, spec=spec, folder=folder, need=need)

    @staticmethod
    def dispersive_scene(first, second):
        """A scene.json with a non-volume material and the two volume materials (feature bits 96) whose record 1 word 17 holds the floats."""
        records = [[0] * 20 for _ in range(8)]
        records[1][17], records[5][17] = bits(first), bits(second)
        materials = [{"feature_bits": 0, "extension_index": -1}, {"feature_bits": 96, "extension_index": 0},
                     {"feature_bits": 96, "extension_index": 4}]
        return {"materials": materials, "material_extensions": {"records": records}, "instances": []}

    def test_e_identical_captures_pass_with_the_evidence_of_both_transports(self):
        for key, transport in ((K11, "rt"), (K13, "probes")):
            f = self.ignored_fixture(key=key, effective=(transport, transport))
            result = self.kind(self.mod.ras6_ignored, f.key, f.spec, f.folder)
            self.assertTrue(result["pass"], (key, result))
            self.assertTrue(result["equal"])
            self.assertEqual(result["differing_pixels"], 0)
            self.assertEqual(result["controls"], {})
            self.assertTrue(result["evidence"]["ok"])
            self.assertEqual(result["evidence"]["transmission_effective"], {"own": transport, "need": transport, "expected": transport})
            self.assertEqual(result["evidence"]["dispersion_words"], {"own": [20.0, 1.0], "need": [0.0, 0.0]})
            self.assertNotIn("reason", result)
            self.assertTrue((f.folder / "evaluation.json").is_file())
            self.assertIn(key, self.printed)

    def test_e_one_changed_float_fails_the_identity(self):
        f = self.ignored_fixture(differing=True)
        result = self.kind(self.mod.ras6_ignored, f.key, f.spec, f.folder)
        self.assertFalse(result["pass"])
        self.assertFalse(result["equal"])
        self.assertEqual(result["differing_pixels"], 1)
        self.assertTrue(result["evidence"]["ok"])  # the evidence is fine: the images alone fail the key
        self.assertIn("1 pixels differ", result["reason"])

    def test_e_the_evidence_fails_a_byte_equal_pair_of_wrong_runs(self):
        cases = (("a snapshot whose slabs carry no dispersion", dict(own_words=(0.0, 0.0))),
                 ("one slab without dispersion", dict(own_words=(20.0, 0.0))),
                 ("a need that is itself dispersive", dict(need_words=(20.0, 1.0))),
                 ("a transport that did not take effect (raster)", dict(effective=("raster", "raster"))),
                 ("the need on another transport", dict(effective=("rt", "probes"))))
        for label, options in cases:
            f = self.ignored_fixture(**options)
            result = self.kind(self.mod.ras6_ignored, f.key, f.spec, f.folder)
            self.assertTrue(result["equal"], label)  # the images are byte-identical, the evidence alone fails the key
            self.assertFalse(result["pass"], label)
            self.assertFalse(result["evidence"]["ok"], label)
            self.assertIn("evidence", result["reason"], label)

    def test_e_the_probes_key_expects_probes_and_the_rt_key_rt(self):
        f = self.ignored_fixture(key=K13, effective=("rt", "rt"))  # the wrong transport for the probes key
        self.assertFalse(self.kind(self.mod.ras6_ignored, f.key, f.spec, f.folder)["pass"])
        f = self.ignored_fixture(key=K11, effective=("probes", "probes"))
        self.assertFalse(self.kind(self.mod.ras6_ignored, f.key, f.spec, f.folder)["pass"])

    def test_e_ignored_missing_captures_and_an_invalid_run(self):
        f = self.ignored_fixture(drop="need")
        result = self.kind(self.mod.ras6_ignored, f.key, f.spec, f.folder)
        self.assertFalse(result["pass"])
        self.assertIn(f"select {f.need}", result["reason"])
        self.assertEqual(result["controls"], {})
        f = self.ignored_fixture(need_image=np.zeros((SH, SW + 1, 3), dtype=np.float32))  # captures of different sizes
        with self.assertRaises(RuntimeError) as caught:
            self.kind(self.mod.ras6_ignored, f.key, f.spec, f.folder)
        self.assertIn("ras6-ignored: invalid run", str(caught.exception))
        with self.assertRaises(ValueError):  # a key that is not an ignored-transport key is a usage error, not an invalid run
            self.kind(self.mod.ras6_ignored, "ras-dispersion@async", dict(self.registry.keys[K7]), self.fresh() / "x")

    # --- ras4-liquid-dispersion ---
    def liquid_fixture(self, routed=1, materials=None, drop=False, **seam):
        out = self.fresh()
        spec = dict(self.registry.keys[ROW11])
        transparency = {"raster_transport_instances": routed, "raster_transport_materials": routed if materials is None else materials}
        folder = self.write(out, ROW11, None if drop else self.candidate, report={"transparency": transparency}, snapshot=True)
        self.seam(**seam)
        return out, spec, folder

    def test_e_the_liquid_row_reports_the_per_channel_statistics_and_never_fails(self):
        _, spec, folder = self.liquid_fixture()
        result = self.kind(self.mod.ras4_liquid_dispersion, ROW11, spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["report_only"])
        self.assertAlmostEqual(result["mean"], 0.001 / 1.001, delta=1e-5)
        for key in ("p95", "p99"):
            self.assertAlmostEqual(result[key], 0.001 / 1.001, delta=1e-5, msg=key)
        self.assertEqual(result["kept_fraction"], 1.0)
        self.assertEqual(result["routing"], "ok")
        self.assertEqual(result["raster_transport_instances"], 1)
        self.assertEqual(result["controls"], {})
        self.assertEqual(len(self.calls), 1)  # the model run only: the row has no control
        self.assertEqual(self.calls[0], ["liquid", str(folder / "snapshot"), "--specular-ms", "on", "--dispersion", "--out", str(folder / "reference")])
        self.assertTrue((folder / "evaluation.json").is_file())
        self.assertIn(ROW11, self.printed)
        # A reference far outside any gate is still reported: pass stays True (report-only, directive R5).
        _, spec, folder = self.liquid_fixture(reference_scale=2.0)
        result = self.kind(self.mod.ras4_liquid_dispersion, ROW11, spec, folder)
        self.assertTrue(result["pass"])
        self.assertAlmostEqual(result["mean"], 0.5, delta=1e-5)  # |c - 2c| / 2c
        self.assertAlmostEqual(result["p99"], 0.5, delta=1e-5)

    def test_e_the_liquid_row_publishes_a_routing_mismatch_without_failing(self):
        for routed, materials in ((2, None), (1, 2)):
            _, spec, folder = self.liquid_fixture(routed=routed, materials=materials)
            result = self.kind(self.mod.ras4_liquid_dispersion, ROW11, spec, folder)
            self.assertTrue(result["pass"], (routed, materials))
            self.assertEqual(result["routing"], "mismatch")
            self.assertEqual(result["raster_transport_instances"], routed)
            self.assertIn("raster_transport", result["reason"])
        everything = np.ones((SH, SW), dtype=bool)  # a void ROI is published as well
        _, spec, folder = self.liquid_fixture(mask=everything)
        result = self.kind(self.mod.ras4_liquid_dispersion, ROW11, spec, folder)
        self.assertTrue(result["pass"])
        self.assertEqual(result["kept_fraction"], 0.5)

    def test_e_the_liquid_row_missing_capture_and_a_tool_refusal(self):
        _, spec, folder = self.liquid_fixture(drop=True)
        result = self.kind(self.mod.ras4_liquid_dispersion, ROW11, spec, folder)
        self.assertFalse(result["pass"])
        self.assertIn(f"select {ROW11}", result["reason"])
        self.assertEqual(self.calls, [])
        _, spec, folder = self.liquid_fixture(code=17)
        with self.assertRaises(RuntimeError) as caught:
            self.kind(self.mod.ras4_liquid_dispersion, ROW11, spec, folder)
        self.assertIn("ras4-liquid-dispersion: invalid run", str(caught.exception))
        self.assertIn("17", str(caught.exception))


if __name__ == "__main__":
    unittest.main(verbosity=1)
