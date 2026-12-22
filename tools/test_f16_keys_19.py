#!/usr/bin/env python3
"""F16 ticket 19 (runner side, brief 19b): tests of the keys module tools/f16_keys/19.py (registry, capture lines, the six evaluation
kinds on synthetic captures), of the reference's edge band (tools/f16_reference.py `edge_band` and `blend(edge_guard=False)`) and of the
`--module` option of tools/f16_vc_assets.py (in-process: the generator's own command line is a GPU process and is never started).

Every expected value below is typed from the brief or the ticket (key counts and names, mask sizes, fixture pixel counts, document
hashes, gate behaviour), never produced by the code under test.  Synthetic snapshots use the helpers of tools/test_f16_reference.py (the
snapshot schema stays 05's); synthetic captures are written with f16_reference.write_pfm.

Run offline (also `ctest -R f16_keys_19_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_19.py [Class ...]
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import pathlib
import shutil
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import numpy as np  # noqa: E402
import f16_check  # noqa: E402
import f16_lit_compare as lit  # noqa: E402
import f16_reference as ref  # noqa: E402
import f16_vc_assets  # noqa: E402
import test_f16_reference as reftests  # noqa: E402
from test_f16_reference import SMALL, Scene, blended, constant  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
W, H = 1280, 720
RIG_LOG = "INFO CORPUS_RIG: 1 instances, bounds min (-2.0000 -2.0000 -0.5000) max (3.1000 3.1000 0.0000), camera distance 6.0000\n"
NOT_SERVED = "overflow skip not served"
CONTROL_LINE = "overflow skip not served (--debug-transparency-corrupt overflow-opaque)"
BIN = "/b/phosphor"

# The 35 keys of the module (brief 19b item 1), by state.
ACTIVE_OF_19 = ["cull-classes", "cull-mixed-overflow", "cull-lit", "cull-lit@rt", "cull-toggle", "cull-classes@ovf",
                "vc-unlit-blend/alpha=0.5@ovf", "vc-unlit-blend/alpha=0.5", "vc-unlit-blend/alpha=0.5@overflow-opaque",
                "vc-unlit-blend/bg=1@ovf-bg", "lit-grid-half@ovf", "lit-shadow-half@rt@ovf"]
SUPPORT_OF_19 = ["cull-classes/bg=1", "cull-classes@cull-mirrored", "cull-mixed-overflow/bg=1", "cull-mixed-overflow@cull-mirrored",
                 "cull-mixed-overflow@unsorted", "cull-lit-opaque", "cull-lit-alpha1", "cull-lit-alpha1@sun", "cull-lit-alpha1@cull-mirrored",
                 "cull-lit-opaque@rt", "cull-lit-alpha1@rt", "cull-lit-alpha1@rt@sun", "cull-lit-opaque/normal-tex=1",
                 "cull-lit-alpha1/normal-tex=1", "cull-classes/toggle=1", "cull-classes/toggle=1@f100", "cull-classes/q5-single=1@f100",
                 "cull-classes@overflow-opaque", "lit-grid-half@overflow-opaque", "lit-grid-half/bg=1@ovf-bg",
                 "lit-shadow-half@rt@overflow-opaque", "lit-shadow-half/bg=1@rt"]
# review F4 / R9: preset_dependent is False on exactly the thirteen unlit cull keys.
NATIVE_BYTES = ["cull-classes", "cull-classes/bg=1", "cull-classes@cull-mirrored", "cull-mixed-overflow", "cull-mixed-overflow/bg=1",
                "cull-mixed-overflow@cull-mirrored", "cull-mixed-overflow@unsorted", "cull-toggle", "cull-classes/toggle=1",
                "cull-classes/toggle=1@f100", "cull-classes/q5-single=1@f100", "cull-classes@ovf", "cull-classes@overflow-opaque"]
OIT1_OF_09B = ["oit-planes-1", "oit-planes-2", "oit-planes-3", "oit-planes-4", "oit-occluded"]
OIT5_OF_10 = ["oit-quads/order=sorted", "oit-quads", "oit-quads@unsorted"]
OVF1_OF_13B = ["oit-planes-1@ovf", "oit-planes-2@ovf", "oit-planes-3@ovf", "oit-planes-4@ovf", "oit-occluded@ovf"]

# The sha256 of the documents frozen by brief 14b1 for this ticket and of 14b's six assets (tools/test_f16_keys_14b.py ASSET_HASHES).
HALF_ALPHA_PLANE = "2870cbe2f2f84848339014b07047e5c5975b543db63fc57b70a455e7a9c65650"
BACKGROUND_TWIN = "b39067bf3ee2af3c5714a43044dc5a94bf44884f4e07f0fc9d61855f4cc298b4"
ASSET_HASHES_19 = {"vc-unlit-blend/alpha=0.5": HALF_ALPHA_PLANE, "vc-unlit-blend/alpha=0.5@overflow-opaque": HALF_ALPHA_PLANE,
                   "vc-unlit-blend/bg=1@ovf-bg": BACKGROUND_TWIN}
ASSET_HASHES_14B = {
    "vc-lit-blend-opaque": "57ab05a76e11f1f20d76763d73f5bc4fe42b6f13f53e08c28eda33e9645b9b9e",
    "vc-lit-blend-alpha1": "1fdb8206e1f252f86c4dd3114c5bbf27ca2f0c4924ba414d723d235e8f9f40b7",
    "vc-lit-blend-alpha1@sun": "1fdb8206e1f252f86c4dd3114c5bbf27ca2f0c4924ba414d723d235e8f9f40b7",
    "vc-lit-blend-nocolor": "16a67dabf1d004a680a60b045cd6a8da5d3e57ae2ae6a379417d8419807baebb",
    "vc-unlit-blend@alpha1": "e0b645a10e3eb4a0c0f584fa010152f7d83b1a3e1b2645703e8e57afe139be28",
    "vc-unlit-blend-nocolor": "8688404f1689245a3292e7ac56098d8ae814399e8073c1a436467d2d6fe58288",
}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load_module_19():
    spec = importlib.util.spec_from_file_location("f16_keys_19_under_test", KEYS_DIR / "19.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def quiet_main(function):
    """`function()` with output swallowed; its return value, or ("exit", code) for a SystemExit."""
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        try:
            return function()
        except SystemExit as exit_:
            return ("exit", exit_.code)


def cull_fixture():
    """Brief 19b item 8, test_c_cull_blend (i): slots 0 and 1 overlap on 10 x 10 px, slot 2 stands alone."""
    scene = Scene(SMALL)
    scene.rect(blended((1.0, 0.5, 0.25), 0.5), 4, 4, 24, 20, 4.0)
    scene.rect(blended((0.25, 0.5, 1.0), 0.5), 14, 10, 34, 28, 5.0)
    scene.rect(blended((0.5, 1.0, 0.5), 0.5), 40, 30, 60, 44, 3.0)
    return scene


def overflow_fixture():
    """Six coincident rectangles at six depths: 6 fragments (more than K = 4) on 32 x 28 = 896 pixels."""
    scene = Scene(SMALL)
    colours = [(1.0, 0.5, 0.25), (0.25, 0.5, 1.0), (0.5, 1.0, 0.5), (0.9, 0.9, 0.1), (0.1, 0.1, 0.9), (0.8, 0.1, 0.8)]
    for k, colour in enumerate(colours):
        scene.rect(blended(colour, 0.5), 8, 8, 40, 36, 3.0 + 0.5 * k)
    return scene


def ovf_fixture():
    """Brief 19b item 8, test_c_ovf_lit: coverage components of 300, 300 and 100 pixels (700 in all)."""
    scene = Scene(SMALL)
    scene.rect(blended((1.0, 0.5, 0.25), 0.5), 2, 2, 22, 17, 4.0)
    scene.rect(blended((0.25, 0.5, 1.0), 0.5), 30, 2, 50, 17, 4.0)
    scene.rect(blended((0.5, 1.0, 0.5), 0.5), 2, 30, 12, 40, 4.0)
    return scene


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-19-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.registry = f16_check.load_registry()
        self.mod = load_module_19()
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

    def kind(self, name):
        return self.mod.KINDS[name]


class Registry(Env):
    def test_a_registry(self):
        keys = self.registry.keys
        listed = [name for name, spec in keys.items() if spec["module"] == "19"]
        self.assertEqual(len(listed), 35)
        self.assertEqual(sorted(listed), sorted(ACTIVE_OF_19 + SUPPORT_OF_19 + ["pending:OVF-1:19c"]))
        for name in listed:
            self.assertEqual(f16_check._numbers(keys[name]), [], name)
        for name in ACTIVE_OF_19:
            self.assertEqual(f16_check.key_state(self.registry, name), "active", name)
            self.assertEqual(keys[name]["owner"], "19", name)
            self.assertIn(name, self.registry.activated, name)
        for name in SUPPORT_OF_19:
            self.assertEqual(f16_check.key_state(self.registry, name), "support", name)
            self.assertEqual(keys[name]["owner"], "19", name)
        self.assertEqual(f16_check.key_state(self.registry, "pending:OVF-1:19c"), "retired")  # retired by tools/f16_keys/19c.py (brief 19c)
        self.assertEqual(keys["pending:OVF-1:19c"]["owner"], "19c")
        self.assertEqual(f16_check.key_state(self.registry, "pending:OVF-1:19"), "retired")
        # 04's row cull-lit/normal-tex=1 (R3: scene None, no needs, owner 19, re-kinded in place) and its two untouched placeholders.
        row = keys["cull-lit/normal-tex=1"]
        self.assertEqual((row["module"], row["owner"], row["kind"], row["scene"]), ("04", "19", "cull-lit-stats", None))
        self.assertNotIn("needs", row)
        self.assertEqual(f16_check.key_state(self.registry, "cull-lit/normal-tex=1"), "active")
        for name, owner in (("lit-grid-half/bg=1", "14a"), ("vc-unlit-blend/bg=1", "14b")):
            self.assertEqual((keys[name]["module"], keys[name]["owner"], keys[name]["scene"]), ("04", owner, None), name)
            self.assertNotIn(name, self.registry.activated, name)
            self.assertEqual(f16_check.key_state(self.registry, name), "pending", name)
        # The gate tables of item 1 and LIT-2 unchanged.
        table = f16_check.gate_table(self.registry)
        self.assertEqual(set(table["OIT-1"]["keys"]), set(OIT1_OF_09B) | {"cull-classes"})
        self.assertTrue(table["OIT-1"]["active"])
        self.assertEqual(set(table["OIT-5"]["keys"]), set(OIT5_OF_10) | {"cull-mixed-overflow"})
        self.assertTrue(table["OIT-5"]["active"])
        self.assertEqual(table["LIT-1"], {"keys": ["lit-grid", "vc-lit-blend", "cull-lit"], "active": True})
        self.assertEqual(set(table["OVF-1"]["keys"]), set(OVF1_OF_13B) | {"cull-classes@ovf", "vc-unlit-blend/alpha=0.5@ovf",
                                                                          "lit-grid-half@ovf", "lit-shadow-half@rt@ovf", "lit-shadow-half@csm@ovf",
                                                                          "gi-room-half@gi@ovf", "fog-pane@fog@ovf"})  # brief 19c
        self.assertTrue(table["OVF-1"]["active"])
        self.assertEqual(set(table["LIT-2"]["keys"]), {"lit-shadow@rt", "lit-shadow@csm"})
        for kind in ("cull-blend", "cull-lit-pair", "cull-lit-stats", "cull-toggle", "ovf-lit", "vc-asset"):
            self.assertIn(kind, self.registry.kinds)
        # preset_dependent: False exactly on the thirteen unlit cull keys, absent on the other twenty-two (review F4).
        native = sorted(name for name in listed if keys[name].get("preset_dependent") is False)
        self.assertEqual(native, sorted(NATIVE_BYTES))
        for name in listed:
            if name not in NATIVE_BYTES:
                self.assertNotIn("preset_dependent", keys[name], name)
        for name in ("cull-lit", "cull-lit-opaque", "cull-lit-alpha1@sun"):
            self.assertNotIn("preset_dependent", keys[name], name)
        # Merge review of 19, finding 1 (brief 19b R12): the cull-mirrored control is path dependent (the meshlet object stage cone-culls
        # Q4, the indexed overflow path shows it); only these support keys capture it, only these keys judge it, no overflow pair needs it.
        mirrored = sorted(n for n, s in self.registry.keys.items() if "cull-mirrored" in s.get("extra", []))
        self.assertEqual(mirrored, ["cull-classes@cull-mirrored", "cull-lit-alpha1@cull-mirrored", "cull-mixed-overflow@cull-mirrored"])
        judges = sorted(n for n, s in self.registry.keys.items() if set(s.get("needs", [])) & set(mirrored))
        self.assertEqual(judges, ["cull-classes", "cull-lit", "cull-mixed-overflow"])
        self.assertEqual([self.registry.keys[n]["kind"] for n in judges], ["cull-blend", "cull-lit-pair", "cull-blend"])
        for name, spec in self.registry.keys.items():
            if spec["kind"] in ("ovf-pair", "ovf-lit", "pr-ovf-pair"):
                self.assertEqual(set(spec.get("needs", [])) & set(mirrored), set(), name)

    def test_a_capture_lines(self):
        def option(command, name):
            self.assertEqual(command.count(name), 1, name)
            return command[command.index(name) + 1]

        def line(name):
            return f16_check.capture_command(BIN, self.registry.keys[name], "/o/k")

        command = line("cull-classes")
        self.assertEqual(option(command, "--material-scenario"), "cull-classes")
        self.assertEqual(option(command, "--frames"), "128")
        self.assertEqual(option(command, "--capture-linear-frame"), "127")
        self.assertEqual(option(command, "--export-reference-frame"), "127")
        command = line("cull-classes/toggle=1@f100")
        self.assertEqual(option(command, "--material-scenario"), "cull-classes/toggle=1")
        self.assertEqual(option(command, "--frames"), "128")
        self.assertEqual(option(command, "--capture-linear-frame"), "100")
        self.assertEqual(option(command, "--export-reference-frame"), "100")
        command = line("cull-lit-alpha1@rt@sun")
        self.assertEqual(option(command, "--rt"), "on")
        self.assertEqual(option(command, "--shadows"), "rt")
        self.assertEqual(option(command, "--debug-transparency-corrupt"), "sun")
        command = line("vc-unlit-blend/bg=1@ovf-bg")
        self.assertEqual(option(command, "--scene"), "build/f16-assets/19/vc-unlit-blend_bg_1@ovf-bg/plane.gltf")
        self.assertEqual(option(command, "--bench"), "4")
        self.assertEqual(option(command, "--corpus-rig"), "0,0")
        self.assertNotIn("--material-scenario", command)
        command = line("lit-grid-half/bg=1@ovf-bg")
        self.assertEqual(option(command, "--material-scenario"), "lit-grid-half/bg=1")
        self.assertEqual(option(command, "--lighting-seed"), "1")

    def test_a_module_text(self):
        text = (KEYS_DIR / "19.py").read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 35)
        for line in lines:
            self.assertLess(line.index('"kind"'), line.index('"scene"'), line)
        imported = []
        for node in ast.parse(text).body:
            if isinstance(node, ast.Import):
                imported += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module)
        self.assertEqual(sorted(imported), ["hashlib", "json", "pathlib", "pfm", "re", "sys"])


class EdgeBand(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-19-edge-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_b_edge_band(self):
        # 05's own guard fixture (tools/test_f16_reference.py): the rectangle's left edge passes through the centres of column 20.
        scene = Scene(SMALL)
        scene.rect(blended((1.0, 0.0, 0.0), 0.5), 20.5, 8, 40, 40, 4.0)
        root = scene.write(self.tmp / "on-centres")
        background = constant(SMALL, 0.5)
        with self.assertRaises(ref.ReferenceRefused):  # the default is unchanged
            ref.analyse(root)
        with self.assertRaises(ref.ReferenceRefused):
            ref.blend(root, background)
        ref.analyse(root, edge_guard=False)
        ref.blend(root, background, edge_guard=False)
        band = ref.edge_band(root)
        self.assertEqual(band.shape, (48, 64))
        self.assertEqual(band.dtype, np.bool_)
        self.assertEqual(int(band.sum()), 32)
        rows, columns = np.nonzero(band)
        self.assertEqual(set(columns.tolist()), {20})
        self.assertEqual((int(rows.min()), int(rows.max())), (8, 39))
        self.assertEqual(int(ref.edge_band(ref.read_snapshot(root)).sum()), 32)  # a snapshot dictionary passes through
        # The same rectangle half a pixel away: no centre is closer than 1/64 px, nothing is refused.
        scene = Scene(SMALL)
        scene.rect(blended((1.0, 0.0, 0.0), 0.5), 21.0, 8, 40, 40, 4.0)
        root = scene.write(self.tmp / "off-centres")
        self.assertEqual(int(ref.edge_band(root).sum()), 0)
        ref.analyse(root)
        ref.blend(root, background)

    def test_b_edge_band_ignores_opaque_instances_and_internal_diagonals(self):
        scene = Scene(SMALL)
        scene.rect(reftests.opaque((0.5, 0.5, 0.5)), 20.5, 8, 40, 40, 4.0)  # an opaque edge through centres is not guarded
        scene.rect(blended((1.0, 0.0, 0.0), 0.5), 8, 8, 40, 40, 3.0)  # its diagonal i + j = 47 passes through pixel centres
        root = scene.write(self.tmp / "opaque")
        self.assertEqual(int(ref.edge_band(root).sum()), 0)


class Blend(Env):
    def blend_case(self, name, scene, engine, background, mirrored=None, unsorted=None, report=None, skip=()):
        """Writes one key folder of `name` (engine capture, snapshot, background, the control captures it needs; a control capture
        defaults to the engine capture) and evaluates it; `skip` names the captures left out: background, mirrored, unsorted."""
        spec = self.registry.keys[name]
        out = self.fresh()
        folder = self.put(out, name, engine)
        scene.write(folder / "snapshot")
        if report is not None:
            (folder / "report.json").write_text(json.dumps(report))
        mirrored_key = next((need for need in spec["needs"] if need.endswith("@cull-mirrored")), None)
        unsorted_key = next((need for need in spec["needs"] if need.endswith("@unsorted")), None)
        if "background" not in skip:
            self.put(out, spec["needs"][0], background)
        if mirrored_key and "mirrored" not in skip:
            self.put(out, mirrored_key, engine if mirrored is None else mirrored)
        if unsorted_key and "unsorted" not in skip:
            self.put(out, unsorted_key, engine if unsorted is None else unsorted)
        return self.kind("cull-blend")(None, name, spec, folder), folder

    def test_c_cull_blend(self):
        scene = cull_fixture()
        background = constant(SMALL, 0.5)
        reference = ref.blend(scene.write(self.tmp / "fixture"), background, edge_guard=False).image
        # (i) OIT-1 on three rectangles, two of them overlapping.
        result, folder = self.blend_case("cull-classes", scene, reference, background, mirrored=reference)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["domain_pixels"], 860)
        self.assertEqual(result["band_pixels"], 0)
        self.assertEqual(result["multi_slot_pixels"], 100)
        self.assertFalse(result["void"])
        order = result["controls"]["submission-order"]
        self.assertTrue(order["fails_gate"])
        self.assertGreater(order["max"], 0.04)  # about 0.049 on the overlap, against the gate's 0.005
        self.assertLess(order["max"], 0.06)
        self.assertFalse(result["controls"]["cull-mirrored"]["fails_gate"])  # the runner's exit 3 case: it equals the reference
        self.assertTrue((folder / "evaluation.json").is_file())
        self.assertTrue((folder / "reference" / "reference.pfm").is_file())
        broken = reference.copy()
        broken[8, 10] *= np.float32(1.1)  # one ROI pixel (slot 0 alone)
        result, _ = self.blend_case("cull-classes", scene, broken, background, mirrored=reference)
        self.assertFalse(result["pass"], result)
        self.assertAlmostEqual(result["max"], 0.1, places=5)
        result, _ = self.blend_case("cull-classes", scene, reference, background, mirrored=reference, skip=("background",))
        self.assertFalse(result["pass"])
        self.assertIn("cull-classes/bg=1", result["reason"])
        result, _ = self.blend_case("cull-classes", scene, reference, background, skip=("mirrored",))
        self.assertFalse(result["pass"])
        self.assertIn("cull-classes@cull-mirrored", result["reason"])
        self.assertNotIn("declared", self.blend_case("cull-classes", scene, reference, background)[0])  # OIT-1 declares nothing
        # (ii) review F5's void rule: both vertical edges pass through pixel centres; the band counts against the ROI fraction.
        void_scene = Scene(SMALL)
        void_scene.rect(blended((1.0, 0.0, 0.0), 0.5), 20.5, 8, 24.5, 40, 4.0)
        void_reference = ref.blend(void_scene.write(self.tmp / "void"), background, edge_guard=False).image
        result, _ = self.blend_case("cull-classes", void_scene, void_reference, background, mirrored=void_reference)
        self.assertEqual(result["domain_pixels"], 160)
        self.assertEqual(result["band_pixels"], 64)
        self.assertEqual(result["roi_pixels"], 96)
        self.assertTrue(result["void"])
        self.assertFalse(result["pass"])
        # (iii) R12: the control is judged on the ROI only, never on a culled quad's footprint (Q4: count 0 in the reference).
        footprint = reference.copy()
        footprint[2:8, 50:56] = 1.0  # x 50..55, y 2..7: no rectangle covers it
        result, _ = self.blend_case("cull-classes", scene, reference, background, mirrored=footprint)
        self.assertFalse(result["controls"]["cull-mirrored"]["fails_gate"])
        self.assertEqual(result["controls"]["cull-mirrored"]["max"], 0.0)
        footprint[5, 5] *= np.float32(1.1)  # a ROI pixel inside slot 0's rectangle
        result, _ = self.blend_case("cull-classes", scene, reference, background, mirrored=footprint)
        self.assertTrue(result["controls"]["cull-mirrored"]["fails_gate"])
        self.assertAlmostEqual(result["controls"]["cull-mirrored"]["max"], 0.1, places=5)

    def test_c_cull_blend_oit5(self):
        """OIT-5 on six coincident rectangles: the pixels above K = 4 fragments, p99 only, `unsorted` declared, rows checked."""
        scene = overflow_fixture()
        background = constant(SMALL, 0.5)
        reference = ref.blend(scene.write(self.tmp / "fixture"), background, edge_guard=False).image
        scaled = (reference * np.float32(1.1)).astype(np.float32)
        result, _ = self.blend_case("cull-mixed-overflow", scene, reference, background, mirrored=reference, unsorted=scaled)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["domain_pixels"], 896)
        self.assertEqual(result["roi_pixels"], 896)
        self.assertEqual(result["p99"], 0.0)
        self.assertFalse(result["controls"]["cull-mirrored"]["fails_gate"])
        self.assertNotIn("submission-order", result["controls"])
        self.assertAlmostEqual(result["declared"]["unsorted"]["p99"], 0.1, places=5)
        result, _ = self.blend_case("cull-mixed-overflow", scene, reference, background, mirrored=scaled)
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["controls"]["cull-mirrored"]["fails_gate"])  # the control is judged on p99
        self.assertEqual(result["declared"]["unsorted"]["p99"], 0.0)  # its capture here equals the engine capture
        result, _ = self.blend_case("cull-mixed-overflow", scene, reference, background, skip=("unsorted",))
        self.assertFalse(result["pass"])
        self.assertIn("cull-mixed-overflow@unsorted", result["reason"])
        broken = reference.copy()
        broken[10, 10] *= np.float32(1.1)  # one pixel: p99 stays 0, the maximum is not gated for OIT-5
        result, _ = self.blend_case("cull-mixed-overflow", scene, broken, background, mirrored=reference)
        self.assertTrue(result["pass"], result)
        self.assertAlmostEqual(result["max"], 0.1, places=5)
        result, _ = self.blend_case("cull-mixed-overflow", scene, scaled, background, mirrored=reference)
        self.assertFalse(result["pass"], result)
        result, _ = self.blend_case("cull-mixed-overflow", scene, reference, background, mirrored=reference,
                                    report={"transparency": {"rows": 4}})
        self.assertTrue(result["pass"], result)
        result, _ = self.blend_case("cull-mixed-overflow", scene, reference, background, mirrored=reference,
                                    report={"transparency": {"rows": 3}})
        self.assertFalse(result["pass"])
        self.assertIn("rows", result["reason"])


class LitPair(Env):
    def lit_run(self, name, images):
        """`images`: {need: array} written under the key's folder suffix; returns the kind's result."""
        spec = self.registry.keys[name]
        out = self.fresh()
        for need, image in images.items():
            self.put(out, need, image)
        return self.kind("cull-lit-pair")(None, name, spec, f16_check.key_dir(out, name))

    def test_c_cull_lit_pair(self):
        mask = self.mod.cull_lit_mask(W, H)
        self.assertEqual(mask.shape, (H, W))
        self.assertEqual(int(mask.sum()), 105656)  # 35156 + 35344 + 35156
        self.assertEqual(int(lit.erode(mask).sum()), 103416)
        base = np.full((H, W, 3), 0.5, dtype=np.float32)
        bright = np.full((H, W, 3), 0.55, dtype=np.float32)  # 10 % brighter
        result = self.lit_run("cull-lit", {"cull-lit-opaque": base, "cull-lit-alpha1": base, "cull-lit-alpha1@sun": bright,
                                           "cull-lit-alpha1@cull-mirrored": bright})
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["roi_pixels"], 103416)
        self.assertEqual(result["max"], 0.0)
        for control in ("sun", "cull-mirrored"):
            self.assertTrue(result["controls"][control]["fails_gate"], control)
        result = self.lit_run("cull-lit", {"cull-lit-opaque": base, "cull-lit-alpha1": bright, "cull-lit-alpha1@sun": base,
                                           "cull-lit-alpha1@cull-mirrored": bright})
        self.assertFalse(result["pass"])  # the candidate is 10 % off: e = 0.1 > 0.03
        self.assertFalse(result["controls"]["sun"]["fails_gate"])  # a control equal to the reference cannot fail the gate
        self.assertTrue(result["controls"]["cull-mirrored"]["fails_gate"])
        # the --rt on --shadows rt rerun: one control, the same kind
        result = self.lit_run("cull-lit@rt", {"cull-lit-opaque@rt": base, "cull-lit-alpha1@rt": base, "cull-lit-alpha1@rt@sun": bright})
        self.assertTrue(result["pass"], result)
        self.assertEqual(list(result["controls"]), ["sun"])
        self.assertTrue(result["controls"]["sun"]["fails_gate"])
        # missing capture: the failing result names the key to select
        out = self.fresh()
        self.put(out, "cull-lit-opaque", base)
        result = self.kind("cull-lit-pair")(None, "cull-lit", self.registry.keys["cull-lit"], f16_check.key_dir(out, "cull-lit"))
        self.assertFalse(result["pass"])
        self.assertIn("cull-lit-alpha1", result["reason"])
        # captures of different sizes are an invalid run
        small, smaller = np.full((8, 8, 3), 0.5, dtype=np.float32), np.full((4, 4, 3), 0.5, dtype=np.float32)
        with self.assertRaises(RuntimeError) as caught:
            self.lit_run("cull-lit", {"cull-lit-opaque": small, "cull-lit-alpha1": smaller, "cull-lit-alpha1@sun": small,
                                      "cull-lit-alpha1@cull-mirrored": small})
        self.assertIn("invalid run", str(caught.exception))
        self.assertIn("size", str(caught.exception))

    def test_c_cull_lit_stats(self):
        spec = self.registry.keys["cull-lit/normal-tex=1"]  # R3: 04's row, no needs
        base = np.full((H, W, 3), 0.5, dtype=np.float32)
        out = self.fresh()
        self.put(out, "cull-lit-opaque/normal-tex=1", base)
        self.put(out, "cull-lit-alpha1/normal-tex=1", base)
        folder = f16_check.key_dir(out, "cull-lit/normal-tex=1")
        result = self.kind("cull-lit-stats")(None, "cull-lit/normal-tex=1", spec, folder)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["symmetry"], 0.0)
        self.assertEqual(result["mean"], 0.0)
        self.assertEqual(result["roi_pixels"], 103416)
        self.assertTrue((folder / "evaluation.json").is_file())
        # a perturbation that covers the whole of L2 (rows 266..453, columns 546..733) and nothing of L1 (columns 297..483) or L3
        perturbed = base.copy()
        perturbed[250:470, 530:750] *= np.float32(1.1)
        out = self.fresh()
        self.put(out, "cull-lit-opaque/normal-tex=1", base)
        self.put(out, "cull-lit-alpha1/normal-tex=1", perturbed)
        result = self.kind("cull-lit-stats")(None, "cull-lit/normal-tex=1", spec, f16_check.key_dir(out, "cull-lit/normal-tex=1"))
        self.assertEqual(result["mean_l1"], 0.0)
        self.assertAlmostEqual(result["mean_l2"], 0.1, places=5)
        self.assertAlmostEqual(result["symmetry"], 0.1, places=5)
        self.assertAlmostEqual(result["max"], 0.1, places=5)
        # without the opaque capture: not passing, naming the key the run must select
        out = self.fresh()
        self.put(out, "cull-lit-alpha1/normal-tex=1", base)
        result = self.kind("cull-lit-stats")(None, "cull-lit/normal-tex=1", spec, f16_check.key_dir(out, "cull-lit/normal-tex=1"))
        self.assertFalse(result["pass"])
        self.assertIn("cull-lit-opaque/normal-tex=1", result["reason"])


class Toggle(Env):
    def toggle_run(self, images):
        spec = self.registry.keys["cull-toggle"]
        out = self.fresh()
        for need, image in zip(spec["needs"], images):
            self.put(out, need, image)
        return self.kind("cull-toggle")(None, "cull-toggle", spec, f16_check.key_dir(out, "cull-toggle"))

    def test_c_cull_toggle(self):
        self.assertEqual(self.registry.keys["cull-toggle"]["needs"],
                         ["cull-classes/toggle=1", "cull-classes", "cull-classes/toggle=1@f100", "cull-classes/q5-single=1@f100"])
        plain, single = constant(SMALL, 0.25), constant(SMALL, 0.75)
        # toggle@127 == plain, toggle@100 == single: pass; q5-present: the frame-100 capture differs from cull-classes
        result = self.toggle_run([plain, plain, single, single])
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["controls"]["q5-present"]["fails_gate"])
        # every capture equal: pass, and the control cannot fail (toggle@100 equals cull-classes)
        result = self.toggle_run([plain, plain, plain, plain])
        self.assertTrue(result["pass"], result)
        self.assertFalse(result["controls"]["q5-present"]["fails_gate"])
        # one differing pixel at frame 127 fails
        off = plain.copy()
        off[3, 5, 1] += np.float32(0.5)
        result = self.toggle_run([off, plain, single, single])
        self.assertFalse(result["pass"])
        self.assertEqual(result["toggle_vs_plain"]["differing_pixels"], 1)
        # one differing pixel at frame 100 fails
        result = self.toggle_run([plain, plain, off, plain])
        self.assertFalse(result["pass"])
        self.assertEqual(result["f100_vs_single"]["differing_pixels"], 1)
        # a missing capture names the key to select
        spec = self.registry.keys["cull-toggle"]
        out = self.fresh()
        self.put(out, spec["needs"][0], plain)
        result = self.kind("cull-toggle")(None, "cull-toggle", spec, f16_check.key_dir(out, "cull-toggle"))
        self.assertFalse(result["pass"])
        self.assertTrue(result["reason"].endswith("select cull-classes"), result["reason"])


class OverflowLit(Env):
    def ovf_run(self, key="lit-grid-half@ovf", forced=None, control=None, forced_log="INFO plain\n", control_log=CONTROL_LINE + "\n",
                scene=None, background_forced=None, context=None):
        """Builds the folders of a --variant overflow run next to the meshlet folders of a plain run and evaluates `key`."""
        spec = self.registry.keys[key]
        rig, control_key, background = spec["needs"]
        meshlet = constant(SMALL, 0.25)
        out = self.fresh()
        self.put(out, rig, meshlet)
        (scene or ovf_fixture()).write(f16_check.key_dir(out, rig) / "snapshot")
        self.put(out, rig, meshlet + np.float32(0.001) if forced is None else forced, log=forced_log, suffix="@overflow")
        self.put(out, control_key, meshlet if control is None else control, log=control_log, suffix="@overflow")
        self.put(out, background, constant(SMALL, 0.0))
        self.put(out, background, constant(SMALL, 0.0) if background_forced is None else background_forced, suffix="@overflow")
        folder = f16_check.key_dir(out, key, "@overflow")
        context = {"variant": "overflow"} if context is None else context
        return self.kind("ovf-lit")(context, key, spec, folder)

    def test_c_ovf_lit(self):
        meshlet = constant(SMALL, 0.25)
        for key in ("lit-grid-half@ovf", "lit-shadow-half@rt@ovf"):
            with self.subTest(key=key):
                result = self.ovf_run(key)
                self.assertTrue(result["pass"], result)
                self.assertEqual(result["cover_pixels"], 700)
                self.assertEqual(result["roi_count"], 2)
                self.assertEqual(result["roi_pixels"], [300, 300])
                self.assertAlmostEqual(result["frame_mean_abs"], 0.001, places=6)
                self.assertFalse(result["controls"]["overflow-opaque"]["fails_gate"])  # the control equals the meshlet capture here
                self.assertEqual(result["background_frame_mean_abs"], 0.0)
        # one ROI + 0.01 fails (the frame mean stays below the bound: 300 x 0.01 / 3072 = 0.00098)
        forced = meshlet.copy()
        forced[2:17, 2:22] += np.float32(0.01)
        result = self.ovf_run(forced=forced)
        self.assertFalse(result["pass"])
        self.assertAlmostEqual(result["roi_mean_abs"][0], 0.01, places=6)
        self.assertEqual(result["roi_mean_abs"][1], 0.0)
        self.assertLess(result["frame_mean_abs"], 0.002)
        # the control's forced capture with one ROI + 1 fails the gate
        control = meshlet.copy()
        control[2:17, 2:22] += np.float32(1.0)
        result = self.ovf_run(control=control)
        self.assertTrue(result["pass"], result)
        self.assertTrue(result["controls"]["overflow-opaque"]["fails_gate"])
        self.assertAlmostEqual(result["control_roi_mean_abs"][0], 1.0, places=6)
        # the background's own frame mean is reported, never part of the verdict
        result = self.ovf_run(background_forced=constant(SMALL, 0.5))
        self.assertTrue(result["pass"], result)
        self.assertAlmostEqual(result["background_frame_mean_abs"], 0.5, places=6)
        # 13a's logs: the rig must not log the skip, the control must log its line
        result = self.ovf_run(forced_log=f"WARN {NOT_SERVED}: an opaque pass served a base pipeline\n")
        self.assertFalse(result["pass"])
        self.assertIn(NOT_SERVED, result["reason"])
        result = self.ovf_run(control_log="INFO nothing\n")
        self.assertFalse(result["pass"])
        self.assertIn(CONTROL_LINE, result["reason"])
        # a snapshot of another size is an invalid run
        other = Scene(reftests.camera(48, 32, 2.0 * math.atan(0.75)))
        other.rect(blended((1.0, 0.5, 0.25), 0.5), 2, 2, 22, 17, 4.0)
        with self.assertRaises(RuntimeError) as caught:
            self.ovf_run(scene=other)
        self.assertIn("invalid run", str(caught.exception))
        # a run without the variant is not evaluated
        result = self.ovf_run(context={"variant": None})
        self.assertFalse(result["pass"])
        self.assertIn("--variant overflow", result["reason"])

    def test_c_ovf_lit_without_a_blended_object_has_no_roi(self):
        scene = Scene(SMALL)
        scene.rect(blended((1.0, 0.5, 0.25), 0.5), 2, 2, 12, 12, 4.0)  # 100 pixels: below the 256-pixel component minimum
        result = self.ovf_run(scene=scene)
        self.assertFalse(result["pass"])
        self.assertEqual(result["roi_count"], 0)
        self.assertEqual(result["cover_pixels"], 100)

    def test_c_ovf_lit_components_are_8_connected(self):
        scene = Scene(SMALL)
        scene.rect(blended((1.0, 0.5, 0.25), 0.5), 2, 2, 12, 12, 4.0)   # 100 pixels
        scene.rect(blended((0.25, 0.5, 1.0), 0.5), 12, 12, 32, 22, 4.0)  # 200 pixels, touching the first one at a corner only
        result = self.ovf_run(scene=scene)
        self.assertEqual(result["cover_pixels"], 300)
        self.assertEqual(result["roi_pixels"], [300])  # one component of 300 pixels: the corner contact joins them


class Assets(Env):
    def asset_root(self):
        base = self.tmp / "repo"
        rows = f16_vc_assets.write_assets(base / "build" / "f16-assets" / "19", module="19")
        return base, rows

    def test_c_vc_asset(self):
        base, rows = self.asset_root()
        self.assertEqual(len(rows), 3)
        self.assertEqual({name: digest for name, digest, _ in rows}, ASSET_HASHES_19)
        for name, digest, path in rows:
            self.assertEqual(sha(pathlib.Path(path).read_text()), digest, name)
        self.assertEqual(sorted(ASSET_HASHES_19), sorted(n for n, s in self.registry.keys.items() if s["kind"] == "vc-asset"))
        self.mod.ASSET_BASE = base
        for name in ASSET_HASHES_19:
            with self.subTest(name=name):
                spec = self.registry.keys[name]
                out = self.fresh()
                folder = f16_check.key_dir(out, name)
                folder.mkdir(parents=True)
                (folder / "engine.log").write_text(RIG_LOG)
                result = self.kind("vc-asset")(None, name, spec, folder)
                self.assertTrue(result["pass"], result)
                self.assertEqual(result["asset"], f"build/f16-assets/19/{f16_check.key_dir('', name).name}/plane.gltf")
                (folder / "engine.log").write_text("INFO the scene viewer fell back to a procedural scene\n")
                result = self.kind("vc-asset")(None, name, spec, folder)
                self.assertFalse(result["pass"])
                self.assertIn("corpus rig", result["reason"])
        # a stale asset fails and names the generator command
        name = "vc-unlit-blend/alpha=0.5"
        stale = next(path for key, _, path in rows if key == name)
        pathlib.Path(stale).write_text("{}\n")
        folder = f16_check.key_dir(self.fresh(), name)
        folder.mkdir(parents=True)
        (folder / "engine.log").write_text(RIG_LOG)
        result = self.kind("vc-asset")(None, name, self.registry.keys[name], folder)
        self.assertFalse(result["pass"])
        self.assertIn("stale", result["reason"])
        self.assertIn("--module 19", result["reason"])
        # a missing asset fails too
        self.mod.ASSET_BASE = self.tmp / "empty"
        result = self.kind("vc-asset")(None, name, self.registry.keys[name], folder)
        self.assertFalse(result["pass"])
        self.assertIn("missing asset", result["reason"])

    def test_d_vc_assets_default(self):
        tmp = self.tmp / "default"
        rows = f16_vc_assets.write_assets(tmp)  # the default module: 14b's six assets
        self.assertEqual({name: digest for name, digest, _ in rows}, ASSET_HASHES_14B)
        for name, digest in ASSET_HASHES_14B.items():
            self.assertEqual(sha((tmp / f16_check.key_dir("", name).name / "plane.gltf").read_text()), digest, name)

    def test_d_the_module_option_belongs_to_the_assets_mode(self):
        tmp = self.tmp / "option"
        code = quiet_main(lambda: f16_vc_assets.main(["--root", str(tmp), "--module", "19", "--defaults"]))
        self.assertEqual(code, ("exit", 2))
        self.assertFalse(tmp.exists())
        code = quiet_main(lambda: f16_vc_assets.main(["--root", str(tmp), "--module", "19"]))
        self.assertEqual(code, 0)
        self.assertEqual(sha((tmp / "vc-unlit-blend_alpha_0.5" / "plane.gltf").read_text()), HALF_ALPHA_PLANE)
        self.assertEqual(sha((tmp / "vc-unlit-blend_bg_1@ovf-bg" / "plane.gltf").read_text()), BACKGROUND_TWIN)
        self.assertFalse((tmp / "vc-lit-blend-alpha1").exists())
        other = self.tmp / "option14b"
        code = quiet_main(lambda: f16_vc_assets.main(["--root", str(other)]))
        self.assertEqual(code, 0)
        self.assertTrue((other / "vc-lit-blend-alpha1" / "plane.gltf").is_file())
        self.assertFalse((other / "vc-unlit-blend_alpha_0.5").exists())


if __name__ == "__main__":
    unittest.main()
