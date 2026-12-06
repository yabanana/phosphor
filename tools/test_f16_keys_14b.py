#!/usr/bin/env python3
"""F16 ticket 14b (runner side, brief 14b1): tests of the generator options of tools/f15_vertex_color_check.py (`scene_text`, the
`write` mode: in-process, the generator's command line is a GPU process and is never started), of tools/f16_vc_assets.py, of the
keys module tools/f16_keys/14b.py (registry, plan mode, evaluators on synthetic captures) and of `plane_mask` / `grid_mask(columns)`
of tools/f16_lit_compare.py.

Every expected value below is typed from the brief or the ticket (the SHA-256 tables, the mask pixel counts, the acceptance bounds, the
capture line), never produced by the code under test.

Run offline (also `ctest -R f16_keys_14b_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_keys_14b.py [Class ...]
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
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
import f15_vertex_color_check as vc  # noqa: E402
import f16_check  # noqa: E402
import f16_lit_compare as lit  # noqa: E402
import f16_reference as ref  # noqa: E402
import f16_vc_assets  # noqa: E402
import test_f16_reference as reftests  # noqa: E402

KEYS_DIR = REPO / "tools" / "f16_keys"
BIN = "/b/phosphor"
W, H = 1280, 720
ELEVEN = ["vc-lit-blend-opaque", "vc-lit-blend-alpha1", "vc-lit-blend-alpha1@sun", "vc-lit-blend-nocolor", "vc-lit-blend",
          "vc-unlit-blend@alpha1", "vc-unlit-blend-nocolor", "vc-unlit-blend", "lit-features", "lit-textured", "lit-textured-tt", "lit-textured-xf"]
RIG_LOG = "INFO CORPUS_RIG: 1 instances, bounds min (-2.0000 -2.0000 -0.5000) max (3.1000 3.1000 0.0000), camera distance 6.0000\n"
RIG = ([0.55, 0.55, -0.25], 6.0)

CASE_HASHES = {
    "unlit": "9039df750829df18fe535f5f9151d32e7fe44820a9d243dffb38414672f32c09",
    "unlit-control": "9966a60790a701084f59cda71689bc46dcb2f12ec6bcd21f7445424e0519997e",
    "lit": "7f39e6d4fcda21653caccf79dd4b588f9131b2e1fd6248734f9559de9a31f697",
    "lit-white": "5cc7732a81167742ae1ef8d12e672c8d6d4dd8d0963d9e7d83864e03a85db73b",
    "cutout": "8ed02eba657ada01a14f87cc126b4bdb1e88bbb2b44ef86d9762bccba366d5e5",
    "cutout-control": "29d8c6a54bcacfacbee0a93ebe46c6cd92b07a9e52ddfb2edc29c60f3276423b",
}
BUILDER_HASHES = (
    (lambda: vc.scene_mirror(True), "1d0d740cb3fe0199169783e9485c4c127121c8df20e5278e78fc895b957ba70c"),
    (lambda: vc.scene_mirror(False), "5600e4bc2734a7a6fe01d956794e77fff8300368a88e9e6c840fe219188ce985"),
    (lambda: vc.scene_shadow(True), "c4f99d8d0259ad7242e5ed9d8d58dfb0d66c707e7f79e3d286defe95a09e8a32"),
    (lambda: vc.scene_shadow(False), "013973f9fc7e31cd7123a94e955e3522309c3168e96f8f604e6784143c9eff47"),
)
ASSET_HASHES = {
    "vc-lit-blend-opaque": "57ab05a76e11f1f20d76763d73f5bc4fe42b6f13f53e08c28eda33e9645b9b9e",
    "vc-lit-blend-alpha1": "1fdb8206e1f252f86c4dd3114c5bbf27ca2f0c4924ba414d723d235e8f9f40b7",
    "vc-lit-blend-alpha1@sun": "1fdb8206e1f252f86c4dd3114c5bbf27ca2f0c4924ba414d723d235e8f9f40b7",
    "vc-lit-blend-nocolor": "16a67dabf1d004a680a60b045cd6a8da5d3e57ae2ae6a379417d8419807baebb",
    "vc-unlit-blend@alpha1": "e0b645a10e3eb4a0c0f584fa010152f7d83b1a3e1b2645703e8e57afe139be28",
    "vc-unlit-blend-nocolor": "8688404f1689245a3292e7ac56098d8ae814399e8073c1a436467d2d6fe58288",
}
LIT_BASE_ALPHA_1 = "2d0576a9e6c5037636bc01a9e46aea5e29cc50856e8f14b0e028aed7b994c80c"
BACKGROUND_TWIN = "b39067bf3ee2af3c5714a43044dc5a94bf44884f4e07f0fc9d61855f4cc298b4"
HALF_ALPHA_PLANE = "2870cbe2f2f84848339014b07047e5c5975b543db63fc57b70a455e7a9c65650"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load_module_14b():
    spec = importlib.util.spec_from_file_location("f16_keys_14b_under_test", KEYS_DIR / "14b.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def quiet_main(function, argv):
    """`function()` with sys.argv patched; its exit code (an int, or the SystemExit code), stderr swallowed."""
    saved = sys.argv
    sys.argv = argv
    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            try:
                return function()
            except SystemExit as exit_:
                return ("exit", exit_.code)
    finally:
        sys.argv = saved


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-14b-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.registry = f16_check.load_registry()
        self.counter = 0

    def fresh(self):
        self.counter += 1
        return self.tmp / f"out{self.counter}"

    def plan(self, *keys, report_only=False):
        out = self.fresh()
        argv = ["--out", str(out), "--binary", BIN]
        if report_only:
            argv.append("--report-only")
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


class Generator(unittest.TestCase):
    def test_a_the_documents_without_options_are_the_base_bytes(self):
        for case, digest in CASE_HASHES.items():
            self.assertEqual(sha(vc.scene_text(case)), digest, case)
        for build, digest in BUILDER_HASHES:
            self.assertEqual(sha(json.dumps(build())), digest)

    def test_a_the_write_mode_writes_one_document(self):
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-14b-write-")).resolve()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        code = quiet_main(vc.main, ["f15_vertex_color_check.py", "write", str(tmp), "--case", "lit"])
        self.assertEqual(code, 0)
        self.assertEqual(sha((tmp / "plane.gltf").read_text()), CASE_HASHES["lit"])

    def test_a_the_options_are_refused_outside_their_mode_and_for_cutout(self):
        tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-14b-refuse-")).resolve()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.assertEqual(quiet_main(vc.main, ["f15_vertex_color_check.py", "run", str(tmp), "--alpha-mode", "blend"]), ("exit", 2))
        self.assertEqual(quiet_main(vc.main, ["f15_vertex_color_check.py", "write", str(tmp), "--case", "cutout", "--alpha-mode", "blend"]),
                         ("exit", 2))
        self.assertFalse((tmp / "plane.gltf").exists())

    def test_a_the_options_change_the_document_as_specified(self):
        self.assertEqual(sha(vc.scene_text("lit", None, 1.0)), LIT_BASE_ALPHA_1)
        twin = json.loads(vc.scene_text("unlit", None, None, False))
        self.assertEqual(sha(vc.scene_text("unlit", None, None, False)), BACKGROUND_TWIN)
        self.assertNotIn("alphaMode", twin["materials"][0])
        self.assertEqual(twin["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"], [1, 1, 1, 1])
        self.assertEqual(twin["accessors"][3], {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR", "byteOffset": 192})
        self.assertEqual(twin["accessors"][0]["count"], 28)
        self.assertEqual(twin["accessors"][0]["min"], [-2.0, -2.0, -0.5])
        self.assertEqual(twin["accessors"][0]["max"], [3.1, 3.1, 0])
        half = json.loads(vc.scene_text("unlit", "blend", 0.5))
        self.assertEqual(sha(vc.scene_text("unlit", "blend", 0.5)), HALF_ALPHA_PLANE)
        self.assertEqual(half["materials"][0]["alphaMode"], "BLEND")
        self.assertEqual(half["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"], [1, 1, 1, 0.5])
        self.assertEqual(json.loads(vc.scene_text("lit", "opaque"))["materials"][0]["alphaMode"], "OPAQUE")


class Assets(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-keys-14b-assets-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_b_every_asset_is_written_with_its_hash(self):
        rows = f16_vc_assets.write_assets(self.tmp)
        self.assertEqual(len(rows), 6)
        for name, digest, path in rows:
            self.assertEqual(digest, ASSET_HASHES[name], name)
            self.assertEqual(sha(pathlib.Path(path).read_text()), ASSET_HASHES[name], name)
        self.assertTrue((self.tmp / "vc-lit-blend-alpha1@sun" / "plane.gltf").is_file())

    def test_b_the_defaults_are_the_six_base_documents(self):
        rows = f16_vc_assets.write_defaults(self.tmp)
        self.assertEqual({case: digest for case, digest, _ in rows}, CASE_HASHES)
        for case, digest in CASE_HASHES.items():
            self.assertEqual(sha((self.tmp / "defaults" / f"{case}.gltf").read_text()), digest, case)

    def test_b_base_alpha_belongs_to_the_defaults(self):
        code = quiet_main(lambda: f16_vc_assets.main(["--root", str(self.tmp), "--base-alpha", "1"]), ["f16_vc_assets.py"])
        self.assertEqual(code, ("exit", 2))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(f16_vc_assets.main(["--root", str(self.tmp), "--defaults", "--base-alpha", "1"]), 0)
        self.assertEqual(sha((self.tmp / "defaults" / "lit.gltf").read_text()), LIT_BASE_ALPHA_1)


class Registry(Env):
    def test_c_the_keys_are_active_and_the_placeholder_stays(self):
        for name in ELEVEN:
            self.assertIn(name, self.registry.activated, name)
            self.assertEqual(f16_check.key_state(self.registry, name), "active", name)
            self.assertEqual(self.registry.keys[name]["owner"], "14b", name)
            self.assertEqual(self.registry.keys[name]["module"], "14b", name)
        self.assertEqual(f16_check.key_state(self.registry, "lit-features-opaque"), "support")
        placeholder = self.registry.keys["vc-unlit-blend/bg=1"]
        self.assertEqual(placeholder["module"], "04")
        self.assertEqual(placeholder["owner"], "14b")
        self.assertNotIn("vc-unlit-blend/bg=1", self.registry.activated)
        for kind in ("gltf-scene", "vc-lit-pair", "vc-unlit", "tt-twin", "tt-xf", "lit-stats"):
            self.assertIn(kind, self.registry.kinds)
        for name, spec in self.registry.keys.items():
            if spec["module"] == "14b":
                self.assertEqual(f16_check._numbers(spec), [], name)

    def test_c_lit_1_lists_the_blended_plane_beside_the_grid(self):
        table = f16_check.gate_table(self.registry)
        self.assertEqual(table["LIT-1"], {"keys": ["lit-grid", "vc-lit-blend", "cull-lit"], "active": True})

    def test_c_the_capture_line_is_the_runner_output_with_the_asset_and_the_rig(self):
        command = f16_check.capture_command("/b/phosphor", self.registry.keys["vc-lit-blend-alpha1@sun"], "/o/k")
        self.assertEqual(command, [
            "/b/phosphor", "--scene", "build/f16-assets/14b/vc-lit-blend-alpha1@sun/plane.gltf", "--bench", "4", "--render-path", "visibility",
            "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off",
            "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "128",
            "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing", "--pipeline-sync", "--transparency", "on",
            "--corpus-rig", "0,0", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off",
            "--debug-transparency-corrupt", "sun", "--capture-linear", "/o/k/engine.pfm", "--capture-linear-frame", "127",
            "--capture-linear-signal", "hdr", "--export-reference", "/o/k/snapshot", "--export-reference-frame", "127", "--report",
            "/o/k/report.json"])

    def test_c_plan_mode_names_the_gate(self):
        code, lines, document, _ = self.plan("vc-lit-blend")
        self.assertEqual(code, 0, self.stderr)
        self.assertIn("# vc-lit-blend: active (ticket 14b, gate LIT-1)", lines)
        for name in ("vc-lit-blend-opaque", "vc-lit-blend-alpha1", "vc-lit-blend-alpha1@sun", "vc-lit-blend-nocolor"):
            self.assertIn(name, document["plan"])
        self.assertNotIn("capture", document["plan"]["vc-lit-blend"])


class ModuleText(unittest.TestCase):
    def test_d_twenty_one_key_lines_and_stdlib_imports(self):
        text = (KEYS_DIR / "14b.py").read_text()
        block = text.split("# f16-keys begin\n", 1)[1].split("# f16-keys end", 1)[0]
        lines = [line for line in block.splitlines() if line.strip().startswith('"')]
        self.assertEqual(len(lines), 21)
        for line in lines:
            self.assertLess(line.index('"kind"'), line.index('"scene"'), line)
        imported = []
        for node in ast.parse(text).body:
            if isinstance(node, ast.Import):
                imported += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module)
        self.assertEqual(sorted(imported), ["hashlib", "json", "pathlib", "re", "sys"])


class Masks(unittest.TestCase):
    def test_e_the_plane_mask_projects_the_plane(self):
        mask = lit.plane_mask(W, H, 6.0, [0.55, 0.55, -0.25])
        self.assertEqual(mask.shape, (H, W))
        self.assertEqual(int(mask.sum()), 188356)
        self.assertTrue(mask[360, 640])
        self.assertFalse(mask[0, 0])

    def test_e_the_grid_mask_takes_columns(self):
        self.assertEqual(int(lit.grid_mask(W, H, columns=(0,)).sum()), 37948)
        self.assertEqual(int(lit.erode(lit.grid_mask(W, H, columns=(0,))).sum()), 35996)
        self.assertEqual(int(lit.grid_mask(W, H, columns=(1, 2, 3, 4, 5)).sum()), 172584)
        self.assertEqual(int(lit.erode(lit.grid_mask(W, H, columns=(1, 2, 3, 4, 5))).sum()), 163364)
        self.assertEqual(int(lit.grid_mask(W, H).sum()), 248480)
        self.assertEqual(int(lit.erode(lit.grid_mask(W, H)).sum()), 235356)


class Evaluators(Env):
    def setUp(self):
        super().setUp()
        self.mod = load_module_14b()
        self.base = self.tmp / "repo"
        f16_vc_assets.write_assets(self.base / "build" / "f16-assets" / "14b")
        self.mod.ASSET_BASE = self.base

    def put(self, out, key, image, log=RIG_LOG):
        folder = f16_check.key_dir(out, key)
        folder.mkdir(parents=True, exist_ok=True)
        reftests.write_pfm_bytes(folder / "engine.pfm", image)
        if log is not None:
            (folder / "engine.log").write_text(log)

    # --- gltf-scene
    def test_f_a_gltf_capture_with_its_asset_and_rig_is_valid(self):
        out = self.fresh()
        folder = f16_check.key_dir(out, "vc-lit-blend-alpha1")
        folder.mkdir(parents=True)
        (folder / "engine.log").write_text(RIG_LOG)
        result = self.mod.gltf_scene(None, "vc-lit-blend-alpha1", self.mod.KEYS["vc-lit-blend-alpha1"], folder)
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["asset"], "build/f16-assets/14b/vc-lit-blend-alpha1/plane.gltf")

    def test_f_a_missing_asset_and_a_log_without_the_rig_fail(self):
        out = self.fresh()
        folder = f16_check.key_dir(out, "vc-lit-blend-alpha1")
        folder.mkdir(parents=True)
        (folder / "engine.log").write_text("INFO the scene viewer fell back to a procedural scene\n")
        result = self.mod.gltf_scene(None, "vc-lit-blend-alpha1", self.mod.KEYS["vc-lit-blend-alpha1"], folder)
        self.assertFalse(result["pass"])
        self.assertIn("names no corpus rig", result["reason"])
        self.mod.ASSET_BASE = self.tmp / "empty"
        result = self.mod.gltf_scene(None, "vc-lit-blend-alpha1", self.mod.KEYS["vc-lit-blend-alpha1"], folder)
        self.assertFalse(result["pass"])
        self.assertTrue(result["reason"].startswith("missing asset"), result)

    # --- vc-lit-pair
    def pair(self, control_scale=0.0, nocolor_scale=2.0, skip=None, candidate_scale=1.004):
        out = self.fresh()
        mask = lit.plane_mask(W, H, *RIG[::-1])
        reference = np.full((H, W, 3), 0.2, dtype=np.float32)
        reference[mask] = 0.5

        def scaled(scale):
            image = reference.copy()
            image[mask] = reference[mask] * np.float32(scale)
            return image

        images = {"vc-lit-blend-opaque": reference, "vc-lit-blend-alpha1": scaled(candidate_scale),
                  "vc-lit-blend-alpha1@sun": scaled(control_scale), "vc-lit-blend-nocolor": scaled(nocolor_scale)}
        for key, image in images.items():
            if key != skip:
                self.put(out, key, image)
        folder = f16_check.key_dir(out, "vc-lit-blend")
        return self.mod.vc_lit_pair(None, "vc-lit-blend", self.registry.keys["vc-lit-blend"], folder), folder

    def test_f_the_blended_plane_passes_and_both_controls_fail_the_gate(self):
        result, folder = self.pair()
        self.assertTrue(result["pass"], result)
        self.assertAlmostEqual(result["max"], 0.004, places=4)
        self.assertTrue(result["controls"]["sun"]["fails_gate"])
        self.assertTrue(result["controls"]["nocolor"]["fails_gate"])
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_f_a_nocolor_capture_equal_to_the_candidate_blocks_the_run(self):
        result, _ = self.pair(nocolor_scale=1.004)
        self.assertTrue(result["pass"])
        self.assertFalse(result["controls"]["nocolor"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "green"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))

    def test_f_a_candidate_over_the_gate_fails_and_a_missing_capture_names_the_key(self):
        result, _ = self.pair(candidate_scale=1.05)
        self.assertFalse(result["pass"])
        result, _ = self.pair(skip="vc-lit-blend-nocolor")
        self.assertFalse(result["pass"])
        self.assertIn("select vc-lit-blend-nocolor", result["reason"])

    def test_f_a_stale_asset_is_an_invalid_run(self):
        stale = self.base / "build" / "f16-assets" / "14b" / "vc-lit-blend-opaque" / "plane.gltf"
        stale.write_text("{}")
        with self.assertRaises(RuntimeError) as caught:
            self.pair()
        self.assertIn("stale asset", str(caught.exception))

    # --- vc-unlit
    @classmethod
    def unlit_images(cls):
        if not hasattr(cls, "_unlit"):
            equal = np.zeros((H, W, 3), dtype=np.float32)
            nocolor = np.zeros((H, W, 3), dtype=np.float32)
            for px, py, x, y in vc.sample_pixels((6.0, RIG[0]), (W, H), margin=0, step=1):
                want = vc.reference(x, y, "unlit")
                if want is not None:
                    equal[py, px] = want[:3]
                nocolor[py, px] = 1.0
            cls._unlit = (equal, nocolor)
        return cls._unlit

    def test_f_the_unlit_plane_matches_the_reference_and_the_nocolor_control_fails(self):
        equal, nocolor = self.unlit_images()
        out = self.fresh()
        self.put(out, "vc-unlit-blend@alpha1", equal)
        self.put(out, "vc-unlit-blend-nocolor", nocolor)
        folder = f16_check.key_dir(out, "vc-unlit-blend")
        result = self.mod.vc_unlit(None, "vc-unlit-blend", self.registry.keys["vc-unlit-blend"], folder)
        self.assertTrue(result["pass"], result)
        self.assertLessEqual(result["max_error"], 0.004)
        self.assertTrue(result["controls"]["nocolor"]["fails_gate"])
        self.assertGreater(result["controls"]["nocolor"]["max_error"], 0.1)

    def test_f_an_unlit_capture_without_the_colour_fails(self):
        equal, nocolor = self.unlit_images()
        out = self.fresh()
        self.put(out, "vc-unlit-blend@alpha1", nocolor)
        self.put(out, "vc-unlit-blend-nocolor", nocolor)
        folder = f16_check.key_dir(out, "vc-unlit-blend")
        result = self.mod.vc_unlit(None, "vc-unlit-blend", self.registry.keys["vc-unlit-blend"], folder)
        self.assertFalse(result["pass"])
        self.assertIn("reason", result)

    # --- tt-twin
    def twin(self, plain_value=0.2, twin_delta=0.0, skip=None):
        out = self.fresh()
        mask = lit.grid_mask(W, H, columns=(0,))
        candidate = np.full((H, W, 3), 0.1, dtype=np.float32)
        candidate[mask] = 0.9
        twin = candidate.copy()
        twin[mask] += np.float32(twin_delta)
        plain = candidate.copy()
        plain[mask] = np.float32(plain_value)
        images = {"lit-textured-alpha1": candidate, "lit-textured-alpha1/tt-twin=1": twin, "lit-textured-alpha1/tt-plain=1": plain}
        for key, image in images.items():
            if key != skip:
                self.put(out, key, image, log=None)
        folder = f16_check.key_dir(out, "lit-textured-tt")
        return self.mod.tt_twin(None, "lit-textured-tt", self.registry.keys["lit-textured-tt"], folder), folder

    def test_f_an_identical_twin_passes_and_the_plain_control_fails_the_gate(self):
        result, folder = self.twin()
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["max_abs"], 0.0)
        self.assertEqual(result["roi_pixels"], 35996)
        self.assertTrue(result["controls"]["plain"]["fails_gate"])
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_f_a_plain_capture_equal_to_the_candidate_blocks_the_run(self):
        result, _ = self.twin(plain_value=0.9)
        self.assertTrue(result["pass"])
        self.assertFalse(result["controls"]["plain"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "green"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))

    def test_f_a_twin_off_by_more_than_the_bound_fails(self):
        result, _ = self.twin(twin_delta=0.01)
        self.assertFalse(result["pass"])
        self.assertAlmostEqual(result["max_abs"], 0.01, places=4)

    def test_f_a_missing_twin_names_the_key_to_select(self):
        result, _ = self.twin(skip="lit-textured-alpha1/tt-twin=1")
        self.assertFalse(result["pass"])
        self.assertIn("select lit-textured-alpha1/tt-twin=1", result["reason"])

    # --- tt-xf (battery decision D10, closure round)
    def xf(self, broken_delta=0.05, twin_delta=0.0, broken_cells=1.0, skip=None):
        out = self.fresh()
        mask = lit.grid_mask(W, H, columns=(0,))
        candidate = np.full((H, W, 3), 0.1, dtype=np.float32)
        candidate[mask] = 0.9
        twin = candidate.copy()
        twin[mask] += np.float32(twin_delta)
        broken = candidate.copy()
        rows = np.flatnonzero(mask.any(axis=1))
        cut = rows[0] + int((rows[-1] - rows[0] + 1) * broken_cells)
        part = mask.copy()
        part[cut:] = False
        broken[part] += np.float32(broken_delta)
        images = {"lit-textured-alpha1/xf-candidate=1": candidate, "lit-textured-alpha1/xf-twin=1": twin,
                  "lit-textured-alpha1/xf-candidate=1@tt-gradient": broken}
        for key, image in images.items():
            if key != skip:
                self.put(out, key, image, log=None)
        folder = f16_check.key_dir(out, "lit-textured-xf")
        return self.mod.tt_xf(None, "lit-textured-xf", self.registry.keys["lit-textured-xf"], folder), folder

    def test_f_xf_an_equal_twin_passes_and_the_broken_gradient_control_fails_the_gate(self):
        result, folder = self.xf()
        self.assertTrue(result["pass"], result)
        self.assertEqual(result["max_abs"], 0.0)
        self.assertTrue(result["controls"]["tt-gradient"]["fails_gate"])
        self.assertGreater(result["controls"]["tt-gradient"]["fraction_over_bound"], 0.9)
        self.assertTrue((folder / "evaluation.json").is_file())

    def test_f_xf_a_control_equal_to_the_candidate_blocks_the_run(self):
        result, _ = self.xf(broken_delta=0.0)
        self.assertTrue(result["pass"])
        self.assertFalse(result["controls"]["tt-gradient"]["fails_gate"])
        entry = {"gated": True, "controls": result["controls"], "expectation": {"met": True}}
        self.assertEqual(f16_check.verdict([entry], "green"), ("BLOCKED_NON_DISCRIMINATING_FIXTURE", 3))

    def test_f_xf_a_control_that_differs_on_a_few_pixels_only_does_not_discriminate(self):
        result, _ = self.xf(broken_cells=0.05)
        self.assertGreater(result["controls"]["tt-gradient"]["max_abs"], self.mod.TT_XF_MAX)
        self.assertLess(result["controls"]["tt-gradient"]["fraction_over_bound"], self.mod.TT_XF_CONTROL_FRACTION)
        self.assertFalse(result["controls"]["tt-gradient"]["fails_gate"])

    def test_f_xf_a_twin_off_by_more_than_the_bound_fails(self):
        result, _ = self.xf(twin_delta=0.01)
        self.assertFalse(result["pass"])
        self.assertAlmostEqual(result["max_abs"], 0.01, places=4)

    def test_f_xf_a_missing_capture_names_the_key_to_select(self):
        result, _ = self.xf(skip="lit-textured-alpha1/xf-candidate=1@tt-gradient")
        self.assertFalse(result["pass"])
        self.assertIn("select lit-textured-alpha1/xf-candidate=1@tt-gradient", result["reason"])

    def test_f_xf_the_control_capture_carries_the_corruption_and_the_pair_does_not(self):
        keys = self.registry.keys
        control = keys["lit-textured-alpha1/xf-candidate=1@tt-gradient"]
        self.assertEqual(control["scene"], keys["lit-textured-alpha1/xf-candidate=1"]["scene"])
        self.assertIn("tt-gradient", control["extra"])
        for name in ("lit-textured-alpha1/xf-candidate=1", "lit-textured-alpha1/xf-twin=1"):
            self.assertNotIn("--debug-transparency-corrupt", keys[name]["extra"], name)

    # --- lit-stats
    def test_f_the_report_only_statistics_of_identical_captures_are_zero(self):
        out = self.fresh()
        mask = lit.grid_mask(W, H)
        image = np.full((H, W, 3), 0.2, dtype=np.float32)
        image[mask] = 0.5
        self.put(out, "lit-textured-opaque", image, log=None)
        self.put(out, "lit-textured-alpha1", image.copy(), log=None)
        folder = f16_check.key_dir(out, "lit-textured")
        result = self.mod.lit_stats(None, "lit-textured", self.registry.keys["lit-textured"], folder)
        self.assertEqual(result["p99"], 0.0)
        self.assertEqual(result["max"], 0.0)
        self.assertEqual(result["mean"], 0.0)
        self.assertEqual(result["roi_pixels"], 235356)
        self.assertTrue(result["report_only"])
        self.assertTrue(result["pass"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
