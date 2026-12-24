#!/usr/bin/env python3
"""Unit tests of tools/f15_corpus.py and tools/f15_corpus_page.py (stdlib only; no GPU, no corpus needed: a fake model is built in a temp folder)."""
import contextlib
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import f15_corpus as c  # noqa: E402
import f15_corpus_page as page  # noqa: E402

LOG = """[INFO] [2026-11-14 10:00:00] x.cpp:1: hello
[WARN] [2026-11-14 10:00:00] /a/src/scene/gltf_loader.cpp:355: Primitive in mesh 'Label' has no POSITION attribute, skipping
2026-11-14 11:01:29.137 phosphor[29722:8568902] Render Command Encoder Set Depth Stencil State Validation.
Redundant call to setDepthStencilState.
2026-11-14 11:01:29.137 phosphor[29722:8568902] Render Command Encoder Set Viewport Validation
Redundant call to setViewport.
PIPELINES requests 148 | archive hits 145, misses 3, unavailable 0 (miss rate 2.0%) | compiler calls 3 (1.0 ms, max 1.0 ms) | render-thread compiles 2 (1.0 ms) | fallbacks 0 (draws 0) | failures 0 | reloads 0 (failed 0)
EXIT 0
"""
REFUSED = ("[ERROR] [2026-11-14 10:00:00] /a/src/main.cpp:38: Fatal: refusing to load glTF /m.gltf: requires extension(s) that cannot be honoured: "
           "KHR_materials_unlit (not understood by this loader)\nEXIT 1\n")


class LogTest(unittest.TestCase):
    def test_baseline_notices_and_loader_warnings_are_classified(self):
        scan = c.scan_log(LOG)
        self.assertEqual(scan["other_messages"], [])
        self.assertEqual(scan["validation_failures"], [])
        self.assertEqual(scan["known_notices"]["Redundant call to setViewport."], 1)
        self.assertEqual(len(scan["loader_messages"]), 1)
        self.assertIn("has no POSITION attribute, skipping", scan["loader_messages"][0])  # F16 ticket 43 (R03)

    def test_an_unknown_error_or_validation_failure_is_not_swallowed(self):
        scan = c.scan_log(LOG + "[ERROR] [t] /a/src/platform/metal/x.cpp:9: boom with Validation Enabled\nfailed assertion `Draw Errors Validation'\n")
        self.assertTrue(any("boom" in line for line in scan["other_messages"]))
        self.assertTrue(scan["validation_failures"])

    def test_the_warnings_of_the_shared_list_are_messages(self):
        samples = (pathlib.Path(c.REPO) / "tools/testdata/metal_log_samples.txt").read_text()
        scan = c.scan_log(samples + "REFLECTION mirror bounces slot 0 | extra specular bounces traced 4 | chains ended by the bound 0\n")
        self.assertEqual(scan["other_messages"], [line for line in samples.splitlines() if line.startswith("[WARN]")])

    def test_an_error_after_many_messages_is_kept(self):
        error = "[ERROR] [t] /a/src/platform/metal/x.cpp:9: boom"
        self.assertIn(error, c.scan_log("unknown line\n" * 64 + error)["other_messages"])

    def test_pipelines_summary(self):
        found = c.PIPELINES_LINE.findall(LOG)[-1]
        self.assertEqual((found[1], found[2], found[5], found[6]), ("145", "3", "0", "0"))
        self.assertEqual(c.fallback_draws(LOG), 0)
        self.assertIsNone(c.fallback_draws("nothing"))

    def test_refusal_reason(self):
        self.assertEqual(c.refusal_reason(REFUSED), "Fatal: refusing to load glTF /m.gltf: requires extension(s) that cannot be honoured: "
                                                    "KHR_materials_unlit (not understood by this loader)")
        self.assertIsNone(c.refusal_reason(LOG))

    def test_rig_line(self):
        line = "CORPUS_RIG: 27 instances, bounds min (-7.3578 -6.2500 -0.0600) max (3.1000 6.8545 1.0500), camera distance 13.2657"
        match = c.RIG_LINE.search(line)
        self.assertEqual(match.group(1), "27")
        self.assertEqual(match.group(4), "13.2657")


class CommandTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.corpus = pathlib.Path(self.tmp.name)
        folder = self.corpus / "ClearCoatTest" / "glTF"
        folder.mkdir(parents=True)
        (folder / "ClearCoatTest.gltf").write_text(json.dumps({
            "asset": {"version": "2.0"}, "extensionsUsed": ["KHR_materials_clearcoat", "KHR_texture_transform"], "extensionsRequired": ["KHR_texture_transform"],
            "images": [{"uri": "a.png"}, {"uri": "b.JPG"}],
            "materials": [{"extensions": {"KHR_materials_clearcoat": {"clearcoatTexture": {"index": 0, "extensions": {"KHR_texture_transform": {"scale": [2, 2]}}}}}},
                          {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0, "extensions": {"KHR_texture_transform": {}}}}}]}))

    def test_capture_command_declares_rig_and_guards_fallbacks(self):
        command = c.capture_command(pathlib.Path("/b/phosphor"), self.corpus, "ClearCoatTest", pathlib.Path("/o"))
        text = " ".join(command)
        for flag in ("--corpus-rig 0,0", "--bench 4", "--pipeline-sync", "--tonemap aces", "--rt on", "--reflections rt", "--warmup 48", "--frames 48",
                     "--capture /o/engine.png", "--resolution 1024x768"):
            self.assertIn(flag, text)
        self.assertNotIn("--no-pipeline-archive", text)
        validation = c.capture_command(pathlib.Path("/b/phosphor"), self.corpus, "ClearCoatTest", pathlib.Path("/o"), validation=True)
        self.assertIn("--no-pipeline-archive", validation)

    def test_static_audit_reads_the_gltf_only(self):
        audit = c.audit_model(self.corpus, "ClearCoatTest")
        self.assertEqual(audit["extensions_required"], ["KHR_texture_transform"])
        self.assertEqual(audit["material_extensions"], {"KHR_materials_clearcoat": 1})
        self.assertEqual(audit["texture_transform_uses"], 2)
        self.assertEqual(audit["images"], ["png", "jpg"])
        self.assertEqual(audit["alpha_modes"], ["OPAQUE", "OPAQUE"])  # F16 ticket 43
        self.assertFalse(c.audit_model(self.corpus, "ToyCar")["present"])

    def test_static_audit_returns_the_alpha_mode_of_every_material(self):  # F16 ticket 43
        folder = self.corpus / "DiffuseTransmissionTest" / "glTF"
        folder.mkdir(parents=True)
        (folder / "DiffuseTransmissionTest.gltf").write_text(json.dumps({
            "asset": {"version": "2.0"}, "materials": [{}, {"alphaMode": "BLEND"}, {"alphaMode": "MASK", "alphaCutoff": 0.3}, {"alphaMode": "OPAQUE"}]}))
        self.assertEqual(c.audit_model(self.corpus, "DiffuseTransmissionTest")["alpha_modes"], ["OPAQUE", "BLEND", "MASK", "OPAQUE"])

    def test_missing_corpus_exits_2(self):
        self.assertEqual(c.main(["--static", "--corpus", str(self.corpus / "absent"), "--out", str(self.corpus / "out")]), 2)

    def test_every_model_has_a_view_and_a_statement(self):
        for name, model in c.MODELS.items():
            self.assertEqual(len(model["view"]), 2, name)
            self.assertTrue(model["shows"], name)
        manifest = json.loads((pathlib.Path(c.REPO) / "tools/khronos_corpus.json").read_text())
        self.assertEqual(set(c.MODELS), set(manifest["models"]))


class PageTest(unittest.TestCase):
    def test_validation_status_texts(self):
        self.assertEqual(page.validation_status(None), "not run")
        clean = {"status": "rendered", "known_notices": {"Redundant call to setViewport.": 96}, "other_messages": [], "validation_failures": []}
        self.assertIn("96 redundant state calls", page.validation_status(clean))
        self.assertIn("unclassified", page.validation_status({**clean, "other_messages": ["x"]}))
        self.assertIn("validation failures", page.validation_status({**clean, "validation_failures": ["y"]}))
        self.assertIn("refused", page.validation_status({"status": "refused"}))

    def test_notes_are_consistent_with_the_models(self):
        notes = json.loads((pathlib.Path(c.REPO) / "tools/f15_corpus_notes.json").read_text())
        notes.pop("_comment")
        self.assertTrue(set(notes) <= set(c.MODELS))
        for name, note in notes.items():
            for defect in note.get("defects", []):
                self.assertIn(defect["status"], {"open", "fixed", "by-design", "named-approximation"}, name)
                self.assertTrue(defect["hypothesis"], name)

    def test_page_refuses_tracked_folders(self):
        with self.assertRaises(SystemExit):
            page.main(["--run", str(c.REPO), "--corpus", str(c.REPO), "--page", str(c.REPO / "docs/page")])


# F16 ticket 06 (OIT review m8): the repeatable --engine-arg of the corpus runner, needed by the `--transparency off` identity runs.
class EngineArgTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = pathlib.Path(self.tmp.name)
        corpus = self.folder / "corpus" / "ClearCoatTest" / "glTF"
        corpus.mkdir(parents=True)
        (corpus / "ClearCoatTest.gltf").write_text("{}")
        self.corpus = self.folder / "corpus"
        self.binary = self.folder / "phosphor"
        self.binary.write_text("not a renderer")

    def argv(self, **kwargs):
        return c.capture_command(pathlib.Path("/b/phosphor"), self.corpus, "ClearCoatTest", pathlib.Path("/o"), **kwargs)

    def test_without_engine_args_the_argv_is_today_s(self):
        gltf = str(self.corpus / "ClearCoatTest" / "glTF" / "ClearCoatTest.gltf")
        today = ["/b/phosphor", "--bench", "4", "--scene", gltf, "--corpus-rig", "0,0",
                 "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "on", "--shadows", "rt", "--lighting", "restir",
                 "--gi", "off", "--reflections", "rt", "--ao", "off", "--lighting-denoise", "custom",
                 "--post", "--tonemap", "aces", "--upscaler", "native", "--resolution", "1024x768",
                 "--warmup", "48", "--frames", "48", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing",
                 "--pipeline-sync",
                 "--capture", "/o/engine.png", "--report", "/o/report.json"]
        self.assertEqual(self.argv(), today)
        self.assertEqual(self.argv(engine_args=()), today)

    def test_engine_args_sit_right_before_capture(self):
        plain = self.argv()
        command = self.argv(engine_args=["--transparency", "off"])
        at = command.index("--capture")
        self.assertEqual(command[at - 2:at], ["--transparency", "off"])
        self.assertEqual(command[at - 3], "--pipeline-sync")
        self.assertEqual(command[:at - 2] + command[at:], plain)
        validation = self.argv(validation=True, engine_args=["--transparency", "off"])
        self.assertEqual(validation[-1], "--no-pipeline-archive")
        self.assertGreater(validation.index("--no-pipeline-archive"), validation.index("--report"))

    def test_parser_collects_the_repeatable_option(self):
        parser = c.build_parser()
        self.assertEqual(parser.parse_args(["--run"]).engine_arg, [])
        args = parser.parse_args(["--run", "--engine-arg=--transparency", "--engine-arg=off"])
        self.assertEqual(args.engine_arg, ["--transparency", "off"])

    def test_the_summary_records_the_engine_args(self):
        import types
        out = self.folder / "summary.json"
        c.write_summary(out, [], types.SimpleNamespace(binary=self.binary, engine_arg=["--transparency", "off"]))
        self.assertEqual(json.loads(out.read_text())["engine_args"], ["--transparency", "off"])
        c.write_summary(out, [], types.SimpleNamespace(binary=self.binary, engine_arg=[]))
        self.assertEqual(json.loads(out.read_text())["engine_args"], [])

    def test_run_models_forwards_the_engine_args_to_run_one(self):
        import types
        seen = []

        def fake_run_one(binary, corpus, name, folder, timeout, validation=False, harvest=None, engine_args=()):
            seen.append((name, list(engine_args)))
            return {"model": name, "status": "rendered", "reason": None}

        args = types.SimpleNamespace(corpus=self.corpus, out=self.folder / "out", binary=self.binary,
                                     wait_busy_minutes=0, timeout=1.0, engine_arg=["--transparency", "off"])
        with mock.patch.object(c, "run_one", fake_run_one), mock.patch.object(c.gpu_lock, "hold", lambda blocking: contextlib.nullcontext()):
            records = c.run_models(args, ["ClearCoatTest"], "run")
        self.assertEqual(seen, [("ClearCoatTest", ["--transparency", "off"])])
        self.assertEqual(records[0]["status"], "rendered")


if __name__ == "__main__":
    unittest.main()
