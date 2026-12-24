#!/usr/bin/env python3
"""Unit tests of tools/f16_corpus.py (F16 ticket 43; stdlib only).  No GPU, no renderer binary and no real corpus: every model, image,
report and log is synthetic and lives in a temporary folder.  Every image is a small 8-bit PNG written by this file's own encoder."""
import contextlib
import copy
import hashlib
import io
import json
import os
import pathlib
import re
import shutil
import struct
import sys
import tempfile
import types
import unittest
import zlib
from unittest import mock

TOOLS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import f15_corpus as c  # noqa: E402
import f16_corpus as fc  # noqa: E402
import test_f15_corpus as t15  # noqa: E402

REPO = TOOLS.parent
CC, TT, SP, TOY, DT = "ClearCoatTest", "TransmissionTest", "SpecularTest", "ToyCar", "DiffuseTransmissionTest"
W, H = 8, 4

PIPELINES = ("PIPELINES requests 148 | archive hits 145, misses {misses}, unavailable 0 (miss rate 2.0%) | compiler calls 3 (1.0 ms, max 1.0 ms) | "
             "render-thread compiles 2 (1.0 ms) | fallbacks 0 (draws {draws}) | failures 0 | reloads 0 (failed 0)")
GATE_LINE = "TRANSPARENCY-GATE held-frames 2 | applies 0 | applied-absent-frames 0 | uncovered-blend-frames 0 | activation-allocations 0"

IDS_TEXT = ("lighting_sun_one_unfiltered_shadow_ray, no_restir_rt_reflections_probes_or_emissive_triangle_lights, "
            "transparent_fragments_use_fast_resolve_module, no_depth_or_motion_written, invisible_to_reflection_gi_ao_fog_rays, "
            "coverage_shadows_only_by_transmitted_shadow_rays_and_csm_transmittance_map")
SUPPORT_IDS = ("lighting_sun_one_unfiltered_shadow_ray", "no_restir_rt_reflections_probes_or_emissive_triangle_lights",
               "transparent_fragments_use_fast_resolve_module", "no_depth_or_motion_written", "invisible_to_reflection_gi_ao_fog_rays",
               "coverage_shadows_only_by_transmitted_shadow_rays_and_csm_transmittance_map")


# --- the test's own PNG encoder (written from the PNG specification, independent of the decoder under test) -----------------------

def png_chunk(kind, data):
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def paeth(a, b, cc):
    p = a + b - cc
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - cc)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return cc


def filter_row(kind, row, previous, bpp):
    out = bytearray([kind])
    for i, value in enumerate(row):
        a = row[i - bpp] if i >= bpp else 0
        b = previous[i]
        cc = previous[i - bpp] if i >= bpp else 0
        prediction = (0, a, b, (a + b) // 2, paeth(a, b, cc))[kind]
        out.append((value - prediction) & 255)
    return bytes(out)


def encode_png(width, height, channels, rows, filters=None, idat_parts=1, bit_depth=8, colour_type=None, interlace=0):
    colour_type = colour_type if colour_type is not None else {3: 2, 4: 6}[channels]
    raw = b""
    previous = bytes(width * channels)
    for y, row in enumerate(rows):
        raw += filter_row(filters[y] if filters else 0, row, previous, channels)
        previous = row
    compressed = zlib.compress(raw)
    step = max(1, -(-len(compressed) // idat_parts))
    parts = [compressed[i:i + step] for i in range(0, len(compressed), step)]
    return (b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, bit_depth, colour_type, 0, 0, interlace))
            + b"".join(png_chunk(b"IDAT", part) for part in parts) + png_chunk(b"IEND", b""))


def solid(rgb, width=W, height=H):
    return bytearray((bytes(rgb) + b"\xff") * (width * height))


def put(image, x, y, rgb, width=W):
    offset = (y * width + x) * 4
    image[offset:offset + 3] = bytes(rgb)


def box(image, x0, y0, x1, y1, rgb, width=W):
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            put(image, x, y, rgb, width)


def png_of(image, width=W, height=H):
    return encode_png(width, height, 4, [bytes(image[y * width * 4:(y + 1) * width * 4]) for y in range(height)])


def write_png(path, image, width=W, height=H):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_of(image, width, height))


def sha_of(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def call_main(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = fc.main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


def line_of(text, prefix):
    found = [line for line in text.splitlines() if line.startswith(prefix)]
    return found[0] if found else None


def make_report(pass_present=False, covered=0, effective="rt", raster=0, capped=0, overflow=0, allocations=0, caps="apple10", transport=None):
    features = [] if transport is None else [{"feature": "transmission", "support": "approximated", "approximation": "", "source": "",
                                              "label": "ratified", "transport": transport}]
    return {"gpu_allocations": allocations,
            "transparency": {"transmission_effective": effective, "pass_present": pass_present, "covered_pixels_last": covered,
                             "capped_triangles": capped, "blended_instances_last": 1 if covered else 0, "raster_transport_instances": raster},
            "meshlets": {"overflow_frames": overflow}, "hardware": {"effective_capabilities": caps},
            "materials": {"count": 1, "materials": [{"name": "glass", "features": features, "encodings": [], "warnings": []}]}}


def write_folder(folder, image=None, report=None, log_extra="", misses=0, draws=0, exit_code=0, timed_out=False, png=True, command_json=True,
                 log=None, width=W, height=H):
    folder.mkdir(parents=True, exist_ok=True)
    if png:
        write_png(folder / "engine.png", image if image is not None else solid((1, 2, 3), width, height), width, height)
    if report is not None:
        (folder / "report.json").write_text(json.dumps(report))
    text = log if log is not None else PIPELINES.format(misses=misses, draws=draws) + "\n" + log_extra + "EXIT 0\n"
    (folder / "engine.log").write_text(text)
    if command_json:
        (folder / "command.json").write_text(json.dumps({"command": ["x"], "env": {}, "exit_code": exit_code, "timed_out": timed_out, "seconds": 1.0}))


class Fixture:
    """A synthetic --out, baseline, record and input set for three models (or four with ToyCar); tests change `images`, `reports`, `logs`,
    `misses`, `draws` or `skip` and then write."""

    def __init__(self, test, models=(CC, TT, SP)):
        self.tmp = tempfile.TemporaryDirectory()
        test.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name).resolve()
        self.out = self.root / "out"
        self.baseline = self.root / "baseline"
        self.apple9 = self.root / "apple9"
        self.override = self.root / "override" / "TransmissionTest.png"
        self.fb = self.root / "fb"
        self.manifest = self.fb / "build" / "f16-baseline" / "MANIFEST.json"
        self.corpus = self.root / "corpus"
        self.binary = self.root / "bin" / "phosphor"
        self.base_binary = self.root / "base" / "phosphor"
        self.models = list(models)
        self.base, self.images, self.reports, self.logs = {}, {}, {}, {}
        self.misses, self.draws, self.skip, self.skip_records = {}, {}, set(), set()
        self.manifest_files = None
        self.diag = False
        self.apple = False
        gray = {CC: 10, TT: 20, SP: 30, TOY: 50}
        raster = {TT: 12, TOY: 1}
        for m in self.models:
            self.base[m] = solid((gray[m],) * 3)
            self.images[("c0", m)] = copy.copy(self.base[m])
            self.images[("c1", m)] = copy.copy(self.base[m])
            self.reports[("c0", m)] = make_report()
            self.reports[("c1", m)] = make_report(effective="rt", transport="rt" if m in raster else None)
        if CC in self.models:
            changed = copy.copy(self.base[CC])
            box(changed, 2, 1, 3, 2, (200, 10, 10))
            self.images[("c1", CC)] = changed
            self.reports[("c1", CC)] = make_report(pass_present=True, covered=16)
            rows = solid((0, 0, 0))
            box(rows, 1, 0, 4, 3, (64, 64, 64))
            self.images[("c1-rows", CC)] = rows
            self.reports[("c1-rows", CC)] = make_report(pass_present=True, covered=16)
        for m in (TT, TOY):
            if m not in self.models:
                continue
            if m == TT:
                self.images[("c2", m)] = solid((21, 20, 20))
                self.images[("c3", m)] = solid((40, 40, 40))
                self.images[("c3-base", m)] = solid((41, 40, 40))
                self.images[("c4", m)] = solid((42, 40, 40))
            else:
                self.images[("c2", m)] = copy.copy(self.base[m])
                self.images[("c3", m)] = solid((60, 60, 60))
                self.images[("c3-base", m)] = solid((60, 60, 60))
                self.images[("c4", m)] = copy.copy(self.images[("c3", m)])
            self.reports[("c2", m)] = make_report(effective="raster", raster=raster[m], transport="raster")
            self.reports[("c3", m)] = make_report(effective="probes", transport="probes")
            self.reports[("c3-base", m)] = make_report(effective="probes", transport="probes")
            self.reports[("c4", m)] = make_report(effective="raster", raster=raster[m], transport="raster")

    # edits
    def set_transport(self, folder, model, name):
        self.reports[(folder, model)]["materials"]["materials"][0]["features"][0]["transport"] = name

    def enable_diag(self):
        self.diag = True

    def enable_apple9(self):
        self.apple = True
        record = {CC: 15, TT: 25}
        for m in (CC, TT):
            if m not in self.models:
                continue
            self.images[("a9-c0", m)] = solid((record[m],) * 3)
            self.reports[("a9-c0", m)] = make_report(caps="apple9")
        if CC in self.models:
            changed = copy.copy(self.images[("a9-c0", CC)])
            box(changed, 2, 1, 3, 2, (200, 15, 15))
            self.images[("a9-c1", CC)] = changed
            self.images[("a9-c1-rows", CC)] = self.images[("c1-rows", CC)]
            self.reports[("a9-c1", CC)] = make_report(pass_present=True, covered=16, caps="apple9")
            self.reports[("a9-c1-rows", CC)] = make_report(pass_present=True, covered=16, caps="apple9")
        if TT in self.models:
            self.images[("a9-c2", TT)] = solid((26, 25, 25))
            self.reports[("a9-c2", TT)] = make_report(effective="raster", raster=12, transport="raster", caps="apple9")

    # writing
    def write_inputs(self):
        for m in self.models:
            write_png(self.baseline / m / "engine.png", self.base[m])
        if TT in self.models:
            write_png(self.override, self.images[("c3", TT)])
        for path, data in ((self.binary, b"renderer"), (self.base_binary, b"base renderer"),
                           (self.base_binary.parent / "shaders" / "phosphor.metallib", b"lib one"),
                           (self.base_binary.parent / "shaders" / "phosphor-archive.metallib", b"lib two")):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        self.corpus.mkdir(parents=True, exist_ok=True)
        self.write_manifest()
        if self.apple:
            for m in (CC, TT):
                if m in self.models and m not in self.skip_records:
                    write_png(self.apple9 / m / "engine.png", self.images[("a9-c0", m)])

    def write_manifest(self, binaries=None):
        self.manifest.parent.mkdir(parents=True, exist_ok=True)
        base = self.base_binary.parent
        document = {"binaries": binaries if binaries is not None else {"phosphor": sha_of(self.base_binary),
                                                                        "shaders/phosphor.metallib": sha_of(base / "shaders" / "phosphor.metallib"),
                                                                        "shaders/phosphor-archive.metallib": sha_of(base / "shaders" / "phosphor-archive.metallib")},
                    "files": self.manifest_files if self.manifest_files is not None else {}}
        self.manifest.write_text(json.dumps(document))

    def write_captures(self, folders=None, models=None):
        if CC in self.models:
            for folder in ("c1-repeat", "c1-async", "c1-transients"):
                self.images.setdefault((folder, CC), self.images[("c1", CC)])
                self.reports.setdefault((folder, CC), copy.deepcopy(self.reports[("c1", CC)]))
        if self.diag and CC in self.models:
            c0, c1 = self.images[("c0", CC)], self.images[("c1", CC)]
            for cause in ("shadows", "reflections", "joint"):
                self.images.setdefault((f"diag-c0-{cause}-off", CC), c0)
                self.images.setdefault((f"diag-c1-{cause}-off", CC), c1)
                self.reports.setdefault((f"diag-c0-{cause}-off", CC), make_report())
                self.reports.setdefault((f"diag-c1-{cause}-off", CC), make_report(pass_present=True, covered=16))
            mask = copy.copy(c0)
            put(mask, 0, 0, (11, 10, 10))
            self.images.setdefault(("diag-c0-mask", CC), mask)
            self.reports.setdefault(("diag-c0-mask", CC), make_report())
            # alpha-edge: C0 masked at one 8-bit code (differs from c0 at 0,0) and the blended geometry = the rows plus the pixel 0,0
            edge = copy.copy(c0)
            put(edge, 0, 0, (12, 10, 10))
            self.images.setdefault(("diag-c0-mask-edge", CC), edge)
            self.reports.setdefault(("diag-c0-mask-edge", CC), make_report())
            geometry = copy.copy(self.images[("c1-rows", CC)])
            put(geometry, 0, 0, (64, 64, 64))
            self.images.setdefault(("diag-c1-rows-notex", CC), geometry)
            self.reports.setdefault(("diag-c1-rows-notex", CC), make_report(pass_present=True, covered=17))
        for (folder, m), image in self.images.items():
            if (folder, m) in self.skip or (folders is not None and folder not in folders) or (models is not None and m not in models):
                continue
            extra = self.logs.get((folder, m), "")
            if folder == "c1" and m == CC:
                extra = GATE_LINE + "\n" + extra
            misses, draws = self.misses.get((folder, m), 0), self.draws.get((folder, m), 0)
            code = fc.FOLDERS.get(folder, {}).get("expect_exit", 0)  # the lg-ovf- captures exit 1 by design
            log = None if code == 0 else PIPELINES.format(misses=misses, draws=draws) + f"\n{extra}EXIT {code}\n"
            write_folder(self.out / folder / m, image, self.reports.get((folder, m)), extra, misses, draws, exit_code=code, log=log)

    def write(self):
        self.write_inputs()
        self.write_captures()

    def argv(self, mode="--evaluate", columns="c0,c1,c1x,c2,c3,c4", only=None, family=None, extra=()):
        argv = [mode, "--out", self.out, "--baseline", self.baseline, "--apple9-baseline", self.apple9, "--manifest", self.manifest,
                "--corpus", self.corpus, "--columns", columns]
        if family:
            argv += ["--family", family]
        if TT in self.models:
            argv += ["--c3-override", f"{TT}={self.override}"]
        for m in (only if only is not None else self.models):
            argv += ["--only", m]
        return argv + list(extra)

    def evaluate(self, **kwargs):
        return call_main(self.argv(**kwargs))


# --- static facts -----------------------------------------------------------------------------------------------------------------

class CorpusFreezeTest(unittest.TestCase):
    """7c 23.2: tools/f16_corpus_freeze.sh's PFM cleanup kept the authored probe faces away from the probe-cooked O7 twins."""

    def test_pfm_cleanup_keeps_probe_inputs(self):
        import subprocess
        import tempfile
        line = next(l for l in (TOOLS / "f16_corpus_freeze.sh").read_text().splitlines() if l.startswith("find $P") and ".pfm" in l)
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            face = root / "probe-inputs" / "analytic-gradient" / "px.pfm"
            capture = root / "f13-f14" / "case" / "linear.pfm"
            for f in (face, capture):
                f.parent.mkdir(parents=True)
                f.write_bytes(b"PF")
            subprocess.run(["bash", "-c", line], env={"P": str(root), "PATH": os.environ.get("PATH", "/usr/bin:/bin")}, check=True)
            self.assertTrue(face.is_file())
            self.assertFalse(capture.exists())   # negative control: every other PFM still goes


class StaticFactsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name).resolve()
        self.corpus = self.root / "corpus"
        self.write_models()

    def write_gltf(self, name, document):
        folder = self.corpus / name / "glTF"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.gltf").write_text(json.dumps(document))

    def clear_coat(self, mode="BLEND"):
        materials = [{"name": f"opaque{i}"} for i in range(5)]
        materials.append({"name": "Partial_Coating", "alphaMode": mode, "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}})
        return {"asset": {"version": "2.0"}, "materials": materials, "meshes": [{"primitives": [{"material": 0}, {"material": 5}]}],
                "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}]}

    def write_models(self):
        self.write_gltf(CC, self.clear_coat())
        self.write_gltf(DT, {"asset": {"version": "2.0"}, "materials": [
            {"name": "textbehind", "alphaMode": "BLEND", "extensions": {"KHR_materials_unlit": {}}, "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 0.25]}}],
            "meshes": [{"primitives": [{"material": 0}]}], "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}]})
        materials = [{"name": f"glass{i}", "alphaMode": "MASK" if i < 6 else "OPAQUE", "extensions": {"KHR_materials_transmission": {}}} for i in range(12)]
        self.write_gltf(TT, {"asset": {"version": "2.0"}, "materials": materials, "meshes": [{"primitives": [{"material": i} for i in range(12)]}],
                             "nodes": [{"mesh": 0}], "scenes": [{"nodes": [0]}]})

    def test_blend_facts_of_the_clear_coat_model(self):
        facts = fc.material_facts(self.corpus, CC)
        self.assertEqual(facts["blend"], [["Partial_Coating", 1, True, True, 1.0]])
        self.assertEqual(facts["alpha_modes"], ["OPAQUE"] * 5 + ["BLEND"])
        self.assertEqual([entry for entry in fc.compare_facts({CC: facts})], [])

    def test_unlit_blend_material_with_a_base_alpha(self):
        self.assertEqual(fc.material_facts(self.corpus, DT)["blend"], [["textbehind", 1, False, False, 0.25]])

    def test_transmission_counts(self):
        facts = fc.material_facts(self.corpus, TT)
        self.assertEqual(facts["transmission"], [12, 6])
        self.assertEqual(facts["volume"], 0)
        self.assertEqual(facts["transmission_blend"], 0)

    def test_a_mismatch_an_absent_model_and_a_dispersion_material_are_reported(self):
        self.write_gltf(CC, self.clear_coat("OPAQUE"))
        found = fc.compare_facts({CC: fc.material_facts(self.corpus, CC)})
        self.assertIn((CC, "blend", [["Partial_Coating", 1, True, True, 1.0]], []), found)
        self.assertIn((SP, "present", True, False), fc.compare_facts({SP: fc.material_facts(self.corpus, SP)}))
        self.write_gltf(SP, {"asset": {"version": "2.0"}, "materials": [{"extensions": {"KHR_materials_dispersion": {}}}]})
        self.assertIn((SP, "dispersion", 0, 1), fc.compare_facts({SP: fc.material_facts(self.corpus, SP)}))

    def test_mirrored_instances(self):
        mesh = [{"primitives": [{}]}]
        flipped = {"scale": [-1, 1, 1]}
        parent_child = {"nodes": [dict(flipped, children=[1]), {"mesh": 0}], "meshes": mesh, "scenes": [{"nodes": [0]}]}
        self.assertEqual(fc.mirrored_instances(parent_child), 1)
        both = {"nodes": [dict(flipped, children=[1]), dict(flipped, mesh=0)], "meshes": mesh, "scenes": [{"nodes": [0]}]}
        self.assertEqual(fc.mirrored_instances(both), 0)
        matrix = {"nodes": [{"matrix": [-2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], "mesh": 0}], "meshes": mesh, "scenes": [{"nodes": [0]}]}
        self.assertEqual(fc.mirrored_instances(matrix), 1)
        no_scenes = {"nodes": [dict(flipped, children=[1]), {"mesh": 0}], "meshes": mesh}
        self.assertEqual(fc.mirrored_instances(no_scenes), 1)
        only_parent = dict(no_scenes, scenes=[{"nodes": [0]}])
        self.assertEqual(fc.mirrored_instances(only_parent), 1)

    def test_module_constants_equal_the_ticket_table(self):
        self.assertEqual(fc.EXPECTED_BLEND, {
            "ClearCoatTest": [["Partial_Coating", 1, True, True, 1.0]], "DiffuseTransmissionTest": [["textbehind", 1, False, False, 0.25]],
            "IridescenceDielectricSpheres": [["Guides Material", 3, True, True, 1.0]], "IridescenceMetallicSpheres": [["Guides Material", 3, True, True, 1.0]]})
        self.assertEqual(fc.EXPECTED_TRANSMISSION, {
            "TransmissionTest": [12, 6], "TransmissionRoughnessTest": [5, 0], "TransmissionThinwallTestGrid": [10, 0], "AttenuationTest": [16, 0],
            "IORTestGrid": [20, 0], "IridescenceSuzanne": [3, 0], "ABeautifulGame": [2, 0], "ToyCar": [1, 0], "AnisotropyBarnLamp": [1, 0]})
        self.assertEqual(fc.EXPECTED_VOLUME_MODELS, ("TransmissionRoughnessTest", "TransmissionThinwallTestGrid", "AttenuationTest", "IORTestGrid",
                                                     "IridescenceSuzanne", "ABeautifulGame", "AnisotropyBarnLamp"))
        self.assertEqual(fc.BLEND_MODELS, ("ClearCoatTest", "DiffuseTransmissionTest", "IridescenceDielectricSpheres", "IridescenceMetallicSpheres"))
        self.assertEqual(fc.TRANSMISSION_MODELS, ("TransmissionTest", "TransmissionRoughnessTest", "TransmissionThinwallTestGrid", "AttenuationTest",
                                                  "IORTestGrid", "IridescenceSuzanne", "ABeautifulGame", "ToyCar", "AnisotropyBarnLamp"))
        self.assertEqual(fc.EXPECTED_TRANSPORT, {"c1": "rt", "c2": "raster", "c3": "probes", "c4": "raster"})
        self.assertEqual((fc.EXIT_PASS, fc.EXIT_FAIL, fc.EXIT_USAGE, fc.EXIT_NON_DISCRIMINATING, fc.EXIT_BUSY, fc.EXIT_INTERNAL, fc.EXIT_CAPTURE,
                          fc.EXIT_ATTRIBUTED), (0, 1, 2, 3, 4, 5, 6, 7))

    def test_static_mode_through_main(self):
        argv = ["--static", "--corpus", self.corpus, "--out", self.root / "out", "--only", CC, "--only", DT, "--only", TT]
        code, out, _ = call_main(argv)
        self.assertEqual(code, 0)
        self.assertIn("STATIC_FACTS_MATCH 3 models", out.splitlines())
        self.assertTrue((self.root / "out" / "static-facts.json").is_file())
        self.write_gltf(CC, self.clear_coat("OPAQUE"))
        code, out, _ = call_main(argv)
        self.assertEqual(code, 1)
        self.assertIn("STATIC_FACTS_MISMATCH ClearCoatTest blend ", out)


# --- column commands ---------------------------------------------------------------------------------------------------------------

def base_argv(binary, gltf, folder):
    return [binary, "--bench", "4", "--scene", gltf, "--corpus-rig", "0,0",
            "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "on", "--shadows", "rt", "--lighting", "restir",
            "--gi", "off", "--reflections", "rt", "--ao", "off", "--lighting-denoise", "custom",
            "--post", "--tonemap", "aces", "--upscaler", "native", "--resolution", "1024x768",
            "--warmup", "48", "--frames", "48", "--fixed-timestep", "--no-ui", "--no-vsync", "--no-gpu-timing",
            "--pipeline-sync",
            "--capture", f"{folder}/engine.png", "--report", f"{folder}/report.json"]


def before_capture(argv, tokens):
    at = argv.index("--capture")
    return argv[:at] + list(tokens) + argv[at:]


def in_place(argv, pairs):
    argv = list(argv)
    for flag, value in pairs:
        argv[argv.index(flag) + 1] = value
    return argv


class ColumnCommandTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.corpus = pathlib.Path(self.tmp.name).resolve() / "corpus"
        for name in (CC, TT):
            folder = self.corpus / name / "glTF"
            folder.mkdir(parents=True)
            (folder / f"{name}.gltf").write_text("{}")
        self.out = pathlib.Path("/o")

    def gltf(self, model):
        return str(self.corpus / model / "glTF" / f"{model}.gltf")

    def command(self, folder, model=CC):
        command, env = fc.folder_command(folder, model, self.out, pathlib.Path("/b/phosphor"), pathlib.Path("/base/phosphor"), self.corpus)
        return command, env

    def expected(self, folder, model=CC, binary="/b/phosphor"):
        return base_argv(binary, self.gltf(model), f"/o/{folder}/{model}")

    RT_OFF = (("--rt", "off"), ("--shadows", "csm"), ("--lighting", "legacy"), ("--reflections", "probes"), ("--lighting-denoise", "off"))

    def test_native_columns(self):
        self.assertEqual(self.command("c1")[0], self.expected("c1"))
        self.assertEqual(self.command("c0")[0], before_capture(self.expected("c0"), ["--transparency", "off"]))
        self.assertEqual(self.command("c1-rows")[0], before_capture(self.expected("c1-rows"), ["--oit-debug", "rows"]))
        self.assertEqual(self.command("c1-async")[0], before_capture(self.expected("c1-async"), ["--debug-async-compute"]))
        self.assertEqual(self.command("c1-transients")[0], before_capture(self.expected("c1-transients"), ["--debug-graph-transients"]))
        self.assertEqual(self.command("c1-repeat")[0], self.expected("c1-repeat"))
        self.assertEqual(self.command("c2", TT)[0], before_capture(self.expected("c2", TT), ["--transmission", "raster"]))

    def test_rt_off_columns_edit_in_place(self):
        self.assertEqual(self.command("c3", TT)[0], in_place(self.expected("c3", TT), self.RT_OFF))
        self.assertEqual(self.command("c3-base", TT)[0], in_place(self.expected("c3-base", TT, "/base/phosphor"), self.RT_OFF))
        self.assertEqual(self.command("c4", TT)[0], before_capture(in_place(self.expected("c4", TT), self.RT_OFF), ["--transmission", "raster"]))

    def test_diagnostic_columns(self):
        self.assertEqual(self.command("diag-c1-shadows-off")[0], in_place(self.expected("diag-c1-shadows-off"), [("--shadows", "off")]))
        self.assertEqual(self.command("diag-c0-reflections-off")[0],
                         before_capture(in_place(self.expected("diag-c0-reflections-off"), [("--reflections", "off")]), ["--transparency", "off"]))
        mask = ["--transparency", "off", "--material-overrides", "/o/diag-overrides/ClearCoatTest.json"]
        self.assertEqual(self.command("diag-c0-mask")[0], before_capture(self.expected("diag-c0-mask"), mask))
        self.assertEqual(self.command("a9-diag-c0-mask")[0], before_capture(self.expected("a9-diag-c0-mask"), mask + ["--force-family", "apple9"]))
        edge = ["--transparency", "off", "--material-overrides", "/o/diag-overrides/ClearCoatTest-edge.json"]
        self.assertEqual(self.command("diag-c0-mask-edge")[0], before_capture(self.expected("diag-c0-mask-edge"), edge))
        notex = ["--oit-debug", "rows", "--material-overrides", "/o/diag-overrides/ClearCoatTest-notex.json"]
        self.assertEqual(self.command("diag-c1-rows-notex")[0], before_capture(self.expected("diag-c1-rows-notex"), notex))
        self.assertEqual(self.command("a9-diag-c1-rows-notex")[0],
                         before_capture(self.expected("a9-diag-c1-rows-notex"), notex + ["--force-family", "apple9"]))

    def test_apple9_columns(self):
        self.assertEqual(self.command("a9-c0")[0], before_capture(self.expected("a9-c0"), ["--transparency", "off", "--force-family", "apple9"]))
        self.assertEqual(self.command("a9-c1")[0], before_capture(self.expected("a9-c1"), ["--force-family", "apple9"]))
        self.assertEqual(self.command("a9-c1-rows")[0], before_capture(self.expected("a9-c1-rows"), ["--oit-debug", "rows", "--force-family", "apple9"]))
        self.assertEqual(self.command("a9-c2", TT)[0], before_capture(self.expected("a9-c2", TT), ["--transmission", "raster", "--force-family", "apple9"]))
        self.assertEqual(self.command("a9-base-c0")[0], self.expected("a9-base-c0", CC, "/base/phosphor") + ["--force-family", "apple9"])

    def test_validation_column(self):
        command, env = self.command("validate-c2", TT)
        self.assertEqual(command, before_capture(self.expected("validate-c2", TT), ["--transmission", "raster"]) + ["--no-pipeline-archive"])
        self.assertEqual(env, c.VALIDATION_ENV)

    def test_environments(self):
        for folder in ("c0", "c1", "c1-rows", "diag-c0-mask", "c3-base"):
            self.assertEqual(self.command(folder)[1], {}, folder)
        for folder in ("a9-c0", "a9-c1", "a9-base-c0", "a9-diag-c1-shadows-off"):
            self.assertEqual(self.command(folder)[1], {"MTL_DEBUG_LAYER": "1"}, folder)
        for folder in ("validate-c1", "validate-c2", "validate-c4"):
            self.assertEqual(self.command(folder)[1], c.VALIDATION_ENV, folder)

    LEGACY = (("--shadows", "off"), ("--lighting", "legacy"), ("--reflections", "off"), ("--lighting-denoise", "off"))

    STACK_LIT = (("--lighting", "legacy"), ("--reflections", "off"), ("--lighting-denoise", "off"), ("--corpus-rig", "65,0"))
    OVF = ["--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"]

    def test_legacy_columns(self):
        # G43b (F16.43, decision C, review): the legacy-lighting variant, every BLEND model, native and Apple9, the lighting edited in place
        legacy = lambda folder, model=CC: in_place(self.expected(folder, model), self.LEGACY)  # noqa: E731
        override = lambda name: ["--material-overrides", f"/o/diag-overrides/{name}.json"]  # noqa: E731
        self.assertEqual(self.command("lg-c0")[0], before_capture(legacy("lg-c0"), ["--transparency", "off"]))
        self.assertEqual(self.command("lg-c1")[0], legacy("lg-c1"))
        mask = ["--transparency", "off"] + override(CC)
        self.assertEqual(self.command("lg-c0-mask")[0], before_capture(legacy("lg-c0-mask"), mask))
        edge = ["--transparency", "off"] + override(f"{CC}-edge")
        self.assertEqual(self.command("lg-c0-mask-edge")[0], before_capture(legacy("lg-c0-mask-edge"), edge))
        self.assertEqual(self.command("lg-c1-rows")[0], before_capture(legacy("lg-c1-rows"), ["--oit-debug", "rows"]))
        self.assertEqual(self.command("lg-c1-rows-notex")[0],
                         before_capture(legacy("lg-c1-rows-notex"), ["--oit-debug", "rows"] + override(f"{CC}-notex")))
        self.assertEqual(self.command("lg-c1-rows-lit")[0],
                         before_capture(legacy("lg-c1-rows-lit"), ["--oit-debug", "rows", "--debug-transparency-corrupt", "footprint-lit"]))
        # forced Apple9: the same captures with the family flag and the API layer
        command, env = self.command("a9-lg-c0-mask")
        self.assertEqual(command, before_capture(legacy("a9-lg-c0-mask"), mask + ["--force-family", "apple9"]))
        self.assertEqual(env, {"MTL_DEBUG_LAYER": "1"})
        self.assertEqual(self.command("a9-lg-c1")[0], before_capture(legacy("a9-lg-c1"), ["--force-family", "apple9"]))
        # the texture-transform case carries its own override files
        self.assertEqual(self.command("lg-tt-c0-mask-edge")[0],
                         before_capture(legacy("lg-tt-c0-mask-edge"), ["--transparency", "off"] + override(f"{CC}-tt-edge")))
        self.assertEqual(self.command("lg-tt-c1-rows-lit")[0],
                         before_capture(legacy("lg-tt-c1-rows-lit"), ["--oit-debug", "rows"] + override(f"{CC}-tt")
                                        + ["--debug-transparency-corrupt", "footprint-lit"]))
        # the layer-stack case: the rig and the lighting edited in place; the lit variant keeps the capture's --shadows rt
        stack_rows = ["--transmission", "raster", "--oit-debug", "rows"] + override(f"{TT}-stack-a")
        lit = self.command("st-rows", TT)[0]
        self.assertEqual(lit, before_capture(in_place(self.expected("st-rows", TT), self.STACK_LIT), stack_rows))
        self.assertEqual(lit[lit.index("--shadows") + 1], "rt")
        self.assertEqual(lit[lit.index("--corpus-rig") + 1], "65,0")
        self.assertEqual(lit.count("--corpus-rig"), 1)
        self.assertEqual(self.command("st-rows-ctl", TT)[0],
                         before_capture(in_place(self.expected("st-rows-ctl", TT), self.STACK_LIT),
                                        stack_rows + ["--debug-transparency-corrupt", "stack-raster"]))
        self.assertEqual(self.command("lg-st-c0-b", TT)[0],
                         before_capture(in_place(self.expected("lg-st-c0-b", TT), self.LEGACY + (("--corpus-rig", "65,0"),)),
                                        ["--transparency", "off"] + override(f"{TT}-stack-b")))
        # the overflow case: the meshlet overflow forced after the folder's own arguments, exit 1 by design
        self.assertEqual(self.command("lg-ovf-c1-rows-notex")[0],
                         before_capture(legacy("lg-ovf-c1-rows-notex"), ["--oit-debug", "rows"] + override(f"{CC}-notex") + self.OVF))
        self.assertEqual({fc.FOLDERS[f]["expect_exit"] for f in fc.column_folders("native", "legacy-ovf")}, {1})
        self.assertEqual({spec["expect_exit"] for name, spec in fc.FOLDERS.items() if not name.startswith("lg-ovf-")}, {0})
        # the column lists
        variant = ["c0", "c1", "c0-mask", "c0-mask-edge", "c1-rows", "c1-rows-notex", "c1-rows-lit"]
        stack = ["c0-a", "c0-b", "rows", "rows-none", "rows-all"]
        self.assertEqual(fc.column_folders("native", "legacy"),
                         [f"lg-{s}" for s in variant] + [f"lg-tt-{s}" for s in variant] + [f"lg-st-{s}" for s in stack])
        self.assertEqual(fc.column_folders("apple9", "legacy"), [f"a9-lg-{s}" for s in variant])
        self.assertEqual(fc.column_folders("native", "stack"), [f"st-{s}" for s in stack] + ["st-rows-ctl"])
        self.assertEqual(fc.column_folders("native", "legacy-ovf"), [f"lg-ovf-{s}" for s in ("c0", "c0-mask", "c0-mask-edge", "c1-rows", "c1-rows-notex")])
        for folder in fc.column_folders("native", "legacy") + fc.column_folders("native", "stack") + fc.column_folders("native", "legacy-ovf"):
            self.assertEqual(self.command(folder, TT if "st-" in folder else CC)[1], {}, folder)
            self.assertTrue(fc.is_diag(folder), folder)
        self.assertTrue(all(fc.is_diag(folder) for folder in fc.column_folders("apple9", "legacy")))
        self.assertEqual(fc.COLUMN_NAMES, {"native": ("c0", "c1", "c1x", "c2", "c3", "c4", "diag", "legacy", "stack", "legacy-ovf", "legacy-vc",
                                                      "legacy-layers"),
                                           "apple9": ("a9", "diag", "legacy", "legacy-vc"), "validate": ("c1", "c2", "c4")})
        for column in ("legacy", "stack", "legacy-ovf", "legacy-vc", "legacy-layers"):
            self.assertNotIn(column, fc.DEFAULT_COLUMNS["native"])  # opt-in, like diag
        self.assertNotIn("legacy-vc", fc.DEFAULT_COLUMNS["apple9"])
        self.assertNotIn("legacy", fc.DEFAULT_COLUMNS["apple9"])
        # the model sets: c0 / c1 / rows over every BLEND model, the alpha folders over the alpha-zero ones
        everything, alpha = list(c.MODELS), [CC, "IridescenceDielectricSpheres", "IridescenceMetallicSpheres"]
        for folder in ("lg-c0", "lg-c1", "lg-c1-rows", "a9-lg-c0", "a9-lg-c1-rows"):
            self.assertEqual(fc.folder_models(folder, everything), list(fc.BLEND_MODELS), folder)
        for folder in ("lg-c0-mask", "lg-c0-mask-edge", "lg-c1-rows-notex", "lg-c1-rows-lit", "a9-lg-c1-rows-lit", "lg-ovf-c0", "lg-ovf-c1-rows"):
            self.assertEqual(fc.folder_models(folder, everything), alpha, folder)
        self.assertEqual(fc.folder_models("lg-c0-mask", everything, failing=[]), alpha)  # no failing filter
        for folder in ("lg-tt-c0", "lg-tt-c1-rows-lit"):
            self.assertEqual(fc.folder_models(folder, everything), [CC], folder)
        for folder in ("lg-st-rows", "st-c0-a", "st-rows-ctl"):
            self.assertEqual(fc.folder_models(folder, everything), [TT], folder)
        # the two ClearCoatTest pixels of G43 (attempt-5 residue: the opaque alpha 2^-12 the blend path cut), reported informationally
        self.assertEqual(fc.LEGACY_TEXELS, ((729, 292), (732, 293)))

    def test_model_sets(self):
        everything = list(c.MODELS)
        nine = [TT, "TransmissionRoughnessTest", "TransmissionThinwallTestGrid", "AttenuationTest", "IORTestGrid", "IridescenceSuzanne",
                "ABeautifulGame", "ToyCar", "AnisotropyBarnLamp"]
        blend = [CC, DT, "IridescenceDielectricSpheres", "IridescenceMetallicSpheres"]
        for folder in ("c2", "c3", "c3-base", "c4", "validate-c2", "validate-c4"):
            self.assertEqual(fc.folder_models(folder, everything), nine, folder)
        for folder in ("c1-repeat", "c1-rows", "c1-async", "c1-transients", "a9-c1", "a9-c1-rows", "validate-c1"):
            self.assertEqual(fc.folder_models(folder, everything), blend, folder)
        self.assertEqual(fc.folder_models("c0", everything), everything)
        self.assertEqual(fc.folder_models("c1", everything), everything)
        self.assertEqual(fc.folder_models("a9-c2", everything), [TT])
        self.assertEqual(fc.folder_models("a9-c0", everything), blend + [TT])
        self.assertEqual(fc.folder_models("diag-c0-mask", blend), [CC, "IridescenceDielectricSpheres", "IridescenceMetallicSpheres"])
        self.assertEqual(fc.folder_models("diag-c1-shadows-off", blend), blend)
        self.assertEqual(fc.folder_models("c0", [CC, SP]), [CC, SP])

    def test_set_flag_replaces_or_appends(self):
        self.assertEqual(fc.set_flag(["--a", "1", "--b", "2"], "--a", "9"), ["--a", "9", "--b", "2"])
        self.assertEqual(fc.set_flag(["--a", "1"], "--b", "2"), ["--a", "1", "--b", "2"])

    def plan(self, *argv):
        code, out, _ = call_main(["--plan", *argv])
        self.assertEqual(code, 0)
        return out.splitlines()

    def test_plan_lines(self):
        lines = self.plan("--columns", "c3", "--only", TT, "--corpus", self.corpus)
        c3 = [line for line in lines if line.startswith(f"PLAN c3 {TT} ")]
        self.assertEqual(len(c3), 1)
        self.assertIn(" --rt off --shadows csm --lighting legacy --gi off --reflections probes --ao off --lighting-denoise off --post ", c3[0])
        self.assertTrue(any(line.startswith(f"PLAN c3-base {TT} ") for line in lines))
        lines = self.plan("--columns", "c1", "--only", TT, "--corpus", self.corpus)
        self.assertIn(" --rt on --shadows rt ", lines[0])
        self.assertNotIn("--rt off", lines[0])

    def test_plan_of_the_diag_column_writes_nothing(self):
        out = pathlib.Path(self.tmp.name).resolve() / "plan-out"
        lines = self.plan("--columns", "diag", "--only", CC, "--only", DT, "--out", out, "--corpus", self.corpus)
        cc = [line for line in lines if f" {CC} " in line and line.startswith("PLAN diag-")]
        dt = [line for line in lines if f" {DT} " in line and line.startswith("PLAN diag-")]
        self.assertEqual(len(cc), 9)
        self.assertEqual(len(dt), 6)
        self.assertIn(f" --material-overrides {out}/diag-overrides/{CC}.json ", cc[4])
        self.assertTrue(cc[4].startswith(f"PLAN diag-c0-mask {CC} "))
        self.assertTrue(cc[6].startswith(f"PLAN diag-c1-joint-off {CC} "))
        for flag in ("--shadows off", "--reflections off", "--lighting-denoise off"):
            self.assertIn(f" {flag} ", cc[6] + " ")
            self.assertIn(f" {flag} ", cc[5] + " ")
        self.assertIn(" --transparency off ", cc[5])
        self.assertNotIn("--transparency off", cc[6])
        self.assertTrue(cc[7].startswith(f"PLAN diag-c0-mask-edge {CC} "))
        self.assertIn(f" --material-overrides {out}/diag-overrides/{CC}-edge.json ", cc[7])
        self.assertIn(" --transparency off ", cc[7])
        self.assertTrue(cc[8].startswith(f"PLAN diag-c1-rows-notex {CC} "))
        self.assertIn(f" --material-overrides {out}/diag-overrides/{CC}-notex.json ", cc[8])
        self.assertIn(" --oit-debug rows ", cc[8])
        self.assertNotIn("--transparency off", cc[8])
        self.assertFalse(any("-edge.json" in line or "-notex.json" in line for line in dt))
        self.assertFalse((out / "diag-overrides").exists())
        self.assertFalse(out.exists())

    def test_plan_prints_the_environment_of_apple9(self):
        lines = self.plan("--family", "apple9", "--only", CC, "--corpus", self.corpus)
        self.assertTrue(any(line.startswith(f"PLAN a9-c0 {CC} env MTL_DEBUG_LAYER=1 ") for line in lines))
        self.assertTrue(any(line.startswith(f"PLAN a9-base-c0 {CC} ") for line in lines))


# --- the alpha-zero override file --------------------------------------------------------------------------------------------------

class AlphaZeroOverrideTest(unittest.TestCase):
    def test_document_and_text(self):
        self.assertEqual(fc.overrides_document(CC), {"schema": "phosphor-material-overrides", "version": 2, "overrides": [
            {"name": "Partial_Coating", "base": {"alphaMode": "mask", "alphaCutoff": 5.960464477539063e-08}}]})
        self.assertEqual(fc.overrides_document("IridescenceMetallicSpheres")["overrides"][0]["name"], "Guides Material")
        text = fc.overrides_text(CC)
        self.assertEqual(json.loads(text), fc.overrides_document(CC))
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(fc.ALPHA_ZERO_CUTOFF, struct.unpack("<e", b"\x01\x00")[0])

    def test_the_alpha_edge_documents(self):
        self.assertEqual(fc.overrides_document(CC, "edge")["overrides"], [{"name": "Partial_Coating", "base": {"alphaMode": "mask", "alphaCutoff": 0.00390625}}])
        self.assertEqual(fc.overrides_document(CC, "notex")["overrides"], [{"name": "Partial_Coating", "base": {"baseColorTexture": None}}])
        self.assertIn('"baseColorTexture": null', fc.overrides_text(CC, "notex"))
        self.assertEqual(fc.ALPHA_EDGE_CUTOFF, 1.0 / 256.0)
        self.assertEqual(fc.override_path("/o", CC, "edge"), pathlib.Path(f"/o/diag-overrides/{CC}-edge.json"))
        self.assertEqual([fc.override_kind(f) for f in ("diag-c0-mask", "a9-diag-c0-mask-edge", "diag-c1-rows-notex", "c1-rows")],
                         ["mask", "edge", "notex", None])
        # a null texture field clears the slot (the reader the notex document relies on)
        reader = (REPO / "src/renderer/material_description_io.cpp").read_text()
        self.assertIn("if (j->is_null()) {\n            ref.index = INVALID_TEXTURE_INDEX;", reader)

    def source_lines(self, relative):
        return (REPO / relative).read_text().splitlines()

    def corpus(self, models=(CC,)):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = pathlib.Path(tmp.name).resolve() / "corpus"
        for model in models:
            (root / model / "glTF").mkdir(parents=True)
            (root / model / "glTF" / f"{model}.gltf").write_text("{}")
        return root

    def test_the_texture_transform_documents(self):
        # G43b review: Partial_Coating's base-colour texture through LEGACY_TT_TRANSFORM, a metallic-roughness slot without a transform
        corpus = self.corpus()
        folder = corpus / CC / "glTF"
        transform = {"offset": [0.25, 0.1], "rotation": 0.5, "scale": [1.5, 0.75]}
        self.assertEqual(fc.LEGACY_TT_TRANSFORM, transform)
        roughness = {"path": str(folder / "PartialCoating.png")}
        alpha = {"path": str(folder / "PartialCoating_Alpha.png"), "transform": transform}
        self.assertEqual(fc.overrides_document(CC, "tt", corpus), {"schema": "phosphor-material-overrides", "version": 2, "overrides": [
            {"name": "Partial_Coating", "base": {"metallicRoughnessTexture": roughness, "baseColorTexture": alpha}}]})
        self.assertEqual(fc.overrides_document(CC, "tt-mask", corpus)["overrides"], [{"name": "Partial_Coating", "base": {
            "alphaMode": "mask", "alphaCutoff": fc.ALPHA_ZERO_CUTOFF, "metallicRoughnessTexture": roughness, "baseColorTexture": alpha}}])
        self.assertEqual(fc.overrides_document(CC, "tt-edge", corpus)["overrides"], [{"name": "Partial_Coating", "base": {
            "alphaMode": "mask", "alphaCutoff": fc.ALPHA_EDGE_CUTOFF, "metallicRoughnessTexture": roughness, "baseColorTexture": alpha}}])
        # notex: the base-colour texture cleared, so no transform at all; the metallic-roughness slot stays
        self.assertEqual(fc.overrides_document(CC, "tt-notex", corpus)["overrides"], [{"name": "Partial_Coating", "base": {
            "baseColorTexture": None, "metallicRoughnessTexture": roughness}}])
        for kind in fc.TT_KINDS:
            base = fc.overrides_document(CC, kind, corpus)["overrides"][0]["base"]
            self.assertNotIn("transform", base["metallicRoughnessTexture"], kind)
            self.assertTrue(pathlib.Path(base["metallicRoughnessTexture"]["path"]).is_absolute(), kind)
            self.assertEqual(json.loads(fc.overrides_text(CC, kind, corpus)), fc.overrides_document(CC, kind, corpus))
        # the document does not alias the module constant
        fc.overrides_document(CC, "tt", corpus)["overrides"][0]["base"]["baseColorTexture"]["transform"]["offset"][0] = 9.0
        self.assertEqual(fc.LEGACY_TT_TRANSFORM, transform)
        self.assertEqual(fc.override_path("/o", CC, "tt-mask"), pathlib.Path(f"/o/diag-overrides/{CC}-tt-mask.json"))
        self.assertEqual([fc.override_kind(f) for f in ("lg-tt-c0", "lg-tt-c0-mask", "lg-tt-c0-mask-edge", "lg-tt-c1-rows-notex", "lg-tt-c1-rows-lit")],
                         ["tt", "tt-mask", "tt-edge", "tt-notex", "tt"])

    def test_the_layer_stack_documents(self):
        corpus = self.corpus((CC, TT))
        stripes = str(corpus / CC / "glTF" / "RoughnessStripes.png")
        document = fc.overrides_document(TT, "stack-a", corpus)
        self.assertEqual(document, {"schema": "phosphor-material-overrides", "version": 2, "overrides": [
            {"name": "GreenMask", "base": {"alphaMode": "mask", "alphaCutoff": 0.13, "baseColorTexture": None,
                                           "baseColor": [0.1499594897031784, 0.83077073097229, 0.19120188057422638, 1.0]},
             "layers": {"mask": {"path": stripes}, "layers": [{"material": "YellowTrans", "maskChannel": "G"},
                                                              {"material": "YellowTransRough", "maskChannel": "B"}]}},
            {"name": "YellowTrans", "base": {"emissive": [1.0, 0.0, 0.0]}},
            {"name": "YellowTransRough", "base": {"baseColor": [0.8468738198280334, 0.8713662624359131, 0.09305903315544128, 0.0],
                                                  "emissive": [1.0, 0.0, 0.0]}}]})
        self.assertTrue(pathlib.Path(stripes).is_absolute())
        b = fc.overrides_document(TT, "stack-b", corpus)["overrides"]
        self.assertEqual([entry["base"]["emissive"] for entry in b[1:]], [[0.0, 0.0, 1.0]] * 2)
        self.assertEqual(b[0], document["overrides"][0])  # only the emission differs between c0-a and c0-b
        none = fc.overrides_document(TT, "stack-none", corpus)["overrides"]
        self.assertEqual(none[0]["base"]["baseColor"][3], 0.0)
        self.assertEqual(none[0]["base"]["alphaCutoff"], fc.STACK_CUTOFF)
        every = fc.overrides_document(TT, "stack-all", corpus)["overrides"]
        self.assertEqual(every[0]["base"]["alphaCutoff"], 2.0 ** -24)
        self.assertEqual(every[0]["base"]["baseColor"][3], 1.0)
        self.assertEqual([entry["base"]["emissive"] for entry in every[1:] + none[1:]], [[1.0, 0.0, 0.0]] * 4)
        self.assertEqual((fc.STACK_RIG, fc.STACK_CUTOFF, fc.STACK_MIN_PIXELS), ("65,0", 0.13, 200))
        self.assertEqual([fc.override_kind(f) for f in ("lg-st-c0-a", "st-c0-b", "st-rows", "st-rows-none", "lg-st-rows-all", "st-rows-ctl")],
                         ["stack-a", "stack-b", "stack-a", "stack-none", "stack-all", "stack-a"])
        self.assertEqual(fc.override_path("/o", TT, "stack-none"), pathlib.Path(f"/o/diag-overrides/{TT}-stack-none.json"))

    def test_the_corpus_kinds_need_the_corpus_folder(self):
        for kind in fc.TT_KINDS:
            with self.assertRaises(fc.CorpusError):
                fc.overrides_document(CC, kind)
        for kind in fc.STACK_KINDS:
            with self.assertRaises(fc.CorpusError):
                fc.overrides_text(TT, kind)
        with self.assertRaises(fc.CorpusError):  # a corpus without ClearCoatTest's glTF
            fc.overrides_document(TT, "stack-a", self.corpus((TT,)))
        self.assertEqual(fc.overrides_text(CC, "edge"), fc.overrides_text(CC, "edge", self.corpus()))  # the plain kinds ignore it

    def test_the_engine_forms_the_override_relies_on(self):
        lines = self.source_lines("src/renderer/material_description_io.cpp")
        self.assertTrue(any("SCHEMA_OVERRIDES" in line and '"' + fc.OVERRIDES_SCHEMA + '"' in line for line in lines))
        self.assertFalse(any('"phosphor-material-overrides-v3"' in line for line in lines))
        versions = [re.search(r"MATERIAL_DESCRIPTION_VERSION = (\d+);", line) for line in self.source_lines("src/renderer/material_description.h")]
        versions = [int(m.group(1)) for m in versions if m]
        self.assertEqual(versions, [fc.OVERRIDES_VERSION])
        self.assertTrue(any("ALPHA_MODE_NAMES" in line and '"mask"' in line for line in lines))
        # G43b review: the keys of the tt and stack documents (texture path and transform, the second slot, emission, the layer stack)
        for key in ('r.get("path")', 'r.get("transform")', 'v.tex("metallicRoughnessTexture"', 'v.arr("emissive"', 'r.get("layers")',
                    'lr.get("material")', 'lr.e("maskChannel"', 'CHANNEL_NAMES[] = {"R", "G", "B", "A"}'):
            self.assertTrue(any(key in line for line in lines), key)
        draw = self.source_lines("shaders/transparency_shading.h")
        self.assertTrue(any("return saturate(alpha) == 0.0f;" in line for line in draw))
        self.assertFalse(any("return saturate(alpha) <= 0.5f;" in line for line in draw))
        forward = self.source_lines("shaders/forward_surface.inc")
        self.assertTrue(any("if (alpha < material.alphaCutoff) discard_fragment();" in line for line in forward))
        self.assertFalse(any("if (a == 0.5f) discard_fragment();" in line for line in forward))


# --- PNG decoding and the pixel tools ----------------------------------------------------------------------------------------------

class PngDecodeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name).resolve()

    @staticmethod
    def pattern(width, height, channels):
        return [bytes((37 * x + 11 * y + 53 * ch) % 256 for x in range(width) for ch in range(channels)) for y in range(height)]

    def write(self, name, data):
        path = self.root / name
        path.write_bytes(data)
        return path

    def test_every_row_filter_decodes_to_the_pattern(self):
        for channels in (4, 3):
            rows = self.pattern(4, 5, channels)
            path = self.write(f"f{channels}.png", encode_png(4, 5, channels, rows, filters=[0, 1, 2, 3, 4]))
            image = fc.decode_png(path)
            self.assertEqual((image.width, image.height, image.channels), (4, 5, channels))
            self.assertEqual(bytes(image.pixels), b"".join(rows))

    def test_split_idat_chunks_decode_the_same(self):
        rows = self.pattern(4, 5, 4)
        whole = fc.decode_png(self.write("whole.png", encode_png(4, 5, 4, rows, filters=[0, 1, 2, 3, 4])))
        split = fc.decode_png(self.write("split.png", encode_png(4, 5, 4, rows, filters=[0, 1, 2, 3, 4], idat_parts=2)))
        self.assertEqual(bytes(whole.pixels), bytes(split.pixels))

    def test_unsupported_formats_raise(self):
        rows = self.pattern(4, 5, 4)
        for name, kwargs in (("depth16", {"bit_depth": 16}), ("palette", {"colour_type": 3}), ("interlaced", {"interlace": 1})):
            path = self.write(f"{name}.png", encode_png(4, 5, 4, rows, **kwargs))
            with self.assertRaises(fc.CorpusError, msg=name):
                fc.decode_png(path)

    def test_pixel_diff_sizes_and_alpha(self):
        write_png(self.root / "a.png", solid((1, 2, 3)), W, H)
        write_png(self.root / "b.png", solid((1, 2, 3), 5, 5), 5, 5)
        with self.assertRaises(fc.CorpusError):
            fc.pixel_diff(fc.decode_png(self.root / "a.png"), fc.decode_png(self.root / "b.png"))
        other = solid((1, 2, 3))
        for i in range(W * H):
            other[i * 4 + 3] = 7
        write_png(self.root / "c.png", other, W, H)
        diff = fc.pixel_diff(fc.decode_png(self.root / "a.png"), fc.decode_png(self.root / "c.png"))
        self.assertEqual(sum(diff), 0)
        self.assertEqual(len(diff), W * H)

    def test_decoding_is_memoised_by_path_mtime_and_size(self):
        path = self.root / "m.png"
        write_png(path, solid((9, 9, 9)), 4, 5)
        first = fc.decode_png(path)
        self.assertIs(fc.decode_png(path), first)
        before = path.stat().st_mtime_ns
        write_png(path, solid((9, 9, 9), 5, 5), 5, 5)
        # A Linux file system stamps a write with a coarse clock (1-4 ms): two rewrites in a row can carry the same mtime_ns and, for a solid
        # colour, the same size, which the memo key cannot tell apart (this failed in the container run of tools/linux_container_check.sh).
        # The test sets the mtime component of the key instead of relying on the clock.
        os.utime(path, ns=(before + 1_000_000_000, before + 1_000_000_000))
        self.assertEqual(fc.decode_png(path).width, 5)

    def test_same_bytes(self):
        write_png(self.root / "a.png", solid((1, 2, 3)))
        write_png(self.root / "b.png", solid((1, 2, 3)))
        write_png(self.root / "c.png", solid((1, 2, 4)))
        self.assertTrue(fc.same_bytes(self.root / "a.png", self.root / "b.png"))
        self.assertFalse(fc.same_bytes(self.root / "a.png", self.root / "c.png"))


class SubsetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name).resolve()
        self.w, self.h = 160, 8
        self.c0 = solid((10, 20, 30), self.w, self.h)
        self.c1 = copy.copy(self.c0)
        box(self.c1, 20, 2, 39, 5, (200, 20, 30), self.w)
        self.rows = solid((0, 0, 0), self.w, self.h)
        box(self.rows, 16, 1, 43, 6, (64, 64, 64), self.w)

    def image(self, name, data):
        write_png(self.root / name, data, self.w, self.h)
        return fc.decode_png(self.root / name)

    def parts(self):
        diff = fc.pixel_diff(self.image("c0.png", self.c0), self.image("c1.png", self.c1))
        return diff, fc.coverage_mask(self.image("rows.png", self.rows))

    def test_the_subset_holds(self):
        diff, mask = self.parts()
        result = fc.subset_test(diff, mask, self.w)
        self.assertEqual((result["diff_pixels"], result["mask_pixels"], result["inside"], result["outside"]), (80, 168, 80, 0))

    def test_the_shifted_mask_control_fails_the_subset(self):
        diff, mask = self.parts()
        shifted = fc.shift_mask(mask, self.w, self.h, 64, 0)
        self.assertEqual(fc.subset_test(diff, shifted, self.w)["outside"], 80)

    def test_a_mask_shifted_out_of_the_image_is_empty(self):
        mask = bytearray(self.w * self.h)
        for y in range(self.h):
            for x in range(140, 160):
                mask[y * self.w + x] = 1
        shifted = fc.shift_mask(mask, self.w, self.h, 64, 0)
        self.assertEqual(fc.subset_test(bytearray(self.w * self.h), shifted, self.w)["mask_pixels"], 0)

    def test_shift_moves_a_pixel(self):
        mask = bytearray(10 * 6)
        mask[1 * 10 + 5] = 1
        shifted = fc.shift_mask(mask, 10, 6, -3, 2)
        self.assertEqual([i for i, v in enumerate(shifted) if v], [3 * 10 + 2])

    def test_an_outside_pixel_is_counted_and_located(self):
        diff, mask = self.parts()
        diff[7 * self.w + 100] = 1
        result = fc.subset_test(diff, mask, self.w)
        self.assertEqual(result["outside"], 1)
        self.assertEqual(result["outside_examples"], [[100, 7]])

    def test_coverage_mask_counts_any_colour_channel(self):
        image = solid((0, 0, 0), 2, 1)
        put(image, 0, 0, (0, 0, 1), 2)
        write_png(self.root / "cov.png", image, 2, 1)
        self.assertEqual(list(fc.coverage_mask(fc.decode_png(self.root / "cov.png"))), [1, 0])


class AttributionTest(unittest.TestCase):
    W, H = 32, 8

    def map_of(self, *regions):
        pixels = bytearray(self.W * self.H)
        for x0, y0, x1, y1 in regions:
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    pixels[y * self.W + x] = 1
        return pixels

    BLOB1, BLOB2 = (2, 1, 3, 2), (20, 5, 20, 6)

    def test_components_in_row_major_order(self):
        found = fc.components(self.map_of(self.BLOB1, self.BLOB2), self.W, self.H)
        self.assertEqual([entry["bbox"] for entry in found], [[2, 1, 3, 2], [20, 5, 20, 6]])
        self.assertEqual([entry["pixels"] for entry in found], [4, 2])

    def test_diagonal_neighbours_join(self):
        found = fc.components(self.map_of((1, 1, 1, 1), (2, 2, 2, 2)), self.W, self.H)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["bbox"], [1, 1, 2, 2])

    def causes(self, **diffs):
        return {name: self.map_of(*regions) for name, regions in diffs.items()}

    def attribute(self, **diffs):
        diff = self.map_of(self.BLOB1, self.BLOB2)
        return [entry["cause"] for entry in fc.attribute(diff, bytearray(self.W * self.H), self.W, self.H, self.causes(**diffs))]

    def test_first_cause_with_no_difference_wins(self):
        self.assertEqual(self.attribute(shadows=[self.BLOB2], reflections=[self.BLOB1]), ["shadows", "reflections"])

    def test_a_component_every_cause_changes_is_unattributed(self):
        self.assertEqual(self.attribute(shadows=[self.BLOB2], reflections=[self.BLOB2]), ["shadows", "unattributed"])

    def test_the_third_cause_attributes_the_rest(self):
        self.assertEqual(self.attribute(shadows=[self.BLOB2], reflections=[self.BLOB2], **{"alpha-zero": [self.BLOB1]}), ["shadows", "alpha-zero"])

    def test_causes_are_tried_in_order(self):
        self.assertEqual(self.attribute(shadows=[self.BLOB2], reflections=[self.BLOB2], **{"alpha-zero": [self.BLOB2]}), ["shadows", "unattributed"])
        self.assertEqual(self.attribute(shadows=[], reflections=[], **{"alpha-zero": []}), ["shadows", "shadows"])

    def found(self, **diffs):
        return fc.attribute(self.map_of(self.BLOB1, self.BLOB2), bytearray(self.W * self.H), self.W, self.H, self.causes(**diffs))

    def test_each_pixel_goes_to_its_own_first_cause(self):
        # G43: BLOB1's top row changes under shadows, its bottom row under reflections: one component, two causes, nothing unattributed
        found = self.found(shadows=[(2, 1, 3, 1)], reflections=[(2, 2, 3, 2)])
        self.assertEqual([(entry["cause"], entry["by_cause"]) for entry in found],
                         [("mixed", {"shadows": 2, "reflections": 2}), ("shadows", {"shadows": 2})])
        self.assertEqual(fc.unattributed_pixels(found), 0)

    def test_a_component_can_be_partly_unattributed(self):
        found = self.found(shadows=[(2, 1, 3, 1)], reflections=[(2, 1, 3, 1)])
        self.assertEqual(found[0]["by_cause"], {"shadows": 2, "unattributed": 2})
        self.assertEqual(found[0]["cause"], "mixed")
        self.assertEqual(fc.unattributed_pixels(found), 2)

    def test_the_joint_cause_is_tried_last(self):
        found = self.found(shadows=[self.BLOB1], reflections=[self.BLOB1], **{"alpha-zero": [self.BLOB1], "joint": [(2, 1, 2, 1)]})
        self.assertEqual(found[0]["by_cause"], {"joint": 3, "unattributed": 1})
        self.assertEqual(list(fc.CAUSES), ["shadows", "reflections", "alpha-zero", "alpha-edge", "joint"])

    def test_the_attribution_line(self):
        entry = {"pixels": 4, "bbox": [2, 1, 3, 2], "cause": "mixed", "by_cause": {"shadows": 3, "unattributed": 1}}
        self.assertEqual(fc.attribution_line(CC, 2, entry), f"ATTRIBUTION {CC} component 2 pixels 4 bbox 2,1,3,2 cause mixed by-cause shadows=3,unattributed=1")

    def test_pixels_inside_the_mask_are_not_components(self):
        diff = self.map_of(self.BLOB1, self.BLOB2)
        mask = self.map_of(self.BLOB1)
        found = fc.attribute(diff, mask, self.W, self.H, self.causes(shadows=[], reflections=[]))
        self.assertEqual([entry["bbox"] for entry in found], [[20, 5, 20, 6]])


# --- capture records ---------------------------------------------------------------------------------------------------------------

class CaptureRecordTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name).resolve()
        self.folder = self.root / "c1" / CC

    def report(self):
        report = make_report(pass_present=True, covered=16, effective="raster", raster=2, overflow=0, caps="apple9", transport="raster")
        report["materials"]["materials"].append({"name": "plain", "features": [], "encodings": []})
        return report

    def test_a_passing_folder(self):
        write_folder(self.folder, report=self.report(), log_extra=GATE_LINE + "\n", misses=3)
        record = fc.capture_record(self.folder)
        self.assertEqual(record["process"], "ok")
        self.assertEqual((record["folder"], record["model"]), ("c1", CC))
        self.assertEqual(record["pipelines"]["archive_misses"], 3)
        self.assertEqual(record["transports"], [["glass", "raster"]])
        self.assertEqual(record["f16_lines"], [GATE_LINE])
        self.assertEqual(record["other_messages"], [])
        self.assertEqual(record["effective_capabilities"], "apple9")
        self.assertEqual(record["meshlets_overflow_frames"], 0)
        self.assertEqual(record["transparency"]["covered_pixels_last"], 16)
        self.assertEqual(record["png_sha256"], sha_of(self.folder / "engine.png"))

    def test_the_pipelines_line_of_the_f15_tests_is_read(self):
        write_folder(self.folder, report=self.report(), log=t15.LOG)
        record = fc.capture_record(self.folder)
        self.assertEqual(record["pipelines"]["archive_misses"], 3)
        self.assertEqual(record["pipelines"]["fallback_draws"], 0)

    def test_an_error_line_lands_in_error_lines(self):
        write_folder(self.folder, report=self.report(), log_extra="[ERROR] [t] /a/src/x.cpp:1: boom\n")
        self.assertEqual(fc.capture_record(self.folder)["error_lines"], ["[ERROR] [t] /a/src/x.cpp:1: boom"])

    def test_a_missing_png_and_a_timeout_fail(self):
        write_folder(self.folder, report=self.report(), png=False)
        self.assertEqual(fc.capture_record(self.folder)["process"], "failed")
        other = self.root / "c1" / "Other"
        write_folder(other, report=self.report(), timed_out=True, exit_code=None)
        record = fc.capture_record(other)
        self.assertEqual((record["process"], record["reason"]), ("failed", "process timeout"))

    def test_a_refused_log_is_refused(self):
        write_folder(self.folder, log=t15.REFUSED, exit_code=1, png=False)
        record = fc.capture_record(self.folder)
        self.assertEqual(record["process"], "refused")
        self.assertIn("KHR_materials_unlit", record["reason"])

    def test_an_overflow_folder_is_ok_with_its_expected_exit_1(self):
        # G43b review: the forced meshlet overflow fails the self-check, so the lg-ovf- captures exit 1 by design
        exit_1 = PIPELINES.format(misses=0, draws=0) + "\nEXIT 1\n"
        folder = self.root / "lg-ovf-c0" / CC
        write_folder(folder, report=self.report(), log=exit_1, exit_code=1)
        self.assertEqual((fc.capture_record(folder)["process"], fc.capture_record(folder)["reason"]), ("ok", None))
        for name, log, code, png in (("exit-0", None, 0, True), ("marker-0", None, 1, True), ("code-0", exit_1, 0, True), ("no-png", exit_1, 1, False)):
            folder = self.root / "lg-ovf-c1-rows" / name
            write_folder(folder, report=self.report(), log=log, exit_code=code, png=png)
            self.assertEqual(fc.capture_record(folder)["process"], "failed", name)
        # every other folder still needs exit 0
        other = self.root / "lg-c0" / CC
        write_folder(other, report=self.report(), log=exit_1, exit_code=1)
        record = fc.capture_record(other)
        self.assertEqual((record["process"], record["reason"]), ("failed", "exit 1, EXIT marker 1; see engine.log"))

    def test_no_command_json_fails(self):
        write_folder(self.folder, report=self.report(), command_json=False)
        record = fc.capture_record(self.folder)
        self.assertEqual((record["process"], record["reason"]), ("failed", "no command.json"))

    def test_run_capture_writes_the_record_files(self):
        folder = self.root / "run" / "c0" / CC
        script = self.root / "fake.py"
        script.write_text("import sys\nprint('EXIT 0')\n")
        record = fc.run_capture([sys.executable, "-I", str(script)], folder, 60, {"MTL_DEBUG_LAYER": "1"})
        self.assertEqual(json.loads((folder / "command.json").read_text())["env"], {"MTL_DEBUG_LAYER": "1"})
        self.assertEqual(record["exit_marker"], 0)
        self.assertEqual(record["process"], "failed")  # the fake renderer writes no capture
        with self.assertRaises(FileExistsError):
            fc.run_capture([sys.executable, "-I", str(script)], folder, 60)


# --- evaluation --------------------------------------------------------------------------------------------------------------------

class EvaluateTest(unittest.TestCase):
    def fixture(self, models=(CC, TT, SP)):
        fx = Fixture(self, models)
        return fx

    def check(self, fx, gate, status, holds=(), code=None, **kwargs):
        got, out, err = fx.evaluate(**kwargs)
        line = line_of(out, f"GATE {gate} ")
        self.assertIsNotNone(line, out + err)
        self.assertTrue(line.startswith(f"GATE {gate} {status}"), line)
        for text in holds:
            self.assertIn(text, line)
        if code is not None:
            self.assertEqual(got, code, out + err)
            self.assertTrue(out.rstrip().splitlines()[-1].endswith(f"(exit {code})"), out)
        return got, out

    def test_every_gate_passes_and_every_control_fails(self):
        fx = self.fixture()
        fx.write()
        code, out, err = fx.evaluate()
        self.assertEqual(code, 0, out + err)
        for gate in ("C0-IDENTITY", "C1-UNCHANGED", "C1-BLEND", "C1-REPEAT", "C1-GRAPH-FLAGS", "C2-C4-TRANSPORT", "C3-IDENTITY", "PATH-CHECKS"):
            self.assertTrue(line_of(out, f"GATE {gate} PASS"), gate + "\n" + out)
        self.assertTrue(line_of(out, "GATE C1-F16-BASELINE NOT_RUN"))
        for control in ("c1-differs", "mask-shifted", "c2-differs-c1", "c4-differs-c3"):
            self.assertTrue(line_of(out, f"CONTROL {control} FAILS"), control + "\n" + out)
        self.assertEqual(out.rstrip().splitlines()[-1], "VERDICT PASS (exit 0)")
        freeze = json.loads((fx.out / "freeze-candidates.json").read_text())
        self.assertEqual(list(freeze), [CC])
        self.assertEqual(freeze[CC], sha_of(fx.out / "c1" / CC / "engine.png"))
        self.assertIn(f"FREEZE_CANDIDATE {CC} {freeze[CC]}", out)
        summary = json.loads((fx.out / "summary-native.json").read_text())
        self.assertEqual((summary["family"], summary["verdict"], summary["exit"]), ("native", "PASS", 0))
        self.assertTrue(summary["captures"])

    def test_c0_identity(self):
        fx = self.fixture()
        put(fx.images[("c0", SP)], 0, 0, (31, 30, 30))
        fx.write()
        self.check(fx, "C0-IDENTITY", "FAIL", [f"{SP}:differs-1px"], code=1)

    def test_c1_blend_subset(self):
        fx = self.fixture()
        put(fx.images[("c1", CC)], 6, 3, (200, 10, 10))
        fx.write()
        self.check(fx, "C1-BLEND", "FAIL", [f"{CC}:outside-1px"], code=1)

    def test_mask_is_not_the_coverage(self):
        fx = self.fixture()
        fx.reports[("c1-rows", CC)]["transparency"]["covered_pixels_last"] = 15
        fx.write()
        self.check(fx, "C1-BLEND", "INVALID", [f"{CC}:mask-not-coverage"], code=3)

    def test_c1_coverage_differs_from_the_rows_capture(self):
        fx = self.fixture()
        fx.reports[("c1", CC)]["transparency"]["covered_pixels_last"] = 15
        fx.write()
        self.check(fx, "C1-BLEND", "INVALID", [f"{CC}:c1-covered-not-rows"], code=3)

    def test_an_unchanged_c1_does_not_discriminate(self):
        fx = self.fixture()
        fx.images[("c1", CC)] = fx.base[CC]
        fx.write()
        got, out = self.check(fx, "C1-BLEND", "PASS", code=3)
        self.assertTrue(line_of(out, "CONTROL c1-differs DOES_NOT_FAIL"))
        self.assertTrue(line_of(out, "CONTROL mask-shifted DOES_NOT_FAIL"))

    def test_c4_equal_to_c3_and_a_wrong_transport(self):
        fx = self.fixture()
        fx.images[("c4", TT)] = fx.images[("c3", TT)]
        fx.write()
        got, out = self.check(fx, "C2-C4-TRANSPORT", "FAIL", [f"{TT}:c4-same-as-c3"], code=1)
        self.assertTrue(line_of(out, "CONTROL c4-differs-c3 DOES_NOT_FAIL"))
        other = self.fixture()
        other.set_transport("c2", TT, "rt")
        other.write()
        self.check(other, "C2-C4-TRANSPORT", "FAIL", [f"{TT}:transport-c2"], code=1)

    def test_routing_is_binding_for_nine_models_and_the_image_difference_for_one(self):
        fx = self.fixture((CC, TT, SP, TOY))
        fx.write()
        got, out = self.check(fx, "C2-C4-TRANSPORT", "PASS", code=0, only=[CC, TT, SP, TOY])
        self.assertIn(f"NOTE C2-C4-DIFFERS {TOY} c2-vs-c1 identical c4-vs-c3 identical", out.splitlines())
        broken = self.fixture((CC, TT, SP, TOY))
        broken.reports[("c2", TOY)]["transparency"]["raster_transport_instances"] = 0
        broken.write()
        self.check(broken, "C2-C4-TRANSPORT", "FAIL", [f"{TOY}:routing-c2"], code=1, only=[CC, TT, SP, TOY])

    def test_repeat_and_graph_flags(self):
        fx = self.fixture()
        other = copy.copy(fx.images[("c1", CC)])
        put(other, 7, 3, (9, 9, 9))
        fx.images[("c1-repeat", CC)] = other
        fx.write()
        self.check(fx, "C1-REPEAT", "FAIL", [f"{CC}:repeat-differs"], code=1)
        fx2 = self.fixture()
        fx2.images[("c1-async", CC)] = other
        fx2.images[("c1-transients", CC)] = other
        fx2.write()
        self.check(fx2, "C1-GRAPH-FLAGS", "FAIL", [f"{CC}:async-differs", f"{CC}:transients-differs"], code=1)

    def test_missing_folder_is_a_capture_failure(self):
        fx = self.fixture()
        fx.skip.add(("c1-rows", CC))
        fx.write()
        code, out, err = fx.evaluate()
        self.assertEqual(code, 6, out + err)
        self.assertEqual(out.rstrip().splitlines()[-1], "VERDICT CAPTURE_FAILED (exit 6)")

    def test_one_model_and_one_column_leave_the_control_unrun(self):
        fx = self.fixture()
        fx.write()
        got, out = self.check(fx, "C0-IDENTITY", "PASS", code=3, columns="c0", only=[SP])
        self.assertTrue(line_of(out, "CONTROL c1-differs NOT_RUN"))
        self.assertTrue(line_of(out, "GATE C1-BLEND NOT_RUN"))

    def test_o7_allocations_and_a_measured_activation(self):
        fx = self.fixture()
        fx.reports[("c1", SP)]["gpu_allocations"] = 1
        fx.write()
        self.check(fx, "PATH-CHECKS", "FAIL", [f"{SP}:c1-allocations"], code=1)
        late = self.fixture()
        late.logs[("c1", CC)] = "TRANSPARENCY-ACTIVATION frame 60 | allocations 0 | measured 1\n"
        late.write()
        self.check(late, "PATH-CHECKS", "FAIL", [f"{CC}:c1-measured-activation"], code=1)
        early = self.fixture()
        early.logs[("c1", CC)] = "TRANSPARENCY-ACTIVATION frame 60 | allocations 0 | measured 0\n"
        early.write()
        self.check(early, "PATH-CHECKS", "PASS")

    def test_path_checks_name_each_failing_check(self):
        fx = self.fixture()
        fx.reports[("c2", TT)]["transparency"]["capped_triangles"] = 1
        fx.reports[("c1", SP)]["meshlets"]["overflow_frames"] = 2
        fx.draws[("c0", SP)] = 1
        fx.misses[("c0", CC)] = 3
        fx.logs[("c0", CC)] = "[ERROR] [t] /a/src/x.cpp:1: boom\n"
        fx.write()
        got, out = self.check(fx, "PATH-CHECKS", "FAIL", [f"{TT}:c2-capped", f"{SP}:c1-overflow", f"{SP}:c0-fallback-draws", f"{CC}:c0-archive-misses",
                                                          f"{CC}:c0-error-lines"], code=1)

    # attribution
    def attribution_fixture(self):
        fx = self.fixture()
        put(fx.images[("c1", CC)], 6, 3, (200, 10, 10))
        fx.enable_diag()
        return fx

    COLUMNS = "c0,c1,c1x,diag"

    def test_shadows_attribute_the_outside_pixel(self):
        fx = self.attribution_fixture()
        shadows = copy.copy(fx.images[("c0", CC)])
        put(shadows, 6, 3, (200, 10, 10))
        fx.images[("diag-c0-shadows-off", CC)] = shadows
        fx.write()
        got, out = self.check(fx, "C1-BLEND", "ATTRIBUTED", code=7, columns=self.COLUMNS, only=[CC])
        self.assertIn(f"ATTRIBUTION {CC} component 0 pixels 1 bbox 6,3,6,3 cause shadows by-cause shadows=1", out.splitlines())
        self.assertTrue((fx.out / "attribution-native.json").is_file())

    def test_reflections_and_alpha_zero_attribute_the_outside_pixel(self):
        fx = self.attribution_fixture()
        reflections = copy.copy(fx.images[("c0", CC)])
        put(reflections, 6, 3, (200, 10, 10))
        fx.images[("diag-c0-reflections-off", CC)] = reflections
        fx.write()
        got, out = self.check(fx, "C1-BLEND", "ATTRIBUTED", code=7, columns=self.COLUMNS, only=[CC])
        self.assertIn(f"ATTRIBUTION {CC} component 0 pixels 1 bbox 6,3,6,3 cause reflections by-cause reflections=1", out.splitlines())
        zero = self.attribution_fixture()
        mask = copy.copy(zero.images[("c0", CC)])
        put(mask, 6, 3, (200, 10, 10))
        zero.images[("diag-c0-mask", CC)] = mask
        zero.write()
        got, out = self.check(zero, "C1-BLEND", "ATTRIBUTED", code=7, columns=self.COLUMNS, only=[CC])
        self.assertIn(f"ATTRIBUTION {CC} component 0 pixels 1 bbox 6,3,6,3 cause alpha-zero by-cause alpha-zero=1", out.splitlines())

    def edge_images(self, fx):
        """The alpha-edge pair explaining the outside pixel 6,3: C0 masked at one code equals C1 there, and 6,3 is blended geometry."""
        edge, geometry = copy.copy(fx.images[("c0", CC)]), copy.copy(fx.images[("c1-rows", CC)])
        put(edge, 0, 0, (12, 10, 10))
        put(edge, 6, 3, (200, 10, 10))
        put(geometry, 0, 0, (64, 64, 64))
        put(geometry, 6, 3, (64, 64, 64))
        return edge, geometry

    def test_alpha_edge_attributes_a_pixel_the_blend_path_cut_and_fails_the_gate(self):
        # G43b (F16.43): with the transparency fragments' derivative footprint aligned to the opaque alpha test the two paths agree
        # at those texels, so alpha-edge stays a cause that must count 0: its pixels are attributed (named) and the model fails.
        fx = self.attribution_fixture()
        edge, geometry = self.edge_images(fx)
        fx.images[("diag-c0-mask-edge", CC)], fx.images[("diag-c1-rows-notex", CC)] = edge, geometry
        fx.reports[("diag-c1-rows-notex", CC)] = make_report(pass_present=True, covered=18)
        fx.write()
        got, out = self.check(fx, "C1-BLEND", "FAIL", [f"{CC}:alpha-edge-1px"], code=1, columns=self.COLUMNS, only=[CC])
        self.assertIn(f"ATTRIBUTION {CC} component 0 pixels 1 bbox 6,3,6,3 cause alpha-edge by-cause alpha-edge=1", out.splitlines())
        # outside the blended geometry the same image comparison explains nothing
        outside = self.attribution_fixture()
        outside.images[("diag-c0-mask-edge", CC)] = edge
        outside.write()
        got, out = self.check(outside, "C1-BLEND", "FAIL", [f"{CC}:unattributed-1px"], code=1, columns=self.COLUMNS, only=[CC])
        self.assertIn(f"ATTRIBUTION {CC} component 0 pixels 1 bbox 6,3,6,3 cause unattributed by-cause unattributed=1", out.splitlines())
        # under the blended geometry, but the opaque path keeps the surface at one code (its alpha is not below 2^-8): unattributed
        kept = self.attribution_fixture()
        kept.images[("diag-c1-rows-notex", CC)] = geometry
        kept.reports[("diag-c1-rows-notex", CC)] = make_report(pass_present=True, covered=18)
        kept.write()
        self.check(kept, "C1-BLEND", "FAIL", [f"{CC}:unattributed-1px"], code=1, columns=self.COLUMNS, only=[CC])
        # alpha-zero is tried before alpha-edge
        both = self.attribution_fixture()
        mask = copy.copy(both.images[("c0", CC)])
        put(mask, 0, 0, (11, 10, 10))
        put(mask, 6, 3, (200, 10, 10))
        both.images[("diag-c0-mask", CC)], both.images[("diag-c0-mask-edge", CC)], both.images[("diag-c1-rows-notex", CC)] = mask, edge, geometry
        both.reports[("diag-c1-rows-notex", CC)] = make_report(pass_present=True, covered=18)
        both.write()
        got, out = self.check(both, "C1-BLEND", "ATTRIBUTED", code=7, columns=self.COLUMNS, only=[CC])
        self.assertIn(f"ATTRIBUTION {CC} component 0 pixels 1 bbox 6,3,6,3 cause alpha-zero by-cause alpha-zero=1", out.splitlines())

    def test_the_joint_pair_attributes_what_no_single_cause_does(self):
        fx = self.attribution_fixture()
        joint = copy.copy(fx.images[("c0", CC)])
        put(joint, 6, 3, (200, 10, 10))
        fx.images[("diag-c0-joint-off", CC)] = joint
        fx.write()
        got, out = self.check(fx, "C1-BLEND", "ATTRIBUTED", code=7, columns=self.COLUMNS, only=[CC])
        self.assertIn(f"ATTRIBUTION {CC} component 0 pixels 1 bbox 6,3,6,3 cause joint by-cause joint=1", out.splitlines())
        self.assertTrue(line_of(out, f"CONTROL attribution-injected FAILS {CC} pixel "), out)

    def test_one_component_with_two_causes_is_attributed_per_pixel(self):
        fx = self.attribution_fixture()
        put(fx.images[("c1", CC)], 7, 3, (200, 10, 10))
        shadows, joint = copy.copy(fx.images[("c0", CC)]), copy.copy(fx.images[("c0", CC)])
        put(shadows, 6, 3, (200, 10, 10))
        put(joint, 7, 3, (200, 10, 10))
        fx.images[("diag-c0-shadows-off", CC)], fx.images[("diag-c0-joint-off", CC)] = shadows, joint
        fx.write()
        got, out = self.check(fx, "C1-BLEND", "ATTRIBUTED", code=7, columns=self.COLUMNS, only=[CC])
        self.assertIn(f"ATTRIBUTION {CC} component 0 pixels 2 bbox 6,3,7,3 cause mixed by-cause shadows=1,joint=1", out.splitlines())
        saved = json.loads((fx.out / "attribution-native.json").read_text())
        self.assertEqual(saved[0]["components"][0]["by_cause"], {"shadows": 1, "joint": 1})
        # the same component with one pixel no cause explains fails, counted per pixel
        partial = self.attribution_fixture()
        put(partial.images[("c1", CC)], 7, 3, (200, 10, 10))
        partial.images[("diag-c0-shadows-off", CC)] = shadows
        partial.write()
        got, out = self.check(partial, "C1-BLEND", "FAIL", [f"{CC}:unattributed-1px"], code=1, columns=self.COLUMNS, only=[CC])
        self.assertIn(f"ATTRIBUTION {CC} component 0 pixels 2 bbox 6,3,7,3 cause mixed by-cause shadows=1,unattributed=1", out.splitlines())
        self.assertTrue(line_of(out, "CONTROL attribution-injected NOT_RUN"), out)

    def test_the_injected_difference_control(self):
        fx = self.attribution_fixture()
        shadows = copy.copy(fx.images[("c0", CC)])
        put(shadows, 6, 3, (200, 10, 10))
        fx.images[("diag-c0-shadows-off", CC)] = shadows
        fx.write()
        before = sha_of(fx.out / "c1" / CC / "engine.png")
        got, out = self.check(fx, "C1-BLEND", "ATTRIBUTED", code=7, columns=self.COLUMNS, only=[CC])
        # the first free pixel 8-adjacent to the outside difference (6,3), row-major: (5,2); the injection stays in memory
        self.assertIn(f"CONTROL attribution-injected FAILS {CC} pixel 5,2: C1 side changed, the gate fails with unattributed-1px", out.splitlines())
        self.assertEqual(sha_of(fx.out / "c1" / CC / "engine.png"), before)
        self.assertEqual(len(json.loads((fx.out / "attribution-native.json").read_text())), 1)
        # a gate that no longer counts unattributed pixels attributes the injected one: the control does not fail, the run is non-discriminating
        with mock.patch.object(fc, "unattributed_pixels", lambda found: 0):
            code, out, err = fx.evaluate(columns=self.COLUMNS, only=[CC])
        self.assertEqual(code, 3, out + err)
        self.assertTrue(line_of(out, f"CONTROL attribution-injected DOES_NOT_FAIL {CC} pixel 5,2: status ATTRIBUTED"), out)

    def test_an_attributed_gate_without_its_control_is_non_discriminating(self):
        fx = self.attribution_fixture()
        shadows = copy.copy(fx.images[("c0", CC)])
        put(shadows, 6, 3, (200, 10, 10))
        fx.images[("diag-c0-shadows-off", CC)] = shadows
        fx.write()
        with mock.patch.object(fc.Evaluation, "attribution_injected", lambda self: ("NOT_RUN", "forced")):
            code, out, err = fx.evaluate(columns=self.COLUMNS, only=[CC])
        self.assertEqual(code, 3, out + err)
        self.assertTrue(line_of(out, "GATE C1-BLEND ATTRIBUTED"), out)

    def test_every_cause_changing_the_pixel_stays_unattributed(self):
        fx = self.attribution_fixture()
        fx.write()
        got, out = self.check(fx, "C1-BLEND", "FAIL", [f"{CC}:unattributed-1px"], code=1, columns=self.COLUMNS, only=[CC])
        self.assertIn(f"ATTRIBUTION {CC} component 0 pixels 1 bbox 6,3,6,3 cause unattributed by-cause unattributed=1", out.splitlines())

    def test_diagnostic_folders_are_judged_by_process_and_fallback_draws_only(self):
        fx = self.attribution_fixture()
        shadows = copy.copy(fx.images[("c0", CC)])
        put(shadows, 6, 3, (200, 10, 10))
        fx.images[("diag-c0-shadows-off", CC)] = shadows
        fx.misses[("diag-c1-shadows-off", CC)] = 3
        fx.write()
        self.check(fx, "PATH-CHECKS", "PASS", columns=self.COLUMNS, only=[CC])
        broken = self.attribution_fixture()
        broken.images[("diag-c0-shadows-off", CC)] = shadows
        broken.draws[("diag-c1-shadows-off", CC)] = 1
        broken.write()
        self.check(broken, "PATH-CHECKS", "FAIL", [f"{CC}:diag-c1-shadows-off-fallback-draws"], columns=self.COLUMNS, only=[CC])

    def test_a_diagnostic_that_does_not_toggle_transparency_is_invalid(self):
        fx = self.attribution_fixture()
        fx.images[("diag-c0-shadows-off", CC)] = fx.images[("c1", CC)]
        fx.write()
        got, out = self.check(fx, "C1-BLEND", "INVALID", [f"{CC}:diag-shadows-not-discriminating"], code=3, columns=self.COLUMNS, only=[CC])
        self.assertIsNone(line_of(out, "ATTRIBUTION "))
        reflections = self.attribution_fixture()
        reflections.reports[("diag-c1-reflections-off", CC)] = make_report(pass_present=True, covered=15)
        reflections.write()
        self.check(reflections, "C1-BLEND", "INVALID", [f"{CC}:diag-reflections-not-discriminating"], code=3, columns=self.COLUMNS, only=[CC])
        masked = self.attribution_fixture()
        masked.images[("diag-c0-mask", CC)] = masked.images[("c0", CC)]
        masked.write()
        self.check(masked, "C1-BLEND", "INVALID", [f"{CC}:diag-alpha-zero-not-discriminating"], code=3, columns=self.COLUMNS, only=[CC])
        # alpha-edge: the masked capture equals c0; the geometry rows: a count that is not the image's, no pixel beyond the real rows, a real
        # row missing, no pass
        rows = masked.images[("c1-rows", CC)]
        lacking = copy.copy(rows)
        put(lacking, 1, 0, (0, 0, 0))
        put(lacking, 0, 0, (64, 64, 64))
        put(lacking, 7, 0, (64, 64, 64))
        for change in ({"images": {"diag-c0-mask-edge": None}}, {"reports": {"diag-c1-rows-notex": make_report(pass_present=True, covered=16)}},
                       {"images": {"diag-c1-rows-notex": rows}, "reports": {"diag-c1-rows-notex": make_report(pass_present=True, covered=16)}},
                       {"images": {"diag-c1-rows-notex": lacking}}, {"reports": {"diag-c1-rows-notex": make_report(covered=17)}}):
            edge = self.attribution_fixture()
            for folder, image in change.get("images", {}).items():
                edge.images[(folder, CC)] = image if image is not None else edge.images[("c0", CC)]
            for folder, report in change.get("reports", {}).items():
                edge.reports[(folder, CC)] = report
            edge.write()
            self.check(edge, "C1-BLEND", "INVALID", [f"{CC}:diag-alpha-edge-not-discriminating"], code=3, columns=self.COLUMNS, only=[CC])
        joint = self.attribution_fixture()
        joint.reports[("diag-c1-joint-off", CC)] = make_report(pass_present=True, covered=15)
        joint.write()
        self.check(joint, "C1-BLEND", "INVALID", [f"{CC}:diag-joint-not-discriminating"], code=3, columns=self.COLUMNS, only=[CC])
        missing = self.attribution_fixture()
        missing.skip.add(("diag-c1-joint-off", CC))
        missing.write()
        self.check(missing, "C1-BLEND", "FAIL", [f"{CC}:outside-1px"], columns=self.COLUMNS, only=[CC])

    # decision D2: the pinned C3-IDENTITY exception
    def exception_fixture(self):
        fx = self.fixture((CC, TT, SP, TOY))
        changed = copy.copy(fx.images[("c3", TOY)])
        put(changed, 1, 1, (61, 60, 60))
        put(changed, 5, 2, (60, 61, 60))
        fx.images[("c3", TOY)] = changed
        fx.images[("c4", TOY)] = copy.copy(changed)
        fx.write()
        return fx

    def pin(self, fx, **change):
        signature = fc.c3_signature(fx.out / "c3" / TOY / "engine.png", fx.out / "c3-base" / TOY / "engine.png")
        signature.update(change)
        return mock.patch.object(fc, "C3_EXCEPTIONS", {TOY: dict(signature, evidence="test")})

    def test_the_pinned_c3_exception_passes_only_its_signature(self):
        fx = self.exception_fixture()
        self.check(fx, "C3-IDENTITY", "FAIL", [f"{TOY}:differs-2px"], code=1, only=[CC, TT, SP, TOY])
        signature = fc.c3_signature(fx.out / "c3" / TOY / "engine.png", fx.out / "c3-base" / TOY / "engine.png")
        self.assertEqual((signature["pixels"], signature["max_delta"]), (2, 1))
        self.assertEqual(signature["indices_sha256"], hashlib.sha256(b"9,21").hexdigest())
        with self.pin(fx):
            got, out = self.check(fx, "C3-IDENTITY", "PASS", [f"pinned exception {TOY} (decision D2)"], only=[CC, TT, SP, TOY])
        self.assertTrue(line_of(out, f"EXCEPTION C3-IDENTITY {TOY} pixels 2 max-delta 1 "), out)
        summary = json.loads((fx.out / "summary-native.json").read_text())
        self.assertEqual(summary["exceptions"][TOY]["pixels"], 2)
        for change in ({"pixels": 3}, {"max_delta": 2}, {"indices_sha256": "0" * 64}, {"c3_sha256": "0" * 64}, {"c3_base_sha256": "0" * 64}):
            with self.pin(fx, **change):
                got, out = self.check(fx, "C3-IDENTITY", "FAIL", [f"{TOY}:differs-2px", f"{TOY}:exception-signature-differs"], code=1,
                                      only=[CC, TT, SP, TOY])
            self.assertIsNone(line_of(out, "EXCEPTION "), change)

    def test_another_difference_of_an_excepted_model_fails(self):
        fx = self.exception_fixture()
        with self.pin(fx):
            put(fx.images[("c3", TOY)], 6, 3, (61, 60, 60))
            fx.images[("c4", TOY)] = copy.copy(fx.images[("c3", TOY)])
            fx.write()
            self.check(fx, "C3-IDENTITY", "FAIL", [f"{TOY}:differs-3px", f"{TOY}:exception-signature-differs"], code=1, only=[CC, TT, SP, TOY])

    def test_the_exception_is_not_needed_when_the_images_agree(self):
        fx = self.fixture((CC, TT, SP, TOY))
        fx.write()
        with mock.patch.object(fc, "C3_EXCEPTIONS", {TOY: {"pixels": 1, "max_delta": 1, "c3_sha256": "", "c3_base_sha256": "", "indices_sha256": "",
                                                          "evidence": "test"}}):
            got, out = self.check(fx, "C3-IDENTITY", "PASS", code=0, only=[CC, TT, SP, TOY])
        self.assertIsNone(line_of(out, "EXCEPTION "))

    # decision D8: the CSM captures of the C3 column are pinned by the sha256 of their at-csm output
    def csm_pin(self, fx, digest=None):
        return mock.patch.object(fc, "C3_CSM_PINS", {TOY: digest or fc.sha256_file(fx.out / "c3" / TOY / "engine.png")})

    def test_a_pinned_csm_capture_passes_only_with_its_sha256(self):
        fx = self.exception_fixture()
        self.check(fx, "C3-IDENTITY", "FAIL", [f"{TOY}:differs-2px"], code=1, only=[CC, TT, SP, TOY])
        with self.csm_pin(fx):
            got, out = self.check(fx, "C3-IDENTITY", "PASS", ["1 CSM captures pinned at the at-csm marker (decision D8)"], only=[CC, TT, SP, TOY])
        self.assertTrue(line_of(out, f"EXCEPTION C3-IDENTITY {TOY} csm-pin "), out)
        summary = json.loads((fx.out / "summary-native.json").read_text())
        self.assertEqual(list(summary["csm_pins"]), [TOY])
        with self.csm_pin(fx, "0" * 64):  # another image than the pinned one: the pin does not cover it
            got, out = self.check(fx, "C3-IDENTITY", "FAIL", [f"{TOY}:differs-2px"], code=1, only=[CC, TT, SP, TOY])
        self.assertIsNone(line_of(out, "EXCEPTION "))

    def test_another_difference_of_a_pinned_csm_model_fails(self):
        fx = self.exception_fixture()
        with self.csm_pin(fx):
            put(fx.images[("c3", TOY)], 6, 3, (61, 60, 60))
            fx.images[("c4", TOY)] = copy.copy(fx.images[("c3", TOY)])
            fx.write()
            self.check(fx, "C3-IDENTITY", "FAIL", [f"{TOY}:differs-3px"], code=1, only=[CC, TT, SP, TOY])

    def test_a_pin_is_not_needed_when_the_images_agree_and_covers_no_other_model(self):
        fx = self.fixture((CC, TT, SP, TOY))
        fx.write()
        with self.csm_pin(fx):
            got, out = self.check(fx, "C3-IDENTITY", "PASS", code=0, only=[CC, TT, SP, TOY])
        self.assertIsNone(line_of(out, "EXCEPTION "))
        fx = self.exception_fixture()
        with mock.patch.object(fc, "C3_CSM_PINS", {SP: fc.sha256_file(fx.out / "c3" / TOY / "engine.png")}):  # pinned model is another one
            self.check(fx, "C3-IDENTITY", "FAIL", [f"{TOY}:differs-2px"], code=1, only=[CC, TT, SP, TOY])

    def test_the_d8_pins_cover_the_nine_c3_models(self):
        self.assertEqual(sorted(fc.C3_CSM_PINS), sorted(fc.TRANSMISSION_MODELS))
        for model, digest in fc.C3_CSM_PINS.items():
            self.assertRegex(digest, r"^[0-9a-f]{64}$", model)
        self.assertEqual(len(set(fc.C3_CSM_PINS.values())), len(fc.C3_CSM_PINS))

    def test_the_d2_signature_is_pinned(self):
        pinned = fc.C3_EXCEPTIONS["TransmissionThinwallTestGrid"]
        self.assertEqual(list(fc.C3_EXCEPTIONS), ["TransmissionThinwallTestGrid"])
        self.assertEqual((pinned["pixels"], pinned["max_delta"]), (299, 1))
        self.assertEqual(sorted(fc.exception_signature("TransmissionThinwallTestGrid")),
                         ["c3_base_sha256", "c3_sha256", "indices_sha256", "max_delta", "pixels"])

    # frozen inputs
    def f16_baseline(self, fx, digest=None, write_list=True):
        folder = fx.fb / "build" / "f16-baseline" / "corpus-f16"
        write_png(folder / CC / "engine.png", fx.images[("c1", CC)])
        if write_list:
            (folder / "freeze-candidates.json").write_text(json.dumps({CC: digest or sha_of(folder / CC / "engine.png")}))
        return folder

    def test_the_f16_baseline_gate(self):
        fx = self.fixture()
        fx.write()
        folder = self.f16_baseline(fx)
        self.check(fx, "C1-F16-BASELINE", "PASS", code=0, extra=["--f16-baseline", folder])

    def test_the_f16_baseline_is_verified_against_its_list(self):
        fx = self.fixture()
        fx.write()
        folder = self.f16_baseline(fx, digest="0" * 64)
        self.assertEqual(fx.evaluate(extra=["--f16-baseline", folder])[0], 2)
        none = self.fixture()
        none.write()
        folder = self.f16_baseline(none, write_list=False)
        self.assertEqual(none.evaluate(extra=["--f16-baseline", folder])[0], 2)

    def test_a_baseline_under_the_manifest_folder_must_match_its_entry(self):
        fx = self.fixture()
        fx.baseline = fx.fb / "build" / "f16-baseline" / "corpus"
        fx.write()
        files = {f"build/f16-baseline/corpus/{m}/engine.png": sha_of(fx.baseline / m / "engine.png") for m in fx.models}
        fx.manifest_files = dict(files)
        fx.write_manifest()
        self.check(fx, "C0-IDENTITY", "PASS", code=0)
        wrong = dict(files)
        wrong[f"build/f16-baseline/corpus/{SP}/engine.png"] = "0" * 64
        fx.manifest_files = wrong
        fx.write_manifest()
        self.assertEqual(fx.evaluate()[0], 2)
        missing = dict(files)
        del missing[f"build/f16-baseline/corpus/{SP}/engine.png"]
        fx.manifest_files = missing
        fx.write_manifest()
        self.assertEqual(fx.evaluate()[0], 2)

    # apple9
    def apple_check(self, fx, gate, status, holds=(), code=None):
        return self.check(fx, gate, status, holds, code=code, family="apple9", columns="a9", only=[CC, TT])

    def test_the_apple9_family_passes(self):
        fx = self.fixture()
        fx.enable_apple9()
        fx.write()
        got, out = self.apple_check(fx, "A9-C0", "PASS", code=0)
        for gate in ("A9-C1-BLEND", "A9-C2", "A9-FAMILY"):
            self.assertTrue(line_of(out, f"GATE {gate} PASS"), gate + "\n" + out)
        self.assertTrue(line_of(out, "CONTROL a9-c1-differs FAILS"))

    def test_apple9_family_checks(self):
        fx = self.fixture()
        fx.enable_apple9()
        fx.reports[("a9-c1", CC)]["hardware"]["effective_capabilities"] = "apple10"
        fx.write()
        self.apple_check(fx, "A9-FAMILY", "FAIL", [f"{CC}:a9-c1-family"], code=1)
        alloc = self.fixture()
        alloc.enable_apple9()
        alloc.reports[("a9-c1", CC)]["gpu_allocations"] = 2
        alloc.write()
        self.apple_check(alloc, "A9-FAMILY", "FAIL", [f"{CC}:a9-c1-allocations"], code=1)

    def test_apple9_c0_against_the_record(self):
        fx = self.fixture()
        fx.enable_apple9()
        fx.write_inputs()  # the record image is written from the unchanged image
        put(fx.images[("a9-c0", CC)], 0, 0, (16, 15, 15))  # the capture then differs from the record by exactly one pixel
        fx.write_captures()
        self.apple_check(fx, "A9-C0", "FAIL", [f"{CC}:differs-1px"], code=1)

    def test_the_record_may_be_missing_when_the_base_binary_capture_holds_the_same_bytes(self):
        fx = self.fixture()
        fx.enable_apple9()
        fx.skip_records.add(TT)
        fx.images[("a9-base-c0", TT)] = fx.images[("a9-c0", TT)]
        fx.reports[("a9-base-c0", TT)] = make_report(caps="apple9")
        fx.write()
        self.apple_check(fx, "A9-C0", "PASS", code=0)
        bare = self.fixture()
        bare.enable_apple9()
        bare.skip_records.add(TT)
        bare.write()
        code, out, err = bare.evaluate(family="apple9", columns="a9", only=[CC, TT])
        self.assertEqual(code, 6, out + err)

    def test_the_device_control_form_fails_the_identity(self):
        fx = self.fixture()
        fx.write()
        fx.baseline = fx.out / "c1"
        code, out, err = fx.evaluate(columns="c0", extra=["--summary", fx.out / "control-summary.json"])
        self.assertEqual(code, 1, out + err)
        self.assertIn(f"{CC}:differs-", line_of(out, "GATE C0-IDENTITY "))
        self.assertTrue((fx.out / "control-summary.json").is_file())

    def test_the_validation_family(self):
        fx = self.fixture()
        fx.write_inputs()
        notices = "Render Command Encoder Set Viewport Validation\nRedundant call to setViewport.\n"
        write_folder(fx.out / "validate-c1" / CC, report=make_report(pass_present=True, covered=16),
                     log_extra=GATE_LINE + "\n" + notices + "Metal Validation Error: injected\n")
        self.check(fx, "VALIDATE-C1", "FAIL", [f"{CC}:validation-failures"], code=1, family="validate", columns="c1", only=[CC])
        clean = self.fixture()
        clean.write_inputs()
        write_folder(clean.out / "validate-c1" / CC, report=make_report(pass_present=True, covered=16), log_extra=GATE_LINE + "\n" + notices)
        self.check(clean, "VALIDATE-C1", "PASS", code=0, family="validate", columns="c1", only=[CC])

    def test_a_validation_capture_that_warns_of_a_missing_transparent_draw_fails(self):
        samples = (TOOLS / "testdata" / "metal_log_samples.txt").read_text().splitlines()
        for words in ("Transparent draw skipped", "Transparent order kernel"):
            with self.subTest(words=words):
                fx = self.fixture()
                fx.write_inputs()
                warning = next(line for line in samples if words in line)
                write_folder(fx.out / "validate-c1" / CC, report=make_report(pass_present=False), log_extra=warning + "\n")
                self.check(fx, "VALIDATE-C1", "FAIL", [f"{CC}:other-messages"], code=1, family="validate", columns="c1", only=[CC])


SURFACE, BACKGROUND, BLENDED, ROW, EMPTY = (90, 90, 90), (10, 10, 10), (120, 60, 60), (165, 165, 165), (0, 0, 0)
ROW2 = (206, 206, 206)  # two occupied rows (fc.ROW_LEVELS)


def lit_pixels(image):
    return sum(1 for i in range(0, len(image), 4) if any(image[i:i + 3]))


class LegacyVariantTest(unittest.TestCase):
    """G43b (F16.43, decision C, review): gate 43's legacy-lighting variants on the 8x4 fixture.  The BLEND surface covers x 1..6 (24 px);
    at TEXELS its opaque alpha is below one 8-bit code (the C0 capture masked at 2^-8 removes it: the discriminating pixels).  On every
    discriminating pixel of the blended geometry the opaque alpha test at 2^-24 and the blend rows must agree; the blend subset test
    attributes the pixels both paths cut to alpha-zero.  The footprint-lit controls (the explicit form forced in legacy) must fail."""
    TEXELS = ((2, 1), (5, 2))

    def setUp(self):
        patcher = mock.patch.object(fc, "LEGACY_TEXELS", self.TEXELS)
        patcher.start()
        self.addCleanup(patcher.stop)

    def captures(self, fx, prefix, model=CC, opaque_kept=False, blend_kept=False, control_kept=True, overflow=0):
        """The folders of `prefix` (those that exist) for one model: the opaque test keeps the discriminating pixels when `opaque_kept`,
        the rows when `blend_kept`, the lit rows when `control_kept`."""
        background = solid(BACKGROUND)
        surface, blended, geometry = copy.copy(background), copy.copy(background), solid(EMPTY)
        box(surface, 1, 0, 6, 3, SURFACE)
        box(blended, 1, 0, 6, 3, BLENDED)
        box(geometry, 1, 0, 6, 3, ROW)
        cut, rows, lit = copy.copy(surface), copy.copy(geometry), copy.copy(geometry)
        for x, y in self.TEXELS:
            put(cut, x, y, BACKGROUND)  # the background behind the cut surface
            if not blend_kept:
                put(rows, x, y, EMPTY)
                put(blended, x, y, BACKGROUND)
            if not control_kept:
                put(lit, x, y, EMPTY)
        images = {"c0": surface, "c1": blended, "c0-mask": surface if opaque_kept else cut, "c0-mask-edge": cut, "c1-rows": rows,
                  "c1-rows-notex": geometry, "c1-rows-lit": lit}
        reports = {"c0": make_report(overflow=overflow), "c1": make_report(pass_present=True, covered=lit_pixels(rows)),
                   "c0-mask": make_report(overflow=overflow), "c0-mask-edge": make_report(overflow=overflow),
                   "c1-rows": make_report(pass_present=True, covered=lit_pixels(rows), overflow=overflow),
                   "c1-rows-notex": make_report(pass_present=True, covered=24, overflow=overflow),
                   "c1-rows-lit": make_report(pass_present=True, covered=lit_pixels(lit))}
        for suffix, image in images.items():
            if f"{prefix}{suffix}" in fc.FOLDERS:
                fx.images[(f"{prefix}{suffix}", model)] = image
                fx.reports[(f"{prefix}{suffix}", model)] = reports[suffix]

    def fixture(self, tt=None, **kwargs):
        """The native legacy column of ClearCoatTest: the lg- folders and the lg-tt- ones (`tt`: other arguments for those)."""
        fx = Fixture(self, (CC,))
        self.captures(fx, "lg-", **kwargs)
        self.captures(fx, "lg-tt-", **(kwargs if tt is None else tt))
        return fx

    def evaluate(self, fx, columns="legacy", family=None):
        fx.write()
        return fx.evaluate(columns=columns, only=[CC], family=family)

    def test_the_cuts_agree_and_the_lit_footprint_controls_fail(self):
        fx = self.fixture()
        code, out, err = self.evaluate(fx)
        lines = out.splitlines()
        self.assertEqual(code, 7, out + err)  # the two pixels both paths cut are attributed to alpha-zero
        self.assertIn("GATE C1-LEGACY-BLEND ATTRIBUTED 1 models, differences attributed", lines)
        self.assertIn(f"ATTRIBUTION {CC} component 0 pixels 1 bbox 2,1,2,1 cause alpha-zero by-cause alpha-zero=1", lines)
        self.assertIn(f"ATTRIBUTION {CC} component 1 pixels 1 bbox 5,2,5,2 cause alpha-zero by-cause alpha-zero=1", lines)
        self.assertIn("GATE C1-LEGACY-FOOTPRINT PASS 1 models", lines)
        self.assertIn(f"LEGACY-FOOTPRINT {CC} lg- discriminating 2 opaque-cut 2 opaque-kept 0 blend-kept-opaque-cut 0 blend-cut-opaque-kept 0 multi-layer 0 multi-layer-undecided 0", lines)
        self.assertIn(f"LEGACY {CC} texel 2,1 opaque cut blend cut", lines)
        self.assertIn(f"LEGACY {CC} texel 5,2 opaque cut blend cut", lines)
        self.assertEqual(len([line for line in lines if line.startswith("LEGACY ")]), 2)  # the texels of the lg- variant only
        self.assertIn("GATE C1-LEGACY-TT ATTRIBUTED 1 models, differences attributed", lines)
        self.assertIn(f"LEGACY-FOOTPRINT {CC} lg-tt- discriminating 2 opaque-cut 2 opaque-kept 0 blend-kept-opaque-cut 0 blend-cut-opaque-kept 0 multi-layer 0 multi-layer-undecided 0", lines)
        self.assertIn("GATE C1-LEGACY-STACK NOT_RUN no selected model", lines)
        for name, prefix in (("legacy-footprint-lit", "lg-"), ("legacy-tt-footprint-lit", "lg-tt-")):
            control = line_of(out, f"CONTROL {name} ")
            self.assertTrue(control.startswith(f"CONTROL {name} FAILS {prefix}c1-rows-lit status FAIL: {CC} FAIL"), control)
            self.assertIn(f"{CC}:blend-kept-opaque-cut-2px", control)
        self.assertTrue(line_of(out, "CONTROL lit-stack-raster NOT_RUN"), out)
        self.assertTrue(line_of(out, "GATE PATH-CHECKS PASS"), out)
        self.assertTrue(line_of(out, "GATE C1-BLEND NOT_RUN"), out)
        # the legacy attribution stays out of the attribution file and of the attribution-injected control
        self.assertFalse((fx.out / "attribution-native.json").exists())
        self.assertTrue(line_of(out, "CONTROL attribution-injected NOT_RUN"), out)

    def test_both_paths_keep_the_discriminating_pixels(self):
        code, out, err = self.evaluate(self.fixture(opaque_kept=True, blend_kept=True, control_kept=False))
        lines = out.splitlines()
        self.assertEqual(code, 0, out + err)
        self.assertIn("GATE C1-LEGACY-BLEND PASS 1 models", lines)
        self.assertIn("GATE C1-LEGACY-FOOTPRINT PASS 1 models", lines)
        self.assertIn("GATE C1-LEGACY-TT PASS 1 models", lines)
        self.assertIn(f"LEGACY-FOOTPRINT {CC} lg- discriminating 2 opaque-cut 0 opaque-kept 2 blend-kept-opaque-cut 0 blend-cut-opaque-kept 0 multi-layer 0 multi-layer-undecided 0", lines)
        self.assertIn(f"LEGACY {CC} texel 2,1 opaque kept blend kept", lines)
        # lit rows that cut what the opaque test keeps fail the control too (both directions are detectable)
        self.assertIn(f"{CC}:blend-cut-opaque-kept-2px", line_of(out, "CONTROL legacy-footprint-lit FAILS "))

    def test_a_control_whose_lit_rows_agree_does_not_fail(self):
        code, out, err = self.evaluate(self.fixture(control_kept=False))
        self.assertEqual(code, 3, out + err)
        self.assertTrue(line_of(out, "CONTROL legacy-footprint-lit DOES_NOT_FAIL lg-c1-rows-lit status PASS"), out)
        self.assertTrue(line_of(out, "CONTROL legacy-tt-footprint-lit DOES_NOT_FAIL"), out)

    def test_a_row_the_opaque_test_cut_fails(self):
        code, out, err = self.evaluate(self.fixture(blend_kept=True))
        self.assertEqual(code, 1, out + err)
        line = line_of(out, "GATE C1-LEGACY-FOOTPRINT ")
        self.assertEqual(line, f"GATE C1-LEGACY-FOOTPRINT FAIL {CC}:blend-kept-opaque-cut-2px")
        self.assertIn(f"LEGACY-FOOTPRINT {CC} lg- discriminating 2 opaque-cut 2 opaque-kept 0 blend-kept-opaque-cut 2 blend-cut-opaque-kept 0 multi-layer 0 multi-layer-undecided 0",
                      out.splitlines())
        self.assertIn(f"LEGACY {CC} texel 2,1 opaque cut blend kept", out.splitlines())

    def test_an_opaque_surface_the_rows_cut_fails(self):
        code, out, err = self.evaluate(self.fixture(opaque_kept=True))
        self.assertEqual(code, 1, out + err)
        line = line_of(out, "GATE C1-LEGACY-FOOTPRINT ")
        self.assertEqual(line, f"GATE C1-LEGACY-FOOTPRINT FAIL {CC}:blend-cut-opaque-kept-2px")
        self.assertIn(f"LEGACY-FOOTPRINT {CC} lg- discriminating 2 opaque-cut 0 opaque-kept 2 blend-kept-opaque-cut 0 blend-cut-opaque-kept 2 multi-layer 0 multi-layer-undecided 0",
                      out.splitlines())

    def test_without_a_discriminating_pixel_the_footprint_is_invalid(self):
        fx = self.fixture()
        for prefix in ("lg-", "lg-tt-"):
            fx.images[(f"{prefix}c0-mask-edge", CC)] = fx.images[(f"{prefix}c0", CC)]  # the edge mask removes nothing
        code, out, err = self.evaluate(fx)
        self.assertEqual(code, 3, out + err)
        self.assertEqual(line_of(out, "GATE C1-LEGACY-FOOTPRINT "), "GATE C1-LEGACY-FOOTPRINT INVALID all:no-discriminating-pixel")
        self.assertIn("all:no-discriminating-pixel", line_of(out, "GATE C1-LEGACY-TT INVALID "))
        self.assertNotIn(f"LEGACY {CC} texel", out)  # informational, only when discriminating
        self.assertTrue(line_of(out, "CONTROL legacy-footprint-lit DOES_NOT_FAIL"), out)

    def test_a_discriminating_pixel_outside_the_blended_geometry_is_not_counted(self):
        fx = self.fixture(blend_kept=True)
        geometry = copy.copy(fx.images[("lg-c1-rows-notex", CC)])
        put(geometry, 5, 2, EMPTY)
        fx.images[("lg-c1-rows-notex", CC)] = geometry
        fx.reports[("lg-c1-rows-notex", CC)] = make_report(pass_present=True, covered=23)
        code, out, err = self.evaluate(fx)
        self.assertEqual(line_of(out, "GATE C1-LEGACY-FOOTPRINT "), f"GATE C1-LEGACY-FOOTPRINT FAIL {CC}:blend-kept-opaque-cut-1px")
        self.assertIn(f"LEGACY-FOOTPRINT {CC} lg- discriminating 1 ", out)

    def test_a_two_layer_pixel_is_judged_by_its_row_count(self):
        # C0 draws the BLEND surfaces opaque, so the masks judge a pixel's front surface.  Over two layers (the notex rows) one row is
        # either layer: undecided, not a mismatch (the G43b final run's 15 ClearCoatTest pixels); two rows keep the front surface too.
        # (round 2: undecided pixels are not discriminating, so the all-undecided case is INVALID)
        for rows_grey, gate, counts in ((ROW, "GATE C1-LEGACY-FOOTPRINT INVALID all:no-discriminating-pixel",
                                         "blend-kept-opaque-cut 0 blend-cut-opaque-kept 0 multi-layer 2 multi-layer-undecided 2"),
                                        (ROW2, f"GATE C1-LEGACY-FOOTPRINT FAIL {CC}:blend-kept-opaque-cut-2px",
                                         "blend-kept-opaque-cut 2 blend-cut-opaque-kept 0 multi-layer 2 multi-layer-undecided 0")):
            fx = self.fixture(blend_kept=True)
            geometry, rows = copy.copy(fx.images[("lg-c1-rows-notex", CC)]), copy.copy(fx.images[("lg-c1-rows", CC)])
            for x, y in self.TEXELS:
                put(geometry, x, y, ROW2)
                put(rows, x, y, rows_grey)
            fx.images[("lg-c1-rows-notex", CC)], fx.images[("lg-c1-rows", CC)] = geometry, rows
            code, out, err = self.evaluate(fx)
            self.assertEqual(line_of(out, "GATE C1-LEGACY-FOOTPRINT "), gate, out + err)
            self.assertIn(f"LEGACY-FOOTPRINT {CC} lg- discriminating 2 opaque-cut 2 opaque-kept 0 {counts}", out.splitlines())

    def test_a_two_layer_pixel_without_a_row_cuts_the_front_surface(self):
        fx = self.fixture(opaque_kept=True)
        geometry = copy.copy(fx.images[("lg-c1-rows-notex", CC)])
        for x, y in self.TEXELS:
            put(geometry, x, y, ROW2)
        fx.images[("lg-c1-rows-notex", CC)] = geometry
        code, out, err = self.evaluate(fx)
        self.assertEqual(line_of(out, "GATE C1-LEGACY-FOOTPRINT "), f"GATE C1-LEGACY-FOOTPRINT FAIL {CC}:blend-cut-opaque-kept-2px", out + err)
        self.assertIn(f"LEGACY-FOOTPRINT {CC} lg- discriminating 2 opaque-cut 0 opaque-kept 2 blend-kept-opaque-cut 0 blend-cut-opaque-kept 2 "
                      "multi-layer 2 multi-layer-undecided 0", out.splitlines())

    def test_row_counts_need_a_known_level_and_no_more_rows_than_layers(self):
        fx = self.fixture(blend_kept=True)
        rows = copy.copy(fx.images[("lg-c1-rows", CC)])
        put(rows, 1, 0, (64, 64, 64))  # not a ROW_LEVELS grey
        put(rows, 2, 1, ROW2)  # two rows over one layer
        fx.images[("lg-c1-rows", CC)] = rows
        code, out, err = self.evaluate(fx)
        line = line_of(out, "GATE C1-LEGACY-FOOTPRINT ")
        self.assertTrue(line.startswith("GATE C1-LEGACY-FOOTPRINT INVALID "), out + err)
        for reason in ("rows-level-unknown", "rows-exceed-layers"):
            self.assertIn(f"{CC}:{reason}", line)
        self.assertEqual(fc.ROW_LEVELS, {165: 1, 206: 2, 223: 3, 232: 4})

    def test_the_footprint_inputs_must_be_consistent(self):
        fx = self.fixture()
        fx.reports[("lg-c1-rows", CC)]["transparency"]["covered_pixels_last"] = 21
        fx.reports[("lg-c0-mask", CC)] = make_report(pass_present=True, covered=1)
        fx.reports[("lg-c1-rows-notex", CC)] = make_report(pass_present=False)
        code, out, err = self.evaluate(fx)
        self.assertEqual(code, 3, out + err)
        line = line_of(out, "GATE C1-LEGACY-FOOTPRINT INVALID ")
        for reason in ("mask-not-coverage", "lg-c0-mask-pass-present", "lg-c1-rows-notex-pass-absent"):
            self.assertIn(f"{CC}:{reason}", line)

    def test_the_blend_gate_fails_an_unattributed_outside_pixel(self):
        fx = self.fixture()
        put(fx.images[("lg-c1", CC)], 0, 0, (200, 10, 10))  # outside the surface, no alpha cause explains it
        code, out, err = self.evaluate(fx)
        self.assertEqual(code, 1, out + err)
        line = line_of(out, "GATE C1-LEGACY-BLEND ")
        self.assertEqual(line, f"GATE C1-LEGACY-BLEND FAIL {CC}:unattributed-1px")
        self.assertIn(f"ATTRIBUTION {CC} component 0 pixels 1 bbox 0,0,0,0 cause unattributed by-cause unattributed=1", out.splitlines())
        self.assertTrue(line_of(out, "GATE C1-LEGACY-FOOTPRINT PASS"), out)

    def test_the_blend_gate_has_no_toggle_causes(self):
        names = fc.legacy_names("lg-")
        self.assertEqual(names, {"c0": "lg-c0", "c1": "lg-c1", "rows": "lg-c1-rows", "diag": "lg-", "toggles": False})
        self.assertEqual(fc.diag_folder_names("native", CC, names), ["lg-c0-mask", "lg-c0-mask-edge", "lg-c1-rows-notex"])
        self.assertEqual(fc.diag_folder_names("apple9", DT, fc.legacy_names("a9-lg-")), [])
        self.assertTrue(fc.blend_names("native")["toggles"])
        self.assertEqual(fc.diag_folder_names("native", CC), fc.diag_folder_names("native", CC, fc.blend_names("native")))

    def test_the_texture_transform_case_combines_both_checks(self):
        code, out, err = self.evaluate(self.fixture(tt={"blend_kept": True}))
        self.assertEqual(code, 1, out + err)
        self.assertTrue(line_of(out, "GATE C1-LEGACY-FOOTPRINT PASS"), out)
        self.assertEqual(line_of(out, "GATE C1-LEGACY-TT "), f"GATE C1-LEGACY-TT FAIL {CC}:blend-kept-opaque-cut-2px")
        fx = self.fixture(tt={"control_kept": False})
        code, out, err = self.evaluate(fx)
        self.assertEqual(code, 3, out + err)
        self.assertTrue(line_of(out, "CONTROL legacy-tt-footprint-lit DOES_NOT_FAIL"), out)
        self.assertTrue(line_of(out, "CONTROL legacy-footprint-lit FAILS"), out)

    def test_a_missing_control_capture_leaves_the_control_unrun(self):
        fx = self.fixture()
        fx.skip.add(("lg-c1-rows-lit", CC))
        code, out, err = self.evaluate(fx)
        self.assertTrue(line_of(out, "CONTROL legacy-footprint-lit NOT_RUN"), out)
        self.assertEqual(code, 6, out + err)  # a planned capture of the column is missing (PATH-CHECKS)

    def test_a_missing_gate_capture_is_a_capture_failure(self):
        fx = self.fixture()
        fx.skip.add(("lg-c1-rows-notex", CC))
        code, out, err = self.evaluate(fx)
        self.assertEqual(code, 6, out + err)
        self.assertTrue(line_of(out, "GATE C1-LEGACY-FOOTPRINT FAIL ClearCoatTest:capture-missing"), out)
        self.assertTrue(line_of(out, "GATE C1-LEGACY-BLEND FAIL ClearCoatTest:capture-missing"), out)  # an alpha-cause folder

    def test_the_legacy_folders_are_judged_like_the_diagnostic_ones(self):
        fx = self.fixture()
        fx.misses[("lg-c1-rows", CC)] = 3  # legacy lighting is outside the harvested archive: misses are not judged
        code, out, err = self.evaluate(fx)
        self.assertEqual(code, 7, out + err)
        broken = self.fixture()
        broken.draws[("lg-tt-c0", CC)] = 1
        code, out, err = self.evaluate(broken)
        self.assertEqual(code, 1, out + err)
        self.assertIn(f"{CC}:lg-tt-c0-fallback-draws", line_of(out, "GATE PATH-CHECKS "))

    def test_the_overflow_variant(self):
        fx = Fixture(self, (CC,))
        self.captures(fx, "lg-ovf-", overflow=1)
        code, out, err = self.evaluate(fx, columns="legacy-ovf")
        self.assertEqual(code, 0, out + err)  # its captures exit 1 by design and are ok
        self.assertIn("GATE C1-LEGACY-OVERFLOW PASS 1 models", out.splitlines())
        self.assertIn(f"LEGACY-FOOTPRINT {CC} lg-ovf- discriminating 2 opaque-cut 2 opaque-kept 0 blend-kept-opaque-cut 0 blend-cut-opaque-kept 0 multi-layer 0 multi-layer-undecided 0",
                      out.splitlines())
        self.assertTrue(line_of(out, "GATE PATH-CHECKS PASS"), out)
        fx = Fixture(self, (CC,))
        self.captures(fx, "lg-ovf-", overflow=1)
        fx.reports[("lg-ovf-c1-rows", CC)]["meshlets"]["overflow_frames"] = 0
        code, out, err = self.evaluate(fx, columns="legacy-ovf")
        self.assertEqual(code, 3, out + err)
        self.assertEqual(line_of(out, "GATE C1-LEGACY-OVERFLOW "), f"GATE C1-LEGACY-OVERFLOW INVALID {CC}:lg-ovf-c1-rows-overflow-not-forced")
        # a mismatch with the overflow forced fails
        fx = Fixture(self, (CC,))
        self.captures(fx, "lg-ovf-", overflow=1, blend_kept=True)
        code, out, err = self.evaluate(fx, columns="legacy-ovf")
        self.assertEqual(code, 1, out + err)
        self.assertEqual(line_of(out, "GATE C1-LEGACY-OVERFLOW "), f"GATE C1-LEGACY-OVERFLOW FAIL {CC}:blend-kept-opaque-cut-2px")
        self.assertNotIn("BOUNDED", out)

    def bounded_fixture(self):
        """lg-ovf- with one mismatch: TEXELS[0] (2,1) kept by the blend rows, cut by the opaque test."""
        fx = Fixture(self, (CC,))
        self.captures(fx, "lg-ovf-", overflow=1, blend_kept=True)
        rows = copy.copy(fx.images[("lg-ovf-c1-rows", CC)])
        put(rows, *self.TEXELS[1], EMPTY)  # one of the two rows the opaque test cut
        fx.images[("lg-ovf-c1-rows", CC)] = rows
        fx.reports[("lg-ovf-c1-rows", CC)]["transparency"]["covered_pixels_last"] -= 1
        return fx

    def test_the_overflow_divergence_is_bounded(self):
        # G43b review item 3, round 2 item 2: the one ClearCoatTest pixel that stays mismatched under the forced overflow (the
        # transparency pass's indexed overflow draw keeps a textured mip-boundary fragment its meshlet twin cuts) is a bounded divergence
        # (ATTRIBUTED) only at that pixel and in that direction; any other pixel, direction or model fails.
        self.assertEqual(fc.LEGACY_OVERFLOW_BOUNDED, {(CC, 741, 240, "blend-kept-opaque-cut")})
        with mock.patch.object(fc, "LEGACY_OVERFLOW_BOUNDED", {(CC, 2, 1, "blend-kept-opaque-cut")}):
            code, out, err = self.evaluate(self.bounded_fixture(), columns="legacy-ovf")
        self.assertEqual(code, 7, out + err)
        self.assertEqual(line_of(out, "GATE C1-LEGACY-OVERFLOW "), "GATE C1-LEGACY-OVERFLOW ATTRIBUTED 1 models, bounded divergence")
        self.assertIn(f"BOUNDED {CC} lg-ovf- 2,1 blend-kept-opaque-cut", out.splitlines())
        for bounded in ({(CC, 5, 2, "blend-kept-opaque-cut")}, {(CC, 2, 1, "blend-cut-opaque-kept")}, {(DT, 2, 1, "blend-kept-opaque-cut")}):
            with mock.patch.object(fc, "LEGACY_OVERFLOW_BOUNDED", bounded):
                code, out, err = self.evaluate(self.bounded_fixture(), columns="legacy-ovf")
            self.assertEqual(line_of(out, "GATE C1-LEGACY-OVERFLOW "), f"GATE C1-LEGACY-OVERFLOW FAIL {CC}:blend-kept-opaque-cut-1px", out + err)
            self.assertNotIn("BOUNDED", out)
        # the bound applies to the overflow gate only: the same pixel fails C1-LEGACY-FOOTPRINT
        fx = self.fixture(blend_kept=True)
        rows = copy.copy(fx.images[("lg-c1-rows", CC)])
        put(rows, *self.TEXELS[1], EMPTY)
        fx.images[("lg-c1-rows", CC)] = rows
        fx.reports[("lg-c1-rows", CC)]["transparency"]["covered_pixels_last"] -= 1
        code, out, err = self.evaluate(fx)
        self.assertEqual(line_of(out, "GATE C1-LEGACY-FOOTPRINT "), f"GATE C1-LEGACY-FOOTPRINT FAIL {CC}:blend-kept-opaque-cut-1px")
        # an INVALID overflow input is never bounded
        fx = Fixture(self, (CC,))
        self.captures(fx, "lg-ovf-", overflow=1, blend_kept=True)
        fx.images[("lg-ovf-c1-rows", CC)] = rows
        fx.reports[("lg-ovf-c1-rows", CC)]["transparency"]["covered_pixels_last"] -= 1
        fx.reports[("lg-ovf-c0", CC)]["meshlets"]["overflow_frames"] = 0
        with mock.patch.object(fc, "LEGACY_OVERFLOW_BOUNDED", {(CC, 2, 1, "blend-kept-opaque-cut")}):
            code, out, err = self.evaluate(fx, columns="legacy-ovf")
        self.assertTrue(line_of(out, "GATE C1-LEGACY-OVERFLOW INVALID "), out + err)

    def test_the_battery_rejects_a_bounded_iridescence_line(self):
        # step 43.run-a7 of the closure fragment: a BOUNDED line on the Iridescence models is rejected, ClearCoatTest's is not
        fragment = pathlib.Path(__file__).resolve().parent.parent / ".scratch/f16/closure-a7/steps/G43.json"
        step = next(s for s in json.loads(fragment.read_text()) if s["id"] == "43.run-a7")
        reject = step["reject_regex"] if isinstance(step["reject_regex"], list) else [step["reject_regex"]]
        rejected = lambda line: any(re.search(rx, line) for rx in reject)  # noqa: E731
        for model in ("IridescenceDielectricSpheres", "IridescenceMetallicSpheres"):
            self.assertTrue(rejected(f"BOUNDED {model} lg-ovf- 741,240 blend-kept-opaque-cut"), model)
        self.assertFalse(rejected(f"BOUNDED {CC} lg-ovf- 741,240 blend-kept-opaque-cut"))
        self.assertTrue(any(re.search(rx, "GATE C1-LEGACY-OVERFLOW ATTRIBUTED 3 models, bounded divergence") for rx in step["expect_regex"]))

    def test_the_apple9_variant(self):
        fx = Fixture(self, (CC,))
        self.captures(fx, "a9-lg-")
        code, out, err = self.evaluate(fx, family="apple9")
        lines = out.splitlines()
        self.assertEqual(code, 7, out + err)
        self.assertIn("GATE A9-LEGACY-BLEND ATTRIBUTED 1 models, differences attributed", lines)
        self.assertIn("GATE A9-LEGACY-FOOTPRINT PASS 1 models", lines)
        self.assertIn(f"LEGACY-FOOTPRINT {CC} a9-lg- discriminating 2 opaque-cut 2 opaque-kept 0 blend-kept-opaque-cut 0 blend-cut-opaque-kept 0 multi-layer 0 multi-layer-undecided 0", lines)
        self.assertTrue(line_of(out, "CONTROL a9-legacy-footprint-lit FAILS a9-lg-c1-rows-lit status FAIL"), out)
        self.assertTrue(line_of(out, "GATE A9-FAMILY PASS"), out)
        self.assertTrue(line_of(out, "GATE A9-C1-BLEND NOT_RUN"), out)
        self.assertFalse((fx.out / "attribution-apple9.json").exists())
        fx = Fixture(self, (CC,))
        self.captures(fx, "a9-lg-", opaque_kept=True)
        code, out, err = self.evaluate(fx, family="apple9")
        self.assertEqual(code, 1, out + err)
        self.assertEqual(line_of(out, "GATE A9-LEGACY-FOOTPRINT "), f"GATE A9-LEGACY-FOOTPRINT FAIL {CC}:blend-cut-opaque-kept-2px")

    def test_the_inputs_of_the_legacy_gates(self):
        fx = Fixture(self, (CC,))
        fx.write_inputs()
        args = fc.build_parser().parse_args([str(a) for a in fx.argv(columns="legacy", only=[CC])])
        fc.prepare(args)
        evaluation = fc.Evaluation(args, "native", {"legacy"})
        alpha = ["lg-c0-mask", "lg-c0-mask-edge", "lg-c1-rows-notex"]
        self.assertEqual(evaluation.inputs("C1-LEGACY-BLEND", [CC]), [(f, CC) for f in ["lg-c0", "lg-c1", "lg-c1-rows"] + alpha])
        self.assertEqual(evaluation.inputs("C1-LEGACY-BLEND", [DT]), [(f, DT) for f in ("lg-c0", "lg-c1", "lg-c1-rows")])
        self.assertEqual(evaluation.inputs("C1-LEGACY-FOOTPRINT", [CC]),
                         [(f, CC) for f in ("lg-c0", "lg-c0-mask", "lg-c0-mask-edge", "lg-c1-rows", "lg-c1-rows-notex")])
        self.assertEqual(evaluation.inputs("C1-LEGACY-TT", [CC]),
                         [(f, CC) for f in ("lg-tt-c0", "lg-tt-c1", "lg-tt-c1-rows", "lg-tt-c0-mask", "lg-tt-c0-mask-edge", "lg-tt-c1-rows-notex")])
        self.assertEqual(evaluation.inputs("C1-LEGACY-OVERFLOW", [CC]),
                         [(f, CC) for f in ("lg-ovf-c0", "lg-ovf-c0-mask", "lg-ovf-c0-mask-edge", "lg-ovf-c1-rows", "lg-ovf-c1-rows-notex")])
        self.assertEqual(evaluation.inputs("C1-LEGACY-STACK", [TT]),
                         [(f, TT) for f in ("lg-st-c0-a", "lg-st-c0-b", "lg-st-rows", "lg-st-rows-none", "lg-st-rows-all")])
        self.assertEqual(evaluation.inputs("C1-LIT-STACK", [TT]), [(f, TT) for f in ("st-c0-a", "st-c0-b", "st-rows", "st-rows-none", "st-rows-all")])
        self.assertEqual(evaluation.inputs("A9-LEGACY-FOOTPRINT", [CC])[3], ("a9-lg-c1-rows", CC))

    def test_the_plan_of_the_legacy_columns(self):
        variant = ("c0", "c1", "c0-mask", "c0-mask-edge", "c1-rows", "c1-rows-notex", "c1-rows-lit")
        self.assertEqual(fc.plan_captures("native", ("legacy",), [CC]), [(f"{p}{s}", CC) for p in ("lg-", "lg-tt-") for s in variant])
        self.assertEqual(fc.plan_captures("native", ("legacy",), [DT]), [(f"lg-{s}", DT) for s in ("c0", "c1", "c1-rows")])
        self.assertEqual(fc.plan_captures("native", ("legacy",), [TT]),
                         [(f"lg-st-{s}", TT) for s in ("c0-a", "c0-b", "rows", "rows-none", "rows-all")])
        self.assertEqual(fc.plan_captures("native", ("legacy", "stack"), [SP]), [])
        self.assertEqual(fc.plan_captures("apple9", ("legacy",), [CC]), [(f"a9-lg-{s}", CC) for s in variant])
        self.assertEqual(fc.plan_captures("native", ("legacy-ovf",), [CC, DT]),
                         [(f"lg-ovf-{s}", CC) for s in ("c0", "c0-mask", "c0-mask-edge", "c1-rows", "c1-rows-notex")])
        self.assertEqual(fc.plan_captures("native", ("stack",), [TT]),
                         [(f"st-{s}", TT) for s in ("c0-a", "c0-b", "rows", "rows-none", "rows-all", "rows-ctl")])

    # --- undecided pixels: pinned, not discriminating, decided on the single-layer twin (round 2 item 1) --------------------------------
    def undecided_fixture(self, both=False, **kwargs):
        """lg- and lg-tt- with TEXELS[0] on two layers and one row (undecided; with `both`, TEXELS[1] too)."""
        fx = self.fixture(**kwargs)
        for prefix in ("lg-", "lg-tt-"):
            geometry, rows = copy.copy(fx.images[(f"{prefix}c1-rows-notex", CC)]), copy.copy(fx.images[(f"{prefix}c1-rows", CC)])
            for x, y in self.TEXELS[:2 if both else 1]:
                put(geometry, x, y, ROW2)
                put(rows, x, y, ROW)
            fx.images[(f"{prefix}c1-rows-notex", CC)], fx.images[(f"{prefix}c1-rows", CC)] = geometry, rows
            for folder in (f"{prefix}c1-rows", f"{prefix}c1"):
                fx.reports[(folder, CC)]["transparency"]["covered_pixels_last"] = lit_pixels(rows)
        return fx

    def test_undecided_pixels_are_pinned(self):
        self.assertEqual(fc.UNDECIDED_LIMITS, {("lg-", CC): 23, ("a9-lg-", CC): 23, ("lg-tt-", CC): 19, ("lg-ovf-", CC): 22})
        for limit, gate in ((0, f"GATE C1-LEGACY-FOOTPRINT FAIL {CC}:multi-layer-undecided-1-above-0"), (1, "GATE C1-LEGACY-FOOTPRINT PASS 1 models")):
            with mock.patch.object(fc, "UNDECIDED_LIMITS", {("lg-", CC): limit, ("lg-tt-", CC): 1}):
                code, out, err = self.evaluate(self.undecided_fixture())
            self.assertEqual(line_of(out, "GATE C1-LEGACY-FOOTPRINT "), gate, out + err)
        # any other (prefix, model) pair allows none
        with mock.patch.object(fc, "UNDECIDED_LIMITS", {("lg-", CC): 1}):
            code, out, err = self.evaluate(self.undecided_fixture())
        self.assertEqual(line_of(out, "GATE C1-LEGACY-TT "), f"GATE C1-LEGACY-TT FAIL {CC}:multi-layer-undecided-1-above-0", out + err)

    def test_undecided_pixels_are_not_discriminating(self):
        with mock.patch.object(fc, "UNDECIDED_LIMITS", {("lg-", CC): 2, ("lg-tt-", CC): 2}):
            code, out, err = self.evaluate(self.undecided_fixture(both=True))
        self.assertEqual(line_of(out, "GATE C1-LEGACY-FOOTPRINT "), "GATE C1-LEGACY-FOOTPRINT INVALID all:no-discriminating-pixel", out + err)

    def layers_fixture(self, twin_layers=1, twin_kept=False):
        """undecided_fixture plus the single-layer twins lg-sl- / lg-sl-tt- (TEXELS[0] on `twin_layers` layers, its row kept when
        `twin_kept`)."""
        fx = self.undecided_fixture()
        for twin in ("lg-sl-", "lg-sl-tt-"):
            self.captures(fx, twin, blend_kept=False)
            geometry, rows = copy.copy(fx.images[(f"{twin}c1-rows-notex", CC)]), copy.copy(fx.images[(f"{twin}c1-rows", CC)])
            put(geometry, *self.TEXELS[0], ROW2 if twin_layers == 2 else ROW)
            if twin_kept or twin_layers == 2:
                put(rows, *self.TEXELS[0], ROW)
            fx.images[(f"{twin}c1-rows-notex", CC)], fx.images[(f"{twin}c1-rows", CC)] = geometry, rows
            fx.reports[(f"{twin}c1-rows", CC)]["transparency"]["covered_pixels_last"] = lit_pixels(rows)
        return fx

    def test_the_single_layer_twin_decides_the_undecided_pixels(self):
        limits = {("lg-", CC): 1, ("lg-tt-", CC): 1}
        with mock.patch.object(fc, "UNDECIDED_LIMITS", limits):
            code, out, err = self.evaluate(self.layers_fixture(), columns="legacy,legacy-layers")
        lines = out.splitlines()
        self.assertEqual(line_of(out, "GATE C1-LEGACY-LAYERS "), "GATE C1-LEGACY-LAYERS PASS 1 models", out + err)
        self.assertIn(f"LAYERS {CC} lg- undecided 1 single-layer-in-lg-sl- 1 matched 1 bounded 0 old-rule-mismatch 1", lines)
        self.assertIn(f"LAYERS {CC} lg-tt- undecided 1 single-layer-in-lg-sl-tt- 1 matched 1 bounded 0 old-rule-mismatch 1", lines)
        self.assertEqual(line_of(out, "CONTROL legacy-layers-plain "),
                         f"CONTROL legacy-layers-plain FAILS {CC} plain as its own twin: status FAIL lg-not-single-layer-1px, lg-tt-not-single-layer-1px")
        # the twin still multi-layer, or its row kept where the opaque test cuts: the gate fails
        for kwargs, reason in (({"twin_layers": 2}, "lg-not-single-layer-1px"), ({"twin_kept": True}, "lg-twin-mismatch-1px")):
            with mock.patch.object(fc, "UNDECIDED_LIMITS", limits):
                code, out, err = self.evaluate(self.layers_fixture(**kwargs), columns="legacy,legacy-layers")
            line = line_of(out, "GATE C1-LEGACY-LAYERS ")
            self.assertTrue(line.startswith("GATE C1-LEGACY-LAYERS FAIL "), out + err)
            self.assertIn(f"{CC}:{reason}", line)
        # without an undecided pixel there is nothing to decide
        with mock.patch.object(fc, "UNDECIDED_LIMITS", limits):
            fx = self.fixture()
            for twin in ("lg-sl-", "lg-sl-tt-"):
                self.captures(fx, twin)
            code, out, err = self.evaluate(fx, columns="legacy,legacy-layers")
        self.assertTrue(line_of(out, "GATE C1-LEGACY-LAYERS INVALID ").endswith(f"{CC}:lg-no-undecided-pixel, {CC}:lg-tt-no-undecided-pixel"), out)

    def test_the_single_layer_twin_bounds_only_the_listed_quad_derivative_pixel(self):
        """Round 2: a twin mismatch listed in LEGACY_LAYERS_BOUNDED (twin, model, pixel, direction) makes the gate ATTRIBUTED with a
        BOUNDED line and decides its undecided pixel as bounded; another pixel, direction or twin fails."""
        self.assertEqual(fc.LEGACY_LAYERS_BOUNDED, {("lg-sl-", CC, 741, 240, "blend-kept-opaque-cut")})
        limits = {("lg-", CC): 1, ("lg-tt-", CC): 1}
        both = {(twin, CC, 2, 1, "blend-kept-opaque-cut") for twin in ("lg-sl-", "lg-sl-tt-")}
        with mock.patch.object(fc, "UNDECIDED_LIMITS", limits), mock.patch.object(fc, "LEGACY_LAYERS_BOUNDED", both):
            code, out, err = self.evaluate(self.layers_fixture(twin_kept=True), columns="legacy,legacy-layers")
        lines = out.splitlines()
        self.assertEqual(line_of(out, "GATE C1-LEGACY-LAYERS "), "GATE C1-LEGACY-LAYERS ATTRIBUTED 1 models, bounded divergence", out + err)
        self.assertIn(f"BOUNDED {CC} lg-sl- 2,1 blend-kept-opaque-cut", lines)
        self.assertIn(f"BOUNDED {CC} lg-sl-tt- 2,1 blend-kept-opaque-cut", lines)
        self.assertIn(f"LAYERS {CC} lg- undecided 1 single-layer-in-lg-sl- 1 matched 0 bounded 1 old-rule-mismatch 1", lines)
        self.assertEqual(code, 7, out + err)
        # another pixel, the other direction, or a twin that is not listed: FAIL
        for bounded, reason in (({(t, CC, 5, 2, "blend-kept-opaque-cut") for t in ("lg-sl-", "lg-sl-tt-")}, "lg-sl-blend-kept-opaque-cut-1px"),
                                ({(t, CC, 2, 1, "blend-cut-opaque-kept") for t in ("lg-sl-", "lg-sl-tt-")}, "lg-sl-blend-kept-opaque-cut-1px"),
                                ({("lg-sl-", CC, 2, 1, "blend-kept-opaque-cut")}, "lg-sl-tt-blend-kept-opaque-cut-1px")):
            with mock.patch.object(fc, "UNDECIDED_LIMITS", limits), mock.patch.object(fc, "LEGACY_LAYERS_BOUNDED", bounded):
                code, out, err = self.evaluate(self.layers_fixture(twin_kept=True), columns="legacy,legacy-layers")
            line = line_of(out, "GATE C1-LEGACY-LAYERS ")
            self.assertTrue(line.startswith("GATE C1-LEGACY-LAYERS FAIL "), out + err)
            self.assertIn(f"{CC}:{reason}", line)
            self.assertEqual(code, 1, out + err)

    def test_the_single_layer_twin_plan_and_document(self):
        variant = ("c0", "c0-mask", "c0-mask-edge", "c1-rows", "c1-rows-notex")
        self.assertEqual(fc.plan_captures("native", ("legacy-layers",), [CC, DT]), [(f"{p}{s}", CC) for p in ("lg-sl-", "lg-sl-tt-") for s in variant])
        command, _ = fc.folder_command("lg-sl-tt-c0-mask", CC, "/o", "/b/phosphor", "/b/base", "/corpus")
        self.assertEqual(command[command.index("--scene") + 1], "/o/twin-scenes/ClearCoatTest-sl.gltf")
        self.assertEqual(command[command.index("--material-overrides") + 1], "/o/diag-overrides/ClearCoatTest-tt-mask.json")
        self.assertEqual(fc.SL_PLATE_Z, 0.05)
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp) / CC / "glTF"
            folder.mkdir(parents=True)
            positions = [(0, 0, 0.0), (1, 0, 0.0), (0, 1, 0.04), (0, 0, 0.5)]  # triangle 0 1 2 on the plate, 0 1 3 above it
            blob = struct.pack("<12f", *[c for p in positions for c in p]) + struct.pack("<6H", 0, 1, 2, 0, 1, 3)
            (folder / "cc.bin").write_bytes(blob)
            document = {"materials": [{"name": "Partial_Coating"}], "buffers": [{"uri": "cc.bin", "byteLength": len(blob)}],
                        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 48}, {"buffer": 0, "byteOffset": 48, "byteLength": 12}],
                        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                                      {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"}],
                        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}]}
            (folder / f"{CC}.gltf").write_text(json.dumps(document))
            files = fc.twin_files(tmp, "sl")
            twin = json.loads(files["ClearCoatTest-sl.gltf"])
            indices = twin["accessors"][twin["meshes"][0]["primitives"][0]["indices"]]
            self.assertEqual((indices["componentType"], indices["count"]), (5123, 3))
            view = twin["bufferViews"][indices["bufferView"]]
            self.assertEqual(struct.unpack_from("<3H", files["ClearCoatTest-sl.bin"], view["byteOffset"]), (0, 1, 3))
            self.assertEqual(twin["accessors"][1], document["accessors"][1])  # the original index accessor stays
            self.assertNotIn("COLOR_0", twin["meshes"][0]["primitives"][0]["attributes"])

    # --- the vertex-colour twin (column legacy-vc) ------------------------------------------------------------------------------------
    ZERO = tuple((1, y) for y in range(H))  # the twin's zero-alpha column: rows in the reference notex, none in the twin's

    def vc_captures(self, fx, prefix="lg-vc-", twin_rows_kept=False, zero=None):
        """The twin's folders: the lg- / a9-lg- captures with the ZERO column cut by the vertex alpha (the opaque masks, the twin's notex
        rows, its lit rows; its rows too unless `twin_rows_kept`, a fragment that ignores COLOR_0) and its reference (the same geometry
        without COLOR_0: rows and notex rows as the plain model's)."""
        self.captures(fx, prefix)
        self.captures(fx, fc.VC_PREFIXES[prefix])
        zero = self.ZERO if zero is None else zero
        for suffix in ("c0-mask", "c0-mask-edge", "c1-rows", "c1-rows-notex", "c1-rows-lit"):
            if suffix == "c1-rows" and twin_rows_kept:
                continue
            key = (f"{prefix}{suffix}", CC)
            image = copy.copy(fx.images[key])
            for x, y in zero:
                put(image, x, y, BACKGROUND if suffix.startswith("c0") else EMPTY)
            fx.images[key] = image
            if suffix.startswith("c1"):
                fx.reports[key]["transparency"]["covered_pixels_last"] = lit_pixels(image)

    def vc_fixture(self, family="native", **kwargs):
        """The legacy column of ClearCoatTest (native: lg- and lg-tt-, apple9: a9-lg-) plus the twin's legacy-vc folders."""
        if family == "native":
            fx = self.fixture()
        else:
            fx = Fixture(self, (CC,))
            self.captures(fx, "a9-lg-")
        self.vc_captures(fx, "lg-vc-" if family == "native" else "a9-lg-vc-", **kwargs)
        return fx

    def test_the_vertex_colour_twin_cuts_agree_and_its_controls_fail(self):
        with mock.patch.object(fc, "VC_MIN_PIXELS", len(self.ZERO)):
            fx = self.vc_fixture()
            code, out, err = self.evaluate(fx, columns="legacy,legacy-vc")
        lines = out.splitlines()
        self.assertEqual(line_of(out, "GATE C1-LEGACY-VC "), "GATE C1-LEGACY-VC PASS 1 models", out + err)
        self.assertIn(f"VC {CC} lg-vc- zero-alpha 4 twin-above-plain 0", lines)
        self.assertIn(f"LEGACY-FOOTPRINT {CC} lg-vc- discriminating 6 opaque-cut 6 opaque-kept 0 blend-kept-opaque-cut 0 blend-cut-opaque-kept 0 "
                      "multi-layer 0 multi-layer-undecided 0", lines)
        control = line_of(out, "CONTROL legacy-vc-footprint-lit ")
        self.assertTrue(control.startswith(f"CONTROL legacy-vc-footprint-lit FAILS lg-vc-c1-rows-lit status FAIL: {CC} FAIL"), control)
        self.assertIn(f"{CC}:blend-kept-opaque-cut-2px", control)
        self.assertEqual(line_of(out, "CONTROL legacy-vc-nocolor "),
                         f"CONTROL legacy-vc-nocolor FAILS {CC} lg-vc- footprint on lg-vc-ref-c1-rows: status FAIL blend-kept-opaque-cut-4px")
        self.assertEqual(code, 7, out + err)  # C1-LEGACY-BLEND attributes the lg- pixels to alpha-zero
        # without the legacy-vc column the gate and its controls do not run
        fx = self.fixture()
        code, out, err = self.evaluate(fx)
        self.assertEqual(line_of(out, "GATE C1-LEGACY-VC "), "GATE C1-LEGACY-VC NOT_RUN columns not judged")
        self.assertEqual(line_of(out, "CONTROL legacy-vc-nocolor "), f"CONTROL legacy-vc-nocolor NOT_RUN needs {CC} in columns legacy and legacy-vc")

    def test_a_twin_fragment_that_ignores_the_vertex_alpha_fails(self):
        with mock.patch.object(fc, "VC_MIN_PIXELS", len(self.ZERO)):
            fx = self.vc_fixture(twin_rows_kept=True)
            code, out, err = self.evaluate(fx, columns="legacy,legacy-vc")
        self.assertEqual(code, 1, out + err)
        self.assertEqual(line_of(out, "GATE C1-LEGACY-VC "), f"GATE C1-LEGACY-VC FAIL {CC}:blend-kept-opaque-cut-4px")

    def test_the_twin_needs_its_zero_region_and_the_plain_geometry(self):
        fx = self.vc_fixture()  # VC_MIN_PIXELS (200) above the 4 zero pixels: the vertex alpha is not exercised
        code, out, err = self.evaluate(fx, columns="legacy,legacy-vc")
        self.assertEqual(line_of(out, "GATE C1-LEGACY-VC "), f"GATE C1-LEGACY-VC INVALID {CC}:few-vc-zero-pixels", out + err)
        self.assertEqual(fc.VC_MIN_PIXELS, 200)
        with mock.patch.object(fc, "VC_MIN_PIXELS", len(self.ZERO)):
            fx = self.vc_fixture()
            notex = copy.copy(fx.images[("lg-vc-c1-rows-notex", CC)])
            put(notex, 3, 0, ROW2)  # two layers where the plain geometry has one
            fx.images[("lg-vc-c1-rows-notex", CC)] = notex
            code, out, err = self.evaluate(fx, columns="legacy,legacy-vc")
        self.assertEqual(line_of(out, "GATE C1-LEGACY-VC "), f"GATE C1-LEGACY-VC INVALID {CC}:vc-twin-above-plain", out + err)
        self.assertIn(f"VC {CC} lg-vc- zero-alpha 4 twin-above-plain 1", out.splitlines())

    def test_the_apple9_vertex_colour_twin(self):
        with mock.patch.object(fc, "VC_MIN_PIXELS", len(self.ZERO)):
            fx = self.vc_fixture(family="apple9")
            code, out, err = self.evaluate(fx, columns="legacy,legacy-vc", family="apple9")
        self.assertEqual(line_of(out, "GATE A9-LEGACY-VC "), "GATE A9-LEGACY-VC PASS 1 models", out + err)
        self.assertTrue(line_of(out, "CONTROL a9-legacy-vc-footprint-lit FAILS a9-lg-vc-c1-rows-lit status FAIL"), out)
        self.assertTrue(line_of(out, "CONTROL a9-legacy-vc-nocolor FAILS"), out)

    def test_the_vertex_colour_twin_plan_inputs_and_command(self):
        variant = ("c0", "c0-mask", "c0-mask-edge", "c1-rows", "c1-rows-notex", "c1-rows-lit", "ref-c1-rows", "ref-c1-rows-notex")
        self.assertEqual(fc.plan_captures("native", ("legacy-vc",), [CC, DT, TT]), [(f"lg-vc-{s}", CC) for s in variant])
        self.assertEqual(fc.plan_captures("apple9", ("legacy-vc",), [CC]), [(f"a9-lg-vc-{s}", CC) for s in variant])
        self.assertEqual(fc.VC_PREFIXES, {"lg-vc-": "lg-vc-ref-", "a9-lg-vc-": "a9-lg-vc-ref-"})
        reference, _ = fc.folder_command("a9-lg-vc-ref-c1-rows-notex", CC, "/o", "/b/phosphor", "/b/base", "/corpus")
        self.assertEqual(reference[reference.index("--scene") + 1], "/o/twin-scenes/ClearCoatTest-sl.gltf")  # no COLOR_0, no plate
        self.assertEqual(reference[reference.index("--force-family") + 1], "apple9")
        self.assertEqual(reference[reference.index("--material-overrides") + 1], "/o/diag-overrides/ClearCoatTest-notex.json")
        self.assertEqual(fc.plan_captures("native", ("legacy",), [CC])[-1], ("lg-tt-c1-rows-lit", CC))  # the legacy column is unchanged
        command, env = fc.folder_command("a9-lg-vc-c0-mask", CC, "/o", "/b/phosphor", "/b/base", "/corpus")
        self.assertEqual(command[command.index("--scene") + 1], "/o/twin-scenes/ClearCoatTest-vc.gltf")
        self.assertEqual(command[command.index("--force-family") + 1], "apple9")
        self.assertEqual(command[command.index("--lighting") + 1], "legacy")
        self.assertEqual(command[command.index("--material-overrides") + 1], "/o/diag-overrides/ClearCoatTest.json")
        plain, _ = fc.folder_command("lg-c0", CC, "/o", "/b/phosphor", "/b/base", "/corpus")
        self.assertNotIn("vc-scene", " ".join(plain))
        fx = Fixture(self, (CC,))
        fx.write_inputs()
        args = fc.build_parser().parse_args([str(a) for a in fx.argv(columns="legacy,legacy-vc", only=[CC])])
        fc.prepare(args)
        evaluation = fc.Evaluation(args, "native", {"legacy", "legacy-vc"})
        self.assertEqual(evaluation.inputs("C1-LEGACY-VC", [CC]),
                         [(f, CC) for f in ("lg-vc-c0", "lg-vc-c0-mask", "lg-vc-c0-mask-edge", "lg-vc-c1-rows", "lg-vc-c1-rows-notex",
                                            "lg-vc-ref-c1-rows-notex")])

    def test_the_vertex_colour_twin_document(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp) / CC / "glTF"
            folder.mkdir(parents=True)
            # four vertices of the shared POSITION accessor, interleaved (stride 16: position + one float); triangle 0 1 2 is the plate
            # (z below SL_PLATE_Z), 0 1 3 stays; y 0.5 and 0.0 lie above VC_ZERO_Y (alpha 0), -0.5 below (alpha 1)
            vertices = ((0.0, 0.5, 0.0), (1.0, -0.5, 0.0), (0.0, -0.5, 0.04), (0.0, 0.0, 0.5))
            blob = struct.pack("<16f", *[c for v in vertices for c in (*v, 9.0)]) + struct.pack("<6H", 0, 1, 2, 0, 1, 3)
            (folder / "cc.bin").write_bytes(blob)
            (folder / "alpha.png").write_bytes(b"png bytes")
            document = {"materials": [{"name": "Simple_Base"}, {"name": "Partial_Coating"}], "images": [{"uri": "alpha.png"}],
                        "buffers": [{"uri": "cc.bin", "byteLength": len(blob)}],
                        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 64, "byteStride": 16},
                                        {"buffer": 0, "byteOffset": 64, "byteLength": 12}],
                        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                                      {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"}],
                        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]},
                                   {"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 1}]}]}
            (folder / f"{CC}.gltf").write_text(json.dumps(document))
            files = fc.vc_twin_files(tmp)
            self.assertEqual(sorted(files), ["ClearCoatTest-vc.bin", "ClearCoatTest-vc.gltf", "alpha.png"])
            self.assertEqual(files["alpha.png"], b"png bytes")
            twin = json.loads(files["ClearCoatTest-vc.gltf"])
            self.assertNotIn("COLOR_0", twin["meshes"][0]["primitives"][0]["attributes"])
            colour = twin["accessors"][twin["meshes"][1]["primitives"][0]["attributes"]["COLOR_0"]]
            self.assertEqual((colour["componentType"], colour["type"], colour["count"]), (5126, "VEC4", 4))
            view = twin["bufferViews"][colour["bufferView"]]
            data = files["ClearCoatTest-vc.bin"]
            self.assertEqual(data[:len(blob)], blob)
            self.assertEqual(twin["buffers"], [{"byteLength": len(data), "uri": "ClearCoatTest-vc.bin"}])
            self.assertEqual(struct.unpack_from("<16f", data, view["byteOffset"]),
                             (1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0))
            self.assertEqual(fc.VC_ZERO_Y, -0.2)
            indices = twin["accessors"][twin["meshes"][1]["primitives"][0]["indices"]]  # the plate removed, as in the sl twin
            self.assertEqual((indices["componentType"], indices["count"]), (5123, 3))
            self.assertEqual(struct.unpack_from("<3H", data, twin["bufferViews"][indices["bufferView"]]["byteOffset"]), (0, 1, 3))
            self.assertEqual(twin["accessors"][1], document["accessors"][1])  # the original index accessor stays
            sl = fc.twin_files(tmp, "sl")  # the reference: the same index data, no COLOR_0
            self.assertNotIn("COLOR_0", json.loads(sl["ClearCoatTest-sl.gltf"])["meshes"][1]["primitives"][0]["attributes"])
            self.assertEqual(sl["ClearCoatTest-sl.bin"], data[:len(sl["ClearCoatTest-sl.bin"])])
            document["materials"][1]["name"] = "Other"
            (folder / f"{CC}.gltf").write_text(json.dumps(document))
            with self.assertRaises(fc.CorpusError):
                fc.vc_twin_files(tmp)


class StackTest(unittest.TestCase):
    """G43b review: the layer-stack check of TransmissionTest on the 8x4 fixture.  Other routed fragments at x 7 (the rows-none capture)
    leave a domain of 28 px; the stack's footprint (rows-all) is x 0..5, the rows cut at the stack cutoff keep x 0..2, and the two marked C0
    captures differ (the layers' emission) exactly there."""

    def setUp(self):
        patcher = mock.patch.object(fc, "STACK_MIN_PIXELS", 2)
        patcher.start()
        self.addCleanup(patcher.stop)

    def captures(self, fx, prefix, kept=((0, 2),), opaque=((0, 2),), footprint=((0, 5),), ctl=((0, 3),)):
        """x ranges per row set: `kept` the rows, `opaque` where c0-a and c0-b differ, `footprint` rows-all, `ctl` st-rows-ctl."""
        def rows_of(ranges):
            image = solid(EMPTY)
            box(image, 7, 0, 7, 3, ROW)  # the other routed fragments
            for x0, x1 in ranges:
                box(image, x0, 0, x1, 3, ROW)
            return image
        a, b = solid((40, 40, 40)), solid((40, 40, 40))
        box(a, 7, 0, 7, 3, (50, 50, 50))
        box(b, 7, 0, 7, 3, (50, 50, 50))
        for x0, x1 in opaque:
            box(a, x0, 0, x1, 3, (200, 0, 0))
            box(b, x0, 0, x1, 3, (0, 0, 200))
        images = {"c0-a": a, "c0-b": b, "rows": rows_of(kept), "rows-none": rows_of(()), "rows-all": rows_of(footprint), "rows-ctl": rows_of(ctl)}
        for suffix, image in images.items():
            if f"{prefix}{suffix}" in fc.FOLDERS:
                fx.images[(f"{prefix}{suffix}", TT)] = image
                fx.reports[(f"{prefix}{suffix}", TT)] = make_report() if suffix.startswith("c0") else make_report(pass_present=True, covered=lit_pixels(image))

    def evaluate(self, fx, columns="stack"):
        fx.write()
        return fx.evaluate(columns=columns, only=[TT])

    def fixture(self, prefix="st-", **kwargs):
        fx = Fixture(self, (TT,))
        self.captures(fx, prefix, **kwargs)
        return fx

    def test_the_stack_cut_agrees_and_the_raster_control_fails(self):
        code, out, err = self.evaluate(self.fixture())
        self.assertEqual(code, 0, out + err)
        self.assertIn("GATE C1-LIT-STACK PASS 1 models", out.splitlines())
        self.assertIn("STACK st- st-rows domain 28 footprint 24 opaque-kept 12 blend-kept 12 blend-kept-opaque-cut 0 blend-cut-opaque-kept 0",
                      out.splitlines())
        self.assertEqual(line_of(out, "CONTROL lit-stack-raster "),
                         f"CONTROL lit-stack-raster FAILS {TT} with the raster stack alpha forced: status FAIL blend-kept-opaque-cut-4px")
        self.assertTrue(line_of(out, "GATE PATH-CHECKS PASS"), out)

    def test_a_row_the_opaque_test_cut_fails(self):
        fx = self.fixture()
        put(fx.images[("st-rows", TT)], 3, 0, ROW)
        fx.reports[("st-rows", TT)] = make_report(pass_present=True, covered=17)
        code, out, err = self.evaluate(fx)
        self.assertEqual(code, 1, out + err)
        self.assertEqual(line_of(out, "GATE C1-LIT-STACK "), f"GATE C1-LIT-STACK FAIL {TT}:blend-kept-opaque-cut-1px")

    def test_an_opaque_stack_pixel_the_rows_cut_fails(self):
        fx = self.fixture()
        put(fx.images[("st-c0-b", TT)], 4, 1, (0, 0, 200))
        code, out, err = self.evaluate(fx)
        self.assertEqual(code, 1, out + err)
        self.assertEqual(line_of(out, "GATE C1-LIT-STACK "), f"GATE C1-LIT-STACK FAIL {TT}:blend-cut-opaque-kept-1px")
        self.assertIn("STACK st- st-rows domain 28 footprint 24 opaque-kept 13 blend-kept 12 blend-kept-opaque-cut 0 blend-cut-opaque-kept 1",
                      out.splitlines())

    def test_a_stack_whose_cutoff_cuts_nothing_is_invalid(self):
        code, out, err = self.evaluate(self.fixture(footprint=((0, 2),)))
        self.assertEqual(code, 3, out + err)
        self.assertEqual(line_of(out, "GATE C1-LIT-STACK "), f"GATE C1-LIT-STACK INVALID {TT}:few-cut-pixels")
        with mock.patch.object(fc, "STACK_MIN_PIXELS", 13):
            code, out, err = self.evaluate(self.fixture())
        self.assertEqual(line_of(out, "GATE C1-LIT-STACK "), f"GATE C1-LIT-STACK INVALID {TT}:few-kept-pixels, {TT}:few-cut-pixels")

    def test_the_stack_inputs_must_be_consistent(self):
        fx = self.fixture(kept=((0, 2), (6, 6)), opaque=((0, 2), (6, 6)))  # a kept pixel outside the footprint
        fx.reports[("st-c0-a", TT)] = make_report(pass_present=True, covered=1)
        fx.reports[("st-rows-all", TT)] = make_report(pass_present=False)
        code, out, err = self.evaluate(fx)
        self.assertEqual(code, 3, out + err)
        line = line_of(out, "GATE C1-LIT-STACK INVALID ")
        for reason in ("st-c0-a-pass-present", "st-rows-all-pass-absent", "kept-outside-footprint"):
            self.assertIn(f"{TT}:{reason}", line)

    def test_a_control_capture_that_agrees_does_not_fail(self):
        code, out, err = self.evaluate(self.fixture(ctl=((0, 2),)))
        self.assertEqual(code, 3, out + err)
        self.assertTrue(line_of(out, "CONTROL lit-stack-raster DOES_NOT_FAIL"), out)
        fx = self.fixture()
        fx.skip.add(("st-rows-ctl", TT))
        code, out, err = self.evaluate(fx)
        self.assertEqual(code, 6, out + err)
        self.assertTrue(line_of(out, "CONTROL lit-stack-raster NOT_RUN"), out)

    def test_the_legacy_stack(self):
        code, out, err = self.evaluate(self.fixture("lg-st-"), columns="legacy")
        self.assertEqual(code, 0, out + err)  # no control: the cut is the legacy form's own
        self.assertIn("GATE C1-LEGACY-STACK PASS 1 models", out.splitlines())
        self.assertIn("STACK lg-st- lg-st-rows domain 28 footprint 24 opaque-kept 12 blend-kept 12 blend-kept-opaque-cut 0 blend-cut-opaque-kept 0",
                      out.splitlines())
        for gate in ("C1-LEGACY-BLEND", "C1-LEGACY-FOOTPRINT", "C1-LEGACY-TT"):
            self.assertTrue(line_of(out, f"GATE {gate} NOT_RUN no selected model"), out)
        fx = self.fixture("lg-st-")
        put(fx.images[("lg-st-c0-b", TT)], 4, 1, (0, 0, 200))
        code, out, err = self.evaluate(fx, columns="legacy")
        self.assertEqual(line_of(out, "GATE C1-LEGACY-STACK "), f"GATE C1-LEGACY-STACK FAIL {TT}:blend-cut-opaque-kept-1px")


# --- orchestration of the runs -----------------------------------------------------------------------------------------------------

class RunOrchestrationTest(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture(self)
        self.fx.enable_apple9()
        self.calls = []

        def fake_run_capture(command, folder, timeout, env_extra=None):
            self.calls.append((folder.parent.name, folder.name, list(command), dict(env_extra or {}), timeout))
            write_folder(folder, solid((1, 2, 3)), make_report())
            return fc.capture_record(folder)

        for target, replacement in ((fc, ("run_capture", fake_run_capture)), (fc, ("PAUSE_SECONDS", 0)),
                                    (fc.gpu_lock, ("running_gpu_processes", lambda: []))):
            patcher = mock.patch.object(target, replacement[0], replacement[1])
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.dict(os.environ, {"F16_GPU_LOCK_FILE": str(self.fx.root / "gpu.lock")})
        patcher.start()
        self.addCleanup(patcher.stop)

    def argv(self, mode, columns=None, only=(CC, SP), extra=()):
        argv = [mode, "--corpus", self.fx.corpus, "--binary", self.fx.binary, "--base-binary", self.fx.base_binary, "--out", self.fx.out,
                "--baseline", self.fx.baseline, "--apple9-baseline", self.fx.apple9, "--manifest", self.fx.manifest]
        if columns:
            argv += ["--columns", columns]
        for m in only:
            argv += ["--only", m]
        return argv + list(extra)

    def folders(self):
        return [(folder, model) for folder, model, *_ in self.calls]

    def test_native_run_is_folder_major_in_corpus_order(self):
        self.fx.write_inputs()
        code, out, err = call_main(self.argv("--run", "c0,c1"))
        self.assertEqual(self.folders(), [("c0", CC), ("c0", SP), ("c1", CC), ("c1", SP)], out + err)
        self.assertEqual({tuple(sorted(call[3].items())) for call in self.calls}, {()})
        self.assertEqual({call[4] for call in self.calls}, {120})
        self.assertTrue((self.fx.out / "summary-native.json").is_file())
        self.assertIn(code, (0, 1, 3, 7))

    def test_apple9_run_with_the_record_present(self):
        self.fx.write_inputs()
        call_main(self.argv("--apple9", only=(CC,)))
        self.assertEqual(self.folders(), [("a9-c0", CC), ("a9-c1", CC), ("a9-c1-rows", CC)])
        self.assertEqual({tuple(call[3].items()) for call in self.calls}, {(("MTL_DEBUG_LAYER", "1"),)})

    def test_apple9_run_with_the_record_missing_adds_the_base_binary_capture(self):
        self.fx.skip_records.add(CC)
        self.fx.write_inputs()
        code, out, err = call_main(self.argv("--apple9", only=(CC,)))
        self.assertEqual(self.folders(), [("a9-c0", CC), ("a9-c1", CC), ("a9-c1-rows", CC), ("a9-base-c0", CC)], out + err)
        base = self.calls[-1]
        self.assertEqual(base[2][0], str(self.fx.base_binary))
        self.assertEqual(base[2][-1], "apple9")

    def test_validate_run(self):
        self.fx.write_inputs()
        call_main(self.argv("--validate", "c2", only=(TT,)))
        self.assertEqual(self.folders(), [("validate-c2", TT)])
        self.assertEqual(self.calls[0][3], c.VALIDATION_ENV)
        self.assertEqual(self.calls[0][2][-1], "--no-pipeline-archive")
        self.assertEqual(self.calls[0][4], 600)
        self.calls.clear()
        shutil.rmtree(self.fx.out)
        call_main(self.argv("--validate", "c2", only=(TT,), extra=["--timeout", "900"]))
        self.assertEqual(self.calls[0][4], 900)

    def test_diag_run_writes_the_override_file_and_orders_the_folders(self):
        put(self.fx.images[("c1", CC)], 6, 3, (200, 10, 10))
        self.fx.write_inputs()
        self.fx.write_captures(folders=("c0", "c1", "c1-repeat", "c1-rows", "c1-async", "c1-transients"), models=(CC,))
        call_main(self.argv("--run", "diag", only=(CC,)))
        self.assertEqual([f for f, _ in self.folders()], ["diag-c0-shadows-off", "diag-c1-shadows-off", "diag-c0-reflections-off",
                                                          "diag-c1-reflections-off", "diag-c0-mask", "diag-c0-joint-off", "diag-c1-joint-off",
                                                          "diag-c0-mask-edge", "diag-c1-rows-notex"])
        path = self.fx.out / "diag-overrides" / f"{CC}.json"
        self.assertEqual(path.read_text(), fc.overrides_text(CC))
        self.assertEqual(json.loads(path.read_text()), {"schema": "phosphor-material-overrides", "version": 2, "overrides": [
            {"name": "Partial_Coating", "base": {"alphaMode": "mask", "alphaCutoff": 5.960464477539063e-08}}]})
        for kind in ("edge", "notex"):
            self.assertEqual((self.fx.out / "diag-overrides" / f"{CC}-{kind}.json").read_text(), fc.overrides_text(CC, kind))
        self.assertEqual(sorted(p.name for p in (self.fx.out / "diag-overrides").iterdir()), [f"{CC}-edge.json", f"{CC}-notex.json", f"{CC}.json"])

    def test_legacy_and_stack_runs_write_the_texture_overrides(self):
        # G43b review: the tt and stack override files name absolute corpus textures (ClearCoatTest's glTF folder)
        self.fx.write_inputs()
        for model in (CC, TT):
            (self.fx.corpus / model / "glTF").mkdir(parents=True)
            (self.fx.corpus / model / "glTF" / f"{model}.gltf").write_text("{}")
        call_main(self.argv("--run", "legacy", only=(CC,)))
        variant = ("c0", "c1", "c0-mask", "c0-mask-edge", "c1-rows", "c1-rows-notex", "c1-rows-lit")
        self.assertEqual(self.folders(), [(f"{p}{s}", CC) for p in ("lg-", "lg-tt-") for s in variant])
        overrides = self.fx.out / "diag-overrides"
        self.assertEqual(sorted(path.name for path in overrides.iterdir()),
                         sorted(f"{CC}{suffix}.json" for suffix in ("", "-edge", "-notex", "-tt", "-tt-mask", "-tt-edge", "-tt-notex")))
        for kind in fc.TT_KINDS:
            self.assertEqual((overrides / f"{CC}-{kind}.json").read_text(), fc.overrides_text(CC, kind, self.fx.corpus))
        document = json.loads((overrides / f"{CC}-tt.json").read_text())
        self.assertEqual(document["overrides"][0]["base"]["baseColorTexture"]["path"], str(self.fx.corpus / CC / "glTF" / "PartialCoating_Alpha.png"))
        tt_c1 = next(call for call in self.calls if call[0] == "lg-tt-c1")
        self.assertIn(str(overrides / f"{CC}-tt.json"), tt_c1[2])
        shutil.rmtree(self.fx.out)
        self.calls.clear()
        call_main(self.argv("--run", "stack", only=(TT,)))
        self.assertEqual([f for f, _ in self.folders()], ["st-c0-a", "st-c0-b", "st-rows", "st-rows-none", "st-rows-all", "st-rows-ctl"])
        self.assertEqual(sorted(path.name for path in overrides.iterdir()), sorted(f"{TT}-{kind}.json" for kind in fc.STACK_KINDS))
        self.assertEqual((overrides / f"{TT}-stack-none.json").read_text(), fc.overrides_text(TT, "stack-none", self.fx.corpus))
        # without ClearCoatTest's glTF the stack files cannot name the mask: refused before any capture
        shutil.rmtree(self.fx.out)
        shutil.rmtree(self.fx.corpus / CC)
        self.calls.clear()
        self.refuses(self.argv("--run", "stack", only=(TT,)))

    # G1 freeze (closure a7, WP G43)
    def judged_run(self, verdict="ATTRIBUTED", blend="ATTRIBUTED", repeat="PASS", binary=None):
        self.fx.write_inputs()
        listing = {}
        for model in fc.BLEND_MODELS:
            write_folder(self.fx.out / "c1" / model, solid((1, 2, 3)), make_report(pass_present=True, covered=16))
            listing[model] = sha_of(self.fx.out / "c1" / model / "engine.png")
        (self.fx.out / "freeze-candidates.json").write_text(json.dumps(listing))
        gates = [{"id": gate, "status": "PASS", "detail": ""} for gate in ("C0-IDENTITY", "C1-UNCHANGED", "C1-GRAPH-FLAGS", "C3-IDENTITY")]
        gates += [{"id": "C1-BLEND", "status": blend, "detail": ""}, {"id": "C1-REPEAT", "status": repeat, "detail": ""}]
        summary = {"family": "native", "binary_sha256": binary or sha_of(self.fx.binary), "verdict": verdict, "gates": gates}
        (self.fx.out / "summary-native.json").write_text(json.dumps(summary))
        return listing

    def freeze_argv(self, target, extra=()):
        return ["--freeze", target, "--corpus", self.fx.corpus, "--binary", self.fx.binary, "--out", self.fx.out, "--manifest", self.fx.manifest] + list(extra)

    def test_freeze_captures_twice_and_writes_the_baseline(self):
        listing = self.judged_run()
        manifest = self.fx.manifest.read_bytes()
        target = self.fx.manifest.parent / "corpus-f16"
        code, out, err = call_main(self.freeze_argv(target))
        self.assertEqual(code, 0, out + err)
        self.assertEqual(self.folders(), [(folder, model) for folder in ("freeze-1", "freeze-2") for model in fc.BLEND_MODELS])
        for folder, model, command, env, _ in self.calls:
            self.assertEqual(command[command.index("--capture") + 1], str(self.fx.out / folder / model / "engine.png"))
            self.assertEqual(command[:command.index("--capture")],
                             fc.folder_command("c1", model, self.fx.out, self.fx.binary, self.fx.binary, self.fx.corpus)[0][:command.index("--capture")])
            self.assertEqual(env, {})
        for model in fc.BLEND_MODELS:
            self.assertEqual(sha_of(target / model / "engine.png"), listing[model])
            self.assertIn(f"FROZEN {model} {listing[model]}", out.splitlines())
        self.assertEqual(json.loads((target / "freeze-candidates.json").read_text()), listing)
        record = json.loads((target / "FREEZE.json").read_text())
        self.assertEqual((record["verdict"], record["binary_sha256"]), ("ATTRIBUTED", sha_of(self.fx.binary)))
        self.assertEqual(record["captures"][CC], {"c1": listing[CC], "freeze-1": listing[CC], "freeze-2": listing[CC]})
        self.assertEqual(self.fx.manifest.read_bytes(), manifest)
        self.assertEqual(sorted(p.name for p in self.fx.manifest.parent.iterdir()), ["MANIFEST.json", "corpus-f16"])
        self.assertEqual(out.rstrip().splitlines()[-1], "VERDICT PASS (exit 0)")
        # the frozen folder is what C1-F16-BASELINE reads; a second freeze is refused (frozen once)
        self.calls.clear()
        shutil.rmtree(self.fx.out / "freeze-1")
        shutil.rmtree(self.fx.out / "freeze-2")
        self.refuses(self.freeze_argv(target), created=True)

    def test_a_dry_run_freeze_target_outside_the_protected_roots(self):
        self.judged_run(verdict="PASS", blend="PASS")
        target = self.fx.root / "dry" / "corpus-f16"
        code, out, err = call_main(self.freeze_argv(target))
        self.assertEqual(code, 0, out + err)
        self.assertTrue((target / "FREEZE.json").is_file())

    def test_freeze_captures_that_differ_are_refused(self):
        self.judged_run()
        original = fc.run_capture

        def flaky(command, folder, timeout, env_extra=None):
            record = original(command, folder, timeout, env_extra)
            if folder.parent.name == "freeze-2" and folder.name == DT:
                write_folder(folder, solid((1, 2, 4)), make_report())
            return fc.capture_record(folder)
        target = self.fx.root / "dry" / "corpus-f16"
        with mock.patch.object(fc, "run_capture", flaky):
            code, out, err = call_main(self.freeze_argv(target))
        self.assertEqual(code, 1, out + err)
        self.assertIn(f"FREEZE_REFUSED {DT} freeze-captures-differ", out.splitlines())
        self.assertFalse(target.exists())
        self.assertEqual(list(target.parent.iterdir()) if target.parent.exists() else [], [])

    def test_freeze_captures_that_differ_from_the_judged_image_are_refused(self):
        self.judged_run()
        write_folder(self.fx.out / "c1" / CC, solid((9, 9, 9)), make_report(pass_present=True, covered=16))
        listing = json.loads((self.fx.out / "freeze-candidates.json").read_text())
        listing[CC] = sha_of(self.fx.out / "c1" / CC / "engine.png")
        (self.fx.out / "freeze-candidates.json").write_text(json.dumps(listing))
        target = self.fx.root / "dry" / "corpus-f16"
        code, out, err = call_main(self.freeze_argv(target))
        self.assertEqual(code, 1, out + err)
        self.assertIn(f"FREEZE_REFUSED {CC} freeze-differs-from-judged-c1", out.splitlines())
        self.assertFalse(target.exists())

    def test_freeze_refusals(self):
        target = self.fx.root / "dry" / "corpus-f16"
        for kwargs in ({"verdict": "FAIL"}, {"verdict": "NON_DISCRIMINATING"}, {"blend": "FAIL"}, {"repeat": "FAIL"}, {"binary": "0" * 64}):
            with self.subTest(**kwargs):
                shutil.rmtree(self.fx.out, ignore_errors=True)
                self.judged_run(**kwargs)
                self.refuses(self.freeze_argv(target), created=True)
                self.assertFalse(target.exists())
        shutil.rmtree(self.fx.out)
        self.judged_run()
        (self.fx.out / "freeze-candidates.json").write_text(json.dumps({CC: "0" * 64}))
        self.refuses(self.freeze_argv(target), created=True)
        shutil.rmtree(self.fx.out)
        self.judged_run()
        (self.fx.out / "summary-native.json").unlink()
        self.refuses(self.freeze_argv(target), created=True)
        shutil.rmtree(self.fx.out)
        self.judged_run()
        (self.fx.out / "freeze-1" / CC).mkdir(parents=True)
        self.refuses(self.freeze_argv(target), created=True)
        # protected roots other than the G1 folder itself
        shutil.rmtree(self.fx.out)
        self.judged_run()
        for protected in (self.fx.manifest.parent / "corpus", self.fx.manifest.parent / "corpus-f16" / "x", self.fx.manifest.parent):
            self.refuses(self.freeze_argv(protected), created=True)
        self.assertEqual(self.calls, [])

    # refusals
    def refuses(self, argv, created=False):
        code, out, err = call_main(argv)
        self.assertEqual(code, 2, out + err)
        self.assertEqual(self.calls, [])
        if not created:
            self.assertFalse(self.fx.out.exists())

    def test_protected_and_misplaced_write_targets_are_refused(self):
        self.fx.write_inputs()
        inside = REPO / "build" / "f16-baseline" / "t43-out"
        self.refuses(self.argv("--run", "c0", extra=["--out", inside]))
        self.assertFalse(inside.exists())
        self.refuses(self.argv("--run", "c0", extra=["--out", self.fx.fb / "build" / "f16-baseline" / "out"]))
        elsewhere = self.fx.root / "elsewhere" / "s.json"
        self.refuses(self.argv("--run", "c0", extra=["--summary", elsewhere]))
        self.assertFalse(elsewhere.exists())

    def test_the_c3_column_needs_its_override_and_an_identical_base_build(self):
        self.fx.write_inputs()
        argv = self.argv("--run", "c3", only=(TT,))
        self.refuses(argv)
        with_override = argv + ["--c3-override", f"{TT}={self.fx.override}"]
        self.fx.base_binary.write_bytes(b"another build")
        self.refuses(with_override)
        self.fx.base_binary.write_bytes(b"base renderer")
        (self.fx.base_binary.parent / "shaders" / "phosphor.metallib").write_bytes(b"other library")
        self.refuses(with_override)

    def test_an_existing_capture_folder_is_refused_even_when_empty(self):
        self.fx.write_inputs()
        (self.fx.out / "c0" / CC).mkdir(parents=True)
        self.refuses(self.argv("--run", "c0", only=(CC,)), created=True)

    def test_diag_without_the_other_columns_and_with_a_foreign_override(self):
        put(self.fx.images[("c1", CC)], 6, 3, (200, 10, 10))
        self.fx.write_inputs()
        self.fx.write_captures(folders=("c0", "c1"), models=(CC,))
        self.refuses(self.argv("--run", "diag", only=(CC,)), created=True)
        self.fx.write_captures(folders=("c1-repeat", "c1-rows", "c1-async", "c1-transients"), models=(CC,))
        path = self.fx.out / "diag-overrides" / f"{CC}.json"
        path.parent.mkdir(parents=True)
        path.write_text("{}\n")
        before = sha_of(path)
        self.refuses(self.argv("--run", "diag", only=(CC,)), created=True)
        self.assertEqual(sha_of(path), before)
        # a foreign alpha-edge override is refused the same way
        path.unlink()
        edge = self.fx.out / "diag-overrides" / f"{CC}-edge.json"
        edge.write_text(fc.overrides_text(CC))
        self.refuses(self.argv("--run", "diag", only=(CC,)), created=True)
        self.assertEqual(edge.read_text(), fc.overrides_text(CC))

    def test_low_disk_space_stops_with_6(self):
        self.fx.write_inputs()
        usage = types.SimpleNamespace(total=10**12, used=10**12 - 10**9, free=10**9)
        with mock.patch.object(shutil, "disk_usage", lambda path: usage):
            code, out, err = call_main(self.argv("--run", "c0"))
        self.assertEqual(code, 6, out + err)
        self.assertEqual(self.calls, [])

    def test_a_busy_gpu_stops_with_4(self):
        self.fx.write_inputs()
        with mock.patch.object(fc.gpu_lock, "running_gpu_processes", lambda: ["1:phosphor"]):
            code, out, err = call_main(self.argv("--run", "c0", extra=["--wait-busy-minutes", "0"]))
        self.assertEqual(code, 4, out + err)
        self.assertEqual(self.calls, [])


class ProtectedTargetTest(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture(self)
        self.fx.write_inputs()
        self.fx.write_captures()

    def test_every_mode_refuses_its_protected_target_and_creates_nothing(self):
        static_out = REPO / "build" / "f16-defects" / "t43-static"
        code, _, _ = call_main(["--static", "--corpus", self.fx.corpus, "--out", static_out, "--only", CC])
        self.assertEqual(code, 2)
        self.assertFalse(static_out.exists())
        inside = self.fx.fb / "build" / "f16-baseline" / "eval"
        self.assertEqual(call_main(self.fx.argv(extra=["--out", inside]))[0], 2)
        self.assertFalse(inside.exists())
        other = self.fx.root / "other" / "s.json"
        self.assertEqual(call_main(self.fx.argv(extra=["--summary", other]))[0], 2)
        self.assertFalse(other.exists())
        page = REPO / "build" / "f16-baseline" / "t43-page"
        self.assertEqual(call_main(["--page", page, "--out", self.fx.out, "--manifest", self.fx.manifest])[0], 2)
        self.assertFalse(page.exists())
        report = REPO / "build" / "f16-defects" / "t43.md"
        self.assertEqual(call_main(["--report-md", report, "--out", self.fx.out, "--manifest", self.fx.manifest])[0], 2)
        self.assertFalse(report.exists())

    def test_the_control_accepts_a_target_outside_the_protected_roots(self):
        args = types.SimpleNamespace(manifest=self.fx.manifest)
        fc.refuse_protected(self.fx.root / "out" / "x", "--out", args)
        with self.assertRaises(fc.CorpusError):
            fc.refuse_protected(self.fx.fb / "build" / "f16-baseline" / "x", "--out", args)


class NotesAndEndStateTest(unittest.TestCase):
    NOTES = {
        CC: ("alphaMode BLEND (material 'Partial_Coating', one primitive, lit and textured; the F15 notes called it the label planes) is composited "
             "by the F16 Transparency pass, the default (`--transparency on`) on the visibility path, with the declared approximations of the support "
             "report's alpha_blend entry: " + IDS_TEXT + "; `--transparency off` renders it opaque as in F15 (ticket 43)."),
        DT: ("The 'textbehind' material is alphaMode BLEND (one primitive, KHR_materials_unlit, base alpha 0.25) and is composited by the F16 "
             "Transparency pass, the default (`--transparency on`) on the visibility path: unlit, its base colour is lowered onto emission as in F15 "
             "and its alpha 0.25 is its coverage; declared approximations of the support report's alpha_blend entry, among them: "
             "no_depth_or_motion_written, invisible_to_reflection_gi_ao_fog_rays, "
             "coverage_shadows_only_by_transmitted_shadow_rays_and_csm_transmittance_map; `--transparency off` renders it opaque as in F15 (ticket 43)."),
    }
    GUIDES = ("alphaMode BLEND (material 'Guides Material', three primitives, lit and textured) is composited by the F16 Transparency pass, the "
              "default (`--transparency on`) on the visibility path, with the declared approximations of the support report's alpha_blend entry: "
              + IDS_TEXT + "; `--transparency off` renders it opaque as in F15 (ticket 43).")

    def test_the_four_notes_are_in_their_models(self):
        notes = json.loads((REPO / "tools" / "f15_corpus_notes.json").read_text())
        for model, text in self.NOTES.items():
            self.assertIn(text, notes[model]["approximations"], model)
        for model in ("IridescenceDielectricSpheres", "IridescenceMetallicSpheres"):
            self.assertEqual(notes[model]["approximations"][-1], self.GUIDES, model)

    def test_the_support_ids_exist_in_the_engine(self):
        source = (REPO / "src" / "renderer" / "material_support.cpp").read_text()
        for identifier in SUPPORT_IDS:
            self.assertIn('"' + identifier + ';"', source, identifier)
        self.assertNotIn('"lighting_sun_two_filtered_rays;"', source)

    def test_no_current_source_tool_or_note_says_the_old_phrase(self):
        self.assertEqual(fc.until_f16_hits([REPO / "src", REPO / "tools"]), [])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = pathlib.Path(tmp.name)
        (root / "note.txt").write_text("rendered opaque " + "until " + "F16" + " (loader warning)\n")
        hits = fc.until_f16_hits([root])
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0].endswith("note.txt:1"))

    @staticmethod
    def message_matches(message, source_line):
        found = re.search(r'LOG_(?:WARN|ERROR)\("((?:[^"\\]|\\.)*)"', source_line)
        if not found:
            return False
        pattern = ""
        for part in re.split(r"(%(?:s|d|u|zu|llu))", found.group(1)):
            if part == "%s":
                pattern += ".*"
            elif part in ("%d", "%u", "%zu", "%llu"):
                pattern += r"\d+"
            else:
                pattern += re.escape(part)
        return re.fullmatch(pattern, message) is not None

    def test_the_loader_sample_of_the_corpus_tests_is_a_current_message(self):
        lines = (REPO / "src" / "scene" / "gltf_loader.cpp").read_text().splitlines()
        checked = 0
        for line in t15.LOG.splitlines():
            found = re.search(r"gltf_loader\.cpp:\d+: (.+)$", line)
            if not found:
                continue
            message = found.group(1)
            self.assertTrue(any(self.message_matches(message, source) for source in lines), line)
            self.assertFalse(any(self.message_matches(message + " (stale)", source) for source in lines), line)  # control
            checked += 1
        self.assertEqual(checked, 1)


class PageReportTest(unittest.TestCase):
    def setUp(self):
        self.fx = Fixture(self)
        self.fx.write()
        code, out, err = self.fx.evaluate()
        self.assertEqual(code, 0, out + err)

    def test_page_and_addendum_are_written(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = pathlib.Path(tmp.name).resolve()
        code, out, err = call_main(["--page", folder / "page", "--out", self.fx.out, "--corpus", self.fx.corpus, "--manifest", self.fx.manifest])
        self.assertEqual(code, 0, out + err)
        html = (folder / "page" / "index.html").read_text()
        self.assertIn("<title>Phosphor F16 corpus matrix</title>", html)
        self.assertIn("C0 --transparency off", html)
        self.assertIn("C1 default", html)
        report = folder / "a.md"
        code, out, err = call_main(["--report-md", report, "--out", self.fx.out, "--manifest", self.fx.manifest])
        self.assertEqual(code, 0, out + err)
        text = report.read_text()
        self.assertEqual(text.splitlines()[0], "## F16 addendum (ticket 43): transparency and the transport matrix")
        self.assertTrue(any(line.startswith("| ClearCoatTest |") for line in text.splitlines()))
        self.assertIn("| Model | C0 | C1 | C2 | C3 | C4 | A9 |", text)

    def test_the_addendum_records_attribution_exception_and_freeze(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = pathlib.Path(tmp.name).resolve()
        components = [{"pixels": 3, "bbox": [1, 1, 2, 2], "cause": "mixed", "by_cause": {"shadows": 2, "joint": 1}},
                      {"pixels": 1, "bbox": [6, 3, 6, 3], "cause": "alpha-zero", "by_cause": {"alpha-zero": 1}}]
        (self.fx.out / "attribution-native.json").write_text(json.dumps([{"model": CC, "components": components}]))
        summary_path = self.fx.out / "summary-native.json"
        summary = json.loads(summary_path.read_text())
        summary["exceptions"] = {"TransmissionThinwallTestGrid": fc.exception_signature("TransmissionThinwallTestGrid")}
        summary_path.write_text(json.dumps(summary))
        frozen = folder / "corpus-f16"
        frozen.mkdir()
        (frozen / "FREEZE.json").write_text(json.dumps({"generated_utc": "2026-12-06T00:00:00Z", "run": "/r", "verdict": "ATTRIBUTED",
                                                        "binary_sha256": "b" * 64, "captures": {CC: {"c1": "c" * 64}}}))
        report = folder / "a.md"
        code, out, err = call_main(["--report-md", report, "--out", self.fx.out, "--manifest", self.fx.manifest, "--f16-baseline", frozen])
        self.assertEqual(code, 0, out + err)
        text = report.read_text().splitlines()
        self.assertIn("| Model | Components | Outside px | shadows | reflections | alpha-zero | alpha-edge | joint | unattributed | mixed components |",
                      text)
        self.assertIn(f"| {CC} | 2 | 4 | 2 | 0 | 1 | 0 | 1 | 0 | 1 |", text)
        self.assertTrue(any(line.startswith("- C3-IDENTITY TransmissionThinwallTestGrid: 299 px, max delta 1, c3 `09d74629") for line in text), text)
        self.assertIn(f"- {CC}: `{'c' * 64}`", text)

    def test_tracked_folders_and_the_dated_report_are_refused(self):
        page = REPO / "docs" / "f16-page"
        self.assertEqual(call_main(["--page", page, "--out", self.fx.out, "--manifest", self.fx.manifest])[0], 2)
        self.assertFalse(page.exists())
        dated = REPO / "docs" / "research" / "2026-11-14-f15-khronos-corpus-report.md"
        before = sha_of(dated)
        self.assertEqual(call_main(["--report-md", dated, "--out", self.fx.out, "--manifest", self.fx.manifest])[0], 2)
        self.assertEqual(sha_of(dated), before)


if __name__ == "__main__":
    unittest.main()
