#!/usr/bin/env python3
"""Tests of tools/decal_check.py against tools/fake_renderer.py: every case passes on its good run, and every row of the mutant tables changes
that run in one way and names the verdict.  The runs of the capture cases are frozen in tools/testdata/decal-runs.txt.  No GPU process, no
lock.
  uv run --offline --no-project --python 3.13 --with numpy python -I tools/test_decal_check.py [Class ...]"""
import contextlib
import functools
import hashlib
import io
import json
import math
import os
import pathlib
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import numpy as np  # noqa: E402
import decal_check  # noqa: E402
import f16_check  # noqa: E402
import f16_reference  # noqa: E402
import test_f16_reference_decal as snapshots  # noqa: E402
import test_f16_reference_decal_normal as stage  # noqa: E402
import test_f16_reference_decal_textured as textured  # noqa: E402
from fake_renderer import FakeRenderer  # noqa: E402

# typed independently of the table under test
BASE = ("--scene procedural --bench 2 --material-scenario decal-mask-64 --render-path visibility --geometry-path mesh --rt off "
        "--shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --resolution 1280x720 --warmup 32 "
        "--frames 32 --fixed-timestep --no-ui --no-vsync --offscreen --pipeline-sync --debug-decals 1")
APPEAR = BASE.replace("decal-mask-64", "decal-mask-appear").replace("--warmup 32 --frames 32", "--warmup 64 --frames 64")
COMMANDS = {
    "decal-mask-64": BASE,
    "decal-mask-64-1080": BASE.replace("--resolution 1280x720", "--resolution 1920x1080"),
    "decal-mask-near": BASE.replace("decal-mask-64", "decal-mask-near"),
    "decal-mask-behind": BASE.replace("decal-mask-64", "decal-mask-behind"),
    "decal-mask-appear": APPEAR,
    "decal-mask-appear-nosync": APPEAR.replace("--frames 64", "--frames 536").replace(" --pipeline-sync", "") + " --no-pipeline-archive",
    "decal-mask-64-apple9": BASE + " --force-family apple9",
    "decal-mask-64-async": BASE + " --debug-async-compute",
    "decal-mask-64-transients": BASE + " --debug-graph-transients",
    "decal-mask-64-temporal": BASE + " --post --upscaler temporal",
    "decal-mask-64-resize": BASE + " --resize-every 20",
    "decal-mask-64-scale": BASE + " --post --upscaler native --render-scale 0.75",
}
CONTROL_TOKENS = " --debug-decals-corrupt mask"

PIPELINES = ("PIPELINES requests 120 | archive hits 118, misses 2, unavailable 0 (miss rate 1.7%) | compiler calls 2 (3.0 ms, max 2.0 ms) | "
             "render-thread compiles 2 (3.0 ms) | fallbacks 0 (draws 0) | failures 0 | reloads 0 (failed 0) | compile retries 0\n")
FALLBACKS = PIPELINES.replace("fallbacks 0 (draws 0)", "fallbacks 3 (draws 2)")


def check_line(frame, kind, outside_band=5, missing=0):
    if kind == "absent":
        return f"DECALS check frame {frame} | absent\n"
    if kind == "FAIL":
        return f"DECALS check frame {frame} | FAIL missing {missing} outside-band {outside_band} band 0 counter 36 nonzero 35\n"
    return f"DECALS check frame {frame} | PASS missing 0 outside-band 0 band 0 counter 36 nonzero 36\n"


class Canned:
    """The good run of a case; a mutant edits it."""

    def __init__(self, case):
        total = {"decal-mask-appear": 128, "decal-mask-appear-nosync": 600}.get(case, 64)
        absent = {"decal-mask-appear": 60, "decal-mask-appear-nosync": 62}.get(case, 0)
        self.kinds = ["absent"] * absent + ["PASS"] * (total - absent)
        self.lines = [check_line(frame, kind) for frame, kind in enumerate(self.kinds)]
        self.status, self.exit_line, self.pipelines = 0, None, PIPELINES
        one = case.removeprefix("decal-mask-") in ("near", "behind", "appear", "appear-nosync")
        self.report = {
            "gpu_allocations": 0,
            "decals": {"effective": True, "count_last": 1 if one else 64, "dropped_last": 0, "rejected_last": 0, "check_failures": 0,
                       "tiles_touched_last": {"decal-mask-near": 3600, "decal-mask-behind": 0}.get(case, 1200),
                       "deferred_frames_total": 2 if case == "decal-mask-appear-nosync" else 0, "checks": total - absent},
            "passes": [{"name": "Scene transforms", "passes": []}, {"name": "Decal tile mask", "passes": []}],
        }
        if case == "decal-mask-64-apple9":
            self.report["hardware"] = {"effective_capabilities": "apple9"}

    def log(self):
        exit_line = self.status if self.exit_line is None else self.exit_line
        return "".join(self.lines) + self.pipelines + f"EXIT {exit_line}\n"


def replace(first, kind, last=None, status=None, **failure):
    """Frames first .. last become lines of `kind`; the report's check count follows."""
    def mutate(run):
        for frame in range(first, (first if last is None else last) + 1):
            run.lines[frame] = check_line(frame, kind, **failure)
            run.kinds[frame] = kind
        run.report["decals"]["checks"] = run.kinds.count("PASS")
        if status is not None:
            run.status = status
    return mutate


def decals(**values):
    return lambda run: run.report["decals"].update(values)


def report(**values):
    return lambda run: run.report.update(values)


def attribute(**values):
    return lambda run: vars(run).update(values)


def drop_line(frame):
    def mutate(run):
        del run.lines[frame]
        run.report["decals"]["checks"] -= 1
    return mutate


def double_line(frame):
    def mutate(run):
        run.lines.insert(frame, run.lines[frame])
        run.report["decals"]["checks"] += 1
    return mutate


NO_PASS = [{"name": "Scene transforms", "passes": []}]
FUSED = [{"name": "Compute group", "passes": ["Scene transforms", "Decal tile mask"]}]
NEAR, BEHIND, APPEARS, NOSYNC = "decal-mask-near", "decal-mask-behind", "decal-mask-appear", "decal-mask-appear-nosync"
MASK, APPLE9 = "decal-mask-64", "decal-mask-64-apple9"

# (name, case, mutation, exit status)
MUTANTS = [
    ("one FAIL line", MASK, replace(10, "FAIL", status=1), 1),
    ("a frame absent", MASK, replace(0, "absent"), 1),
    ("a frame missing", MASK, drop_line(30), 1),
    ("a frame duplicated", MASK, double_line(30), 1),
    ("3599 tiles", NEAR, decals(tiles_touched_last=3599), 1),
    ("one tile behind", BEHIND, decals(tiles_touched_last=1), 1),
    ("no tiles", MASK, decals(tiles_touched_last=0), 1),
    ("63 decals", MASK, decals(count_last=63), 1),
    ("a dropped decal", MASK, decals(dropped_last=1), 1),
    ("a rejected decal", MASK, decals(rejected_last=1), 1),
    ("not effective", MASK, decals(effective=False), 1),
    ("a check not counted", MASK, decals(checks=63), 1),
    ("a check failure", MASK, decals(check_failures=1), 1),
    ("no decals object", MASK, lambda run: run.report.pop("decals"), 1),
    ("a deferred frame", MASK, decals(deferred_frames_total=1), 1),
    ("pass not in the report", MASK, report(passes=NO_PASS), 1),
    ("pass in a fused unit", MASK, report(passes=FUSED), 0),
    *[(f"an allocation, {case}", case, report(gpu_allocations=1), 1)
      for case in (MASK, "decal-mask-64-1080", NEAR, BEHIND, APPLE9, "decal-mask-64-scale", APPEARS, NOSYNC)],
    *[(f"allocations allowed, {case}", case, report(gpu_allocations=2), 0)
      for case in ("decal-mask-64-async", "decal-mask-64-transients", "decal-mask-64-temporal", "decal-mask-64-resize")],
    ("appears one frame early", APPEARS, replace(59, "PASS"), 1),
    ("appears one frame late", APPEARS, replace(60, "absent"), 1),
    ("half the frames", APPEARS, lambda run: run.lines.__delitem__(slice(64, None)) or run.report["decals"].update(checks=4), 1),
    ("cold: nothing deferred", NOSYNC, decals(deferred_frames_total=0), 1),
    ("cold: prefix of 59", NOSYNC, replace(59, "PASS", last=61), 1),
    ("cold: prefix of 400", NOSYNC, replace(62, "absent", last=399), 0),
    ("cold: absent between passes", NOSYNC, replace(100, "absent"), 1),
    ("cold: last frame absent", NOSYNC, replace(599, "absent"), 1),
    ("cold: fallback draws", NOSYNC, attribute(pipelines=FALLBACKS), 0),
    ("return code 2", MASK, attribute(status=2), 3),
    ("signal", MASK, attribute(status=-9, exit_line=0), 3),
    ("EXIT line disagrees", MASK, attribute(exit_line=1), 3),
    ("no EXIT line", MASK, attribute(exit_line=""), 3),
    ("fallback draws", MASK, attribute(pipelines=FALLBACKS), 3),
    ("no pipelines line", MASK, attribute(pipelines=""), 3),
    ("no report", MASK, attribute(report=None), 3),
    ("report is not JSON", MASK, attribute(report="this is not json {"), 3),
    ("apple9 not effective", APPLE9, report(hardware={"effective_capabilities": "apple10"}), 3),
    ("exit 1 without FAIL", MASK, attribute(status=1), 3),
    ("exit 0 with FAIL", MASK, replace(5, "FAIL"), 3),
]


def all_fail(**failure):
    return replace(0, "FAIL", last=63, status=1, **failure)


def some_fail(run):
    all_fail()(run)
    replace(7, "PASS")(run)


# the control discriminates (1) only when every check fails outside the band
CONTROL_MUTANTS = [
    ("every check fails", all_fail(), 1),
    ("nothing outside the band", all_fail(outside_band=0, missing=2), 0),
    ("one check passes", some_fail, 0),
    ("nothing fails", lambda run: None, 0),
    ("no check line", lambda run: run.lines.clear(), 0),
    ("no check line, exit 1", lambda run: run.lines.clear() or setattr(run, "status", 1), 3),
]


TOOL_BASE = decal_check.BASE


class DecalCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="decal-check-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.renderer = FakeRenderer(self.tmp)
        self.outdir = self.tmp / "out"
        self.ps = self.tmp / "ps.txt"
        self.ps.write_text("")
        environment = mock.patch.dict(os.environ, {"F16_GPU_LOCK_PS_FILE": str(self.ps)})
        environment.start()
        self.addCleanup(environment.stop)

    def run_case(self, case, mutate=lambda run: None, control=None):
        shutil.rmtree(self.outdir, ignore_errors=True)
        canned = Canned(case)
        mutate(canned)
        self.renderer.can(canned.log(), canned.status, canned.report)
        argv = [str(self.renderer.path), str(self.outdir), case] + (["--control", control] if control else [])
        self.output = io.StringIO()
        with contextlib.redirect_stdout(self.output), contextlib.redirect_stderr(self.output):
            return decal_check.main(argv)

    def summary(self):
        return json.loads((self.outdir / "summary.json").read_text())

    def assert_verdict(self, code, expected):
        self.assertEqual(code, expected, self.output.getvalue())
        self.assertEqual(self.summary()["exit"], expected)

    def test_every_case_passes_with_its_command(self):
        self.assertEqual(set(decal_check.TILE_CASES), set(COMMANDS))
        for case, line in COMMANDS.items():
            with self.subTest(case=case):
                self.assert_verdict(self.run_case(case), 0)
                self.assertEqual(self.renderer.argv(), line.split() + ["--report", str(self.outdir / "report.json")])

    def test_mutants(self):
        for name, case, mutate, expected in MUTANTS:
            with self.subTest(mutant=name):
                self.assert_verdict(self.run_case(case, mutate), expected)

    def test_control_mutants(self):
        for name, mutate, expected in CONTROL_MUTANTS:
            with self.subTest(mutant=name):
                self.assert_verdict(self.run_case(MASK, mutate, control="mask"), expected)
                self.assertEqual(self.renderer.argv(), (BASE + CONTROL_TOKENS).split() + ["--report", str(self.outdir / "report.json")])

    def test_failure_of_the_tool_is_an_invalid_run(self):
        for where, error in (("subprocess.run", OSError(8, "Exec format error")), ("decal_check.tile_reasons", RuntimeError("boom"))):
            with self.subTest(where=where), mock.patch(where, side_effect=error):
                self.assert_verdict(self.run_case(MASK), 3)
                self.assertIn(type(error).__name__, self.summary()["reason"])

    def test_timeout_is_an_invalid_run(self):
        with mock.patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("renderer", 1)):
            self.assert_verdict(self.run_case(MASK), 3)
        self.assertIn("timed out", self.summary()["reason"])

    def test_a_stale_report_never_stands_in_for_the_one_of_a_run(self):
        def stale(run):
            self.outdir.mkdir()
            (self.outdir / "report.json").write_text(json.dumps(run.report))
            run.report = None

        self.assert_verdict(self.run_case(MASK, stale), 3)

    def test_a_busy_gpu_starts_nothing(self):
        self.ps.write_text("999 1 phosphor\n")
        self.assert_verdict(self.run_case(MASK), 3)
        self.assertIn("another GPU process", self.summary()["reason"])
        self.assertEqual(self.renderer.calls(), [])

    def test_an_inherited_diagnostic_variable_does_not_reach_the_run(self):
        with mock.patch.dict(os.environ, {NO_MARKER: "1"}):
            self.assert_verdict(self.run_case(MASK), 0)
        self.assertEqual(self.renderer.environments(), [[]])

    def test_usage_errors_exit_2_without_a_run(self):
        self.renderer.can("", 0, None)
        for arguments in (["nonsense"], [NEAR, "--control", "mask"], [MASK, "--control", "other"]):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(decal_check.main([str(self.renderer.path), str(self.outdir), *arguments]), 2)
        self.assertEqual(self.renderer.calls(), [])
        self.assertFalse(self.outdir.exists())


# --- the capture cases ------------------------------------------------------------------------------------------------------------------

# typed independently of the table under test
CAPTURE_BASE = ("--scene procedural --bench 2 --material-scenario {scene} --render-path visibility --geometry-path mesh --resolution 1280x720 "
                "--frames 128 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --offscreen")
MODES = {
    "U": "--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off",
    "C": "--rt on --shadows rt --lighting clustered --gi off --reflections off --ao off --lighting-denoise off",
    "R": "--rt on --shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise off",
    "D": "--rt on --shadows rt --lighting restir --gi ddgi --reflections off --ao off --lighting-denoise off",
    "X": "--rt on --shadows rt --lighting restir --gi off --reflections rt --ao rtao --lighting-denoise custom",
}
NO_MARKER = "PHOSPHOR_DIAGNOSTIC_DECAL_CLASS_NO_MARKER"
SSR = "--reflections ssr --lighting-denoise custom"
GUIDES = ["guide-albedo", "guide-normal", "guide-material", "guide-emission"]


def frozen_runs():
    """{"case" or "case:control": [(run, scene, signal, frame, mode, flags, extras)]} of tools/testdata/decal-runs.txt."""
    table = {}
    for line in (REPO / "tools" / "testdata" / "decal-runs.txt").read_text().splitlines():
        if line.startswith("#"):
            continue
        case, name, scene, signal, frame, mode, *rest = line.split()
        flags = [token for token in rest if token.startswith("+")]
        table.setdefault(case, []).append((name, scene, signal, int(frame), mode, flags, rest[len(flags):]))
    return table


FROZEN = frozen_runs()


def is_stage(rig):
    """The normal and emission cases: judged on the stage camera's surfaces."""
    return rig.startswith(("normal", "emission", "outside-normal", "outside-shade"))


def extent_of(rig):
    """(width, height) of a case's canned captures.  The footprint and outside cases are judged at the gate's extent: the reference's counts
    hold only there.  At 64 x 32 the band would void the normal cases, so their stage camera renders 512 x 256."""
    if is_stage(rig):
        return 512, 256
    if rig.startswith("textured"):
        return 64, 32
    return (1280, 720) if rig.startswith(("footprint", "outside", "attach", "order")) else (16, 8)


def quantise(values):
    return np.floor(np.clip(values, 0.0, 1.0) * 255.0 + 0.5) / 255.0


def engine_chains():
    """The two 256 x 256 decal textures typed from the engine's formulas (decal_validation.cpp), every mip the 2 x 2 mean of the level above."""
    coords = (np.arange(256) + 0.5) / 256.0
    ripple = np.clip(4.0 * np.sin(8.0 * math.pi * coords), -1.0, 1.0)
    c = 0.5 + 0.25 * ripple[None, :] * ripple[:, None]
    radius = np.hypot(coords[None, :] - 0.5, coords[:, None] - 0.5)
    ramp = np.clip((radius - 0.42) / (0.48 - 0.42), 0.0, 1.0)
    first = (np.stack([quantise(c), quantise(1.0 - c), quantise(np.full_like(c, 0.5))], axis=2),
             quantise(1.0 - ramp * ramp * (3.0 - 2.0 * ramp)))
    u = np.broadcast_to(coords[None, :], (256, 256))
    v = np.broadcast_to(coords[:, None], (256, 256))
    second = (np.stack([quantise(0.5 + 0.5 * u), quantise(0.2 + 0.6 * v), quantise((u >= 0.5).astype(np.float64))], axis=2),
              np.ones((256, 256)))
    for level in (first, second):
        levels = [level]
        while levels[-1][0].shape[0] > 1:
            rgb, alpha = levels[-1]
            n = rgb.shape[0] // 2
            levels.append((rgb.reshape(n, 2, n, 2, 3).mean(axis=(1, 3)), alpha.reshape(n, 2, n, 2).mean(axis=(1, 3))))
        yield levels


@functools.cache
def textured_fixture():
    """The snapshot of the textured rig and what its reference says about each pixel."""
    camera = stage.make_camera((3.2, 0.3, 3.6), (0.0, -1.0, -1.0), 30.0, *extent_of("textured"))
    snapshot = stage.write_scene(shared_folder() / "textured", camera)
    for index, levels in zip((4, 5), engine_chains()):
        textured.write_chain(snapshot, index, levels)
    plane, point = f16_reference._decal_hits(f16_reference.decal_read_camera(snapshot))
    positions, valid = point.astype(np.float32), plane >= 0
    found = f16_reference.decal_textured_reference(snapshot, positions, valid, "textured", 1.0)
    inside = np.asarray(found["inside"]).astype(np.int64)
    roi = valid & (inside != 0) & (np.asarray(found["band"]) == 0)
    alpha_zero = np.asarray(found["alpha_zero"]) != 0
    magnified = roi & ((inside & 1) != 0) & (np.asarray(found["lod0"]) <= -0.5) & ~alpha_zero
    return {"snapshot": snapshot, "positions": positions, "valid": valid, "albedo": found["albedo"].astype(np.float32),
            "material": found["material"].astype(np.float32), "roi": roi, "magnified": magnified,
            "edges": roi & (np.asarray(found["edge"]) != 0) & ~magnified,  # the quad error; D0's magnified set keeps validation (a) clean
            "alpha zero": alpha_zero, "covered": (inside != 0) & ~alpha_zero}


SIGNAL_VALUE = {"hdr": (0.3, 0.3, 0.3), "guide-albedo": (0.5, 0.5, 0.5), "guide-material": (0.8, 0.0, 1.0), "guide-normal": (0.0, 1.0, 0.0),
                "guide-emission": (0.1, 0.1, 0.1), "resolve-normal": (0.0, 1.0, 0.0), "reactive": (0.2, 0.2, 0.2),
                "shadow-position": (1.0, 1.0, 1.0)}


def textured_image(scene, signal):
    fixture = textured_fixture()
    if signal == "shadow-position":
        return fixture["positions"]
    image = np.zeros_like(fixture["positions"]) + np.array(SIGNAL_VALUE[signal], dtype=np.float32)
    if "1x1" in scene or "equals" in scene or signal not in ("guide-albedo", "guide-material"):
        return image
    if scene.endswith("-away"):  # the stage without decals
        return np.where(fixture["valid"][..., None], image, np.float32(0.0))
    return fixture[signal.removeprefix("guide-")]


EMISSIVE = np.array([2.0, 1.0, 0.5], dtype=np.float32)  # D1's emissive
FLAT = np.array([0.25, 0.5, 0.125], dtype=np.float32)  # exactly representable: decorated = parked + emissive is exact in float32


@functools.cache
def stage_snapshot():
    return stage.write_scene(shared_folder() / "stage", stage.make_camera((0.0, 2.5, 4.0), (0.0, -2.0, -4.0), 60.0, *extent_of("normal")))


def normal_rig_of(scene):
    if "-sphere" in scene:
        return "normal-sphere"
    return "normal-plane-half" if "-half" in scene else "normal-plane-mirrored" if "-mirrored" in scene else "normal-plane"


@functools.cache
def normal_images(rig_name):
    """(the parked capture, the decorated capture) of a normal reference rig: the engine as the reference describes it."""
    surfaces = f16_reference.decal_normal_surfaces(stage_snapshot(), rig_name)
    receiver = np.zeros((*surfaces["surface"].shape, 3), dtype=np.float32)
    receiver[surfaces["surface"] == 0] = (0.0, 1.0, 0.0)
    if rig_name != "normal-sphere":
        for patch_index, normal in stage.PATCH_NORMALS.items():
            receiver[(surfaces["surface"] == 0) & (surfaces["patch"] == patch_index)] = normal
    receiver[surfaces["surface"] == 1] = (0.0, 0.0, 1.0)
    receiver[surfaces["surface"] == 2] = surfaces["n0"][surfaces["surface"] == 2]
    bent = f16_reference.decal_normal_reference(stage_snapshot(), rig_name, receiver)["normal"].astype(np.float32)
    return receiver, np.where(surfaces["inside"][..., None], bent, receiver)


@functools.cache
def emission_regions():
    """D1 and the pixels outside every footprint and band, on the stage camera."""
    footprint = f16_reference.decal_reference(stage_snapshot(), "footprint")
    inside = np.asarray(footprint["inside"]).astype(np.int64)
    d1 = (inside & 1) != 0
    band = np.asarray(footprint["band"]) != 0
    return {"d1": d1, "d1 core": d1 & ~band, "d1 band": d1 & band, "clear": (inside == 0) & ~band, "clear band": (inside == 0) & band}


def stage_image(scene, signal):
    if scene.startswith("decal-normal-"):
        return normal_images(normal_rig_of(scene))[0 if scene.endswith("-away") else 1]
    image = np.zeros((*emission_regions()["d1"].shape, 3), dtype=np.float32) + FLAT
    if signal == "hdr" and scene.startswith("decal-emission") and "-away" not in scene:
        image[emission_regions()["d1"]] += EMISSIVE
    return image


@functools.cache
def shared_folder():
    folder = pathlib.Path(tempfile.mkdtemp(prefix="decal-check-shared-"))
    unittest.addModuleCleanup(shutil.rmtree, folder, ignore_errors=True)
    return folder


def attached_kind(name):
    """The panel fixture of an attached scene or reference rig."""
    return "hier" if "-hier" in name else "mirrored" if "-mirrored" in name else "attached"


@functools.cache
def attached_snapshot(kind, frame=127):
    return snapshots.write_attached_snapshot(shared_folder() / f"attached-{kind}-{frame}", frame, kind, width=1280, height=720)


DECAL_REFERENCE = f16_reference.decal_reference  # tests patch the module's one; the cached fixtures must not see that


@functools.cache
def reference(name, scale=1.0, frame=127):
    snapshot = (attached_snapshot(attached_kind(name), frame) if name.startswith("attached") else
                snapshots.write_snapshot(shared_folder() / "snapshot"))
    return {key: np.asarray(value) for key, value in DECAL_REFERENCE(snapshot, name, scale).items()
            if key in ("albedo", "material", "plane", "band", "inside", "foreign")}


@functools.cache
def panel_positions(kind):
    """A position capture of the panel: every panel pixel of the reference holds a point of the panel's plane."""
    panel = snapshots.panel_world(127, kind)
    on_panel = reference("attached" if kind == "attached" else f"attached-{kind}")["plane"] == f16_reference.DECAL_SURFACE_PANEL
    positions = np.zeros((*on_panel.shape, 3), dtype=np.float32)
    positions[on_panel] = panel[:3, 3] + 0.25 * panel[:3, 0]
    return positions


def region_mask(region):
    """`rig:name`: a set of pixels of a reference rig, at its frame 127 unless the name ends in a frame."""
    rig, _, name = region.partition(":")
    if name.startswith("ring"):  # the one-pixel ring around the panel of that frame, clear of the widened panel of the other: an orphan drops both
        panels = {f"ring {frame}": reference(kind, frame=frame)["plane"] == f16_reference.DECAL_SURFACE_PANEL
                  for kind, frame in (("attached", 59), ("attached-away", 70))}
        panel, (other,) = panels.pop(name), panels.values()
        return snapshots.dilate(panel) & ~panel & ~snapshots.dilate(other)
    masks = reference(rig)
    band, inside = masks["band"] != 0, masks["inside"] != 0
    if name == "ab":  # the overlap of the first two order decals outside the third
        return (masks["inside"] == 0b011) & ~band
    if name == "band":
        return band
    if name == "inside":
        return inside & ~band
    if name == "outside":
        return ~inside & ~band
    foreign = masks["foreign"] != 0
    return foreign & (band if name == "foreign band" else ~band)


def first_pixel(mask):
    return tuple(int(v) for v in np.argwhere(mask)[0])


def pixel_in(region):
    """(row, column) of one pixel of a region: of a reference rig, the stage camera or the textured fixture."""
    if ":" in region:
        return first_pixel(region_mask(region))
    if region in ("alpha zero", "covered"):
        return first_pixel(textured_fixture()[region])
    if region.startswith(("d1", "clear")):
        return first_pixel(emission_regions()[region])
    if region == "normal roi":
        found = f16_reference.decal_normal_reference(stage_snapshot(), "normal-plane", normal_images("normal-plane")[0])
        return first_pixel(found["roi"])
    if region.endswith(("floor outside", "floor band")):
        surfaces = f16_reference.decal_normal_surfaces(stage_snapshot(), "normal-sphere" if "sphere" in region else "normal-plane")
        band = surfaces["band"] if region.endswith("floor band") else ~surfaces["band"]
        return first_pixel((surfaces["surface"] == 0) & ~surfaces["inside"] & band)
    masks = reference("footprint")
    band, inside, plane = masks["band"] != 0, masks["inside"] != 0, masks["plane"] >= 0
    return {"centre": lambda: snapshots.pixel_of((0.3, 0.0, 0.4)), "band": lambda: first_pixel(band),
            "band inside": lambda: first_pixel(band & inside), "outside": lambda: first_pixel(~band & ~inside),
            "inside": lambda: first_pixel(inside & ~band), "plane outside": lambda: first_pixel(~band & ~inside & plane),
            "corner": lambda: (0, 0)}[region]()


def is_dec6(rig):
    return decal_check.RIGS.get(rig, {}).get("judge", "").startswith("dec6")


def dec6_masks():
    """The reference masks of a dec6 case on a 16 x 8 image: decal 0 on a 4 x 4 block at the top left, decal 1 on one at the bottom, the band
    on one pixel of decal 0 and one outside both, every pixel on a plane and facing the projector."""
    inside, band = np.zeros((8, 16), dtype=np.int64), np.zeros((8, 16), dtype=bool)
    inside[0:4, 0:4], inside[4:8, 8:12] = 1, 2
    band[0, 0] = band[0, 15] = True
    return {"inside": inside, "band": band, "plane": np.zeros((8, 16), dtype=np.int64), "facing": np.ones((8, 16))}


def default_image(rig, scene, signal):
    if rig in decal_check.RIGS and (is_dec6(rig) or decal_check.RIGS[rig]["judge"] == "overflow-pair"):
        return np.zeros((8, 16, 3), dtype=np.float32) + np.array(SIGNAL_VALUE[signal], dtype=np.float32)
    if is_stage(rig):
        return stage_image(scene, signal)
    if rig.startswith("textured"):
        return textured_image(scene, signal)
    if rig.startswith(("attach", "order")):
        if signal == "shadow-position":
            return panel_positions(attached_kind(scene))
        if rig in ("attached-footprint", "attached-apple9") and signal == "guide-albedo" and "unlit" not in scene:
            kind = attached_kind(scene)
            return reference("attached" if kind == "attached" else f"attached-{kind}")["albedo"].astype(np.float32)
        if rig in ("order-footprint", "order-swapped"):
            judged = reference("order" if rig == "order-footprint" else "order-swapped")
            return judged["albedo" if signal == "guide-albedo" else "material"].astype(np.float32)
        return np.zeros((720, 1280, 3), dtype=np.float32) + np.array(SIGNAL_VALUE[signal], dtype=np.float32)
    if extent_of(rig) == (16, 8):
        image = np.random.default_rng(sum(signal.encode())).random((8, 16, 3), dtype=np.float32)
        image[0, 0, :] = 0.25  # a value whose 8-bit step is far from a rounding boundary
        return image
    masks = reference("footprint-away" if "away" in scene else "footprint-half" if scene.endswith("half") else "footprint")
    if signal == "guide-albedo":
        return masks["albedo"].astype(np.float32)
    if signal == "guide-material" and rig.startswith("footprint"):
        return masks["material"].astype(np.float32)
    plane = reference("footprint")["plane"].astype(np.float32)
    return np.repeat((plane[..., None] + 1.0) * 0.25, 3, axis=2).astype(np.float32)


def pfm_bytes(image):
    header = f"PF\n{image.shape[1]} {image.shape[0]}\n-1.0\n".encode()
    return header + np.ascontiguousarray(image[::-1], dtype="<f4").tobytes()


@functools.cache
def stored(data):
    path = shared_folder() / f"{hashlib.sha1(data).hexdigest()}.pfm"
    path.write_bytes(data)
    return path


def merge(target, update):
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge(target[key], value)
        else:
            target[key] = value


TILE_UNIT = {"name": "Decal tile mask", "passes": ["Decal tile mask"]}
OTHER_UNIT = {"name": "Forward", "passes": ["Opaque", "Sky"]}
LOBE_PASS = "LOBE-GUIDE check frame {frame} | pixels 128 extended 24 base 104 unverified 0 | PASS"
LOBE_FAIL = ("LOBE-GUIDE check frame {frame} | pixels 128 extended 24 base 104 unverified 0 | FAIL (3 mismatches)\n"
             "  pixel (1,2) material 2: word 3 got 0x00000001 want 0x00000002 | ior got 1.5 want 1.5")


def lobe_log(*lines, status=0):
    return "".join(line + "\n" for line in lines) + PIPELINES + f"EXIT {status}\n"


LERP_LINE = "Decals: the guides kernel blends decal normals with the projector direction (--debug-decals-corrupt normal-lerp, ticket 40)"
EMISSION_LINE = "Decals: the guides kernel adds the decal emission to the DI emission guide (--debug-decals-corrupt emission-guide, ticket 40)"
QUAD_LINE = ("Decals: the guides kernel applies decals with 2x2-quad UV differences (--debug-decals-corrupt quad-derivatives, "
             "ticket 39)")
ATTACH_LINE = "Decals: the attachment slot test is skipped (--debug-decals-corrupt attach, ticket 41)"
ORDER_LINE = "Decals: the decal table is left in component creation order (--debug-decals-corrupt order, ticket 41)"
CONTROL_LINES = {"normal-lerp": LERP_LINE, "emission-guide": EMISSION_LINE, "quad-derivatives": QUAD_LINE, "attach": ATTACH_LINE,
                 "order": ORDER_LINE}
CHECK_PASS = "DECALS check frame {frame} | PASS missing 0 outside-band 0 band 12 counter 40 nonzero 40"
CHECK_FAIL = "DECALS check frame {frame} | FAIL missing 3 outside-band 0 band 12 counter 40 nonzero 40"
ROWS_PASS = "DECALS rows frame {frame} | PASS attached 1 mismatched 0 rejected 0 counter 1"
ROWS_FAIL = "DECALS rows frame {frame} | FAIL attached 1 mismatched 1 rejected 0 counter 1"


def rows_lines(frames=128, **bad):
    """The lines of a `--debug-decals 1` run; `at<frame>=(check, rows)` replaces the passing pair of a frame, None drops a line."""
    return [line.format(frame=frame) for frame in range(frames) for line in bad.get(f"at{frame}", (CHECK_PASS, ROWS_PASS)) if line]


def decal_count(scene):
    """The decal rows of a scene."""
    if scene.startswith("decal-attached-orphan"):  # the panel and its decal are destroyed before the captured frame
        return 0
    if scene.startswith(("decal-equals-material", "decal-features-", "decal-normal-", "decal-textured-1x1-", "decal-attached")):
        return 1
    return 4 if scene.startswith("decal-textured") else 3


class CannedRun:
    """The good outputs of one renderer process of a capture case; a mutant edits them."""

    def __init__(self, rig, row):
        name, scene, signal, frame, mode, flags, extras = row
        overflow = "--debug-meshlets-corrupt" in extras
        tile, adaptive, off = "--tile-resolve" in extras, "--adaptive-shading" in extras, "--decals" in extras
        inactive = tile or adaptive or off
        binned = "--material-binning" in extras
        listed = rig.endswith("-inactive") and name == "T-hdr"
        self.image = default_image(rig, scene, signal)
        self.capture = None  # raw bytes replacing the image
        self.snapshot = None
        if "+snap" in flags or "+snap59" in flags:
            self.snapshot = (textured_fixture()["snapshot"] if rig.startswith("textured") else
                             stage_snapshot() if is_stage(rig) else
                             attached_snapshot(attached_kind(scene), 59 if "+snap59" in flags else frame)
                             if scene.startswith("decal-attached") else shared_folder() / "snapshot")
        self.status = 1 if overflow else 0
        self.log = ("MESHLETS checks 128 | failures 128 | FAIL\n" if overflow else "") + lobe_log(
            *(rows_lines() if "--debug-decals" in extras else []),
            *[line for switch, line in CONTROL_LINES.items() if switch in extras],
            *[LOBE_PASS.format(frame=at) for at in (63, 127) if "--debug-lobe-guide" in extras], status=self.status)
        self.report = {
            "hardware": {"effective_capabilities": "apple9" if "apple9" in extras else "apple10"},
            "meshlets": {"overflow_frames": 128 if overflow else 0},
            "passes": [OTHER_UNIT] + ([TILE_UNIT] if listed else []),
            "rendering": {"mip_bias_last": 0.0, "material_binning_requested": binned, "binned_frames_total": 128 if binned else 0,
                          "generic_frames_total": 0 if binned else 128,
                          "feature_binned_frames_total": 128 if binned and scene.startswith("decal-features-") else 0},
            "decals": {"effective": not inactive,
                       "inactive_reason": "tile resolve" if tile else "adaptive shading" if adaptive else "off" if off else "",
                       "count_last": 0 if inactive else decal_count(scene), "deferred_frames_total": 0,
                       "unapplied_overflow_frames_total": 128 if "no-overflow" in extras else 0,
                       "rejected_last": 1 if scene.startswith("decal-attached-orphan") else 0},
        }


# --- the mutations: each takes the canned runs of a case by name ----------------------------------------------------------------------

def change(name, at, value_of):
    """`name`'s capture holds `value_of(old)` at `at`: an array index, or a region of `pixel_in` followed by the rest of the index."""
    def mutate(runs):
        index = pixel_in(at[0]) + at[1:] if isinstance(at[0], str) else at
        image = np.array(runs[name].image)
        image[index] = value_of(image[index])
        runs[name].image = image
    return mutate


def paint(name, at, value):
    return change(name, at, lambda old: value)


def add(name, at, amount):
    return change(name, at, lambda old: old + np.float32(amount))


def next_float(name, at=(2, 3, 1)):
    """One value of `name`'s capture moved to the next representable float."""
    return change(name, at, lambda old: np.nextafter(old, np.float32(np.inf)))


def set_run(name, **values):
    return lambda runs: vars(runs[name]).update(values)


def patch(name, **sections):
    return lambda runs: merge(runs[name].report, sections)


def without(name, section):
    return lambda runs: runs[name].report.pop(section)


def both(*mutations):
    def mutate(runs):
        for mutation in mutations:
            mutation(runs)
    return mutate


def log_of(name, *lines, status=0):
    return set_run(name, log=lobe_log(*lines, status=status), status=status)


def cut(name, change):
    """`name`'s capture file is `change(the good bytes)`."""
    return lambda runs: setattr(runs[name], "capture", change(runs[name].image))


def refused_snapshot(name, **values):
    return lambda runs: setattr(runs[name], "snapshot", snapshots.write_snapshot(shared_folder() / "refused" / "-".join(values), **values))


def plain_run_differs(runs):
    """The image without the rig's flag differs, as with adaptive shading: only the flagged runs are compared."""
    runs["T-hdr"].image = runs["T-hdr"].image * 0.5


def scaled_box(runs):
    runs["FP-guide-albedo"].image = reference("footprint", 1.05)["albedo"].astype(np.float32)


def fill(name, region, value, share=1.0):
    """Channel 0 of the first `share` of a region's pixels, in raster order, set to `value`."""
    def mutate(runs):
        pixels = np.flatnonzero(region_mask(region))
        image = np.array(runs[name].image)
        image.reshape(-1, 3)[pixels[:int(share * len(pixels))], 0] = value
        runs[name].image = image
    return mutate


def reference_image(name, rig_name, scale):
    return set_run(name, image=reference(rig_name, scale)["albedo"].astype(np.float32))


def turn(name, rig_name, degrees, everywhere=False):
    """The unit normals of `name`'s capture turned by exactly `degrees`: the first pixel of the reference roi, or all of it."""
    def mutate(runs):
        reference = f16_reference.decal_normal_reference(stage_snapshot(), rig_name, normal_images(rig_name)[0])
        pixels = np.argwhere(reference["roi"])
        image = np.array(runs[name].image)
        for y, x in pixels if everywhere else pixels[:1]:
            n = image[y, x].astype(np.float64)
            axis = np.cross(n, (0.0, 0.0, 1.0))
            if np.linalg.norm(axis) < 1e-6:
                axis = np.cross(n, (1.0, 0.0, 0.0))
            axis /= np.linalg.norm(axis)
            image[y, x] = n * math.cos(math.radians(degrees)) + np.cross(axis, n) * math.sin(math.radians(degrees))
        runs[name].image = image
    return mutate


def narrow_footprint(name):
    """Only three pixels of the plane footprint outside the band stay captured: the band dominates."""
    def mutate(runs):
        surfaces = f16_reference.decal_normal_surfaces(stage_snapshot(), "normal-plane")
        core = np.nonzero(surfaces["inside"] & ~surfaces["band"])
        image = np.array(runs[name].image)
        image[core[0][3:], core[1][3:]] = 0.0
        runs[name].image = image
    return mutate


def scaled(name, region, factor):
    """`name`'s capture times `factor` over a region of the textured fixture."""
    def mutate(runs):
        image = np.array(runs[name].image)
        image[textured_fixture()[region]] *= np.float32(factor)
        runs[name].image = image
    return mutate


def scaled_part(name, factor):
    """Every 20th pixel of the textured roi."""
    def mutate(runs):
        roi = textured_fixture()["roi"]
        chosen = np.zeros(roi.shape, dtype=bool)
        chosen.ravel()[np.flatnonzero(roi.ravel())[::20]] = True
        image = np.array(runs[name].image)
        image[chosen] *= np.float32(factor)
        runs[name].image = image
    return mutate


def lift_undecorated(runs):
    """Three undecorated pixels leave their plane: only the no-plane rule of the fixture sees it."""
    fixture = textured_fixture()
    chosen = np.argwhere(fixture["valid"] & ~fixture["covered"] & ~fixture["alpha zero"])[:3]
    image = np.array(runs["G-shadow-position"].image)
    image[tuple(chosen.T)] += np.array([0, 0.01, 0], np.float32)
    runs["G-shadow-position"].image = image


PASS63, PASS127 = LOBE_PASS.format(frame=63), LOBE_PASS.format(frame=127)

# (name, case[:control], mutation, exit status)
CAPTURE_MUTANTS = [
    # pairs
    ("one 8-bit pixel", "equal-unlit", paint("B-hdr", (0, 0, 0), 0.35), 1),
    ("under the 8-bit step", "equal-unlit", paint("B-hdr", (0, 0, 0), 0.25 + 2.0 ** -20), 0),
    *[(f"one pixel of {signal}", "equal-ddgi", paint(f"B-{signal}", (3, 3, 1), 0.9), 1) for signal in GUIDES + ["direct"]],
    ("a negative normal component", "equal-clustered",
     both(paint("A-guide-normal", (3, 3, 2), -0.5), paint("B-guide-normal", (3, 3, 2), -0.25)), 1),
    ("equal negative normals", "equal-clustered",
     both(paint("A-guide-normal", (3, 3, 2), -0.5), paint("B-guide-normal", (3, 3, 2), -0.5)), 0),
    ("native differs from Apple9 by one bit", "equal-unlit-apple9", next_float("A-hdr"), 1),
    ("the Apple9 pair differs", "equal-unlit-apple9", paint("B-hdr-apple9", (0, 0, 0), 0.35), 1),
    ("published only", "equal-ddgi-hdr", paint("B-hdr", (slice(None), slice(None)), 0.9), 0),
    ("published only, rtrefl", "equal-rtrefl-hdr", paint("B-hdr", (slice(None), slice(None)), 0.9), 0),
    # inactive resolves
    *[row for rig in ("tile-inactive", "adaptive-inactive") for row in [
        (f"{rig}: the mask pass runs", rig, patch("T-hdr-inactive", passes=[OTHER_UNIT, TILE_UNIT]), 1),
        (f"{rig}: the mask pass fused", rig, patch("T-hdr-inactive", passes=[{"name": "Forward", "passes": ["Decal tile mask"]}]), 1),
        (f"{rig}: the plain run lists no mask pass", rig, patch("T-hdr", passes=[OTHER_UNIT]), 3),
        (f"{rig}: effective", rig, patch("T-hdr-inactive", decals={"effective": True}), 1),
        (f"{rig}: another reason", rig, patch("T-hdr-inactive", decals={"inactive_reason": "off"}), 1),
        (f"{rig}: differs from the off run", rig, paint("T-hdr-off", (0, 0, 0), 0.35), 1),
        (f"{rig}: decal rows applied", rig, patch("T-hdr-inactive", decals={"count_last": 3}), 3),
    ]],
    ("the plain tile run differs", "tile-inactive", plain_run_differs, 0),
    ("the plain adaptive run differs", "adaptive-inactive", plain_run_differs, 0),
    # appear, overflow, identities
    ("frame 59 is not the off run", "appear", next_float("AP-guide-albedo-f59"), 1),
    ("frame 60 is not the footprint", "appear", next_float("FP-guide-albedo-f60"), 1),
    ("decorated in overflow", "overflow-undecorated", next_float("AW-guide-albedo"), 1),
    ("unapplied frames not counted", "overflow-undecorated", patch("FP-guide-albedo", decals={"unapplied_overflow_frames_total": 100}), 1),
    ("overflow not forced", "overflow-undecorated", set_run("FP-guide-albedo", status=0, log=PIPELINES + "EXIT 0\n"), 3),
    ("overflow frames disagree", "overflow-undecorated", patch("FP-guide-albedo", meshlets={"overflow_frames": 5}), 3),
    *[(f"one bit in {name}", rig, next_float(name), 1) for rig, name in (
        ("async", "FP-guide-albedo-async"), ("transients", "FP-guide-albedo-transients"), ("reactive-temporal", "AW-reactive"),
        ("exact-all-guides", "EA-guide-normal"), ("exact-all-guides-material", "EA-guide-emission"),
        ("features-guides-apple9-native", "A-guide-material-apple9"), ("features-async", "A-guide-albedo-async"),
        ("features-transients", "A-guide-albedo-transients"))],
    # binning
    ("a binned pixel differs", "binning-restir", paint("BN-guide-albedo", (3, 3, 0), 0.9), 1),
    *[(f"{run} {counters}", rig, patch(run, rendering=counters), 3) for rig, run, counters in (
        ("binning-unlit", "BN-hdr", {"binned_frames_total": 0}), ("binning-unlit", "BN-hdr", {"generic_frames_total": 1}),
        ("binning-unlit", "GN-hdr", {"binned_frames_total": 128}), ("binning-unlit", "GN-hdr", {"generic_frames_total": 0}),
        ("binning-unlit", "BN-hdr", {"material_binning_requested": False}), ("binning-unlit", "BN-hdr", {"binned_frames_total": "128"}),
        ("features-binned", "BN-hdr", {"feature_binned_frames_total": 127}),
        ("binning-unlit", "BN-hdr", {"feature_binned_frames_total": 128}))],
    ("no rendering object", "binning-unlit", without("BN-hdr", "rendering"), 3),
    # lobe guide
    ("a FAIL line with exit 1", "features-lobe-guide", log_of("LG-B-hdr", PASS63, LOBE_FAIL.format(frame=127), status=1), 1),
    ("a FAIL line with exit 0", "features-lobe-guide", log_of("LG-B-hdr", PASS63, LOBE_FAIL.format(frame=127)), 3),
    *[(f"lobe guide: {label}", "features-lobe-guide", log_of("LG-A-hdr", *lines), 3) for label, lines in (
        ("one check", [PASS63]), ("three checks", [PASS63, PASS127, PASS127]), ("no check", []),
        ("not allocated", [f"LOBE-GUIDE check frame {at} | scene has no material features: guide not allocated | PASS" for at in (63, 127)]),
        ("skipped", [f"LOBE-GUIDE check frame {at} | skipped: producers not specialised yet (base fallback) | SKIP" for at in (63, 127)]),
        ("no extended pixel", [PASS63.replace("extended 24", "extended 0"), PASS127]),
        ("no pixel", [PASS63.replace("pixels 128", "pixels 0"), PASS127]))],
    ("lobe guide: exit 1 and no snapshot pass", "features-lobe-guide",
     log_of("LG-B-hdr", "LOBE-GUIDE check frame 63 | FAIL (snapshot pass did not run)", PASS127, status=1), 3),
    ("lobe guide: exit 1 and two passes", "features-lobe-guide", log_of("LG-B-hdr", PASS63, PASS127, status=1), 3),
    # validity of a run
    ("a signal in the log", "equal-unlit", set_run("A-hdr", status=-9, log=PIPELINES + "EXIT -9\n"), 3),
    ("EXIT line disagrees", "equal-unlit", set_run("A-hdr", log=PIPELINES + "EXIT 1\n"), 3),
    ("no EXIT line", "equal-unlit", set_run("A-hdr", log=PIPELINES), 3),
    ("non-zero exit", "equal-unlit", set_run("A-hdr", status=1, log=PIPELINES + "EXIT 1\n"), 3),
    ("no report", "equal-unlit", set_run("A-hdr", report=None), 3),
    ("report is not JSON", "equal-unlit", set_run("A-hdr", report="{not json"), 3),
    ("fallback draws", "equal-unlit", set_run("A-hdr", log=FALLBACKS + "EXIT 0\n"), 3),
    ("no pipelines line", "equal-unlit", set_run("A-hdr", log="EXIT 0\n"), 3),
    # both captures damaged alike: their bytes stay identical, so only the capture check rejects them
    *[(label, "async", both(*[cut(name, change) for name in ("FP-guide-albedo", "FP-guide-albedo-async")]), 3) for label, change in (
        ("a short capture", lambda image: pfm_bytes(image)[:-4]),
        ("a capture of another extent", lambda image: pfm_bytes(image[:, :-1])),
        ("a big-endian capture", lambda image: pfm_bytes(image).replace(b"-1.0", b"1.0")))],
    ("apple9 not effective", "equal-unlit-apple9", patch("A-hdr-apple9", hardware={"effective_capabilities": "apple10"}), 3),
    ("apple9 not effective, features", "features-guides-apple9-native",
     patch("A-guide-albedo-apple9", hardware={"effective_capabilities": "apple10"}), 3),
    ("three decals where one is", "equal-unlit", patch("A-hdr", decals={"count_last": 3}), 3),
    ("one decal row in a feature scene", "equal-features-unlit", patch("A-hdr", decals={"count_last": 3}), 3),
    ("one decal where three are", "async", patch("FP-guide-albedo", decals={"count_last": 1}), 3),
    ("a deferred frame", "equal-unlit", patch("A-hdr", decals={"deferred_frames_total": 1}), 3),
    ("a deferred binned frame", "binning-unlit", patch("BN-hdr", decals={"deferred_frames_total": 1}), 3),
    ("no decals object", "equal-unlit", without("A-hdr", "decals"), 3),
    # footprint
    *[(f"2^-9 inside, {signal}", "footprint", add(f"FP-{signal}", ("centre", channel), 2.0 ** -9), 1)
      for signal, channel in (("guide-albedo", 0), ("guide-material", 2))],
    ("2^-11 inside", "footprint", add("FP-guide-albedo", ("centre", 0), 2.0 ** -11), 0),
    ("an error in the band", "footprint", add("FP-guide-albedo", ("band inside",), 0.25), 0),
    ("a plane pixel not grey when parked", "footprint", paint("AW-guide-albedo", ("plane outside",), 0.6), 1),
    ("a grey sky pixel when parked", "footprint", paint("AW-guide-albedo", ("corner",), 0.5), 1),
    ("Apple9 bytes differ", "footprint-apple9", add("FP-guide-material-apple9", ("centre", 1), 2.0 ** -20), 1),
    ("a jittered snapshot", "footprint", refused_snapshot("FP-guide-albedo", jitter=(0.25, 0.0)), 3),
    ("no snapshot", "footprint", set_run("FP-guide-albedo", snapshot=None), 3),
    # outside the footprint
    ("1 ULP outside", "outside-restir", next_float("FP-guide-normal", ("outside", 0)), 1),
    ("1 ULP in the band", "outside-restir", next_float("FP-guide-normal", ("band", 0)), 0),
    ("1 ULP inside the footprint", "outside-restir", next_float("FP-guide-normal", ("inside", 0)), 0),
    ("1 ULP in the reactive", "outside-restir-resolve", next_float("FP-reactive", ("outside", 2)), 1),
    ("1 ULP in the unlit hdr", "outside-unlit", next_float("FP-hdr", ("outside", 2)), 1),
    ("an orthographic snapshot", "outside-restir", refused_snapshot("FP-guide-albedo", projection="orthographic"), 3),
    # controls: 1 when the planted difference is seen, 0 when it is not
    *[row for case in FROZEN if case.endswith((":decals-off", ":after-guides")) for row in [
        (f"{case} discriminates", case, paint(FROZEN[case][0][0], (1, 1, 1), 0.9), 1),
        (f"{case} does not", case, lambda runs: None, 0)]],
    *[row for case in ("binning-unlit:binning-no-marker", "binning-restir:binning-no-marker") for row in [
        (f"{case} discriminates", case, paint("BN-hdr-nomarker", (1, 1, 1), 0.9), 1),
        (f"{case} does not", case, lambda runs: None, 0),
        (f"{case} without binning", case, patch("BN-hdr-nomarker", rendering={"binned_frames_total": 0}), 3)]],
    ("box scaled", "footprint:box-scaled", lambda runs: None, 1),
    ("the engine follows the scaled box", "footprint:box-scaled", scaled_box, 0),
    ("identity", "outside-restir:identity", lambda runs: None, 1),
    ("identity of two equal images", "outside-restir:identity",
     lambda runs: setattr(runs["FP-guide-albedo"], "image", runs["AW-guide-albedo"].image), 0),
    # decal normals
    ("0.3 degrees on the plane", "normal", turn("G-guide-normal", "normal-plane", 0.3), 1),
    ("0.1 degrees on the plane", "normal", turn("G-guide-normal", "normal-plane", 0.1), 0),
    ("0.3 degrees on the sphere alone", "normal", turn("S-guide-normal", "normal-sphere", 0.3), 1),
    ("the band dominates the footprint", "normal", narrow_footprint("G-guide-normal"), 3),
    ("three decals on a normal case", "normal", patch("G-guide-normal", decals={"count_last": 3}), 3),
    ("lerp: one degree over the sphere", "normal:normal-lerp", turn("S-guide-normal-lerp", "normal-sphere", 1.0, everywhere=True), 1),
    ("lerp: the reference", "normal:normal-lerp", lambda runs: None, 0),
    ("lerp: no control line", "normal:normal-lerp", log_of("S-guide-normal-lerp"), 3),
    ("lerp: the control line twice", "normal:normal-lerp", log_of("S-guide-normal-lerp", LERP_LINE, LERP_LINE), 3),
    ("lerp: not a number", "normal:normal-lerp", turn("S-guide-normal-lerp", "normal-sphere", math.nan), 3),
    ("a normal that is not a number", "normal", paint("G-guide-normal", ("normal roi",), math.nan), 1),
    ("a guide normal that is not a number", "normal-resolve", paint("G-guide-normal", ("normal roi",), math.nan), 1),
    ("native differs from Apple9", "normal-apple9", turn("S-guide-normal", "normal-sphere", 0.01), 1),
    ("resolve 2^-9 from the guide", "normal-resolve", add("G-resolve-normal", ("normal roi", 0), 2.0 ** -9), 1),  # 0.11 degrees: within DEC-4, over 2^-10
    *[(f"one bit in {name}", rig, next_float(name, ("normal roi", 0)), 1) for rig, name in (
        ("normal-rtrefl", "X-guide-normal"), ("normal-async", "G-guide-normal-async"),
        ("normal-transients", "G-guide-normal-transients"))],
    ("a bit outside the footprint", "outside-normal", next_float("G-resolve-normal", ("floor outside", 0)), 1),
    *[(f"a bit outside the footprint, {name}", "outside-normal", next_float(name, (region, 0)), 1) for name, region in (
        ("G-guide-normal", "floor outside"), ("S-guide-normal", "sphere floor outside"),
        ("S-resolve-normal", "sphere floor outside"))],
    ("a bit inside the footprint", "outside-normal", next_float("G-resolve-normal", ("normal roi", 0)), 0),
    ("a bit in the floor band", "outside-normal", next_float("G-guide-normal", ("floor band", 0)), 0),
    *[(f"a bit anywhere in the whole image, {name}", "outside-shade", next_float(name, ("clear", 0)), 1)
      for name in ("E-guide-normal", "E-resolve-normal", "K-guide-normal")],
    # decal emission
    ("2e-5 more in D1", "emission", add("E-hdr", ("d1 core", 2), 2e-5), 1),
    ("a bit outside every footprint", "emission", next_float("E-hdr", ("clear", 0)), 1),
    ("1 more in D1's band", "emission", add("E-hdr", ("d1 band", 0), 1.0), 0),
    ("a bit in the band outside every footprint", "emission", next_float("E-hdr", ("clear band", 0)), 0),
    ("a bit in the emission guide", "emission-guide", next_float("E-guide-emission-ssr", ("clear", 0)), 1),
    ("a bit in the emission guide without SSR", "emission-guide", next_float("E-guide-emission", ("clear", 0)), 1),
    ("planted emission guide seen", "emission-guide:emission-guide", add("E-guide-emission-control", ("clear", 0), 0.1), 1),
    ("planted emission guide unseen", "emission-guide:emission-guide", lambda runs: None, 0),
    ("planted emission guide without its line", "emission-guide:emission-guide", log_of("E-guide-emission-control"), 3),
    ("5e-5 in D1 under SSR", "emission-ssr", add("E-hdr-ssr", ("d1 core", 0), 5e-5), 0),
    ("1.5e-4 in D1 under SSR", "emission-ssr", add("E-hdr-ssr", ("d1 core", 0), 1.5e-4), 1),
    ("unapplied overflow frames", "emission-overflow", patch("O-hdr", decals={"unapplied_overflow_frames_total": 128}), 1),
    ("unapplied overflow frames when parked", "emission-overflow",
     patch("P-hdr", decals={"unapplied_overflow_frames_total": 128}), 1),
    ("a parked run that fails", "emission", set_run("F-hdr", status=1, log=PIPELINES + "EXIT 1\n"), 3),
    # textured decals
    *[(f"10 % over a twentieth of the roi, {rig}", rig, scaled_part("G-guide-albedo", 1.10), 1)
      for rig in ("textured", "textured-mirrored")],
    ("1 % on the magnified set: validation (a) alone", "textured", scaled("G-guide-albedo", "magnified", 1.01), 1),
    ("three decals where four are", "textured", patch("G-guide-albedo", decals={"count_last": 3}), 3),
    ("positions off every plane", "textured", lift_undecorated, 3),
    ("no mip bias", "textured", patch("G-guide-albedo", rendering={"mip_bias_last": None}), 3),
    *[(f"one bit, {rig}", rig, next_float(name), 1) for rig, name in (
        ("textured-clustered", "C-guide-albedo"), ("textured-async", "G-guide-albedo-async"),
        ("textured-transients", "G-guide-albedo-transients"), ("textured-apple9", "G-guide-albedo"))],
    ("the 1x1 pair differs, unlit", "textured-1x1-unlit", add("B-hdr", (3, 3, 0), 0.2), 1),
    ("the 1x1 pair differs, restir", "textured-1x1-restir", add("B-guide-albedo", (3, 3, 0), 0.2), 1),
    ("a bit where alpha is 0", "textured-alpha-edge", next_float("G-guide-albedo", ("alpha zero", 0)), 1),
    ("a material bit where alpha is 0", "textured-alpha-edge", next_float("G-guide-material", ("alpha zero", 0)), 1),
    ("a bit where alpha is not 0", "textured-alpha-edge", next_float("G-guide-albedo", ("covered", 0)), 0),
    ("quad: 30 % at the depth edges", "textured:quad-derivatives", scaled("G-guide-albedo-quad", "edges", 1.30), 1),
    ("quad: the reference", "textured:quad-derivatives", lambda runs: None, 0),
    ("quad: validation (a) broken", "textured:quad-derivatives",
     both(scaled("G-guide-albedo-quad", "edges", 1.30), scaled("G-guide-albedo-quad", "magnified", 1.01)), 3),
    ("quad: no control line", "textured:quad-derivatives", log_of("G-guide-albedo-quad"), 3),
    ("quad: the control line twice", "textured:quad-derivatives", log_of("G-guide-material-quad", QUAD_LINE, QUAD_LINE), 3),
    # attached decals: the post inside the box is bit equal to the parked scene (DEC-8)
    *[(f"a decorated post, {rig_name}", "attach", paint(f"{tag}-guide-albedo", (f"{rig_name}:foreign", 0), 0.9), 1)
      for tag, rig_name in (("AT", "attached"), ("AH", "attached-hier"), ("AM", "attached-mirrored"))],
    ("a post bit in the band", "attach", next_float("AT-guide-albedo", ("attached:foreign band", 0)), 0),
    ("a bit outside the box", "attach", next_float("AT-guide-albedo", ("attached:outside", 0)), 0),
    ("attach: every mask pixel moved", "attach:attach", fill("AT-guide-albedo-corrupt", "attached:foreign", 0.1), 1),
    ("attach: moved by 0.25", "attach:attach", fill("AT-guide-albedo-corrupt", "attached:foreign", 0.25), 0),
    ("attach: 89 % moved", "attach:attach", fill("AT-guide-albedo-corrupt", "attached:foreign", 0.1, share=0.89), 0),
    ("attach: 91 % moved", "attach:attach", fill("AT-guide-albedo-corrupt", "attached:foreign", 0.1, share=0.91), 1),
    ("attach: no control line", "attach:attach", log_of("AT-guide-albedo-corrupt"), 3),
    # draw order (DEC-9)
    ("one creation order differs", "order", next_float("OR-o3"), 1),
    ("order: the overlap reversed", "order:order",
     both(fill("OR-o0", "order:ab", 0.1), fill("OR-o1-corrupt", "order:ab", 0.9)), 1),
    ("order: moved by 0.7", "order:order",
     both(fill("OR-o0", "order:ab", 0.1), fill("OR-o1-corrupt", "order:ab", np.float32(0.1) + np.float32(0.7))), 0),
    ("order: no control line", "order:order", log_of("OR-o1-corrupt"), 3),
    # the footprint on the panel (DEC-2)
    *[(f"an error on the panel, {rig_name}", "attached-footprint", add(f"{tag}-guide-albedo", (f"{rig_name}:inside", 0), 0.3), 1)
      for tag, rig_name in (("AT", "attached"), ("AH", "attached-hier"), ("AM", "attached-mirrored"))],
    ("a captured point off the panel", "attached-footprint", add("AM-shadow-position", ("attached-mirrored:inside",), 0.01), 1),
    ("attached box scaled", "attached-footprint:box-scaled", lambda runs: None, 1),
    ("attached box: the scaled image", "attached-footprint:box-scaled", reference_image("AT-guide-albedo", "attached", 1.05), 0),
    ("order footprint: albedo", "order-footprint", paint("OF-guide-albedo", ("order:inside", 0), 0.0), 1),
    ("order footprint: material", "order-footprint", add("OF-guide-material", ("order:inside", 1), 0.3), 1),
    ("swapped order footprint", "order-swapped", paint("SW-guide-albedo", ("order-swapped:inside", 0), 0.0), 1),
    ("order box scaled", "order-footprint:box-scaled", lambda runs: None, 1),
    ("order box: the scaled image", "order-footprint:box-scaled", reference_image("OF-guide-albedo", "order", 1.05), 0),
    # outside the attached footprint (DEC-3)
    ("attached: a bit outside", "attached-outside", next_float("FP-guide-material", ("attached:outside", 1)), 1),
    ("attached: inside the footprint", "attached-outside", next_float("FP-guide-albedo", ("attached:inside", 0)), 0),
    ("attached: in the band", "attached-outside", next_float("FP-guide-normal", ("attached:band", 0)), 0),
    ("attached unlit: a bit outside", "attached-outside-unlit", next_float("FP-hdr", ("attached:outside", 0)), 1),
    ("attached identity: a bit inside", "attached-outside:identity", next_float("FP-guide-albedo", ("attached:inside", 0)), 1),
    ("attached identity: no difference", "attached-outside:identity", lambda runs: None, 0),
    # the decal of a destroyed panel
    *[(f"orphan: {label}", "attached-orphan", next_float(f"SU-guide-{signal}", (region, 0)), expected) for label, signal, region, expected in (
        ("a bit outside", "emission", "attached:outside", 1), ("a bit around the panel of frame 59", "albedo", "orphan:ring 59", 0),
        ("a bit around the panel of frame 70", "normal", "orphan:ring 70", 0))],
    ("orphan-reuse: a bit outside", "attached-orphan-reuse", next_float("SU-guide-albedo", ("attached:outside", 0)), 1),
    ("orphan: nothing rejected", "attached-orphan", patch("SU-guide-normal", decals={"rejected_last": 0}), 1),
    ("orphan: a rows pass", "attached-orphan", patch("SU-guide-normal", passes=[{"name": "Decal rows", "passes": []}]), 1),
    # the checked runs
    ("rows: a FAIL rows line", "attached-rows", log_of("RW-hier", *rows_lines(at7=(CHECK_PASS, ROWS_FAIL)), status=1), 1),
    ("rows: a FAIL check line", "attached-rows", log_of("RW-hier", *rows_lines(at7=(CHECK_FAIL, ROWS_PASS)), status=1), 1),
    ("rows: exit 1 without FAIL", "attached-rows", log_of("RW-hier", *rows_lines(), status=1), 3),
    *[(f"rows: {label}", "attached-rows", log_of("RW-attached", *lines), 1) for label, lines in (
        ("an absent frame", rows_lines(at9=("DECALS check frame {frame} | absent",))),
        ("no rows line", rows_lines(at9=(CHECK_PASS,))),
        ("attached 0", rows_lines(at9=(CHECK_PASS, ROWS_PASS.replace("attached 1", "attached 0")))),
        ("127 frames", rows_lines(127)), ("a duplicated frame", rows_lines() + rows_lines(1)),
        ("an unknown line", rows_lines() + ["DECALS something else"]))],
    ("rows mask: a failed check", "attached-rows:mask", log_of("RW-mask", *rows_lines(at4=(CHECK_FAIL, ROWS_PASS)), status=1), 1),
    ("rows mask: every check passes", "attached-rows:mask", lambda runs: None, 0),
    ("a FAIL line without --debug-decals", "equal-unlit", log_of("A-hdr", ROWS_FAIL.format(frame=5), status=1), 3),
    # path matrix
    ("attached Apple9 bytes differ", "attached-apple9", next_float("AT-guide-material-apple9"), 1),
    ("attached Apple9: the footprint is wrong", "attached-apple9",
     both(*[add(name, ("attached:inside", 0), 0.3) for name in ("AT-guide-albedo", "AT-guide-albedo-apple9")]), 1),
    ("attached apple9 not effective", "attached-apple9",
     patch("AT-guide-albedo-apple9", hardware={"effective_capabilities": "apple10"}), 3),
    ("attached async differs", "attached-async", next_float("AT-guide-albedo-async"), 1),
    ("attached transients: a FAIL rows line", "attached-transients",
     log_of("AT-guide-albedo-transients", *rows_lines(at3=(CHECK_PASS, ROWS_FAIL)), status=1), 1),
    ("attached temporal is published only", "attached-temporal", paint("FP-hdr", (0, 0, 0), 0.9), 0),
    # DEC-6: the meshlet path against the forced overflow (dec6_masks places the footprints and the band)
    ("dec6: albedo within the bound", "decal-footprint", add("O-guide-albedo", (2, 2, 1), 1.9e-3), 0),
    ("dec6: albedo over the bound", "decal-footprint", add("O-guide-albedo", (2, 2, 1), 2.1e-3), 1),
    ("dec6: roughness is judged", "decal-footprint", add("O-guide-material", (2, 2, 0), 3e-3), 1),
    ("dec6: metallic is not", "decal-footprint", add("O-guide-material", (2, 2, 1), 0.5), 0),
    ("dec6: the reference band", "decal-footprint", add("O-guide-albedo", (0, 15, 0), 0.5), 0),
    ("dec6: the capture band", "decal-footprint",
     both(paint("M-guide-albedo", (3, 7), 0.8), paint("O-guide-albedo", (3, 7), 0.8), add("O-guide-albedo", (3, 7, 0), 0.5)), 0),
    ("dec6: written in one capture only", "decal-footprint", paint("O-guide-albedo", (5, 5), 0.0), 0),
    ("dec6: below 90 % outside the band", "decal-footprint", paint("M-guide-albedo", (slice(None), slice(0, 8, 2)), 0.9), 3),
    ("material: occlusion is judged", "decal-footprint+material", add("O-guide-material", (2, 2, 2), 3e-3), 1),
    ("material: roughness is not", "decal-footprint+material", add("O-guide-material", (2, 2, 0), 0.5), 0),
    ("hdr: every mean within the bound", "decal-footprint+hdr", add("O-hdr", (slice(None),), 1.9e-3), 0),
    ("hdr: one footprint over it", "decal-footprint+hdr", add("O-hdr", (slice(4, 8), slice(8, 12)), 2.1e-3), 1),
    ("hdr: a footprint without a roi pixel", "decal-footprint+hdr", paint("M-guide-albedo", (slice(0, 4), slice(0, 4)), 0.0), 3),
    ("unlit: hdr is judged", "decal-footprint-unlit", add("O-hdr", (slice(4, 8), slice(8, 12)), 2.1e-3), 1),
    ("apple9: native bytes differ", "decal-footprint+apple9", next_float("O-guide-albedo"), 1),
    ("apple9: the forced Apple9 run differs", "decal-footprint+apple9",
     both(add("O-guide-albedo", (2, 2, 0), 3e-3), add("O-guide-albedo-apple9", (2, 2, 0), 3e-3)), 1),
    ("overflow pair: one pixel", "decal-equals-material-unlit+pair", add("B-hdr", (3, 3, 0), 0.1), 1),
    *[(f"an unapplied overflow frame, {case}", case, patch(name, decals={"unapplied_overflow_frames_total": 128}), 1)
      for case, name in (("decal-footprint", "O-guide-albedo"), ("decal-textured", "O-hdr"), ("decal-normal-plane", "O-hdr"),
                         ("decal-equals-material-unlit+pair", "B-hdr"))],
    ("overflow not forced", "decal-footprint", log_of("O-guide-albedo"), 3),
    ("lobe guide: a FAIL on the meshlet run", "decal-features-restir+lobe-guide", log_of("M-hdr", LOBE_PASS.format(frame=63),
                                                                                       LOBE_FAIL.format(frame=127), status=1), 1),
    ("lobe guide: a FAIL on the overflow run", "decal-features-restir+lobe-guide",
     log_of("O-hdr", "MESHLETS checks 128 | failures 128 | FAIL", LOBE_PASS.format(frame=63), LOBE_FAIL.format(frame=127), status=1), 3),
    ("no-overflow: no difference", "decal-footprint:no-overflow", lambda runs: None, 0),
    ("no-overflow: the meshlet path decorates", "decal-footprint:no-overflow", paint("M-guide-albedo", (slice(None),), 0.9), 1),
    ("no-overflow: the switch did not act", "decal-footprint:no-overflow",
     patch("O-guide-albedo-noov", decals={"unapplied_overflow_frames_total": 0}), 3),
    ("no-overflow textured", "decal-textured:no-overflow", add("M-guide-albedo", (slice(0, 4), slice(0, 4)), 0.4), 1),
    ("no-overflow normal", "decal-normal-plane:no-overflow", paint("O-guide-normal-noov", (2, 2), (0.6, 0.8, 0.0)), 1),
    ("no-overflow normal: not a number", "decal-normal-plane:no-overflow", paint("O-guide-normal-noov", (2, 2), math.nan), 3),
    # DEC-6 textured: mean abs per channel and footprint
    ("textured: one channel of one decal", "decal-textured", add("O-guide-material", (slice(0, 4), slice(0, 4), 1), 3e-3), 1),
    ("textured: half the error on both", "decal-textured",
     both(add("O-guide-material", (slice(0, 4), slice(0, 4), 1), 1.5e-3),
          add("O-guide-material", (slice(4, 8), slice(8, 12), 1), 1.5e-3)), 0),
    ("textured: an albedo channel", "decal-textured", add("O-guide-albedo", (slice(4, 8), slice(8, 12), 1), 3e-3), 1),
    ("textured: below 90 % judged", "decal-textured", paint("O-guide-albedo", (slice(0, 2), slice(0, 4)), 0.0), 3),
    ("textured: no mip bias", "decal-textured", patch("M-guide-albedo", rendering={"mip_bias_last": None}), 3),
    # DEC-6 normal: max angle of the guide normal, on a unit vector turned about z
    *[(f"normal: {degrees} degrees", "decal-normal-plane",
       paint("O-guide-normal", (2, 2), (math.sin(math.radians(degrees)), math.cos(math.radians(degrees)), 0.0)), expected)
      for degrees, expected in ((0.1, 0), (0.3, 1))],
    ("normal: not a number", "decal-normal-plane", paint("O-guide-normal", (2, 2), math.nan), 1),
    ("normal: the band is not judged", "decal-normal-plane", paint("O-guide-normal", (0, 0), (1.0, 0.0, 0.0)), 0),
    ("normal: below 90 % valid", "decal-normal-plane",  # 8 footprint pixels stay valid, one of them band
     both(paint("O-guide-normal", (slice(4, 8), slice(8, 12)), 0.0), paint("O-guide-normal", (slice(2, 4), slice(0, 4)), 0.0)), 3),
]


class CaptureCases(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="decal-check-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        ps = self.tmp / "ps.txt"
        ps.write_text("")
        self.start(mock.patch.dict(os.environ, {"F16_GPU_LOCK_PS_FILE": str(ps)}))
        self.outdir = self.tmp / "out"

    def start(self, patcher):
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_case(self, case, mutate=lambda runs: None, patched_run=None):
        """Runs `case` (`rig` or `rig:control`) on its mutated canned outputs, in a fresh renderer."""
        rig, _, control = case.partition(":")
        shutil.rmtree(self.tmp / "renderer", ignore_errors=True)
        shutil.rmtree(self.outdir, ignore_errors=True)
        (self.tmp / "renderer").mkdir()
        self.renderer = FakeRenderer(self.tmp / "renderer")
        width, height = extent_of(rig)
        runs = {row[0]: CannedRun(rig, row) for row in FROZEN[case]}
        mutate(runs)
        for name, run in runs.items():
            capture = run.capture if run.capture is not None else pfm_bytes(run.image)
            self.renderer.can(run.log, run.status, run.report, run=name, capture=stored(capture), snapshot=run.snapshot)
        small = TOOL_BASE.replace("1280x720", f"{width}x{height}")
        if is_dec6(rig):  # their references are the typed masks of dec6_masks
            masks = dec6_masks()
            self.references = []
            for name in ("decal_reference", "decal_textured_reference", "decal_normal_surfaces"):
                def fake(*arguments, name=name):
                    self.references.append((name, arguments[-2] if name == "decal_textured_reference" else arguments[1]))
                    return masks
                patcher = mock.patch.object(f16_reference, name, fake)
                patcher.start()
                self.addCleanup(patcher.stop)
        argv = [str(self.renderer.path), str(self.outdir), rig] + (["--control", control] if control else [])
        out, err = io.StringIO(), io.StringIO()
        # the 64 x 32 fixture has far fewer magnified pixels than the gate's extent
        magnified = 1 if rig.startswith("textured") else decal_check.D0_MAGNIFIED_MIN_PX
        with mock.patch.object(decal_check, "BASE", small), mock.patch.object(decal_check, "D0_MAGNIFIED_MIN_PX", magnified), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            if patched_run is None:
                code = decal_check.main(argv)
            else:
                with mock.patch.object(subprocess, "run", patched_run):
                    code = decal_check.main(argv)
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code

    def summary(self):
        return json.loads((self.outdir / "summary.json").read_text())

    def assert_verdict(self, code, expected):
        self.assertEqual(code, expected, self.stdout + self.stderr)
        self.assertEqual(self.summary()["exit"], expected)

    def command(self, case, row):
        """The argv of a frozen run, without the binary."""
        name, scene, signal, frame, mode, flags, extras = row
        base = CAPTURE_BASE.format(scene=scene).replace("1280x720", "{}x{}".format(*extent_of(case.partition(":")[0])))
        if "+timing" in flags:
            base = base.replace(" --no-gpu-timing", "")
        # the SSR extras replace two values of the mode
        options = MODES[mode]
        if " ".join(extras).startswith(SSR):
            options, extras = options.replace("--reflections off", "--reflections ssr").replace("denoise off", "denoise custom"), extras[4:]
        command = base.split() + options.split() + extras + [
            "--capture-linear", f"{self.outdir}/{name}.pfm", "--capture-linear-frame", str(frame), "--capture-linear-signal", signal]
        if "+snap" in flags or "+snap59" in flags:
            command += ["--export-reference", f"{self.outdir}/{name}-snap", "--export-reference-frame",
                        "59" if "+snap59" in flags else str(frame)]
        return command + ["--report", f"{self.outdir}/{name}.json"]

    def test_every_case_and_control_has_its_frozen_runs(self):
        cases = set(decal_check.RIGS) | {f"{rig}:{control}" for rig, spec in decal_check.RIGS.items() for control in spec["controls"]}
        self.assertEqual(cases, set(FROZEN))

    def test_every_case_passes_with_its_commands(self):
        for case in FROZEN:
            if ":" in case:
                continue
            with self.subTest(case=case):
                self.assert_verdict(self.run_case(case), 0)
                self.assertEqual(self.renderer.calls(), [self.command(case, row) for row in FROZEN[case]])

    def test_every_control_runs_only_its_runs(self):
        for case in FROZEN:
            if ":" not in case:
                continue
            with self.subTest(case=case):
                self.run_case(case)
                self.assertEqual(self.renderer.calls(), [self.command(case, row) for row in FROZEN[case]])

    def test_mutants(self):
        for name, case, mutate, expected in CAPTURE_MUTANTS:
            with self.subTest(mutant=name):
                self.assert_verdict(self.run_case(case, mutate), expected)

    def test_a_dec8_mask_below_its_minimum_is_an_invalid_run(self):
        self.assert_verdict(self.run_case("attach"), 0)
        smallest = min(entry["mask_pixels"] for entry in self.summary()["attach"].values())
        for minimum, expected in ((smallest, 0), (smallest + 1, 3)):
            with self.subTest(minimum=minimum), mock.patch.object(decal_check, "DEC8_MIN_MASK_PIXELS", minimum):
                self.assert_verdict(self.run_case("attach"), expected)

    def test_an_empty_region_is_an_invalid_run(self):
        real = f16_reference.decal_reference

        def filled(value):
            def found(*arguments):
                arrays = real(*arguments)
                return dict(arrays, inside=np.full_like(arrays["inside"], value))
            return found

        for case, value in (("attached-footprint", 0), ("order:order", 0), ("attached-outside", 1)):
            with self.subTest(case=case), mock.patch.object(f16_reference, "decal_reference", filled(value)):
                self.assert_verdict(self.run_case(case), 3)

    def test_a_stale_output_never_stands_in_for_the_one_of_a_run(self):
        def stale_snapshot(runs):  # the engine refuses to export over a folder, the stand-in copies into it
            (self.outdir / "FP-guide-albedo-snap").mkdir(parents=True)

        def stale_report(runs):
            self.outdir.mkdir()
            (self.outdir / "A-hdr.json").write_text(json.dumps(runs["A-hdr"].report))
            runs["A-hdr"].report = None

        self.assert_verdict(self.run_case("footprint", stale_snapshot), 0)
        self.assert_verdict(self.run_case("equal-unlit", stale_report), 3)

    def test_each_dec6_case_judges_against_its_own_reference(self):
        expected = {"decal-footprint": ("decal_reference", "footprint"), "decal-footprint-half": ("decal_reference", "footprint-half"),
                    "decal-footprint-mirrored": ("decal_reference", "footprint"), "decal-footprint-vc": ("decal_reference", "footprint"),
                    "decal-footprint-away": ("decal_reference", "footprint-away"), "decal-attached": ("decal_reference", "attached"),
                    "decal-order": ("decal_reference", "order"), "decal-textured": ("decal_textured_reference", "textured"),
                    "decal-normal-plane": ("decal_normal_surfaces", "normal-plane"),
                    "decal-normal-sphere": ("decal_normal_surfaces", "normal-sphere")}
        for case, call in expected.items():
            with self.subTest(case=case):
                self.assert_verdict(self.run_case(case), 0)
                self.assertEqual(self.references[-1], call)
        self.assertIn("facing_subset_max_angle_degrees", self.summary()["signals"]["guide-normal"])

    def test_a_failed_area_validation_fails_the_gate(self):
        real = f16_reference.decal_validate_areas
        with mock.patch.object(f16_reference, "decal_validate_areas", lambda *arguments: dict(real(*arguments), ok=False)):
            for case in ("footprint", "footprint-half", "footprint-mirrored", "footprint-apple9"):
                with self.subTest(case=case):
                    self.assert_verdict(self.run_case(case), 1)
                    self.assertIn("validation (b)", self.summary()["reason"])

    def test_the_summary_publishes_the_differences(self):
        self.run_case("equal-unlit", paint("B-hdr", (0, 0, 0), 0.25 + 2.0 ** -20))
        self.assertEqual(self.summary()["pairs"]["hdr"], {"px8": 0, "bitwise": 1, "max_ulp": 32})
        self.run_case("outside-restir", next_float("FP-guide-normal", ("outside", 0)))
        self.assertEqual(self.summary()["outside"]["signals"]["guide-normal"], {"worst_ulp": 1, "bitwise_px": 1})

    def test_the_summary_publishes_the_normal_and_emission_numbers(self):
        self.run_case("normal", turn("G-guide-normal", "normal-plane", 0.3))
        published = self.summary()["published"]["dec4"]
        self.assertEqual(sorted(published), ["G-guide-normal@normal-plane", "S-guide-normal@normal-sphere"])
        plane = published["G-guide-normal@normal-plane"]
        self.assertAlmostEqual(plane["roi"]["max"], 0.3, places=3)
        self.assertGreater(plane["validation"]["mapped"]["pixels"], 0)
        self.assertGreater(published["S-guide-normal@normal-sphere"]["facing_excluded_pixels"], 0)
        self.run_case("normal-mirrored")
        self.assertIsNone(self.summary()["published"]["dec4"]["M-guide-normal@normal-plane-mirrored"]["validation"]["mapped"])
        self.run_case("emission-unlit")
        self.assertEqual(sorted(self.summary()["published"]["unlit"]), ["U-hdr-Q-hdr", "UO-hdr-QO-hdr"])

        def half_emissive(runs):
            image = np.array(runs["E-hdr-fog"].image)
            image[emission_regions()["d1"]] -= EMISSIVE * np.float32(0.5)
            runs["E-hdr-fog"].image = image

        self.assert_verdict(self.run_case("emission-fog", half_emissive), 0)
        for field in ("min", "mean", "max"):
            np.testing.assert_allclose(self.summary()["published"]["fog"][field], (0.5, 0.5, 0.5), atol=1e-6, rtol=0)

    def test_the_summary_publishes_the_textured_numbers(self):
        self.assert_verdict(self.run_case("textured"), 0)
        dec5 = self.summary()["dec5"]
        self.assertLessEqual(dec5["p99"], 1e-6)
        self.assertEqual(dec5["validation_a"]["pixels"], int(textured_fixture()["magnified"].sum()))
        self.assertTrue(dec5["validation_c"]["ok"])
        self.assertEqual((dec5["no_plane"], len(dec5["material_p99"])), (0, 3))
        self.run_case("textured:quad-derivatives", scaled("G-guide-albedo-quad", "edges", 1.30))
        self.assertGreater(self.summary()["dec5"]["p99_edge"], 0.02)
        self.run_case("textured-alpha-edge", next_float("G-guide-albedo", ("alpha zero", 0)))
        self.assertEqual(self.summary()["alpha_edge"]["differing"]["G-guide-albedo"], 1)
        self.assert_verdict(self.run_case("textured-unlit-temporal", add("T-hdr", (slice(None),), 0.01)), 0)
        self.assertAlmostEqual(self.summary()["temporal"]["mean_abs"], 0.01, places=6)
        self.assertEqual(self.summary()["temporal"]["mip_bias_last"], {"U-hdr": 0.0, "T-hdr": 0.0})

    def test_a_fixture_that_cannot_discriminate_is_an_invalid_run(self):
        real = f16_reference.decal_textured_reference

        def without_alpha_zero(*args, **kwargs):
            found = real(*args, **kwargs)
            found["alpha_zero"] = np.zeros_like(found["alpha_zero"])
            return found

        textured_fixture()
        with mock.patch.object(f16_reference, "decal_textured_reference", without_alpha_zero):
            self.assert_verdict(self.run_case("textured-alpha-edge"), 3)
        self.run_case("textured")
        with mock.patch.object(decal_check, "BASE", TOOL_BASE.replace("1280x720", "64x32")):  # the gate's own minimum of magnified pixels
            argv = [str(self.renderer.path), str(self.outdir), "textured"]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assert_verdict(decal_check.main(argv), 3)
        self.assertIn("validation (a)", self.summary()["reason"])

    def test_a_case_stops_at_its_first_invalid_run(self):
        self.assert_verdict(self.run_case("equal-clustered", set_run("B-hdr", log="EXIT 0\n")), 3)
        self.assertEqual(len(self.renderer.calls()), 2)
        self.assertEqual(len(self.stderr.strip().splitlines()), 1)

    def test_diagnostic_variables_reach_only_the_control_run_that_sets_them(self):
        with mock.patch.dict(os.environ, {NO_MARKER: "1", "PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE": "pre-pack"}):
            self.run_case("equal-unlit")
            self.assertEqual(self.renderer.environments(), [[], []])
            self.run_case("binning-unlit:binning-no-marker")
            self.assertEqual(self.renderer.environments(), [[f"{NO_MARKER}=1"], []])

    def test_a_signal_a_timeout_or_a_crash_is_an_invalid_run(self):
        real = subprocess.run

        def killed(*args, **kwargs):
            return subprocess.CompletedProcess(real(*args, **kwargs).args, -6)

        def hung(*args, **kwargs):
            raise subprocess.TimeoutExpired(args[0], 120)

        def broken(*args, **kwargs):
            raise PermissionError("denied")

        for patched, reason in ((killed, "signal 6"), (hung, "timed out"), (broken, "PermissionError")):
            for case in ("equal-unlit", "equal-unlit:decals-off"):
                with self.subTest(reason=reason, case=case):
                    self.assert_verdict(self.run_case(case, patched_run=patched), 3)
                    self.assertIn(reason, self.summary()["reason"])
        with mock.patch.object(decal_check, "compare_pair", side_effect=RuntimeError("bug")):
            self.assert_verdict(self.run_case("equal-unlit"), 3)

    def test_a_busy_gpu_or_an_exhausted_budget_starts_nothing(self):
        (self.tmp / "ps.txt").write_text("999 1 phosphor\n")
        self.assert_verdict(self.run_case("equal-unlit"), 3)
        self.assertIn("another GPU process", self.summary()["reason"])
        self.assertEqual(self.renderer.calls(), [])
        (self.tmp / "ps.txt").write_text("")
        with mock.patch.object(decal_check, "BUDGET_SECONDS", 0):
            self.assert_verdict(self.run_case("equal-unlit"), 3)
        self.assertIn("budget", self.summary()["reason"])
        self.assertEqual(self.renderer.calls(), [])

    def test_an_unwritable_summary_is_an_invalid_run(self):
        real = subprocess.run

        def blocking(*args, **kwargs):
            (self.outdir / "summary.json").mkdir(exist_ok=True)
            return real(*args, **kwargs)

        self.assertEqual(self.run_case("equal-unlit", patched_run=blocking), 3)
        self.assertEqual(len(self.stderr.strip().splitlines()), 1, self.stderr)
        self.assertIn("summary.json", self.stderr)

    def test_usage_errors_exit_2_without_a_run(self):
        self.run_case("equal-unlit")
        for arguments in (["equal-ddgi", "--control", "decals-off"], ["equal-unlit", "--control", "after-guides"],
                          ["outside-restir", "--control", "box-scaled"], ["footprint", "--control", "identity"],
                          ["features-binned", "--control", "binning-no-marker"], ["normal-half", "--control", "normal-lerp"],
                          ["emission", "--control", "emission-guide"], ["textured-mirrored", "--control", "quad-derivatives"]):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(decal_check.main([str(self.renderer.path), str(self.outdir), *arguments]), 2)
        self.assertEqual(len(self.renderer.calls()), 2)

    def test_every_run_of_a_case_is_judged(self):
        for rig, spec in decal_check.RIGS.items():
            with self.subTest(rig=rig):
                names = {run.name for run in spec["runs"]}
                if spec["judge"] in ("inactive", "lobe-guide", "rows"):  # their judges read spec["runs"]
                    continue
                if spec["judge"] == "dec6-textured":  # the position run only gives the reference its planes
                    names.remove("M-shadow-position")
                groups = [pair for _, pairs in spec.get("groups", []) for pair in pairs]
                judged = {name for pair in spec.get("pairs", []) + spec.get("identical", []) + groups for name in pair[:2]}
                judged |= {name for pair in spec.get("sets", []) for name in pair}
                judged |= {name for case in spec.get("cases", []) for name in case[1:] if name}
                judged |= set(spec.get("names", ()))
                self.assertNotIn(None, judged)  # a footprint set without its material run
                if spec.get("away"):
                    judged.add(spec["away"])
                self.assertEqual(judged, names)

    def test_a_pair_that_names_a_missing_run_is_an_invalid_run(self):
        for case in ("equal-unlit", "outside-restir"):
            spec = decal_check.RIGS[case]
            pairs = spec["pairs"] + [("no-such-run", spec["runs"][0].name, "hdr")]
            with self.subTest(case=case), mock.patch.dict(spec, {"pairs": pairs}):
                self.assert_verdict(self.run_case(case), 3)


class ImageComparisons(unittest.TestCase):
    def test_the_8_bit_images(self):
        colour = np.array([[[0.0, 1.0, 0.5], [-1.0, 2.0, 0.0031308]]], dtype=np.float32)
        for signal in ("hdr", "guide-albedo", "resolve-normal", "direct"):
            np.testing.assert_array_equal(decal_check.signal_8bit(signal, colour), [[[0, 255, 188], [0, 255, 10]]])
        normal = np.array([[[-1.0, 0.0, 1.0], [-0.5, -0.25, 2.0]]], dtype=np.float32)
        np.testing.assert_array_equal(decal_check.signal_8bit("guide-normal", normal), [[[0, 128, 255], [64, 96, 255]]])

    def test_the_ulp_distance_crosses_zero(self):
        zeros = np.array([[[0.0, -0.0, 0.0]]], dtype=np.float32)
        tiny = np.array([[[1.4e-45, 1.4e-45, -1.4e-45]]], dtype=np.float32)  # the smallest subnormal
        np.testing.assert_array_equal(decal_check.ulp_distance(zeros, tiny), [[[1, 1, 1]]])
        np.testing.assert_array_equal(decal_check.ulp_distance(tiny, -tiny), [[[2, 2, 2]]])
        np.testing.assert_array_equal(decal_check.ulp_distance(zeros, -zeros), [[[0, 0, 0]]])


class Keys(unittest.TestCase):
    def test_every_key_of_the_wrapper_names_a_case(self):
        registry = f16_check.load_registry()
        keys = {name: spec for name, spec in registry.keys.items() if spec.get("script") == "tools/decal_check.sh"}
        self.assertLessEqual({*keys, "dec-overflow-normal", "dec-overflow-textured"}, registry.activated)
        # the dec-overflow* keys name no case: they are run as <key>/rig=<case>
        by_rig = [rig for module in ("38c", "41") for rig in runpy.run_path(str(REPO / "tools" / "f16_keys" / f"{module}.py"))["DEC6_RIGS"]]
        by_rig += ["decal-textured", "decal-normal-plane", "decal-normal-sphere"]
        for rig in by_rig:
            self.assertEqual(decal_check.RIGS[rig]["controls"], ("no-overflow",), rig)
        keys = {name: spec for name, spec in keys.items() if spec["rig"]}
        self.assertEqual(sorted([*(spec["rig"] for spec in keys.values()), *by_rig]), sorted(decal_check.CASES))
        self.assertEqual([name for name in registry.keys if name.startswith("pending:DEC-") and name not in registry.retired], [])
        for name, spec in keys.items():
            controls = [control for control, rigs in decal_check.CONTROLS.items() if spec["rig"] in rigs]
            self.assertEqual(spec["controls"], controls, name)
            judge = decal_check.RIGS.get(spec["rig"], {}).get("judge")
            gate = {"pair-px": ("DEC-1", "dec1"), "publish": ("DEC-1", "dec1"), "footprint": ("DEC-2", "dec2"),
                    "outside": ("DEC-3", "dec3"), "normal-outside": ("DEC-3", "dec3"), "whole": ("DEC-3", "dec3"),
                    "dec4": ("DEC-4", "dec4"), "emission": ("DEC-7", "dec7"), "emission-ssr": ("DEC-7", "dec7"),
                    "guide-emission": ("DEC-7", "dec7"), "dec5": ("DEC-5", "dec5"), "attach": ("DEC-8", "dec8"),
                    "order": ("DEC-9", "dec9"), "attached-footprint": ("DEC-2", "dec2")}.get(judge, (None, None))
            if spec["rig"] in ("normal-resolve", "order-swapped", "attached-apple9", "attached-temporal"):  # acceptance runs, no gate of their own
                gate = (None, None)
            gated = judge not in ("publish", "unlit", "fog", "temporal")
            self.assertEqual((spec["gate"], spec["threshold"], spec["gated"]), (*gate, gated), name)
        wrapper = (REPO / "tools" / "decal_check.sh").read_text()
        self.assertIn('exec uv run --offline --no-project --python 3.13 --with numpy python -I "${0:A:h}/decal_check.py" "$@"', wrapper)


if __name__ == "__main__":
    unittest.main()
