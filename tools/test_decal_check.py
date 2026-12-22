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
import os
import pathlib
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
        for where, error in (("subprocess.run", OSError(8, "Exec format error")), ("tile_reasons", RuntimeError("boom"))):
            with self.subTest(where=where), mock.patch(f"decal_check.{where}", side_effect=error):
                self.assert_verdict(self.run_case(MASK), 3)
                self.assertIn(type(error).__name__, self.summary()["reason"])

    def test_timeout_is_an_invalid_run(self):
        expired = decal_check.subprocess.TimeoutExpired("renderer", 1)
        with mock.patch("decal_check.subprocess.run", side_effect=expired):
            self.assert_verdict(self.run_case(MASK), 3)
        self.assertIn("timed out", self.summary()["reason"])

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
        self.assertFalse((self.tmp / "argv.txt").exists())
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


def is_wide(rig):
    """The footprint and outside cases are judged at the gate's extent: the reference's counts hold only there."""
    return rig.startswith(("footprint", "outside"))


@functools.cache
def shared_folder():
    folder = pathlib.Path(tempfile.mkdtemp(prefix="decal-check-shared-"))
    unittest.addModuleCleanup(shutil.rmtree, folder, ignore_errors=True)
    return folder


@functools.cache
def reference(name, scale=1.0):
    snapshot = snapshots.write_snapshot(shared_folder() / "snapshot")
    return {key: np.asarray(value) for key, value in f16_reference.decal_reference(snapshot, name, scale).items()
            if key in ("albedo", "material", "plane", "band", "inside")}


def first_pixel(mask):
    return tuple(int(v) for v in np.argwhere(mask)[0])


def pixel_in(region):
    """(row, column) of one pixel of a region of the footprint reference."""
    masks = reference("footprint")
    band, inside, plane = masks["band"] != 0, masks["inside"] != 0, masks["plane"] >= 0
    return {"centre": lambda: snapshots.pixel_of((0.3, 0.0, 0.4)), "band": lambda: first_pixel(band),
            "band inside": lambda: first_pixel(band & inside), "outside": lambda: first_pixel(~band & ~inside),
            "inside": lambda: first_pixel(inside & ~band), "plane outside": lambda: first_pixel(~band & ~inside & plane),
            "corner": lambda: (0, 0)}[region]()


def default_image(rig, scene, signal):
    if not is_wide(rig):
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


class CannedRun:
    """The good outputs of one renderer process of a capture case; a mutant edits them."""

    def __init__(self, rig, row):
        name, scene, signal, frame, mode, flags, extras = row
        overflow = rig == "overflow-undecorated"
        tile, adaptive, off = "--tile-resolve" in extras, "--adaptive-shading" in extras, "--decals" in extras
        inactive = tile or adaptive or off
        binned = "--material-binning" in extras
        listed = rig.endswith("-inactive") and name == "T-hdr"
        self.image = default_image(rig, scene, signal)
        self.capture = None  # raw bytes replacing the image
        self.snapshot = shared_folder() / "snapshot" if "+snap" in flags else None
        self.status = 1 if overflow else 0
        self.log = ("MESHLETS checks 128 | failures 128 | FAIL\n" if overflow else "") + lobe_log(
            *[LOBE_PASS.format(frame=at) for at in (63, 127) if "--debug-lobe-guide" in extras], status=self.status)
        self.report = {
            "hardware": {"effective_capabilities": "apple9" if "apple9" in extras else "apple10"},
            "meshlets": {"overflow_frames": 128 if overflow else 0},
            "passes": [OTHER_UNIT] + ([TILE_UNIT] if listed else []),
            "rendering": {"material_binning_requested": binned, "binned_frames_total": 128 if binned else 0,
                          "generic_frames_total": 0 if binned else 128,
                          "feature_binned_frames_total": 128 if binned and scene.startswith("decal-features-") else 0},
            "decals": {"effective": not inactive,
                       "inactive_reason": "tile resolve" if tile else "adaptive shading" if adaptive else "off" if off else "",
                       "count_last": 0 if inactive else 1 if scene.startswith(("decal-equals-material", "decal-features-")) else 3,
                       "deferred_frames_total": 0, "unapplied_overflow_frames_total": 128 if overflow else 0},
        }


# --- the mutations: each takes the canned runs of a case by name ----------------------------------------------------------------------

def paint(name, at, value):
    """`name`'s capture holds `value` at `at` (row, column, channel), or in the region of the footprint reference `at` names."""
    def mutate(runs):
        index = pixel_in(at[0]) + at[1:] if isinstance(at[0], str) else at
        image = runs[name].image.copy()
        image[index] = value
        runs[name].image = image
    return mutate


def add(name, at, amount):
    def mutate(runs):
        index = pixel_in(at[0]) + at[1:]
        image = runs[name].image.copy()
        image[index] += np.float32(amount)
        runs[name].image = image
    return mutate


def next_float(name, at=(2, 3, 1)):
    """One value of `name`'s capture moved to the next representable float."""
    def mutate(runs):
        index = pixel_in(at[0]) + at[1:] if isinstance(at[0], str) else at
        image = runs[name].image.copy()
        image[index] = np.nextafter(image[index], np.float32(np.inf))
        runs[name].image = image
    return mutate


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
        width, height = (1280, 720) if is_wide(rig) else (16, 8)
        runs = {row[0]: CannedRun(rig, row) for row in FROZEN[case]}
        mutate(runs)
        for name, run in runs.items():
            capture = run.capture if run.capture is not None else pfm_bytes(run.image)
            self.renderer.can(run.log, run.status, run.report, run=name, capture=stored(capture), snapshot=run.snapshot)
        small = TOOL_BASE.replace("1280x720", f"{width}x{height}")
        argv = [str(self.renderer.path), str(self.outdir), rig] + (["--control", control] if control else [])
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(decal_check, "BASE", small), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            if patched_run is None:
                code = decal_check.main(argv)
            else:
                with mock.patch.object(decal_check.subprocess, "run", patched_run):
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
        base = CAPTURE_BASE.format(scene=scene)
        if not is_wide(case):
            base = base.replace("1280x720", "16x8")
        if "+timing" in flags:
            base = base.replace(" --no-gpu-timing", "")
        command = base.split() + MODES[mode].split() + extras + [
            "--capture-linear", f"{self.outdir}/{name}.pfm", "--capture-linear-frame", str(frame), "--capture-linear-signal", signal]
        if "+snap" in flags:
            command += ["--export-reference", f"{self.outdir}/{name}-snap", "--export-reference-frame", str(frame)]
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
                          ["features-binned", "--control", "binning-no-marker"]):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(decal_check.main([str(self.renderer.path), str(self.outdir), *arguments]), 2)
        self.assertEqual(len(self.renderer.calls()), 2)

    def test_every_run_of_a_case_is_judged(self):
        for rig, spec in decal_check.RIGS.items():
            with self.subTest(rig=rig):
                names = {run.name for run in spec["runs"]}
                if spec["judge"] in ("inactive", "lobe-guide"):  # their judges read spec["runs"]
                    continue
                judged = {name for pair in spec.get("pairs", []) + spec.get("identical", []) for name in pair[:2]}
                judged |= {name for pair in spec.get("sets", []) for name in pair}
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
        keys = {name: spec for name, spec in f16_check.load_registry().keys.items() if spec.get("script") == "tools/decal_check.sh"}
        self.assertEqual(sorted(spec["rig"] for spec in keys.values()), sorted(decal_check.CASES))
        for name, spec in keys.items():
            controls = [control for control, rigs in decal_check.CONTROLS.items() if spec["rig"] in rigs]
            self.assertEqual(spec["controls"], controls, name)
            judge = decal_check.RIGS.get(spec["rig"], {}).get("judge")
            gate = {"pair-px": ("DEC-1", "dec1"), "publish": ("DEC-1", "dec1"), "footprint": ("DEC-2", "dec2"),
                    "outside": ("DEC-3", "dec3")}.get(judge, (None, None))
            self.assertEqual((spec["gate"], spec["threshold"], spec["gated"]), (*gate, judge != "publish"), name)
        wrapper = (REPO / "tools" / "decal_check.sh").read_text()
        self.assertIn('exec uv run --offline --no-project --python 3.13 --with numpy python -I "${0:A:h}/decal_check.py" "$@"', wrapper)


if __name__ == "__main__":
    unittest.main()
