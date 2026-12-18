#!/usr/bin/env python3
"""F16 ticket 26b (brief 26b): tests of the clip groups `glass*` of tools/f16_clip_check.py and of the key `clip-glass-orbit` and the kinds
`glass-clip` / `ras-thin-fog-report` of tools/f16_keys/26b.py.  No GPU process: a fake capture writes synthetic PFM frames, logs and reports
shaped on the engine forms the brief cites (the `PIPELINES ...` line of src/pipeline/pipeline_registry.cpp:24-30, the report's
`transparency.pass_present` / `pyramid_bytes` / `raster_transport_instances` of src/diagnostics/bench_report.cpp:221, :232, :236).  Every
expected value is typed from the ticket or the brief, never produced by the code under test.  The helpers of 20b1's test
(tools/test_f16_clip_blend.py) are imported, never copied.

Run: uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_clip_glass.py [Class ...]
"""
import contextlib
import importlib.util
import io
import json
import os
import pathlib
import re
import sys
import time
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import numpy as np  # noqa: E402
import f13_f14_check  # noqa: E402
import f16_check  # noqa: E402
import f16_clip_check  # noqa: E402
import f16_raster_compare as compare  # noqa: E402
import f16_raster_reference  # noqa: E402
import temporal_light_metrics as tlm  # noqa: E402
from test_f16_clip_blend import (DECAL_HEADER, FRAMES, H, LOG_LINES, REGISTRATION, SECTION_HEADER as BLEND_HEADER, Tmp, W,  # noqa: E402
                                 FakeCapture, checker_frame, column_zero_imports, last_line_before_main, pattern, write_clip)

HEADER = REPO / "src/testbench/transparency_validation.h"
KEY_PATH = REPO / "tools/f16_keys/26b.py"
KEY_25B_PATH = REPO / "tools/f16_keys/25b.py"
CLIP_PATH = REPO / "tools/f16_clip_check.py"
GLASS_HEADER = "# --- clip groups glass / glass-fog (F16 ticket 26b: the raster-glass orbit clip) ---"
GLASS_NAMES = ["glass", "glass-fog", "glass-fog-seeds-0", "glass-fog-seeds-1", "glass-fog-seeds-2", "glass-fog-seeds-3", "glass-lag",
               "glass-seeds-0", "glass-seeds-1", "glass-seeds-2", "glass-seeds-3"]
SEEDS = [f"glass-control-{k}" for k in range(8)]
GLASS_REPORT = {"transparency": {"pass_present": True, "raster_transport_instances": 1, "pyramid_bytes": 1024}}
FOG_REPORT = {"transparency": {"pass_present": True, "raster_transport_instances": 4},
              "lighting": {"atmosphere": True, "fog": True, "clouds": False, "fog_homogeneous": True, "sun_index": 0,
                           "volume_oracle": "/o/ras-thin-smooth@fog/oracle"}}
FOG_KEY = "ras-thin-smooth@fog"
KEY_NAMES = ["clip-glass-orbit", "ras-thin-smooth@fog"]
PPM_PREFIX = b"P6\n160 90\n255\n"


def fog_spec(key):
    """The registry entry of ras-thin-smooth@fog as the activation commit adds it (brief 26b, Interface), from the module's own lists."""
    return {"gate": None, "kind": "ras-thin-fog-report", "owner": "26b", "threshold": None, "controls": [], "scene": "ras-thin-smooth",
            "gated": False, "needs": ["ras-thin-smooth@model"], "extra": [*key.R11_EXTRA, *key.FOG_EXTRA],
            "folder_extra": ["--volume-oracle", "oracle"]}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def case_files(folder, report=GLASS_REPORT, log=LOG_LINES):
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "log.txt").write_text(log + "\nEXIT 0\n")
    (folder / "report.json").write_text(json.dumps(report))


def build(root, candidate=lambda n: pattern(n), lag=lambda n: pattern(max(n - 1, 0)), half_a=lambda n: pattern(n),
          half_b=lambda n: pattern(n), names=tuple(SEEDS), report=GLASS_REPORT):
    """<root>/glass with the control, its halves, the candidate and lag clips, the control state and the eight seed folders (the shape of
    20b1's `build` with the glass names)."""
    group_dir = pathlib.Path(root) / "glass"
    write_clip(group_dir / "control" / "linear", lambda n: pattern(n))
    write_clip(group_dir / "control-A" / "linear", half_a)
    write_clip(group_dir / "control-B" / "linear", half_b)
    write_clip(group_dir / "clip-glass-orbit" / "linear", candidate)
    write_clip(group_dir / "clip-glass-orbit-lag" / "linear", lag)
    (group_dir / "control-state").mkdir(parents=True, exist_ok=True)
    (group_dir / "control-state" / "state.json").write_text(json.dumps({"seeds": list(names), "A": 4, "B": 4}))
    for name in SEEDS:
        case_files(group_dir / name)
    case_files(group_dir / "clip-glass-orbit", report=report)
    case_files(group_dir / "clip-glass-orbit-lag")
    return group_dir


def write_pfm_array(path, image):
    """A top-row-first float32 (H, W, 3) array as a PFM: rows bottom-up, scale -1.0, parents created."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.asarray(image, dtype=np.float32)
    path.write_bytes(b"PF\n%d %d\n-1.0\n" % (image.shape[1], image.shape[0]) + np.ascontiguousarray(image[::-1], dtype="<f4").tobytes())


PMAP = compare.pane_map("ras-thin-smooth", W, H)
FOG = np.full((H, W, 3), 0.25, dtype=np.float32)
for _k in range(4):
    FOG[PMAP == _k] = 1.0 + _k
UNFOGGED = np.full((H, W, 3), 0.25, dtype=np.float32)
UNFOGGED[PMAP >= 0] = 0.5


def fog_case(root, fog_image, report=FOG_REPORT, unfogged=True, suffix=""):
    """<root>/ras-thin-smooth@fog<suffix>/{engine.pfm, report.json, engine.log, snapshot/scene.json} and, when `unfogged`, the unfogged
    capture of need 0 next to it; returns the fogged capture's folder."""
    root = pathlib.Path(root)
    folder = root / ("ras-thin-smooth@fog" + suffix)
    write_pfm_array(folder / "engine.pfm", fog_image)
    (folder / "report.json").write_text(json.dumps(report))
    (folder / "engine.log").write_text("EXIT 0\n")
    (folder / "snapshot").mkdir(parents=True, exist_ok=True)
    (folder / "snapshot" / "scene.json").write_text(json.dumps(
        {"sky": [0.1, 0.2, 0.3], "lights": [{"type": 0, "position": [0, 0, 0], "direction": [0.0, -1.0, 0.0], "color": [1.0, 1.0, 1.0],
                                              "intensity": 3.0, "range": 0.0}]}))
    if unfogged:
        write_pfm_array(root / ("ras-thin-smooth@model" + suffix) / "engine.pfm", UNFOGGED)
    return folder


class GlassFake(FakeCapture):
    """FakeCapture whose report is the glass report (the engine's raster routing and pyramid fields)."""

    def __call__(self, command, log, timeout, env=None):
        result = super().__call__(command, log, timeout, env)
        pathlib.Path(command[command.index("--report") + 1]).write_text(json.dumps(GLASS_REPORT))
        return result


class Registry(Tmp):
    def test_the_entries(self):
        groups = f16_clip_check.CLIP_GROUPS
        self.assertEqual(sorted(k for k in groups if k.startswith("glass")), GLASS_NAMES)
        glass = groups["glass"]
        self.assertEqual((glass.name, glass.owner, glass.control, glass.candidates, glass.negative_delay, glass.control_seeds, glass.seeds,
                          glass.frames), ("glass", "26b", "control", ("clip-glass-orbit",), 1, 8, (), 240))
        self.assertEqual(groups["glass-fog"].candidates, ("clip-glass-orbit@fog",))
        lag = groups["glass-lag"]
        self.assertEqual((lag.name, lag.candidates), ("glass", ("clip-glass-orbit-lag",)))
        self.assertEqual(lag.cases(pathlib.Path("/o"), pathlib.Path("/b/phosphor")), [])
        seeds = groups["glass-seeds-2"]
        self.assertEqual((seeds.seeds, seeds.control_seeds), (("glass-control-4", "glass-control-5"), 2))
        self.assertEqual(groups["glass-fog-seeds-3"].seeds, ("glass-fog-control-6", "glass-fog-control-7"))
        for call in (lambda: f16_clip_check.glass_seed_group(1, 2), lambda: f16_clip_check.glass_seed_group(0, 3)):
            with self.assertRaises(ValueError):
                call()
        self.assertEqual(groups["blend"].candidates, ("clip-blend-orbit",))   # control: the glass section overwrote nothing


class Commands(Tmp):
    CANDIDATE = ("--scene procedural --bench 2 --material-scenario clip-glass-orbit --render-path visibility --geometry-path mesh --rt on "
                 "--shadows rt --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao --lighting-denoise custom "
                 "--post --upscaler native --transparency on --resolution 1280x720 --frames 240 --warmup 0 --fixed-timestep "
                 "--lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --capture-linear-sequence "
                 "/o/glass/clip-glass-orbit/linear --capture-linear-signal hdr --report /o/glass/clip-glass-orbit/report.json "
                 "--transmission raster --offscreen")

    def cases(self, name):
        return f16_clip_check.CLIP_GROUPS[name].cases(pathlib.Path("/o"), pathlib.Path("/b/phosphor"))

    def test_the_candidate_and_the_lag_case(self):
        cases = self.cases("glass")
        self.assertEqual([c["name"] for c in cases], ["clip-glass-orbit", "clip-glass-orbit-lag"])
        self.assertEqual(" ".join(cases[0]["command"][1:]), self.CANDIDATE)
        self.assertEqual((cases[0]["folder"], cases[0]["env"]), ("/o/glass/clip-glass-orbit", {}))
        self.assertTrue(" ".join(cases[1]["command"]).endswith("--report /o/glass/clip-glass-orbit-lag/report.json --transmission raster "
                                                                "--debug-transparency-corrupt lag --offscreen"))
        self.assertEqual((cases[1]["folder"], cases[1]["env"]), ("/o/glass/clip-glass-orbit-lag", {}))

    def test_a_seed_block(self):
        second = self.cases("glass-seeds-1")[1]
        self.assertEqual(second["name"], "glass-control-3")
        self.assertIn("--lighting-seed 1003", " ".join(second["command"]))
        self.assertEqual((second["folder"], second["env"]), ("/o/glass/glass-control-3", {}))

    def test_the_fog_cases(self):
        cases = self.cases("glass-fog")
        self.assertTrue(" ".join(cases[0]["command"]).endswith("/o/glass-fog/clip-glass-orbit@fog/report.json --transmission raster "
                                                                "--atmosphere on --atmo-freeze-clock --fog on --clouds off --offscreen"))
        self.assertTrue(" ".join(cases[1]["command"]).endswith("--clouds off --debug-transparency-corrupt lag --offscreen"))

    def test_an_inherited_renderer_switch_is_refused_per_group(self):
        refused = [k for k in f16_clip_check.CLIP_GROUPS if k.startswith("glass") and k != "glass-lag"]
        self.assertEqual(len(refused), 10)
        with mock.patch.dict(os.environ, {"PHOSPHOR_DIAGNOSTIC_X": "1"}):
            for name in refused:
                with self.assertRaises(ValueError, msg=name):
                    self.cases(name)
            self.assertEqual(self.cases("glass-lag"), [])   # starts no process: the refusal is per group, not global

    def test_the_glass_builder_copies_and_never_mutates(self):
        command = f16_clip_check.blend_clip_command(pathlib.Path("/b/phosphor"), "/o/x", 1)
        self.assertEqual(command[command.index("--material-scenario") + 1], "clip-blend-orbit")
        self.assertNotIn("--transmission", command)


class Rois(unittest.TestCase):
    def test_the_rois_at_two_sizes(self):
        self.assertEqual(f16_clip_check.glass_rois(), {"pane-g": [592, 280, 96, 202]})
        self.assertEqual(f16_clip_check.glass_rois(160, 90), {"pane-g": [76, 37, 8, 21]})

    def test_the_rois_follow_the_camera_path_and_refuse_a_tiny_image(self):
        f16_clip_check._glass_rois.cache_clear()
        self.addCleanup(f16_clip_check._glass_rois.cache_clear)
        with mock.patch.object(f16_clip_check, "BLEND_ORBIT_AMPLITUDE_DEGREES", 6.0):   # control: another path must change the rectangle
            self.assertEqual(f16_clip_check.glass_rois()["pane-g"], [547, 281, 186, 199])
        f16_clip_check._glass_rois.cache_clear()
        with self.assertRaises(ValueError):
            f16_clip_check.glass_rois(32, 18)

    def test_the_configuration(self):
        config = f16_clip_check.glass_config()
        self.assertEqual([r["name"] for r in config["rois"]], ["pane-g"])
        self.assertEqual([r["xywh"] for r in config["rois"]], [[592, 280, 96, 202]])
        self.assertEqual([r["scale"] for r in config["rois"]], [1.0])
        self.assertEqual([r["ghost_metric"] for r in config["rois"]], ["error-change"])
        self.assertEqual([r["require_change"] for r in config["rois"]], [True])
        for roi in config["rois"]:
            for field in f16_clip_check.THRESHOLD_FIELDS:
                self.assertEqual(roi["thresholds"][field], f13_f14_check.THRESHOLDS[field])
        self.assertEqual(config["events"], [])
        self.assertIs(config["frozen_before_run"], True)


def header_values(text):
    def number(name):
        match = re.search(rf"\b{name} = (-?\d+(?:\.\d+)?)f?[,;]", text)
        return float(match.group(1)) if match else None
    return {name: number(name) for name in ("PaneAX", "PaneAY", "PaneAZ", "PaneAWidth", "PaneAHeight", "ClipGlassWallCell",
                                            "ClipGlassRoughness", "ClipGlassIor", "ClipGlassWallColumns", "ClipGlassWallRows")}


def literal_mismatches(text):
    """Names whose value in the header text differs from the clip tool's literal or from the ticket's number."""
    v = header_values(text)
    bad = [name for name, value in (("ClipGlassWallCell", 0.25), ("ClipGlassRoughness", 0.2), ("ClipGlassIor", 1.5),
                                    ("ClipGlassWallColumns", 64), ("ClipGlassWallRows", 24)) if v[name] != value]
    if f16_clip_check.GLASS_PANE != ("pane-g", (v["PaneAX"], v["PaneAY"], v["PaneAZ"]), 0.0, v["PaneAWidth"] / 2, v["PaneAHeight"] / 2):
        bad.append("pane-g")
    scenario = re.search(r'\bClipGlassOrbit = "([^"]+)"', text)
    if scenario is None or scenario.group(1) != f16_clip_check.GLASS_SCENARIO:
        bad.append("scenario")
    return bad


class Constants(unittest.TestCase):
    def test_the_header_and_the_tool_share_the_literals(self):
        text = HEADER.read_text()
        self.assertEqual(literal_mismatches(text), [])
        self.assertIn("PaneAX = 0.0f", text)
        self.assertEqual(literal_mismatches(text.replace("PaneAX = 0.0f", "PaneAX = 0.5f")), ["pane-g"])   # canary


class SyntheticLag(unittest.TestCase):
    def test_the_lag_control_exceeds_the_ghost_bound(self):
        """The ticket's acceptance item (R11): a one-frame-lagged raster-glass checker exceeds the ghost bound on a pane-sized ROI."""
        w = f16_raster_reference.transmitted_weight(np.ones((1, 3)), np.array([0.2]), np.array([1.5]), 1.0, 0.0, np.array([0.0]),
                                                    np.ones((1, 3)), np.array([0.0]), np.array([1.0]), True)[0, 0]
        self.assertAlmostEqual(float(w), 0.9601, delta=1e-4)   # the ticket's "about 0.96"
        x, y, rw, rh = f16_clip_check.glass_rois()["pane-g"]
        self.assertEqual((rw, rh), (96, 202))
        # T_rgb bg: the tint {64 / 255, 1} times w over the uniform background 0.5; 17 px cells; the clip's 85 px sin(2 pi n / 120) profile
        frames = [checker_frame(n, rw + 4, rh + 4, 17, 85.0, 120, 64 / 255, 1.0, (0.5 * w,) * 3) for n in range(240)]
        config = f16_clip_check.make_config([f16_clip_check.make_roi("pane-g", 1.0, xywh=[2, 2, rw, rh], require_change=True)])
        same = tlm.analyse_clips(frames, frames, config)
        region = same["regions"]["pane-g"]
        self.assertIs(same["passed"], True)
        self.assertEqual(region["metrics"]["error_change_ghost_fraction"], 0.0)
        self.assertEqual(region["metrics"]["support_ghost_fraction_max"], 0.0)
        lagged = tlm.analyse_clips(frames[1:], frames[:-1], config)   # exactly stale_clip's delay 1
        region = lagged["regions"]["pane-g"]
        self.assertIs(region["checks"]["ghost_support"], False)
        self.assertAlmostEqual(region["metrics"]["error_change_ghost_fraction"], 0.6347, delta=5e-4)
        self.assertAlmostEqual(region["metrics"]["support_ghost_fraction_max"], 0.7393, delta=5e-4)
        self.assertGreater(region["metrics"]["error_change_ghost_fraction"], f13_f14_check.THRESHOLDS["support_ghost_fraction_max"])
        self.assertGreater(region["metrics"]["support_ghost_fraction_max"], f13_f14_check.THRESHOLDS["support_ghost_fraction_max"])
        # Control (the redesign rule's premise: the ghost needs the checker): a uniform pane lagged has no ghost and no dynamics.
        flat = [checker_frame(n, rw + 4, rh + 4, 17, 85.0, 120, 1.0, 1.0, (0.5 * w,) * 3) for n in range(240)]
        flat_lagged = tlm.analyse_clips(flat[1:], flat[:-1], config)["regions"]["pane-g"]
        self.assertEqual(flat_lagged["metrics"]["error_change_ghost_fraction"], 0.0)
        self.assertEqual(flat_lagged["metrics"]["support_ghost_fraction_max"], 0.0)
        self.assertIs(flat_lagged["checks"]["dynamic_sensitivity"], False)


def keys_without(folder, skip):
    """A key folder of symlinks to every module of tools/f16_keys except `skip` (a registry that lacks one module)."""
    folder.mkdir(parents=True)
    for path in sorted((REPO / "tools" / "f16_keys").glob("*.py")):
        if path.name != skip:
            os.symlink(path, folder / path.name)
    return folder


class Key(Tmp):
    def test_the_registry(self):
        registry = f16_check.load_registry()
        spec = dict(registry.keys["clip-glass-orbit"])
        self.assertEqual(spec.pop("module"), "26b")
        self.assertEqual(spec, {"gate": "temporal", "kind": "glass-clip", "owner": "26b", "threshold": None,
                                "controls": ["stale-clip", "lag"], "scene": None, "gated": True})
        self.assertEqual(f16_check.key_state(registry, "clip-glass-orbit"), "active")
        self.assertEqual(f16_check.key_state(registry, "pending:temporal:26b"), "retired")
        fog = dict(registry.keys[FOG_KEY])  # added by the activation commit after tickets 17 and 17b (brief 26b, Interface)
        self.assertEqual(fog.pop("module"), "26b")
        self.assertEqual(fog, fog_spec(load_module(KEY_PATH, "f16_keys_26b")))
        self.assertEqual(f16_check.key_state(registry, FOG_KEY), "active")
        fog_out = (self.tmp / "plan-fog").resolve()  # the runner resolves --out (/var -> /private/var on macOS)
        fog_stdout = io.StringIO()
        with contextlib.redirect_stdout(fog_stdout):
            fog_code = f16_check.main(["--out", str(fog_out), "--only", FOG_KEY])
        self.assertEqual(fog_code, 0)
        fog_lines = fog_stdout.getvalue().splitlines()
        self.assertEqual(fog_lines[0], "# ras-thin-smooth@fog: active (ticket 26b, gate None)")
        self.assertIn(f" --debug-lighting 1 --volume-oracle {fog_out}/ras-thin-smooth@fog/oracle --capture-linear ", fog_lines[1])
        self.assertEqual(registry.kinds["glass-clip"].__module__, "f16_keys_26b")
        self.assertEqual(registry.kinds["ras-thin-fog-report"].__module__, "f16_keys_26b")
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = f16_check.main(["--out", str(self.tmp / "plan"), "--only", "clip-glass-orbit"])
        self.assertEqual(code, 0)
        self.assertEqual(stdout.getvalue().splitlines()[0], "# clip-glass-orbit: active (ticket 26b, gate temporal)")

    def test_the_arguments_are_25bs_and_carry_no_oracle_directory(self):
        key, key25 = load_module(KEY_PATH, "f16_keys_26b"), load_module(KEY_25B_PATH, "f16_keys_25b")
        self.assertEqual(key.R11_EXTRA, key25.R11_EXTRA)
        self.assertEqual(key.FOG_EXTRA, key25.FOG_EXTRA)
        self.assertNotIn("--volume-oracle", fog_spec(key)["extra"])   # the directory is the folder_extra's

    def test_a_registry_without_the_module_does_not_know_the_key(self):
        registry = f16_check.load_registry(keys_without(self.tmp / "keys", "26b.py"))
        with self.assertRaises(f16_check.RegistryError):
            f16_check.select(registry, ["clip-glass-orbit"])

    def test_the_module_text(self):
        text = KEY_PATH.read_text()
        block = text.split("# f16-keys begin")[1].split("# f16-keys end")[0]
        key_lines = [line for line in block.splitlines() if line.startswith('    "')]
        self.assertEqual([line.split('"')[1] for line in key_lines], KEY_NAMES)
        for line in key_lines:
            self.assertLess(line.index('"kind"'), line.index('"scene"'))
        self.assertEqual(column_zero_imports(text), ["json", "pathlib", "sys"])
        self.assertNotEqual(column_zero_imports(text + "\nimport os\n"), ["json", "pathlib", "sys"])  # canary


class Judge(Tmp):
    def setUp(self):
        super().setUp()
        self.small = f16_clip_check.glass_group(width=W, height=H, frames=FRAMES)
        self.key = load_module(KEY_PATH, "f16_keys_26b")

    def judge(self, root):
        return self.key.judge_glass(root, self.small)

    def test_a_good_run(self):
        root = self.tmp / "o1"
        build(root)
        result = self.judge(root)
        self.assertIs(result["pass"], True)
        self.assertIs(result["controls"]["stale-clip"]["fails_gate"], True)
        self.assertIs(result["controls"]["lag"]["fails_gate"], True)
        self.assertEqual(result["seeds"]["names"], SEEDS)

    def test_a_biased_candidate_fails(self):
        root = self.tmp / "o2"
        build(root, candidate=lambda n: pattern(n, 0.2))
        result = self.judge(root)
        self.assertIs(result["pass"], False)
        self.assertIn("pane-g.worst_frame", result["reason"])

    def test_a_lag_clip_without_lag_does_not_exceed_the_bound(self):
        root = self.tmp / "o3"
        build(root, lag=lambda n: pattern(n))
        result = self.judge(root)
        self.assertIs(result["controls"]["lag"]["fails_gate"], False)
        self.assertIs(result["pass"], True)

    def test_a_control_that_is_not_converged_judges_nothing(self):
        root = self.tmp / "o4"
        build(root, half_a=lambda n: pattern(n, 0.1), half_b=lambda n: pattern(n, -0.1))
        result = self.judge(root)
        self.assertIs(result["pass"], False)
        self.assertIn("not converged", result["reason"])
        self.assertIs(result["controls"]["stale-clip"]["fails_gate"], False)
        self.assertIs(result["controls"]["lag"]["fails_gate"], False)

    def test_invalid_runs(self):
        root = self.tmp / "o5"
        build(root)
        (root / "glass" / "clip-glass-orbit-lag" / "log.txt").write_text(LOG_LINES.replace("fallbacks 0 (draws 0)", "fallbacks 0 (draws 1)")
                                                                          + "\nEXIT 0\n")
        result = self.judge(root)
        self.assertIs(result["invalid"], True)
        self.assertIn("clip-glass-orbit-lag: fallback draws 1", result["reason"])
        root = self.tmp / "o6"
        build(root, names=tuple(SEEDS[:7]))
        self.assertIs(self.judge(root)["invalid"], True)
        empty = self.tmp / "empty"
        empty.mkdir()
        self.assertIs(self.judge(empty)["invalid"], True)   # never raises

    def test_the_raster_glass_must_be_routed_and_sample_a_pyramid(self):
        root = self.tmp / "o8"
        build(root, report={"transparency": {"pass_present": True, "raster_transport_instances": 0, "pyramid_bytes": 1024}})
        result = self.judge(root)
        self.assertIs(result["invalid"], True)
        self.assertIn("raster_transport_instances is 0, expected 1", result["reason"])
        root = self.tmp / "o9"
        build(root, report={"transparency": {"pass_present": True, "raster_transport_instances": 1, "pyramid_bytes": 0}})
        result = self.judge(root)
        self.assertIs(result["invalid"], True)
        self.assertIn("pyramid_bytes is 0", result["reason"])

    def test_an_exception_is_an_invalid_run(self):
        root = self.tmp / "o7"
        build(root)
        with mock.patch.object(f16_clip_check, "evaluate", side_effect=RuntimeError("boom")):
            result = self.judge(root)
        self.assertIs(result["invalid"], True)
        self.assertIn("RuntimeError: boom", result["reason"])

    def test_the_evaluator(self):
        good = self.tmp / "good"
        build(good / "clip-glass-orbit")
        with mock.patch.dict(f16_clip_check.CLIP_GROUPS, {"glass": self.small}):
            result = self.key.evaluate_glass_clip({"out": str(good)}, "clip-glass-orbit", {}, good)
        self.assertIs(result["pass"], True)
        self.assertTrue(result["note"].endswith("clip-glass-orbit"))


class EndToEnd(Tmp):
    def invoke(self, out, fake, groups, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (mock.patch.object(f16_clip_check, "capture", fake), mock.patch.object(f16_clip_check.gpu_lock, "hold", lambda blocking=False: contextlib.nullcontext()),
              mock.patch.object(f16_clip_check.gpu_lock, "running_gpu_processes", lambda: []),
              contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr)):
            try:
                code = f16_clip_check.main(["--binary", str(self.binary), "--out", str(out), *args], groups=groups)
            except SystemExit as exit_:
                code = exit_.code
        return code, stdout.getvalue(), stderr.getvalue()

    def test_four_blocks_then_glass(self):
        groups, fake, out = f16_clip_check.glass_groups(width=W, height=H, frames=FRAMES), GlassFake(), self.tmp / "out"
        for b in range(4):
            code, _, _ = self.invoke(out, fake, groups, "--run", "--only", f"glass-seeds-{b}")
            self.assertIn(code, (0, 3), b)
        code, stdout, _ = self.invoke(out, fake, groups, "--run", "--only", "glass")
        self.assertEqual(code, 0)
        self.assertIn("CLIPS_PASS", stdout)
        code, stdout, _ = self.invoke(out, fake, groups, "--evaluate", "--only", "glass-lag")
        self.assertEqual(code, 1)
        self.assertIn("CLIPS_FAIL", stdout)
        self.assertIs(load_module(KEY_PATH, "f16_keys_26b").judge_glass(out, groups["glass"])["pass"], True)
        self.assertEqual(len(fake.calls), 10)
        self.assertEqual([c[1][c[1].index("--lighting-seed") + 1] for c in fake.calls], [str(1000 + k) for k in range(8)] + ["1", "1"])
        for _, command in fake.calls:
            self.assertEqual(command[command.index("--transmission") + 1], "raster")
            self.assertEqual(command[command.index("--material-scenario") + 1], "clip-glass-orbit")


class FogReport(Tmp):
    def setUp(self):
        super().setUp()
        self.key = load_module(KEY_PATH, "f16_keys_26b")
        self.spec = fog_spec(self.key)

    def report(self, folder):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.key.ras_thin_fog_report({}, FOG_KEY, self.spec, folder)

    def test_a_good_report(self):
        root = self.tmp / "r1"
        folder = fog_case(root, FOG)
        result = self.report(folder)
        self.assertIs(result["pass"], True)
        self.assertEqual([p["pixels"] for p in result["per_pane"]], [225, 225, 225, 225])
        for pane, mean in enumerate((1.0, 2.0, 3.0, 4.0)):
            row = result["per_pane"][pane]
            self.assertAlmostEqual(row["fog"]["mean"], mean, delta=1e-9)
            self.assertAlmostEqual(row["fog"]["p99"], mean, delta=1e-9)
            self.assertAlmostEqual(row["unfogged"]["mean"], 0.5, delta=1e-9)
            self.assertAlmostEqual(row["unfogged"]["p99"], 0.5, delta=1e-9)
        self.assertEqual(result["roi_pixels"], 900)
        self.assertEqual(result["nonfinite_pixels"], 0)
        self.assertEqual(result["negative_pixels"], 0)
        self.assertEqual(result["raster_transport_instances"], 4)
        self.assertEqual(result["lighting"], FOG_REPORT["lighting"])
        self.assertEqual(result["environment"]["fog"], {"sky": [0.1, 0.2, 0.3], "lights": [
            {"type": 0, "direction": [0.0, -1.0, 0.0], "color": [1.0, 1.0, 1.0], "intensity": 3.0}]})
        self.assertEqual(result["environment"]["unfogged"], "not available")
        self.assertEqual(json.loads((folder / "evaluation.json").read_text()), json.loads(json.dumps(result)))
        fog_ppm, unfogged_ppm = (folder / "fog-8bit.ppm").read_bytes(), (folder / "unfogged-8bit.ppm").read_bytes()
        self.assertTrue(fog_ppm.startswith(PPM_PREFIX))
        self.assertEqual(len(fog_ppm), 43214)
        fog_pixels = np.frombuffer(fog_ppm[len(PPM_PREFIX):], dtype=np.uint8).reshape(H, W, 3)
        unfogged_pixels = np.frombuffer(unfogged_ppm[len(PPM_PREFIX):], dtype=np.uint8).reshape(H, W, 3)
        rows, cols = np.nonzero(PMAP == 0)
        middle = (int(rows[len(rows) // 2]), int(cols[len(rows) // 2]))
        self.assertEqual(middle, (32, 67))
        self.assertEqual(fog_pixels[middle].tolist(), [255, 255, 255])
        self.assertEqual(fog_pixels[0, 0].tolist(), [137, 137, 137])   # sRGB of 0.25
        self.assertEqual(unfogged_pixels[middle].tolist(), [188, 188, 188])   # sRGB of 0.5

    def test_a_non_finite_pixel_fails(self):
        image = FOG.copy()
        image[0, 0, 1] = np.nan
        result = self.report(fog_case(self.tmp / "r2", image))
        self.assertIs(result["pass"], False)
        self.assertEqual(result["nonfinite_pixels"], 1)
        self.assertIn("non-finite", result["reason"])

    def test_a_negative_pixel_fails(self):
        image = FOG.copy()
        image[0, 0, 2] = -0.1
        result = self.report(fog_case(self.tmp / "r3", image))
        self.assertIs(result["pass"], False)
        self.assertEqual(result["negative_pixels"], 1)

    def test_a_missing_unfogged_capture_fails(self):
        result = self.report(fog_case(self.tmp / "r4", FOG, unfogged=False))
        self.assertIs(result["pass"], False)
        self.assertIn("ras-thin-smooth@model/engine.pfm", result["reason"])

    def test_the_routing_count_is_checked(self):
        report = {**FOG_REPORT, "transparency": {"pass_present": True, "raster_transport_instances": 3}}
        result = self.report(fog_case(self.tmp / "r5", FOG, report=report))
        self.assertIs(result["pass"], False)
        self.assertIn("raster_transport_instances 3, expected 4", result["reason"])

    def test_the_fog_flags_are_checked(self):
        report = {**FOG_REPORT, "lighting": {**FOG_REPORT["lighting"], "fog": False}}
        result = self.report(fog_case(self.tmp / "r6", FOG, report=report))
        self.assertIs(result["pass"], False)
        self.assertIn("fog_homogeneous", result["reason"])

    def test_a_capture_of_another_size_is_an_invalid_run_not_an_exception(self):
        result = self.report(fog_case(self.tmp / "r7", FOG[:, :80]))
        self.assertIs(result["invalid"], True)

    def test_the_validate_suffix_reads_the_validate_sibling(self):
        result = self.report(fog_case(self.tmp / "r8", FOG, suffix="@validate"))
        self.assertIs(result["pass"], True)
        self.assertTrue(result["images"]["unfogged_hdr"].endswith("ras-thin-smooth@model@validate/engine.pfm"))

    def test_through_the_runner(self):
        root = self.tmp / "r9"
        fog_case(root, FOG)
        registry = f16_check.load_registry()
        registry.keys[FOG_KEY] = dict(fog_spec(self.key), module="26b")  # the test's own entry (brief 26b R13)
        with contextlib.redirect_stdout(io.StringIO()):
            entries = f16_check.evaluate(registry, [FOG_KEY], root, "green", pathlib.Path("/b/phosphor"))
        self.assertIs(entries[0]["result"]["pass"], True)
        self.assertEqual(entries[0]["expectation"], {"asserted": False, "met": True})
        self.assertEqual(f16_check.verdict(entries, "green", None, False), ("GREEN", 0))


class Section(unittest.TestCase):
    def test_the_insertion(self):
        text = CLIP_PATH.read_text()
        registration = "CLIP_GROUPS.update(glass_groups())"
        self.assertEqual(text.count(GLASS_HEADER), 1)
        self.assertEqual(text.count(registration), 1)
        self.assertLess(text.index(BLEND_HEADER), text.index(GLASS_HEADER))
        self.assertLess(text.index(GLASS_HEADER), text.index(DECAL_HEADER))
        self.assertLess(text.index(GLASS_HEADER), text.index(registration))
        self.assertLess(text.index(registration), text.index(DECAL_HEADER))
        self.assertEqual(last_line_before_main(text), REGISTRATION)
        broken = text.replace('if __name__ == "__main__":', 'x = 1\n\nif __name__ == "__main__":')
        self.assertNotEqual(last_line_before_main(broken), REGISTRATION)  # canary


if __name__ == "__main__":
    started = time.time()
    program = unittest.main(verbosity=1, exit=False)
    print(f"test duration {time.time() - started:.1f} s")
    raise SystemExit(0 if program.result.wasSuccessful() else 1)
