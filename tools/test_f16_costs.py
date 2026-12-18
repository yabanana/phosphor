#!/usr/bin/env python3
"""Tests for tools/f16_costs.py (F16 ticket 45).  No GPU and no subprocess: every mode runs through `f16_costs.main([...])` in process with
stdout captured, the seams (band_run, run_process, gpu_hold, battery_rest, battery_state) replaced by fakes.  Expected values are typed from
decision 13, the ticket and the brief, never produced by the driver.
"""
import contextlib
import hashlib
import io
import json
import os
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import f16_costs  # noqa: E402

REPO = HERE.parent
MIB = 1048576
KEYS = ("compute_pipeline_descriptors", "mesh_render_pipeline_descriptors", "render_pipeline_descriptors",
        "tile_render_pipeline_descriptors")
PAIR = {"Transparency": 0.2, "Transparency composite": 0.1}
RESOLVE_A = {"Material resolve": 1.0, "Pre-resolve material lighting guides": 0.5}
RESOLVE_B = {"Material resolve": 1.3, "Pre-resolve material lighting guides": 0.6}
MEM_A = {"Transient": 100 * MIB, "Textures": 50 * MIB}
MEM_B = {"Transient": 100 * MIB + MIB // 2, "Textures": 50 * MIB}


def rep(frame=10.0, p95=None, passes=None, memory=None, pass_present=False, depth_bytes=0, pyramid_bytes=0, alive=0, decals=0, alloc=0,
        fallback=0, overflow=None, shortfall=0):
    """An f16_band-shaped report: `passes` = {name: p50 or {p50, min, p95}}."""
    entries = []
    for name, value in (passes or {}).items():
        gpu = value if isinstance(value, dict) else {"p50": value, "min": value, "p95": value}
        entries.append({"name": name, "gpu_ms": gpu})
    report = {"gpu_ms": {"p50": frame, "p95": frame if p95 is None else p95}, "passes": entries,
              "memory": {"categories": {k: {"bytes_max": v} for k, v in (MEM_A if memory is None else memory).items()}},
              "transparency": {"pass_present": pass_present, "opaque_depth_bytes": depth_bytes, "pyramid_bytes": pyramid_bytes},
              "particles": {"alive_last": alive}, "decals": {"count_last": decals}, "gpu_allocations": alloc,
              "pipelines": {"measured": {"fallbackDraws": fallback, "archiveMisses": 0}}}
    if overflow is not None:
        report["meshlets"] = {"overflow_frames": overflow}
    if shortfall is not None:  # F16 closure (OIT5): the engine writes the key in every report
        report["transparency"]["order_shortfall_frames"] = shortfall
    return report


def const(**kw):
    return lambda r: dict(kw)


def seq(key, values, **kw):
    return lambda r: dict(kw, **{key: values[r - 1]})


def measure(result, name):
    for entry in result["measures"]:
        if entry["name"] == name:
            return entry
    raise AssertionError(f"no measure {name} in {[m['name'] for m in result['measures']]}")


class CostsBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name).resolve()
        self.saved = {name: getattr(f16_costs, name) for name in ("band_run", "run_process", "gpu_hold", "battery_rest", "battery_state",
                                                                  "PENDING_ROWS", "NOISE_RULE_CONFIRMED")}
        self.real_pending = f16_costs.PENDING_ROWS
        f16_costs.PENDING_ROWS = {"6": "27b"}
        self.band_calls, self.process_calls, self.rests, self.holds = [], [], [], []
        self.band_codes, self.process_codes = [], {}
        self.log_last_line = "EXIT 0"
        self.report_alloc = 0
        self.report_fallback = 0
        self.band_overrides = {}
        f16_costs.band_run = self.fake_band_run
        f16_costs.run_process = self.fake_run_process
        f16_costs.gpu_hold = self.fake_hold
        f16_costs.battery_rest = lambda first: self.rests.append(first)
        f16_costs.battery_state = lambda: {"percent": 80, "external": True}
        self.binary = self.dir / "phosphor"
        self.binary.write_text("#!/bin/sh\n")
        os.chmod(self.binary, 0o755)
        self.sha = hashlib.sha256(self.binary.read_bytes()).hexdigest()
        self.base_binary = self.dir / "phosphor-base"
        self.base_binary.write_text("#!/bin/sh\n# base\n")
        os.chmod(self.base_binary, 0o755)

    def tearDown(self):
        for name, value in self.saved.items():
            setattr(f16_costs, name, value)
        self.tmp.cleanup()

    # --- fakes -------------------------------------------------------------------------------------------------------------------
    @contextlib.contextmanager
    def fake_hold(self):
        self.holds.append(True)
        yield

    def rig_report(self, rig, extra=(), arm=None):
        """The report of a rig (and extra arguments) that satisfies every check of the driver."""
        if rig is None:  # row 1: the D2 arms by name
            p95 = {"base": 17.0, "final": 16.5, "cost": 17.4}[arm]
            return rep(frame=p95 - 1.0, p95=p95, alloc=self.report_alloc, fallback=self.report_fallback)
        base, _, form = rig.partition("/")
        kw = {"alloc": self.report_alloc, "fallback": self.report_fallback}
        if form in ("bg=1", "env=0/bg=1") or "--transparency" in extra:
            return rep(frame=10.05 if "--transparency" in extra else 10.0, passes=dict(RESOLVE_A), **kw)
        kw["memory"] = MEM_B
        passes = dict(RESOLVE_A)
        if base == "cost-quad64":
            return rep(frame=10.1, passes=dict(PAIR, **passes), pass_present=True, **kw)
        if base == "cost-pane-1":
            return rep(frame=10.9, passes=dict(PAIR, **passes), pass_present=True, **kw)
        if base == "cost-pane-2":
            return rep(frame=12.0, passes=dict(PAIR, **passes), pass_present=True, **kw)
        if base == "cost-four-panes":
            return rep(frame=11.5, passes=dict(PAIR, **passes), pass_present=True, **kw)
        if base == "cost-glass-pane":
            passes.update(PAIR)
            passes["Opaque colour pyramid"] = 0.3
            if form == "volume=1":
                passes["Opaque depth copy"] = 0.02
                return rep(frame=11.0, passes=passes, pass_present=True, pyramid_bytes=22118400, depth_bytes=8294400, **kw)
            return rep(frame=11.0, passes=passes, pass_present=True, pyramid_bytes=22118400, **kw)
        if base == "cost-particles":
            passes.update({"Particle step": 0.2, "Particle order": 0.1, "Particle lighting": 0.3, "Transparency": 0.8,
                           "Transparency composite": 0.2})
            return rep(frame=15.0 if form else 11.0, passes=passes, pass_present=True, alive=1048576 if form else 65536, **kw)
        if base == "cost-decals":
            passes = dict(RESOLVE_B, **{"Decal tile mask": 0.04})
            if form == "attached=1":
                passes["Decal rows"] = 0.01
            return rep(frame=10.5, passes=passes, decals=64, **kw)
        raise AssertionError(f"no fake report for {rig}")

    def fake_band_run(self, argv, log_path):
        self.band_calls.append(list(argv))
        code = self.band_codes.pop(0) if self.band_codes else 0
        out = Path(argv[argv.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text("f16_band log\n")
        arms = [argv[i + 1] for i, token in enumerate(argv) if token == "--arm"]
        names = [text.partition("=")[0] for text in arms]
        (out / "meta.json").write_text(json.dumps({"arms": {n: {"sha256": self.sha} for n in names}}))
        (out / "quiet.json").write_text(json.dumps({"ran": True, "disturbed": False, "load_max": 1.0, "waited_s": 30, "busy_seen": []}))
        for text in arms:
            name, _, rest = text.partition("=")
            pieces = rest.split(",")
            rig, extra = None, ()
            if "--material-scenario" in pieces:
                at = pieces.index("--material-scenario")
                rig, extra = pieces[at + 1], tuple(pieces[at + 2:])
            for r in range(1, 6):
                report = self.band_overrides.get((name, r)) or self.rig_report(rig, extra, name)
                (out / f"r{r}-{name}.json").write_text(json.dumps(report))
        return code

    def fake_run_process(self, command, log_path, timeout):
        self.process_calls.append(list(command))
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        key = command[0]
        if key == "tests":
            return self.fake_layouts(command, log_path)
        at = command.index("--material-scenario")
        rig = command[at + 1]
        report_path = Path(command[command.index("--report") + 1])
        report_path.parent.mkdir(parents=True, exist_ok=True)
        if "--debug-meshlets-corrupt" in command:
            log_path.write_text("MESHLETS checks 64 | failures 64 | FAIL\nEXIT 1\n")
            report_path.write_text(json.dumps(rep(frame=12.0, overflow=64)))
            return 1
        extra = tuple(command[at + 2:command.index("--report")])
        report = self.rig_report(rig, extra)
        report["gpu_allocations"] = self.report_alloc
        report_path.write_text(json.dumps(report))
        log_path.write_text(f"frames done\n{self.log_last_line}\n")
        if "--dump-graph" in command:
            dot = Path(command[command.index("--dump-graph") + 1])
            if "volume=1" in rig:
                label = "Opaque depth copy@0\\nR32Float 1920x1080, 7.910 MiB"
            else:
                label = "Opaque colour pyramid@1\\nRGBA16Float 1920x1080, 21.094 MiB"
            dot.write_text('digraph g {\n  r7_v1 [shape=ellipse, label="' + label + '\\n[placement offset 0 size 1]"];\n}\n')
        return 0

    def fake_layouts(self, command, log_path):
        log_path.write_text(self.layout_text)
        return self.layout_code

    layout_text = "[doctest] test cases:   27 |   27 passed |  0 failed | 1803 skipped\n"
    layout_code = 0

    # --- helpers -----------------------------------------------------------------------------------------------------------------
    def main(self, args):
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = f16_costs.main([str(a) for a in args])
        return code, out.getvalue() + err.getvalue()

    def run_args(self, *more, out=None):
        out = out or (self.dir / "out")
        return ["run", "--out", out, "--binary", self.binary, "--binary-sha256", self.sha, "--base-binary", self.base_binary, *more]

    def default_maker(self, window, name):
        w = f16_costs.WINDOWS[window]
        if name in w["a_arms"]:
            return const(frame=10.0, passes=dict(RESOLVE_A))
        kw = {"frame": 10.2, "passes": {n: 0.01 for n in w["expect"].get(name, ())}, "memory": MEM_B, "pass_present": True}
        if "Material resolve" in w["passes"]:
            kw["passes"].update(RESOLVE_B)
        if w.get("depth_bytes") is not None:
            kw["depth_bytes"] = w["depth_bytes"]
        if "Opaque colour pyramid" in w["expect"].get(name, ()):
            kw["pyramid_bytes"] = 22118400
        if w.get("alive"):
            kw["alive"] = 65536
        if w.get("decals"):
            kw["decals"] = w["decals"]
        return const(**kw)

    def write_attempt(self, window, per_arm=None, folder=None, sha=None):
        """An f16_band-shaped attempt folder of `window` (5 replicas per arm)."""
        per_arm = per_arm or {}
        folder = Path(folder) if folder else self.dir / f"attempt-{window}"
        folder.mkdir(parents=True, exist_ok=True)
        names = [a["name"] for a in f16_costs.WINDOWS[window]["arms"]]
        for name in names:
            maker = per_arm.get(name) or self.default_maker(window, name)
            for r in range(1, 6):
                (folder / f"r{r}-{name}.json").write_text(json.dumps(rep(**maker(r))))
        (folder / "meta.json").write_text(json.dumps({"arms": {n: {"sha256": sha or self.sha} for n in names}}))
        (folder / "quiet.json").write_text(json.dumps({"ran": True, "disturbed": False, "load_max": 1.0, "waited_s": 30, "busy_seen": []}))
        return folder

    def evaluate(self, window, per_arm=None):
        return f16_costs.evaluate_window(window, self.write_attempt(window, per_arm))

    def install(self, out, window, per_arm=None, sha=None):
        """A measured window in an output folder: OUT/<window>/attempt-1 and costs.json."""
        out = Path(out)
        self.write_attempt(window, per_arm, out / window / "attempt-1", sha)
        (out / window / "costs.json").write_text(json.dumps({"window": window, "state": "measured", "attempt": 1}))
        (out / "meta.json").write_text(json.dumps({"binary": str(self.binary), "binary_sha256": self.sha}))

    def script(self, counts, name="script.json"):
        path = self.dir / name
        path.write_text(json.dumps({"pipeline_descriptors": {k: [{"i": i} for i in range(n)] for k, n in zip(KEYS, counts)}}))
        return path

    def fat(self, magic, slices, name="fat.bin"):
        path = self.dir / name
        data = struct.pack(">II", magic, len(slices))
        for offset, size in slices:
            data += struct.pack(">iiIII", 0x1000013, 0x113, offset, size, 4)
        path.write_bytes(data)
        return path


class TablesTest(CostsBase):
    def test_tables(self):  # (a)
        self.assertEqual(f16_costs.BUDGETS, {
            "1": {"band_ms": 0.10, "abs_ms": 16.67, "allocations": 0}, "2": {"frame_ms": 0.40, "memory_mib": 20},
            "3": {"pane_ms": 1.2}, "4": {"frame_ms": 2.8}, "5": {"pass_ms": 0.50, "memory_mib": 24},
            "6": {"pass_ms": 0.05, "memory_mib": 8, "bytes": 8294400}, "7": {"frame_ms": 1.6},
            "8": {"sim_ms": 0.8, "raster_ms": 1.5, "memory_mib": 12}, "9": {"resolve_ms": 0.6, "mask_ms": 0.05, "memory_mib": 1},
            "10": {"descriptors": 2876, "last_offset_below": 3800000000},
            "11": {"GPUMaterial": 80, "GPUDISurface": 96, "RtPayload": 128, "RtPayloadLite": 16}})
        self.assertEqual(f16_costs.MEASURED_PASSES, ("Transparency", "Transparency composite", "Opaque colour pyramid", "Opaque depth copy",
                                                    "Particle step", "Particle order", "Particle lighting", "Decal rows", "Decal tile mask"))
        common = ("--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "on",
                  "--shadows", "rt", "--lighting", "restir", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64",
                  "--reflections", "off", "--ao", "off", "--lighting-denoise", "custom", "--fog", "on", "--post", "--upscaler", "native",
                  "--resolution", "1920x1080", "--frames", "256", "--warmup", "384", "--fixed-timestep", "--offscreen", "--no-ui",
                  "--no-vsync", "--gpu-timing-serial", "--pipeline-sync")
        rt_off = ("--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off",
                  "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
                  "--lighting-denoise", "custom", "--fog", "on", "--post", "--upscaler", "native", "--resolution", "1920x1080",
                  "--frames", "256", "--warmup", "384", "--fixed-timestep", "--offscreen", "--no-ui", "--no-vsync",
                  "--gpu-timing-serial", "--pipeline-sync")
        temporal = ("--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off",
                    "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off",
                    "--lighting-denoise", "off", "--fog", "off", "--post", "--upscaler", "temporal", "--resolution", "1920x1080",
                    "--frames", "256", "--warmup", "384", "--fixed-timestep", "--offscreen", "--no-ui", "--no-vsync",
                    "--gpu-timing-serial", "--pipeline-sync")
        self.assertEqual(f16_costs.COMMON, common)
        self.assertEqual(f16_costs.RT_OFF, rt_off)
        self.assertEqual(f16_costs.TEMPORAL, temporal)
        self.assertEqual(self.real_pending, {})  # pending P3 fired (2026-12-02): 27b merged, row 6 measured with the others
        self.assertIs(f16_costs.NOISE_RULE_CONFIRMED, False)
        self.assertEqual(f16_costs.NOISE_DIVISOR, 3)
        self.assertEqual(f16_costs.FAST_STATE_MS, 0.030)
        self.assertEqual(f16_costs.BAND_TIMEOUT_S, 600.0)
        self.assertEqual(f16_costs.LAYOUT_MIN_CASES, 27)

    def test_pass_names_follow_the_engine_header(self):
        literal = ("Decal rows", "Decal tile mask", "Opaque depth copy", "Opaque colour pyramid", "Particle step", "Particle order",
                   "Particle lighting", "Transparency", "Transparency composite", "Imageblock probe", "Opaque depth copy check",
                   "Guide capture signal", "Decal mask snapshot", "Transparency lag copy", "Fog export snapshot")
        self.assertEqual(f16_costs.F16_PASSES, literal)
        text = (REPO / "src" / "renderer" / "f16_names.h").read_text()
        names = dict(re.findall(r'inline constexpr std::string_view (k\w+) = "([^"]+)";', text))
        block = re.search(r"kPassNames\{(.*?)\};", text, re.S).group(1)
        scanned = tuple(names[key] for key in re.findall(r"pass::(k\w+)", block))
        self.assertEqual(len(scanned), 15)
        self.assertIn("Opaque depth copy", scanned)
        self.assertEqual(f16_costs.F16_PASSES, scanned)

    def test_common_scene_args_file_equals_the_cost_scene(self):
        # F16 closure a7 (box 09a:136): the committed copy of the `common` scene that the no-draw band step reads must not drift from COMMON.
        text = (REPO / "tools" / "testdata" / "f16_cost_scene_args.txt").read_text()
        self.assertEqual(text, "\n".join(f16_costs.COMMON) + "\n")

    def test_rig_bases_follow_the_bench_header(self):
        text = (REPO / "src" / "testbench" / "transparency_validation.h").read_text()
        statement = re.search(r"static constexpr std::string_view CostQuad64 = [^;]*;", text).group(0)
        bench = set(re.findall(r'"(cost-[a-z0-9-]+)"', statement))
        self.assertEqual(len(bench), 6)
        used = set()
        for window in f16_costs.WINDOWS.values():
            for arm in window["arms"]:
                if arm.get("rig"):
                    used.add(arm["rig"].partition("/")[0])
        used.discard("cost-decals")
        self.assertTrue(used)
        self.assertLessEqual(used, bench)
        self.assertIn("cost-decals", {a["rig"].partition("/")[0] for a in f16_costs.WINDOWS["row9"]["arms"]})


class PlanTest(CostsBase):
    def plan(self, *more):
        out = self.dir / "plan"
        code, text = self.main(["plan", "--out", out, *more])
        self.assertFalse(out.exists())
        return code, text

    def test_plan_lines(self):  # (b)
        code, text = self.plan()
        self.assertEqual(code, 0, text)
        d = self.dir / "plan"
        row4 = (f"python3 -I tools/f16_band.py run --out {d}/row4/attempt-1 --scene-args {d}/row4/scene-args.txt --statistic p50 "
                f"--timeout 600 --rest 20 --arm aa=build/release/phosphor,--material-scenario,cost-four-panes/bg=1 "
                f"--arm a=build/release/phosphor,--material-scenario,cost-four-panes/bg=1 "
                f"--arm b=build/release/phosphor,--material-scenario,cost-four-panes ")
        self.assertTrue(any(line.startswith(row4) for line in text.splitlines()), text)
        self.assertIn("# row6: pending (ticket 27b): not run", text.splitlines())
        row5 = next(line for line in text.splitlines() if "/row5/attempt-1" in line and line.startswith("python3"))
        self.assertIn(" --pass 'Opaque colour pyramid' ", row5)
        self.assertIn(" --forbid-pass 'aa=Opaque colour pyramid' ", row5)
        self.assertIn(" --forbid-pass 'a=Opaque colour pyramid' ", row5)
        self.assertIn(" --arm a=build/release/phosphor,--material-scenario,cost-glass-pane/bg=1,--transmission,raster ", row5)
        row7 = next(line for line in text.splitlines() if "/row7/attempt-1" in line and line.startswith("python3"))
        self.assertIn(" --arm t=build/release/phosphor,--material-scenario,cost-glass-pane,--transparency,off ", row7)
        self.assertNotIn("--transparency,off,--transmission", row7)
        row1 = next(line for line in text.splitlines() if "/row1/attempt-1" in line and line.startswith("python3"))
        self.assertIn(" --arm 'cost=build/f16-base/phosphor,--debug-gpu-cost,<N>' --control cost", row1)
        temporal = next(line for line in text.splitlines() if line.startswith("# scene-args") and "/rep-temporal/" in line)
        self.assertIn("--upscaler temporal", temporal)
        self.assertIn("--fog off", temporal)
        row11 = next(line for line in text.splitlines() if "-sf=" in line)
        self.assertTrue(row11.endswith("-sf=*test_f16_layouts.cpp,*test_rt_payload_pins.cpp"), row11)
        self.assertEqual(self.main(["plan", "--only", "99", "--out", self.dir / "plan"])[0], 2)

    def test_plan_with_row6_active(self):
        f16_costs.PENDING_ROWS = {}
        code, text = self.plan()
        self.assertEqual(code, 0, text)
        row6 = next(line for line in text.splitlines() if "/row6/attempt-1" in line and line.startswith("python3"))
        self.assertIn("cost-glass-pane/volume=1,--transmission,raster", row6)
        self.assertIn(" --pass 'Opaque depth copy' ", row6)
        self.assertNotIn("pending", text)


class EvaluateTest(CostsBase):
    def test_row2_and_3(self):  # (c)
        fb = [10.5, 10.0, 10.0, 10.1, 10.1]
        fb3 = [12.0, 11.0, 11.0, 12.0, 12.0]
        faa = [10.01, 10.0, 10.02, 10.0, 10.01]
        mem_b = {"Transient": 110 * MIB, "Textures": 52 * MIB}
        per_arm = {"aa": seq("frame", faa, memory=MEM_A), "a": const(frame=10.0, memory=MEM_A), "a3": const(frame=10.0, memory=MEM_A),
                   "b": seq("frame", fb, passes=PAIR, memory=mem_b, pass_present=True),
                   "b3": seq("frame", fb3, passes=PAIR, memory=mem_b, pass_present=True), "t": const(frame=10.05, memory=MEM_A)}
        result, problems = self.evaluate("row2-3", per_arm)
        self.assertEqual(problems, [])
        frame = measure(result, "2.frame")
        self.assertAlmostEqual(frame["value"], 0.1, delta=1e-9)
        self.assertEqual(frame["verdict"], "met")
        memory = measure(result, "2.memory")
        self.assertEqual(memory["value"], 12582912)
        self.assertEqual(memory["verdict"], "met")
        self.assertEqual(memory["categories"], {"Transient": 10485760, "Textures": 2097152})
        pane = measure(result, "3.pane")
        self.assertAlmostEqual(pane["value"], 1.5, delta=1e-9)
        self.assertEqual(pane["verdict"], "missed")
        self.assertAlmostEqual(result["reported"]["3.raw"], 2.0, delta=1e-9)
        self.assertAlmostEqual(result["reported"]["opaque_drawn"], 0.05, delta=1e-9)
        noise = frame["noise"]
        self.assertEqual(noise["statistic"], "frame")
        self.assertAlmostEqual(noise["aa_ms"], 0.01, delta=1e-9)
        self.assertTrue(noise["within"])
        self.assertAlmostEqual(noise["limit_ms"], 0.4 / 3, delta=1e-9)
        out = self.dir / "out"
        self.install(out, "row2-3", per_arm)
        code, text = self.main(["summarize", "--out", out])
        summary = (out / "summary.md").read_text()
        match = [line for line in summary.splitlines() if "2.memory categories:" in line]
        self.assertTrue(match, summary)
        self.assertIn("Transient +10.000 MiB", match[0])
        self.assertIn("Textures +2.000 MiB", match[0])
        self.assertEqual(code, 1, text)

    def test_row5_and_6_and_8_and_9(self):  # (d)
        mem_t = {"Transient": 100 * MIB + 16588800, "Textures": 50 * MIB}
        pyr = ("Opaque colour pyramid",)
        per_arm = {"b": seq("passes", [dict(PAIR, **{pyr[0]: v}) for v in (0.30, 0.31, 0.29, 0.50, 0.30)],
                            memory=mem_t, pass_present=True, pyramid_bytes=22118400)}
        result, problems = self.evaluate("row5", per_arm)
        self.assertEqual(problems, [])
        self.assertAlmostEqual(measure(result, "5.pass")["value"], 0.30, delta=1e-9)
        self.assertEqual(measure(result, "5.pass")["verdict"], "met")
        self.assertEqual(measure(result, "5.memory")["value"], 22118400)
        self.assertEqual(measure(result, "5.memory")["verdict"], "met")
        self.assertEqual(result["reported"]["5.transient"], 16588800)
        self.assertNotIn("5.transient", [m["name"] for m in result["measures"]])
        per_arm["b"] = const(passes=dict(PAIR, **{pyr[0]: 0.3}), memory=mem_t, pass_present=True, pyramid_bytes=25165825)
        result, problems = self.evaluate("row5", per_arm)
        self.assertEqual(measure(result, "5.memory")["value"], 25165825)
        self.assertEqual(measure(result, "5.memory")["verdict"], "missed")
        bad = lambda r: dict(passes=dict(PAIR, **{pyr[0]: 0.3}), memory=mem_t, pass_present=True, pyramid_bytes=22118400,
                             depth_bytes=8294400 if r == 3 else 0)
        _, problems = self.evaluate("row5", {"b": bad})
        self.assertIn("arm b r3: transparency.opaque_depth_bytes is 8294400, expected 0", problems)
        # row 6
        depth = [0.020, 0.065, 0.021, 0.064, 0.022]
        base = dict(PAIR, **{pyr[0]: 0.3})
        per_arm = {"b": lambda r: dict(passes=dict(base, **{"Opaque depth copy": depth[r - 1]}), pass_present=True, pyramid_bytes=22118400,
                                       depth_bytes=8294400)}
        result, problems = self.evaluate("row6", per_arm)
        self.assertEqual(problems, [])
        self.assertAlmostEqual(measure(result, "6.pass")["value"], 0.022, delta=1e-9)
        self.assertEqual(measure(result, "6.pass")["verdict"], "met")
        self.assertEqual(measure(result, "6.bytes")["value"], 8294400)
        self.assertEqual(measure(result, "6.bytes")["verdict"], "met")
        states = [entry["state"] for entry in result["reported"]["6.states"]]
        self.assertEqual(states, ["fast", "slow", "fast", "slow", "fast"])
        self.assertEqual([entry["p50"] for entry in result["reported"]["6.states"]], depth)
        per_arm["b"] = lambda r: dict(passes=dict(base, **{"Opaque depth copy": 0.02}), pass_present=True, pyramid_bytes=22118400,
                                      depth_bytes=8294401 if r == 2 else 8294400)
        _, problems = self.evaluate("row6", per_arm)
        self.assertIn("arm b r2: transparency.opaque_depth_bytes is 8294401, expected 8294400", problems)
        # row 8
        mem_a = {"Transient": 100 * MIB, "Scene": 10 * MIB}
        mem_b = {"Transient": 100 * MIB + 13631488, "Scene": 10 * MIB}
        step = {"Particle step": 0.2, "Particle order": 0.1, "Particle lighting": 0.3, "Transparency": 1.0, "Transparency composite": 0.2}
        per_arm = {"aa": const(memory=mem_a), "a": const(memory=mem_a), "b": const(passes=step, memory=mem_b, pass_present=True, alive=65536)}
        result, problems = self.evaluate("row8", per_arm)
        self.assertEqual(problems, [])
        self.assertAlmostEqual(measure(result, "8.sim")["value"], 0.6, delta=1e-9)
        self.assertEqual(measure(result, "8.sim")["verdict"], "met")
        self.assertAlmostEqual(measure(result, "8.raster")["value"], 1.2, delta=1e-9)
        self.assertEqual(measure(result, "8.raster")["verdict"], "met")
        self.assertEqual(measure(result, "8.memory")["value"], 13631488)
        self.assertEqual(measure(result, "8.memory")["verdict"], "missed")
        # row 9
        per_arm = {"aa": const(passes={"Material resolve": 1.05, "Pre-resolve material lighting guides": 0.5}),
                   "a": const(passes=dict(RESOLVE_A)),
                   "b": seq("passes", [dict(RESOLVE_B, **{"Decal tile mask": v}) for v in (0.04, 0.06, 0.04, 0.06, 0.05)],
                            memory=MEM_B, decals=64)}
        result, problems = self.evaluate("row9", per_arm)
        self.assertEqual(problems, [])
        self.assertAlmostEqual(measure(result, "9.resolve")["value"], 0.4, delta=1e-9)
        self.assertEqual(measure(result, "9.resolve")["verdict"], "met")
        self.assertAlmostEqual(measure(result, "9.mask")["value"], 0.05, delta=1e-9)
        self.assertEqual(measure(result, "9.mask")["verdict"], "met")
        noise = measure(result, "9.resolve")["noise"]
        self.assertEqual(noise["statistic"], "resolve")
        self.assertAlmostEqual(noise["aa_ms"], 0.05, delta=1e-9)
        self.assertTrue(noise["within"])
        self.assertAlmostEqual(noise["limit_ms"], 0.6 / 3, delta=1e-9)
        self.assertAlmostEqual(result["reported"]["aa"], 0.0, delta=1e-12)

    def test_validity(self):  # (e)
        def problems_of(window, per_arm):
            return self.evaluate(window, per_arm)[1]

        self.assertIn("arm a r1: lists F16 pass 'Transparency'", problems_of("row4", {"a": const(passes={"Transparency": 0.1})}))
        self.assertIn("arm a r1: particles.alive_last is 5, expected 0", problems_of("row4", {"a": const(alive=5)}))
        found = problems_of("row4", {"a": const(decals=3, pass_present=True)})
        self.assertIn("arm a r1: decals.count_last is 3, expected 0", found)
        self.assertIn("arm a r1: transparency.pass_present is True, expected false", found)
        found = problems_of("row4", {"a": const(passes=PAIR, pass_present=True)})  # the A arm equal to B
        self.assertTrue(any("no feature difference" in p for p in found), found)
        self.assertIn("arm b r1: missing F16 pass 'Opaque colour pyramid'", problems_of("row5", {"b": const(passes=PAIR, pass_present=True)}))
        self.assertIn("arm t r1: lists F16 pass 'Transparency'", problems_of("row4", {"t": const(passes={"Transparency": 0.1})}))
        found = problems_of("row9", {"a": const(passes={"Pre-resolve material lighting guides": 0.5})})
        self.assertIn("arm a r1: missing pass 'Material resolve'", found)
        # an A report that lacks "Decal tile mask" (a measured pass) is no problem: it is forbidden there
        self.assertEqual(problems_of("row9", {"a": const(passes=dict(RESOLVE_A))}), [])

    def test_missing_memory_category(self):
        mem_a = {"Transient": 100 * MIB, "Scene": 10 * MIB}
        step = {"Particle step": 0.2, "Particle order": 0.1, "Particle lighting": 0.3, "Transparency": 0.8, "Transparency composite": 0.2}
        found = self.evaluate("row8", {"aa": const(memory=mem_a), "a": const(memory=mem_a),
                                       "b": const(passes=step, memory={"Transient": 100 * MIB}, pass_present=True, alive=1)})[1]
        self.assertIn("arm b r1: no memory category 'Scene'", found)

    def test_noise(self):  # (f)
        per_arm = {"aa": const(frame=11.0), "a": const(frame=10.0), "b": const(frame=11.0, passes=PAIR, pass_present=True),
                   "t": const(frame=10.0)}
        result, problems = self.evaluate("row4", per_arm)
        self.assertEqual(problems, [])
        frame = measure(result, "4.frame")
        self.assertAlmostEqual(frame["value"], 1.0, delta=1e-9)
        self.assertEqual(frame["verdict"], "met")
        self.assertFalse(frame["noise"]["within"])
        self.assertAlmostEqual(frame["noise"]["limit_ms"], 2.8 / 3, delta=1e-9)
        f16_costs.NOISE_RULE_CONFIRMED = True
        result, _ = self.evaluate("row4", per_arm)
        self.assertEqual(measure(result, "4.frame")["verdict"], "void (noise)")

    def test_row1(self):  # (g)
        def attempt(cost_p95, final_extra=None):
            folder = self.dir / f"d2-{cost_p95}-{bool(final_extra)}"
            folder.mkdir(parents=True)
            for r in range(1, 6):
                (folder / f"r{r}-base.json").write_text(json.dumps(rep(p95=17.0)))
                (folder / f"r{r}-final.json").write_text(json.dumps(rep(p95=16.5, passes=final_extra)))
                (folder / f"r{r}-cost.json").write_text(json.dumps(rep(p95=cost_p95)))
            (folder / "meta.json").write_text(json.dumps({"arms": {n: {"sha256": self.sha} for n in ("base", "final", "cost")}}))
            return folder

        result, problems = f16_costs.evaluate_window("row1", attempt(17.4))
        self.assertEqual(problems, [])
        self.assertAlmostEqual(measure(result, "1.band")["value"], -0.5, delta=1e-9)
        self.assertEqual(measure(result, "1.band")["verdict"], "met")
        self.assertAlmostEqual(measure(result, "1.abs")["value"], 16.5, delta=1e-9)
        self.assertEqual(measure(result, "1.abs")["verdict"], "met")
        self.assertEqual(measure(result, "1.allocations")["value"], 0)
        _, problems = f16_costs.evaluate_window("row1", attempt(17.05))
        self.assertTrue(any("known-cost inside the band" in p for p in problems), problems)
        _, problems = f16_costs.evaluate_window("row1", attempt(17.4, {"Particle step": 0.1}))
        self.assertIn("D2 final r1 lists F16 pass 'Particle step'", problems)

    def test_cross_check(self):  # (h)
        run = self.dir / "xrun"
        run.mkdir()
        (run / "log.txt").write_text("done\nEXIT 0\n")
        dot = self.dir / "row.dot"
        head = '  r7_v1 [shape=ellipse, label="Opaque colour pyramid@1\\nRGBA16Float 1920x1080, 21.094 MiB\\n[placement offset 0 size 22118400 life 3..4]"];\n'

        def check(bytes_value, text, name="xcheck-5", field="pyramid_bytes"):
            (run / "report.json").write_text(json.dumps({"transparency": {field: bytes_value}}))
            dot.write_text(text)
            return f16_costs.evaluate_xcheck(name, run, dot)[0]

        self.assertTrue(check(22118400, head)["equal"])
        self.assertFalse(check(23000000, head)["equal"])
        second = head + '  r8_v2 [shape=ellipse, label="Opaque colour pyramid@2\\nRGBA16Float 1920x1080, 21.000 MiB"];\n'
        self.assertFalse(check(22118400, second)["equal"])
        depth = '  r2_v0 [shape=ellipse, label="Opaque depth copy@0\\nR32Float 1920x1080, 7.910 MiB"];\n'
        self.assertTrue(check(8294400, depth, "xcheck-6", "opaque_depth_bytes")["equal"])
        self.assertFalse(check(8294400, "digraph g {}\n")["equal"])


class RunTest(CostsBase):
    def test_default_run(self):  # (i)
        code, text = self.main(self.run_args())
        self.assertEqual(code, 8, text)
        windows = ["row2-3", "row4", "row5", "row7", "row8", "row9", "rep3-linearity", "rep8-big", "rep9-variants", "rep-rt-off",
                   "rep-temporal"]
        called = [re.search(r"/out/([^/]+)/attempt-1", " ".join(argv)).group(1) for argv in self.band_calls]
        self.assertEqual(called, windows)
        self.assertEqual(len(self.process_calls), 2)  # xcheck-5 then rep-overflow; never xcheck-6
        self.assertEqual(Path(self.process_calls[0][self.process_calls[0].index("--dump-graph") + 1]).name, "row5.dot")
        self.assertIn("--debug-meshlets-corrupt", self.process_calls[1])
        self.assertEqual(self.rests[0], True)
        self.assertTrue(all(first is False for first in self.rests[1:]))
        self.assertEqual(len(self.rests), len(windows) + 2)
        out = self.dir / "out"
        for window in windows + ["xcheck-5", "rep-overflow"]:
            self.assertTrue((out / window / "costs.json").is_file(), window)
        self.assertTrue((out / "results.json").is_file())
        summary = (out / "summary.md").read_text()
        self.assertTrue(any(line.startswith("| 6 |") and "pending (ticket 27b)" in line for line in summary.splitlines()), summary)
        results = json.loads((out / "results.json").read_text())
        for row in "2345789":
            self.assertEqual(results["rows"][row]["verdict"], "met", (row, results["rows"][row]))
        self.assertEqual(json.loads((out / "rep-overflow" / "costs.json").read_text())["state"], "measured")
        before = (len(self.band_calls), len(self.process_calls))
        code, _ = self.main(self.run_args())
        self.assertEqual((len(self.band_calls), len(self.process_calls)), before)
        self.assertEqual(code, 8)

    def test_void_and_codes(self):
        self.band_codes = [7, 7, 7]
        code, text = self.main(self.run_args("--only", "4,5"))
        self.assertEqual(code, 7, text)
        out = self.dir / "out"
        record = json.loads((out / "row4" / "costs.json").read_text())
        self.assertEqual((record["state"], record["attempts"]), ("void", 3))
        outs = [argv[argv.index("--out") + 1] for argv in self.band_calls[:3]]
        self.assertEqual([o[-len("row4/attempt-1"):] for o in outs], ["row4/attempt-1", "row4/attempt-2", "row4/attempt-3"])
        self.assertTrue(Path(outs[0] + ".log").is_file())  # attempt-1.log sits beside the attempt-1 folder
        self.assertTrue(Path(outs[1] + ".log").is_file())
        self.assertEqual(len(self.band_calls), 4)
        self.assertTrue((out / "row5" / "costs.json").is_file())
        self.assertEqual(len(json.loads((out / "row4" / "attempts.json").read_text())), 3)
        for scripted in (75, 4, 6):
            self.band_calls.clear()
            self.band_codes = [scripted]
            code, _ = self.main(self.run_args("--only", "4,5", out=self.dir / f"out-{scripted}"))
            self.assertEqual(code, scripted)
            self.assertEqual(len(self.band_calls), 1)

    def test_invalid_a_arm_stops(self):
        self.band_overrides[("a", 1)] = rep(passes={"Transparency": 0.1})
        code, text = self.main(self.run_args("--only", "4,5"))
        self.assertEqual(code, 6, text)
        self.assertIn("invalid: row4:", text)
        self.assertEqual(len(self.band_calls), 1)

    def test_argument_checks(self):
        calls = lambda: len(self.band_calls) + len(self.process_calls)
        wrong = ["run", "--out", self.dir / "o1", "--binary", self.binary, "--binary-sha256", "0" * 64]
        self.assertEqual(self.main(wrong)[0], 2)
        self.assertEqual(self.main(["run", "--out", self.dir / "o2", "--binary", self.binary])[0], 2)
        out = self.dir / "o3"
        out.mkdir()
        (out / "meta.json").write_text(json.dumps({"binary_sha256": "1" * 64}))
        self.assertEqual(self.main(self.run_args(out=out))[0], 2)
        self.assertEqual(self.main(["run", "--out", self.dir / "o4", "--binary", self.dir / "absent", "--binary-sha256", self.sha])[0], 2)
        self.assertEqual(self.main(self.run_args("--only", "1", out=self.dir / "o5"))[0], 2)
        self.assertEqual(self.main(self.run_args("--only", "99", out=self.dir / "o6"))[0], 2)
        self.assertEqual(calls(), 0)
        code, text = self.main(self.run_args("--only", "6", out=self.dir / "o7"))
        self.assertEqual(code, 8, text)
        self.assertIn("# row6: pending (ticket 27b): not run", text)
        self.assertEqual(calls(), 0)

    def test_row1_run(self):
        code, text = self.main(self.run_args("--only", "1", "--known-cost", "5"))
        self.assertEqual(code, 0, text)
        argv = self.band_calls[0]
        self.assertIn("base=" + str(self.base_binary), argv)
        self.assertIn(f"cost={self.base_binary},--debug-gpu-cost,5", argv)
        self.assertEqual(argv[argv.index("--control") + 1], "cost")
        self.assertNotIn("--scene-args", argv)
        results = json.loads((self.dir / "out" / "results.json").read_text())
        self.assertEqual(results["rows"]["1"]["verdict"], "met")

    def test_controls(self):
        code, text = self.main(self.run_args("--control", "no-difference", "--only", "4"))
        self.assertEqual(code, 6, text)
        self.assertIn("no feature difference", text)
        argv = self.band_calls[0]
        arms = {argv[i + 1].partition("=")[0]: argv[i + 1] for i, token in enumerate(argv) if token == "--arm"}
        for name in ("a", "aa", "b"):
            self.assertTrue(arms[name].endswith(",--material-scenario,cost-four-panes"), arms[name])
        self.assertTrue(arms["t"].endswith(",--material-scenario,cost-four-panes,--transparency,off"), arms["t"])
        self.assertNotIn("--forbid-pass", argv)
        self.assertIn("control-no-difference/row4/", argv[argv.index("--out") + 1])
        self.assertFalse((self.dir / "out" / "row4" / "costs.json").exists())
        self.band_calls.clear()
        self.band_codes = [6]
        code, text = self.main(self.run_args("--control", "a-arm-clean", "--only", "4", out=self.dir / "out2"))
        self.assertEqual(code, 6, text)
        self.assertIn("a=Transparency", self.band_calls[0])
        self.assertIn("control-a-arm-clean/row4/", self.band_calls[0][self.band_calls[0].index("--out") + 1])
        self.assertFalse((self.dir / "out2" / "results.json").exists())

    def test_row6_active(self):  # (i2)
        f16_costs.PENDING_ROWS = {}
        code, text = self.main(self.run_args())
        self.assertEqual(code, 0, text)
        called = [re.search(r"/out/([^/]+)/attempt-1", " ".join(argv)).group(1) for argv in self.band_calls]
        self.assertEqual(called[called.index("row5") + 1:called.index("row5") + 3], ["row6", "row7"])
        dots = [next(a for a in c if a.endswith(".dot")) for c in self.process_calls if "--dump-graph" in c]
        self.assertEqual([Path(d).name for d in dots], ["row5.dot", "row6.dot"])
        self.assertEqual(len(self.process_calls), 3)
        self.assertNotIn("pending", text)
        summary = (self.dir / "out" / "summary.md").read_text()
        self.assertTrue(any(line.startswith("| 6 |") and "| met |" in line for line in summary.splitlines()), summary)


class SmokeTest(CostsBase):
    def test_smoke(self):  # (j)
        code, text = self.main(self.run_args("--smoke", "--only", "4"))
        self.assertEqual(code, 0, text)
        self.assertIn("smoke: 3 arms valid", text.splitlines())
        self.assertEqual(len(self.process_calls), 3)
        for command in self.process_calls:
            self.assertEqual(command[command.index("--frames") + 1], "8")
            self.assertEqual(command[command.index("--warmup") + 1], "16")
        self.assertEqual(self.rests, [])
        self.assertEqual(self.band_calls, [])
        self.assertNotIn("incomplete schedule", text)
        self.assertFalse((self.dir / "out" / "row4" / "costs.json").exists())
        self.report_alloc = 3
        code, text = self.main(self.run_args("--smoke", "--only", "4", out=self.dir / "out2"))
        self.assertEqual(code, 0, text)

    def test_smoke_problems(self):
        self.log_last_line = "crashed"
        code, text = self.main(self.run_args("--smoke", "--only", "4"))
        self.assertEqual(code, 6, text)
        self.assertTrue(any("arm b r1: " in line and "EXIT 0" in line for line in text.splitlines()), text)
        self.log_last_line = "EXIT 0"
        self.report_fallback = 1
        code, text = self.main(self.run_args("--smoke", "--only", "4", out=self.dir / "out2"))
        self.assertEqual(code, 6, text)
        self.assertIn("fallbackDraws is 1, expected 0", text)

    def test_smoke_controls(self):
        code, text = self.main(self.run_args("--smoke", "--control", "a-arm-clean", "--only", "4"))
        self.assertEqual(code, 6, text)
        self.assertIn("arm a r1: lists F16 pass 'Transparency'", text)
        code, text = self.main(self.run_args("--smoke", "--control", "no-difference", "--only", "9", out=self.dir / "out2"))
        self.assertEqual(code, 6, text)
        self.assertIn("no feature difference", text)


class CpuRowsTest(CostsBase):
    runs = 0

    def row10(self, script, fat=None):
        """(exit code, verdict of row 10, its costs.json) of `run --only 10` in a folder of its own."""
        CpuRowsTest.runs += 1
        out = self.dir / f"o10-{CpuRowsTest.runs}"
        args = ["run", "--only", "10", "--out", out, "--script", script]
        if fat is not None:
            args += ["--fat", fat]
        code, _ = self.main(args)
        results = json.loads((out / "results.json").read_text())
        return code, results["rows"]["10"]["verdict"], json.loads((out / "row10" / "costs.json").read_text())

    def test_row10(self):  # (k)
        self.assertEqual(self.row10(self.script((1700, 300, 700, 176)))[:2], (0, "met"))
        self.assertEqual(self.row10(self.script((1700, 300, 700, 177), "script2.json"))[:2], (1, "missed"))
        script = self.script((1700, 300, 700, 176))
        self.assertEqual(self.row10(script, self.fat(0xCAFEBABE, [(4096, 100), (3700000000, 100)]))[:2], (0, "met"))
        self.assertEqual(self.row10(script, self.fat(0xCAFEBABE, [(4096, 100), (3900000000, 100)], "fat2.bin"))[:2], (1, "missed"))
        code, verdict, record = self.row10(script, self.fat(0xCBFEBABE, [(4096, 100), (3700000000, 100)], "fat3.bin"))
        self.assertEqual((code, verdict), (0, "met"))
        self.assertEqual(record["fat"]["magic"], 0xCBFEBABE)
        code, verdict, record = self.row10(script, self.fat(0xCAFEBABF, [(4096, 100), (3700000000, 100)], "fat4.bin"))
        self.assertEqual((code, verdict), (8, "not measured"))
        self.assertEqual(record["fat"]["state"], "refused")

    def row11(self, text, code):
        """(exit code, verdict of row 11, its costs.json) for a fake layouts run that writes `text` and returns `code`."""
        self.layout_text, self.layout_code = text, code
        CpuRowsTest.runs += 1
        out = self.dir / f"o11-{CpuRowsTest.runs}"
        status, _ = self.main(["run", "--only", "11", "--out", out, "--tests-binary", "tests"])
        results = json.loads((out / "results.json").read_text())
        return status, results["rows"]["11"]["verdict"], json.loads((out / "row11" / "costs.json").read_text())

    def test_row11(self):
        status, verdict, record = self.row11("[doctest] test cases:   27 |   27 passed |  0 failed | 1803 skipped\n", 0)
        self.assertEqual((status, verdict), (0, "met"))
        self.assertEqual(record["cases"], 27)
        self.assertEqual(self.process_calls[-1], ["tests", "-sf=*test_f16_layouts.cpp,*test_rt_payload_pins.cpp"])
        ansi = ("\x1b[1m[doctest] \x1b[0mtest cases: \x1b[1;32m   27\x1b[0m | \x1b[1;32m   27 passed\x1b[0m | \x1b[1;32m 0 failed\x1b[0m"
                " | 1803 skipped\n")
        self.assertEqual(self.row11(ansi, 0)[1], "met")
        self.assertEqual(self.row11("[doctest] test cases: 27 | 26 passed | 1 failed | 0 skipped\n", 1)[1], "missed")
        self.assertEqual(self.row11("[doctest] test cases: 0 | 0 passed | 0 failed | 1830 skipped\n", 0)[1], "missed")
        self.assertEqual(self.row11("[doctest] test cases: 26 | 26 passed | 0 failed | 1 skipped\n", 0)[1], "missed")
        self.assertEqual(self.row11("no summary here\n", 0)[1], "missed")


class SummarizeTest(CostsBase):
    def install_checks(self, out):
        for window, dot in (("xcheck-5", "row5.dot"), ("xcheck-6", "row6.dot")):
            run = out / window / "run"
            run.mkdir(parents=True, exist_ok=True)
            (run / "log.txt").write_text("EXIT 0\n")
            depth = window == "xcheck-6"
            (run / "report.json").write_text(json.dumps({"transparency": {"opaque_depth_bytes": 8294400} if depth else {"pyramid_bytes": 22118400}}))
            label = "Opaque depth copy@0\\nR32Float 1920x1080, 7.910 MiB" if depth else "Opaque colour pyramid@1\\nRGBA16Float 1920x1080, 21.094 MiB"
            (out / dot).write_text('  r1_v0 [shape=ellipse, label="' + label + '"];\n')
            (out / window / "costs.json").write_text(json.dumps({"window": window, "state": "measured", "code": 0, "dot": dot}))

    def test_summarize_exit_codes(self):  # (l)
        f16_costs.PENDING_ROWS = {}
        out = self.dir / "all"
        for window in ("row2-3", "row4", "row5", "row6", "row7", "row8", "row9"):
            per_arm = None
            if window == "row6":
                per_arm = {"b": const(passes=dict(PAIR, **{"Opaque colour pyramid": 0.3, "Opaque depth copy": 0.02}), pass_present=True,
                                      pyramid_bytes=22118400, depth_bytes=8294400)}
            if window == "row5":
                per_arm = {"b": const(passes=dict(PAIR, **{"Opaque colour pyramid": 0.3}), pass_present=True, pyramid_bytes=22118400)}
            self.install(out, window, per_arm)
        self.install_checks(out)
        # rows 1, 10, 11: a D2 window, a script and a layouts record
        d2 = out / "row1" / "attempt-1"
        d2.mkdir(parents=True)
        for r in range(1, 6):
            (d2 / f"r{r}-base.json").write_text(json.dumps(rep(p95=17.0)))
            (d2 / f"r{r}-final.json").write_text(json.dumps(rep(p95=16.5)))
            (d2 / f"r{r}-cost.json").write_text(json.dumps(rep(p95=17.4)))
        (d2 / "meta.json").write_text(json.dumps({"arms": {n: {"sha256": self.sha} for n in ("base", "final", "cost")}}))
        (out / "row1" / "costs.json").write_text(json.dumps({"window": "row1", "state": "measured", "attempt": 1}))
        (out / "row10").mkdir()
        (out / "row10" / "costs.json").write_text(json.dumps({"window": "row10", "state": "measured", "descriptors": 2663, "fat": None,
                                                              "archive": None}))
        (out / "row11").mkdir()
        (out / "row11" / "costs.json").write_text(json.dumps({"window": "row11", "state": "measured", "code": 0, "cases": 27, "passed": 27,
                                                              "failed": 0}))
        code, text = self.main(["summarize", "--out", out])
        self.assertEqual(code, 0, text)
        # one missed row: row 4's frame delta
        self.install(out, "row4", {"b": const(frame=14.0, passes=PAIR, pass_present=True)})
        self.assertEqual(self.main(["summarize", "--out", out])[0], 1)
        self.install(out, "row4")
        self.assertEqual(self.main(["summarize", "--out", out])[0], 0)
        # rows absent -> 8
        partial = self.dir / "partial"
        self.install(partial, "row4")
        self.assertEqual(self.main(["summarize", "--out", partial])[0], 8)
        # a pending row (the table before P3 fired: row 6 pending on 27b), its windows without costs.json
        f16_costs.PENDING_ROWS = {"6": "27b"}
        for name in ("row6", "xcheck-6"):
            path = out / name / "costs.json"
            if path.exists():
                path.unlink()
        code, text = self.main(["summarize", "--out", out])
        self.assertEqual(code, 8, text)
        results = json.loads((out / "results.json").read_text())
        self.assertEqual(results["rows"]["6"]["verdict"], "pending (ticket 27b)")
        f16_costs.PENDING_ROWS = {}
        code, text = self.main(["summarize", "--out", out])
        self.assertEqual(code, 8, text)
        self.assertEqual(json.loads((out / "results.json").read_text())["rows"]["6"]["verdict"], "not measured")

    def test_sha_mismatch_is_invalid(self):
        out = self.dir / "sha"
        self.install(out, "row4", sha="f" * 64)
        code, _ = self.main(["summarize", "--out", out])
        self.assertEqual(code, 6)
        results = json.loads((out / "results.json").read_text())
        self.assertEqual(results["rows"]["4"]["verdict"], "invalid (binary sha256 differs)")


class BatteryPauseCharged(unittest.TestCase):
    """tools/battery_pause.py (9a3c22d5): the command form skips its fixed rest on external power at FULL_PERCENT or more; module callers
    and --keep-rest (battery_rest below: a timing window's cool-down) keep it.  Kept here, beside the --keep-rest caller, so the change stays
    under tools/ (a binary-neutral path for the battery root)."""

    @staticmethod
    def status(percent, external=True):
        return {"percent": percent, "external": external, "charging": True, "battery_w": 0.0, "load_w": 0.0}

    def sleeps(self, readings, call):
        from unittest import mock
        import battery_pause
        slept = []
        with mock.patch.object(battery_pause, "read", side_effect=list(readings)), \
                mock.patch.object(battery_pause.time, "sleep", side_effect=slept.append), mock.patch("sys.stdout", io.StringIO()):
            record = call(battery_pause)
        return slept, record

    def test_command_skips_only_when_charged_on_external_power(self):
        argv = ["--rest", "300", "--low", "40", "--high", "60"]
        self.assertEqual(self.sleeps([self.status(100)] * 2, lambda bp: bp.main(argv))[0], [])
        self.assertEqual(self.sleeps([self.status(89)] * 2, lambda bp: bp.main(argv))[0], [300.0])
        slept, _ = self.sleeps([self.status(95, external=False)] * 2 + [self.status(95)], lambda bp: bp.main(argv))
        self.assertEqual(slept[0], 300.0)
        self.assertEqual(self.sleeps([self.status(100)] * 2, lambda bp: bp.main(argv + ["--keep-rest"]))[0], [300.0])

    def test_module_callers_keep_the_rest_and_record_the_skip(self):
        slept, record = self.sleeps([self.status(100)] * 2, lambda bp: bp.rest(300, 1.0, 40, 60, log=io.StringIO()))
        self.assertEqual((slept, record["rest_skipped_charged"]), ([300.0], False))
        slept, record = self.sleeps([self.status(100)] * 2, lambda bp: bp.rest(300, 1.0, 40, 60, log=io.StringIO(), skip_when_charged=True))
        self.assertEqual((slept, record["rest_skipped_charged"]), ([], True))

    def test_costs_passes_keep_rest(self):
        self.assertIn('"--keep-rest"', (HERE / "f16_costs.py").read_text())


if __name__ == "__main__":
    unittest.main()


class RepOverflowReport(unittest.TestCase):
    """F16 closure (OIT5, third review item 4): rep-overflow's measured report must show overflow frames > 0 and a zero
    transparency.order_shortfall_frames (the key required)."""

    LOG = "MESHLETS checks 64 | failures 64 | FAIL\nEXIT 1\n"

    def evaluate(self, report):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "log.txt").write_text(self.LOG)
            if report is not None:
                (run / "report.json").write_text(json.dumps(report))
            return f16_costs.evaluate_overflow(run, 1)[1]

    def test_the_valid_report_is_accepted(self):
        self.assertEqual(self.evaluate(rep(frame=12.0, overflow=64)), [])

    def test_no_overflow_frames_is_rejected_by_the_explicit_assertion(self):
        for overflow in (0, None, True):
            report = rep(frame=12.0, overflow=64)
            if overflow is None:
                del report["meshlets"]
            else:
                report["meshlets"]["overflow_frames"] = overflow
            problems = self.evaluate(report)
            self.assertTrue(any("expected > 0" in p for p in problems), (overflow, problems))

    def test_a_short_frame_a_missing_key_or_a_missing_transparency_object_is_rejected(self):
        short = self.evaluate(rep(frame=12.0, overflow=64, shortfall=2))
        self.assertTrue(any("order_shortfall_frames is 2" in p for p in short), short)
        self.assertEqual(sum("order_shortfall_frames is 2" in p for p in short), 1)  # reported once
        missing = self.evaluate(rep(frame=12.0, overflow=64, shortfall=None))
        self.assertIn("transparency.order_shortfall_frames is missing", missing)
        no_object = rep(frame=12.0, overflow=64)
        del no_object["transparency"]
        self.assertIn("transparency.order_shortfall_frames is missing (the report has no transparency object)", self.evaluate(no_object))
        self.assertTrue(self.evaluate(None))  # no report at all

