#!/usr/bin/env python3
"""F16 ticket 20a (brief 20a1): tests of tools/f16_reactive_check.py (the backend of the reactive-mask keys) and of the key module
tools/f16_keys/20a.py.

A `fake-renderer` shell script (a temporary folder, no GPU, no lock, the wrapper is never run) records its argv, prints the canned log, copies the
canned report, dump files, PFM, graph dump and snapshot folder to the paths named by the options of its command line and exits with the canned
code; the backend's `main` runs in process.  The canned set is chosen by the argv, first match wins: `--material-scenario pane-room/bg=1` or
`--particles off` serves the background set, `--debug-meshlets` the overflow set, `--debug-transparency-corrupt` the control set, everything
else the main set.  The commands, the label counts and every judge value are typed from the ticket and the brief.

Run offline (also `ctest -R f16_reactive_check_python`):
  uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/test_f16_reactive_check.py [Class ...]
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import pathlib
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import f16_check  # noqa: E402
import f16_particles_reference as ref  # noqa: E402
import f16_reactive_check as check  # noqa: E402

# --- the commands of the brief (item 1), typed ------------------------------------------------------------------------------------------
TEMPORAL = ("--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler temporal")
NATIVE = ("--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native")
DENOISED = ("--rt on --shadows rt --lighting clustered --gi off --reflections off --ao off --lighting-denoise metalfx --metalfx-native-diagnostic "
            "--post --upscaler native --atmosphere off --fog off --clouds off")
HEAD = ("--scene procedural --bench 2 --material-scenario {scene} --render-path visibility --geometry-path mesh {tokens} --resolution 1280x720 "
        "--frames {frames} --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync --transparency on")


def pane_line(scene, tokens, out, extra=""):
    return (HEAD.format(scene=scene, tokens=tokens, frames=16) + (" " + extra if extra else "") + f" --capture-linear {out}/engine.pfm "
            f"--capture-linear-frame 15 --capture-linear-signal reactive --report {out}/report.json")


def particle_line(out, extra=""):
    return (HEAD.format(scene="particles-image-sparse", tokens=TEMPORAL, frames=120) + (" " + extra if extra else "")
            + " --particle-capacity 4096 --particle-sort on --debug-particles 120 "
            f"--debug-particles-dump {out}/dump --capture-linear {out}/engine.pfm --capture-linear-frame 119 --capture-linear-signal reactive "
            f"--export-reference {out}/snapshot --export-reference-frame 119 --report {out}/report.json")


def particle_background_line(out):
    return (HEAD.format(scene="particles-image-sparse", tokens=TEMPORAL, frames=120) + f" --particles off --capture-linear {out}/engine.pfm "
            f"--capture-linear-frame 119 --capture-linear-signal reactive --report {out}/report.json")


# --- the canned helpers --------------------------------------------------------------------------------------------------------------------
PIPELINES = "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2\n"
PIPELINES_FALLBACK = "PIPELINES requests 120 | hits 118 | fallbacks 1 (draws 1) | compiled 2\n"


def emitter(colour, opacity, flags=0):
    return {"color_start": (*colour, opacity), "color_end": (*colour, opacity), "size_start": 1.0, "size_end": 1.0, "flags": flags}


def dump_files(dump, frame):
    """pool-<f>.bin / .json and order-<f>.bin in the engine form."""
    info = {"frame": frame, "step": dump["step"], "alive": dump["alive"], "capacity": 4096,
            "emitter_words": [[int(w) for w in words] for words in dump["emitters"]], "params_words": [int(w) for w in dump["params"]]}
    files = {f"pool-{frame}.bin": dump["pool"].tobytes(), f"pool-{frame}.json": json.dumps(info).encode()}
    if dump["order"] is not None:
        files[f"order-{frame}.bin"] = np.asarray(dump["order"], dtype="<u4").tobytes()
    return files


def pfm(image):
    """A (H, W) mask as the engine's PFM: R replicated to RGB, bottom row first, little-endian."""
    image = np.repeat(np.asarray(image, dtype=np.float64)[..., None], 3, axis=2)
    return b"PF\n%d %d\n-1.0\n" % (image.shape[1], image.shape[0]) + np.ascontiguousarray(image[::-1], dtype="<f4").tobytes()


def log_text(pipelines=PIPELINES, exit_line=0, lines=()):
    return "".join(line + "\n" for line in lines) + pipelines + f"EXIT {exit_line}\n"


def pane_report(present=True, **over):
    report = {"transparency": {"pass_present": present, "deferred_draws": 0}}
    report.update(over)
    return report


def case(log=None, code=0, report=None, pfm_bytes=None, dump=None, snapshot=None, dot=None):
    return {"log": log_text() if log is None else log, "code": code, "report": pane_report() if report is None else report,
            "pfm": pfm_bytes, "dump": dump, "snapshot": snapshot, "dot": dot}


# --- the 6 x 10 pane fixture of the end-to-end cases (columns 0-4 label 0, 5-9 label 1; columns 0-2 and 7-9 lie outside the 2-pixel band) ---
SMALL_HEIGHT, SMALL_WIDTH = 6, 10
SMALL_LABELS = np.zeros((SMALL_HEIGHT, SMALL_WIDTH), dtype=np.uint8)
SMALL_LABELS[:, 5:] = 1
MASK_BACKGROUND = np.zeros((SMALL_HEIGHT, SMALL_WIDTH))
MASK_PANE = np.zeros((SMALL_HEIGHT, SMALL_WIDTH))
MASK_PANE[:, 5:] = 128.0 / 255.0


def graph_lines(extra=()):
    """graph_dump's format (src/rendergraph/graph_dump.cpp:255-391): box nodes per pass, ellipse nodes per resource version, labelled edges."""
    return [
        "digraph G {",
        '  p0 [shape=box, label="Visibility opaque A\\ngraphics, graphics queue"];',
        '  p1 [shape=box, label="Transparency\\ngraphics, graphics queue"];',
        '  p2 [shape=box, label="Transparency composite\\ncompute, graphics queue"];',
        '  p3 [shape=box, label="Temporal reconstruction\\ncompute, graphics queue"];',
        '  r0_v1 [shape=ellipse, label="Depth@1\\n1280x720"];',
        '  r1_v1 [shape=ellipse, label="Linear HDR@1\\n1280x720"];',
        '  r1_v2 [shape=ellipse, label="Linear HDR@2\\n1280x720"];',
        '  r2_v1 [shape=ellipse, label="Motion pixels@1\\n1280x720"];',
        '  r3_v1 [shape=ellipse, label="Reactive mask@1\\n1280x720"];',
        '  r4_v1 [shape=ellipse, label="Reactive mask with transparents@1\\n1280x720"];',
        '  r5_v1 [shape=ellipse, label="Transparent accumulation@1\\n1280x720"];',
        '  p0 -> r0_v1 [label="DepthAttachment load=clear store=store"];',
        '  r0_v1 -> p1 [label="DepthRead load=load store=dontcare"];',
        '  p1 -> r5_v1 [label="ColorAttachment load=clear store=store"];',
        '  r5_v1 -> p2 [label="ShaderRead"];',
        '  r1_v1 -> p2 [label="ShaderRead"];',
        '  r3_v1 -> p2 [label="ShaderRead"];',
        '  p2 -> r1_v2 [label="ShaderWrite"];',
        '  p2 -> r4_v1 [label="ShaderWrite"];',
        '  r4_v1 -> p3 [label="ShaderRead"];',
        '  p1 -> p2 [label="event 1", style=dashed, color=blue, fontcolor=blue, constraint=false];',
        *extra,
        "}",
    ]


def graph_text(extra=(), without=()):
    return "\n".join(line for line in graph_lines(extra) if not any(line.lstrip().startswith(prefix) for prefix in without)) + "\n"


DOT_WITH_RESOURCE = graph_text()
DOT_WITHOUT_RESOURCE = graph_text(without=("r4_v1 [shape=ellipse",))

FAKE_RENDERER = """#!/bin/sh
here="$(dirname "$0")"
bg=0
ov=0
ct=0
previous=""
for argument in "$@"; do
    if [ "$previous" = "--material-scenario" ] && [ "$argument" = "pane-room/bg=1" ]; then bg=1; fi
    if [ "$previous" = "--particles" ] && [ "$argument" = "off" ]; then bg=1; fi
    if [ "$argument" = "--debug-meshlets" ]; then ov=1; fi
    if [ "$argument" = "--debug-transparency-corrupt" ]; then ct=1; fi
    previous="$argument"
done
if [ "$bg" = 1 ]; then set=background; elif [ "$ov" = 1 ]; then set=overflow; elif [ "$ct" = 1 ]; then set=control; else set=main; fi
count=0
while [ -f "$here/argv-$set-$count.txt" ]; do count=$((count + 1)); done
printf '%s\\n' "$@" > "$here/argv-$set-$count.txt"
cat "$here/$set/log.txt"
previous=""
for argument in "$@"; do
    case "$previous" in
        --report)
            if [ -f "$here/$set/report.json" ]; then cp "$here/$set/report.json" "$argument"; fi ;;
        --debug-particles-dump)
            if [ -d "$here/$set/dump" ]; then mkdir -p "$argument"; cp "$here/$set/dump/"* "$argument/"; fi ;;
        --capture-linear)
            if [ -f "$here/$set/engine.pfm" ]; then mkdir -p "$(dirname "$argument")"; cp "$here/$set/engine.pfm" "$argument"; fi ;;
        --export-reference)
            if [ -d "$here/$set/snapshot" ]; then cp -R "$here/$set/snapshot" "$argument"; fi ;;
        --dump-graph)
            if [ -f "$here/$set/graph.dot" ]; then cp "$here/$set/graph.dot" "$argument"; fi ;;
    esac
    previous="$argument"
done
exit "$(cat "$here/$set/exit.txt")"
"""


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-reactive-test-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.renderer = self.tmp / "fake-renderer"
        self.renderer.write_text(FAKE_RENDERER)
        os.chmod(self.renderer, 0o755)
        self.outdir = self.tmp / "out"
        self.stdout = self.stderr = ""

    def reset(self):
        for name in ("main", "background", "control", "overflow", "out"):
            shutil.rmtree(self.tmp / name, ignore_errors=True)
        for path in self.tmp.glob("argv-*.txt"):
            path.unlink()

    def write_canned(self, name, canned):
        folder = self.tmp / name
        folder.mkdir(parents=True)
        (folder / "log.txt").write_text(canned["log"])
        (folder / "exit.txt").write_text(str(canned["code"]))
        if canned["report"] is not None:
            (folder / "report.json").write_text(json.dumps(canned["report"]))
        if canned["dump"]:
            (folder / "dump").mkdir()
            for filename, data in canned["dump"].items():
                (folder / "dump" / filename).write_bytes(data)
        if canned["pfm"] is not None:
            (folder / "engine.pfm").write_bytes(canned["pfm"])
        if canned["snapshot"] is not None:
            (folder / "snapshot").mkdir()
            (folder / "snapshot" / "scene.json").write_text(canned["snapshot"])
        if canned["dot"] is not None:
            (folder / "graph.dot").write_text(canned["dot"])

    def run_case(self, rig, canned, control=None, arguments=None, busy=(), small=True, labels=SMALL_LABELS, size=None):
        """main([...]) in process on the canned sets, the GPU lock patched to `busy` (no process); the pane fixture is 10 x 6 unless `size`."""
        self.reset()
        for name, content in canned.items():
            self.write_canned(name, content)
        argv = arguments
        if argv is None:
            argv = [str(self.renderer), str(self.outdir), rig] + (["--control", control] if control else [])
        width, height = size if size else (SMALL_WIDTH, SMALL_HEIGHT)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(out))
            stack.enter_context(contextlib.redirect_stderr(err))
            stack.enter_context(mock.patch.object(check.gpu_lock, "running_gpu_processes", return_value=list(busy)))
            if small:
                stack.enter_context(mock.patch.object(check, "WIDTH", width))
                stack.enter_context(mock.patch.object(check, "HEIGHT", height))
                stack.enter_context(mock.patch.object(check, "pane_labels", return_value=labels))
            code = check.main(argv)
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code

    def summary(self):
        return json.loads((self.outdir / "summary.json").read_text())

    def reason(self):
        return self.summary()["reason"]

    def assert_verdict(self, code, expected):
        detail = self.stdout + self.stderr + (self.reason() if (self.outdir / "summary.json").exists() else "")
        self.assertEqual(code, expected, detail)
        self.assertEqual(self.summary()["exit"], expected)

    def recorded(self, which):
        return sorted(path.name for path in self.tmp.glob(f"argv-{which}-*.txt"))


# --- the canned sets of the pane rigs ----------------------------------------------------------------------------------------------------
def pane_sets(candidate=MASK_PANE, control=MASK_BACKGROUND, background=MASK_BACKGROUND, dot=None, report=None, background_report=None):
    return {
        "main": case(pfm_bytes=pfm(candidate), dot=dot, report=report),
        "control": case(pfm_bytes=pfm(control), dot=dot, report=report),
        "background": case(pfm_bytes=pfm(background), report=pane_report(False) if background_report is None else background_report),
    }


def denoised_report(effective, frames):
    return pane_report(lighting={"denoise_effective": effective, "denoise_native_encoded_frames": frames})


def overflow_log(pipelines=PIPELINES):
    lines = [f"MESHLETS frame {frame} | FAIL | overflow lists" for frame in range(16)] + ["MESHLETS checks 16 | failures 16 | FAIL"]
    return log_text(pipelines, 1, lines)


class Commands(Base):
    def test_head_and_pane_lines(self):
        self.assertEqual(" ".join(check.pane_command("BIN", "/o", "temporal")[1:]), pane_line("pane-room", TEMPORAL, "/o"))
        self.assertEqual(" ".join(check.pane_command("BIN", "/o", "temporal", background=True)[1:]), pane_line("pane-room/bg=1", TEMPORAL, "/o"))
        self.assertEqual(" ".join(check.pane_command("BIN", "/o", "native", graph=True)[1:]),
                         pane_line("pane-room", NATIVE, "/o") + " --dump-graph /o/graph.dot")
        self.assertEqual(" ".join(check.pane_command("BIN", "/o", "denoised")[1:]), pane_line("pane-room", DENOISED, "/o"))
        self.assertEqual(" ".join(check.pane_command("BIN", "/o", "temporal", extra=check.REACTIVE_OFF)[1:]),
                         pane_line("pane-room", TEMPORAL, "/o", "--debug-transparency-corrupt reactive-off"))
        self.assertEqual(check.pane_command("BIN", "/o", "temporal")[0], "BIN")

    def test_particle_lines(self):
        self.assertEqual(" ".join(check.particle_command("BIN", "/o")[1:]), particle_line("/o"))
        self.assertEqual(" ".join(check.particle_command("BIN", "/o", extra=check.REACTIVE_OFF)[1:]),
                         particle_line("/o", "--debug-transparency-corrupt reactive-off"))
        self.assertEqual(" ".join(check.particle_background_command("BIN", "/o/background")[1:]), particle_background_line("/o/background"))

    def test_the_rig_table(self):
        self.assertEqual(check.RIGS, {
            "pane": {"kind": "pane", "mode": "temporal", "extra": (), "controls": ("reactive-off",)},
            "pane-denoised": {"kind": "denoised", "mode": "denoised", "extra": (), "controls": ("reactive-off",)},
            "pane-native": {"kind": "native", "mode": "native", "extra": (), "controls": ("temporal",)},
            "pane-graph": {"kind": "graph", "mode": "temporal", "extra": (), "controls": ("opaque-pass",)},
            "pane-overflow": {"kind": "equal", "mode": "temporal", "extra": ("--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"),
                              "controls": ("reactive-off",)},
            "pane-apple9": {"kind": "pane", "mode": "temporal", "extra": ("--force-family", "apple9"), "controls": ("reactive-off",)},
            "pane-async": {"kind": "equal", "mode": "temporal", "extra": ("--debug-async-compute",), "controls": ("reactive-off",)},
            "pane-transients": {"kind": "equal", "mode": "temporal", "extra": ("--debug-graph-transients",), "controls": ("reactive-off",)},
            "particles-sparse": {"kind": "particles", "mode": "temporal", "extra": (), "controls": ("reactive-off",)}})


class Geometry(unittest.TestCase):
    def test_labels_at_six_pixels(self):
        labels = check.pane_labels()  # index [row, column]
        self.assertEqual(int(labels[360, 640]), 1)
        self.assertEqual(int(labels[360, 740]), 3)
        self.assertEqual(int(labels[360, 820]), 2)
        self.assertEqual(int(labels[360, 100]), 0)
        self.assertEqual(int(labels[100, 640]), 0)
        self.assertEqual(int(labels[359, 639]), 1)

    def test_label_counts(self):
        labels = check.pane_labels()
        counts = [int((labels == value).sum()) for value in range(4)]
        for got, typed in zip(counts, (849317, 44035, 15131, 13117)):
            self.assertLessEqual(abs(got - typed), 4, counts)
        self.assertEqual(sum(counts), 921600)
        band = check.band_mask(labels)
        self.assertLessEqual(abs(int(band.sum()) - 6670), 16)
        outside = [int(((labels == value) & ~band).sum()) for value in range(4)]
        for got, typed in zip(outside, (846957, 41788, 14060, 12125)):
            self.assertLessEqual(abs(got - typed), 4, outside)

    def test_band_on_a_small_array(self):
        labels = np.array([[0, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=np.uint8)
        expected = np.array([[True, True, True, True, False]] * 4)
        self.assertTrue(np.array_equal(check.band_mask(labels, radius=1), expected))


class Judges(unittest.TestCase):
    def test_temporal(self):
        labels = np.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.uint8)
        band = np.zeros((2, 4), dtype=bool)
        existing = np.array([[0, 0, 0, 0], [191 / 255, 191 / 255, 191 / 255, 1.0]])
        mask = np.array([[0, 128 / 255, 204 / 255, 230 / 255], [191 / 255, 191 / 255, 204 / 255, 1.0]])
        result = check.temporal_judge(mask, existing, labels, band)
        self.assertTrue(result["met"])
        self.assertLessEqual(result["max_error"], 1 / 255)
        self.assertEqual(result["pane_pixels"], 6)
        raised = mask.copy()
        raised[0, 1] += 2 / 255
        result = check.temporal_judge(raised, existing, labels, band)
        self.assertFalse(result["met"])
        self.assertEqual(result["failing"], 1)
        banded = band.copy()
        banded[0, 1] = True
        self.assertTrue(check.temporal_judge(raised, existing, labels, banded)["met"])
        with self.assertRaises(check.InvalidRun):
            check.temporal_judge(mask, existing, np.zeros((2, 4), dtype=np.uint8), band)

    def test_denoised(self):
        labels = np.array([[0, 1, 2, 3]], dtype=np.uint8)
        band = np.zeros((1, 4), dtype=bool)
        existing = np.array([[51 / 255, 0, 0, 0]])
        mask = np.array([[51 / 255, 1.0, 1.0, 1.0]])
        self.assertTrue(check.denoised_judge(mask, existing, labels, band)["met"])
        wrong = mask.copy()
        wrong[0, 2] = 230 / 255
        result = check.denoised_judge(wrong, existing, labels, band)
        self.assertFalse(result["met"])
        self.assertEqual(result["not_one"], 1)
        moved = mask.copy()
        moved[0, 0] = 0.0
        result = check.denoised_judge(moved, existing, labels, band)
        self.assertFalse(result["met"])
        self.assertEqual(result["changed"], 1)

    def test_exact(self):
        first = np.array([[0.0, 0.5, 1.0], [0.25, 0.75, 0.125]])
        self.assertTrue(check.exact_judge(first, first.copy())["met"])
        moved = first.copy()
        moved[1, 1] = np.nextafter(moved[1, 1], 1.0)
        result = check.exact_judge(moved, first)
        self.assertFalse(result["met"])
        self.assertEqual(result["differing"], 1)

    def test_particles(self):
        dump, camera = particle_scene()
        alpha, covered, rim, transmittance = check.particle_coverage(dump, camera)
        self.assertEqual(alpha.shape, (49, 65))
        self.assertTrue(alpha[24, 32])
        self.assertFalse(rim[24, 32])
        self.assertEqual(float(transmittance[24, 32]), 0.5)
        self.assertTrue(covered[24, 12])
        self.assertFalse(alpha[24, 12])
        self.assertEqual(float(transmittance[24, 12]), 1.0)
        self.assertFalse(covered[0, 0])
        self.assertEqual(float(transmittance[0, 0]), 1.0)
        additive_only = covered & ~alpha
        self.assertTrue(additive_only.any())
        self.assertTrue(np.all(transmittance[additive_only] == 1.0))
        # the judge on typed 1 x 4 arrays
        t = np.array([[0.5, 1.0, 0.25, 1.0]])
        a = np.array([[True, False, True, False]])
        c = np.array([[True, True, True, False]])
        r = np.zeros((1, 4), dtype=bool)
        existing = np.zeros((1, 4))
        mask = np.array([[128 / 255, 0.0, 191 / 255, 0.0]])
        result = check.particle_judge(mask, existing, a, c, r, t)
        self.assertTrue(result["met"])
        self.assertEqual(result["alpha_pixels"], 2)
        self.assertEqual(result["additive_pixels"], 1)
        flat = mask.copy()
        flat[0, 0] = 0.0
        self.assertFalse(check.particle_judge(flat, existing, a, c, r, t)["met"])
        touched = mask.copy()
        touched[0, 1] = 1 / 255
        result = check.particle_judge(touched, existing, a, c, r, t)
        self.assertEqual(result["additive_changed"], 1)
        self.assertFalse(result["met"])
        with self.assertRaises(check.InvalidRun):
            check.particle_judge(mask, existing, np.zeros((1, 4), dtype=bool), c, r, t)
        with self.assertRaises(check.InvalidRun):
            check.particle_judge(mask, existing, a, a.copy(), r, t)


def particle_scene():
    """Canned dump (65 x 49 camera at the origin along -z): an alpha particle at (0, 0, -4) and an additive one at (-1.9, 0, -4); pixel (24, 32)
    is the projection of (0, 0, -4) (r2 = 0)."""
    emitters = [emitter((1.0, 0.5, 0.25), 0.5), emitter((1.0, 0.5, 0.25), 0.5, flags=ref.EMITTER_FLAG_ADDITIVE)]
    particles = [{"position": (0.0, 0.0, -4.0), "age": 0.0, "lifetime": 60.0, "size": 0.75, "slot": 0},
                 {"position": (-1.9, 0.0, -4.0), "age": 0.0, "lifetime": 60.0, "size": 0.75, "slot": 1}]
    params = {"view_row": (0.0, 0.0, -1.0, 0.0), "near": 0.05, "sort": True}
    dump = ref.make_dump(particles, emitters, params, order=[0, 1], frame=119, step=120)
    camera = {"position": [0.0, 0.0, 0.0], "direction": [0.0, 0.0, -1.0], "up": [0.0, 1.0, 0.0], "fov_y_radians": math.pi / 3.0, "near": 0.05,
              "width": 65, "height": 49, "jitter_pixels": [0.0, 0.0]}
    return dump, camera


class Graph(unittest.TestCase):
    def test_parse(self):
        parsed = check.parse_graph(DOT_WITH_RESOURCE)
        self.assertEqual(sorted(parsed["passes"].values()),
                         ["Temporal reconstruction", "Transparency", "Transparency composite", "Visibility opaque A"])
        self.assertEqual(len(parsed["passes"]), 4)
        self.assertEqual(sorted(parsed["resources"].values()),
                         ["Depth", "Linear HDR", "Motion pixels", "Reactive mask", "Reactive mask with transparents", "Transparent accumulation"])
        self.assertEqual(len(parsed["resources"]), 6)
        self.assertEqual(len(parsed["writes"]), 4)
        self.assertEqual(sum(1 for write in parsed["writes"] if write[0] == "Transparency composite"), 2)  # the event edge adds none

    def test_the_gate_and_its_control(self):
        parsed = check.parse_graph(DOT_WITH_RESOURCE)
        gate = check.graph_judge(parsed, ("Transparency", "Transparency composite"), True)
        self.assertTrue(gate["met"])
        self.assertTrue(gate["depth_read"])
        self.assertTrue(gate["reactive_written"])
        control = check.graph_judge(parsed, ("Visibility opaque A",), False)
        self.assertFalse(control["met"])
        self.assertEqual(control["forbidden_writes"], [["Visibility opaque A", "Depth"]])
        bad = check.parse_graph(graph_text(extra=['  p1 -> r0_v2 [label="DepthAttachment load=load store=store"];']))
        self.assertFalse(check.graph_judge(bad, ("Transparency", "Transparency composite"), True)["met"])
        gone = check.parse_graph(graph_text(without=("p1 [shape=box",)))
        with self.assertRaises(check.InvalidRun):
            check.graph_judge(gone, ("Transparency", "Transparency composite"), True)

    def test_native_judge(self):
        mask = np.zeros((2, 2))
        result = check.native_judge(check.parse_graph(DOT_WITH_RESOURCE), mask, mask.copy())
        self.assertTrue(result["resource_in_graph"])
        self.assertFalse(result["met"])
        result = check.native_judge(check.parse_graph(DOT_WITHOUT_RESOURCE), mask, mask.copy())
        self.assertFalse(result["resource_in_graph"])
        self.assertTrue(result["met"])


class EndToEnd(Base):
    def test_pane_gate_and_control(self):
        code = self.run_case("pane", pane_sets())
        self.assert_verdict(code, 0)
        self.assertEqual(self.summary()["labels"], {"0": 18, "1": 18, "2": 0, "3": 0})
        self.assertEqual(len(self.recorded("main")), 1)
        self.assertEqual(len(self.recorded("background")), 1)
        code = self.run_case("pane", pane_sets(), control="reactive-off")
        self.assert_verdict(code, 1)
        self.assertEqual(len(self.recorded("control")), 1)

    def test_pane_apple9_needs_the_family_in_the_report(self):
        report = pane_report(hardware={"effective_capabilities": "Apple9"})
        sets = pane_sets(report=report, background_report=pane_report(False, hardware={"effective_capabilities": "Apple9"}))
        self.assert_verdict(self.run_case("pane-apple9", sets), 0)
        self.assert_verdict(self.run_case("pane-apple9", pane_sets()), 3)

    def test_denoised_void_when_not_ready(self):
        for effective, frames in (("custom", 4), ("metalfx", 0)):
            with self.subTest(effective=effective, frames=frames):
                sets = pane_sets(report=denoised_report(effective, frames), background_report=denoised_report(effective, frames))
                code = self.run_case("pane-denoised", sets)
                self.assert_verdict(code, 3)
                self.assertTrue(self.reason().startswith("void"), self.reason())

    def test_native_gate_and_control(self):
        sets = pane_sets(candidate=MASK_BACKGROUND, dot=DOT_WITHOUT_RESOURCE)
        self.assert_verdict(self.run_case("pane-native", sets), 0)
        sets = pane_sets(candidate=MASK_BACKGROUND, dot=DOT_WITH_RESOURCE)
        self.assert_verdict(self.run_case("pane-native", sets, control="temporal"), 1)

    def test_graph_gate_and_control(self):
        sets = {"main": case(pfm_bytes=pfm(MASK_PANE), dot=DOT_WITH_RESOURCE)}
        self.assert_verdict(self.run_case("pane-graph", sets), 0)
        self.assert_verdict(self.run_case("pane-graph", sets, control="opaque-pass"), 1)

    def test_overflow_gate_and_an_invalid_candidate(self):
        report = pane_report(meshlets={"overflow_frames": 16})
        sets = {"overflow": case(log=overflow_log(), code=1, report=report, pfm_bytes=pfm(MASK_PANE)), "main": case(pfm_bytes=pfm(MASK_PANE))}
        self.assert_verdict(self.run_case("pane-overflow", sets), 0)
        sets["overflow"] = case(log=overflow_log(PIPELINES_FALLBACK), code=1, report=report, pfm_bytes=pfm(MASK_PANE))
        self.assert_verdict(self.run_case("pane-overflow", sets), 3)

    def test_particles_gate_and_control(self):
        dump, camera = particle_scene()
        snapshot = json.dumps({"schema": 1, "linear": True, "camera": dict(camera, projection="perspective_reverse_z_infinite")})
        alpha, covered, rim, transmittance = check.particle_coverage(dump, camera)
        mask = np.round(np.minimum(1.0 - transmittance, 0.9) * 255.0) / 255.0
        image_report = {"transparency": {"deferred_draws": 0}, "particles": {"effective": True}}
        sets = {
            "main": case(report=image_report, pfm_bytes=pfm(mask), dump=dump_files(dump, 119), snapshot=snapshot),
            "control": case(report=image_report, pfm_bytes=pfm(np.zeros((49, 65))), dump=dump_files(dump, 119), snapshot=snapshot),
            "background": case(report={"particles": {"effective": False}}, pfm_bytes=pfm(np.zeros((49, 65)))),
        }
        self.assert_verdict(self.run_case("particles-sparse", sets, size=(65, 49)), 0)
        self.assert_verdict(self.run_case("particles-sparse", sets, control="reactive-off", size=(65, 49)), 1)

    def test_usage(self):
        sets = pane_sets()
        for arguments in ([str(self.renderer), str(self.outdir), "nope"],
                          [str(self.renderer), str(self.outdir), "pane", "--control", "nope"],
                          [str(self.tmp / "missing"), str(self.outdir), "pane"]):
            with self.subTest(arguments=arguments):
                self.assertEqual(self.run_case("pane", sets, arguments=arguments), 2)
                self.assertFalse((self.outdir / "summary.json").exists())

    def test_a_busy_gpu_is_an_invalid_run(self):
        self.assert_verdict(self.run_case("pane", pane_sets(), busy=("phosphor",)), 3)


class Registry(unittest.TestCase):
    NAMES = ("reactive-pane", "reactive-pane-denoised", "reactive-pane@native", "reactive-pane@graph", "reactive-pane@overflow",
             "reactive-pane@apple9", "reactive-pane@async", "reactive-pane@transients", "particles-image-sparse@temporal")

    def test_the_nine_keys(self):
        registry = f16_check.load_registry()
        for name in self.NAMES:
            with self.subTest(key=name):
                spec = registry.keys[name]
                self.assertEqual(spec["owner"], "20a")
                self.assertEqual(spec["kind"], "script")
                self.assertIn(name, registry.activated)
                self.assertEqual(f16_check.key_state(registry, name), "active")
                self.assertIn(spec["rig"], check.RIGS)
                self.assertEqual(tuple(spec["controls"]), check.RIGS[spec["rig"]]["controls"])
        self.assertEqual(sorted(name for name, spec in registry.keys.items() if spec["owner"] == "20a"), sorted(self.NAMES))

    def test_the_plan_of_the_first_key(self):
        out = tempfile.mkdtemp(prefix="f16-reactive-plan-")
        self.addCleanup(shutil.rmtree, out, ignore_errors=True)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = f16_check.main(["--out", out, "--only", "reactive-pane"])
        self.assertEqual(code, 0)
        self.assertIn("# reactive-pane: active (ticket 20a, gate None)", stdout.getvalue().splitlines())


if __name__ == "__main__":
    unittest.main()
