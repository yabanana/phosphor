#!/usr/bin/env python3
"""F16 ticket 22 (brief 22b): tests of tools/f16_png.py (the shared PNG module), of tools/f16_activation_gate.py (the backend of the activation
keys of tools/f16_keys/22.py), of the registry module and of the two shared-allowlist lines.  Stdlib only.  The backend's `main` runs in
process against a `fake-renderer` script of a temporary folder (no GPU process, no lock, no wrapper through zsh); the activation script of
`toggle-acceptance` is replaced by a fake through the backend's test seam F16_ACTIVATION_SCRIPT.  Every expected value is typed from the
ticket or the brief (the frozen command lines are tests/test_blend_gate.cpp frozenLines())."""
import contextlib
import io
import json
import os
import pathlib
import shutil
import struct
import sys
import tempfile
import unittest
import zlib
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f16_activation_gate as act  # noqa: E402
import f16_check  # noqa: E402
import f16_collect  # noqa: E402
import f16_png as png  # noqa: E402

BIN = "/b/phosphor"


# --- a stdlib PNG encoder (the test's own: every filter type, colour types 2 and 6) ---------------------------------------------------
def paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def filter_row(kind, row, prior, bpp):
    out = bytearray()
    for i, x in enumerate(row):
        a = row[i - bpp] if i >= bpp else 0
        b = prior[i]
        c = prior[i - bpp] if i >= bpp else 0
        predictor = (0, a, b, (a + b) // 2, paeth(a, b, c))[kind]
        out.append((x - predictor) & 255)
    return bytes([kind]) + bytes(out)


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def raw_rows(rows, color_type, filters=None):
    bpp = 3 if color_type == 2 else 4
    prior = bytes(len(rows[0]) * bpp)
    out = b""
    for y, row in enumerate(rows):
        flat = bytes(v for pixel in row for v in pixel)
        out += filter_row((filters or [0])[y % len(filters or [0])] if filters else 0, flat, prior, bpp)
        prior = flat
    return out


def encode_png(rows, color_type=2, filters=None):
    """rows: list of rows of pixel tuples (3 or 4 values); `filters` cycles per row (0 None, 1 Sub, 2 Up, 3 Average, 4 Paeth)."""
    height, width = len(rows), len(rows[0])
    header = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    data = zlib.compress(raw_rows(rows, color_type, filters))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", data) + chunk(b"IEND", b"")


def solid(color, width=2, height=2):
    return encode_png([[color] * width for _ in range(height)])


PIXELS_RGB = [[(10, 200, 30), (250, 3, 77), (0, 255, 128)],
              [(99, 98, 97), (5, 250, 5), (255, 0, 255)],
              [(1, 2, 3), (4, 5, 6), (7, 8, 9)],
              [(200, 100, 50), (10, 20, 30), (255, 255, 0)],
              [(0, 0, 0), (128, 64, 32), (17, 34, 51)]]
PIXELS_RGBA = [[(r, g, b, 255 - r // 2) for (r, g, b) in row] for row in PIXELS_RGB]


def flat_rows(pixels):
    return [bytes(v for pixel in row for v in pixel) for row in pixels]


# --- log lines the backend parses --------------------------------------------------------------------------------------------------------
def switch_line(n=4, hitches=0, compile_ms="0.00"):
    # src/diagnostics/frame_trace.cpp:159-174
    return (f"SWITCH n={n} hitches {hitches} | load ms mean/max: total 0.50/0.60, waitIdle 0.10/0.20, setup 0.10/0.20, upload 0.10/0.20, "
            f"gc 0.00/0.00, pipelines 0.00/0.00 | render-thread compile {compile_ms} ms | post-switch frames over 3.20 ms: 0 (worst 1.00 ms, "
            "steady p99 1.10 ms, worst ratio 0.90) | event pump worst 0.20 ms, platform stalls 0")


def gate_line(held=3, applies=1, absent=0, uncovered=0, allocations=21):
    # src/renderer/blend_gate.h:66-75
    return (f"TRANSPARENCY-GATE held-frames {held} | applies {applies} | applied-absent-frames {absent} | uncovered-blend-frames {uncovered} | "
            f"activation-allocations {allocations}")


def activation_line(frame=149, allocations=21, measured=1):
    # src/renderer/blend_gate.h:78-86
    return f"TRANSPARENCY-ACTIVATION frame {frame} | allocations {allocations} | measured {measured}"


PIPELINES = "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2"
GATE_LITERAL = "TRANSPARENCY-GATE held-frames 3 | applies 1 | applied-absent-frames 0 | uncovered-blend-frames 0 | activation-allocations 21"
ACTIVATION_LITERAL = "TRANSPARENCY-ACTIVATION frame 149 | allocations 21 | measured 1"


def report_of(allocations=21, fallback=0, **transparency):
    document = {"gpu_allocations": allocations, "pipelines": {"measured": {"fallbackDraws": fallback}}}
    if transparency:
        document["transparency"] = transparency
    return document


def hitch_run(hitches=0, compile_ms="0.00", gate=None, activations=None, report=None, extra_log=(), **over):
    log = [switch_line(hitches=hitches, compile_ms=compile_ms), PIPELINES]
    log += [gate_line() if gate is None else gate] if gate != "" else []
    log += [activation_line()] if activations is None else activations
    log += list(extra_log)
    run = {"log": log, "report": report_of() if report is None else report,
           "trace": {"frames": 600, "flags": {}, "switches": [29, 31, 179, 329, 479], "cpu": {"31": 2.5}, "event": {"31": 0.5}}}
    run.update(over)
    return run


T1, T2, T3 = 119, 239, 359


def toggle_log(*frames):
    """The engine's `Bench toggle (frame F)` log lines (src/app/engine.cpp, LOG_INFO prefix included)."""
    return [f"[INFO] [2026-12-07 07:49:46] src/app/engine.cpp:1614: Bench toggle (frame {frame})" for frame in frames]


def timeout_line(held=241, frame=359, ended=True):
    return f"ACTIVATION RIG TIMEOUT key=activation-toggle held={held} frame={frame}" + (" (the run ended)" if ended else "")


def sequence_images(a=124, t1=T1, t2=T2, t3=T3, total=360, mode="normal"):
    ids = []
    for index in range(total):
        if mode == "declared":
            ids.append("opaque" if index < t1 else "blend" if index < t2 else "opaque" if index < t3 else "blend")
        else:
            ids.append("opaque" if index < a else "blend" if index < t2 else "opaque" if index < t3 else "blend")
    return ids


def sequence_trace(a=124, t1=T1, t2=T2, total=360, held=True):
    flags = {str(index): 32 for index in range(t1, a)} if held else {}
    if held:
        flags[str(a)] = 4
        flags[str(t2)] = 4
    return {"frames": total, "flags": flags, "switches": []}


def sequence_case(a=124, t1=T1, t2=T2, t3=T3, total=360, gate=None, report=None, toggles=None):
    log = ([gate_line() if gate is None else gate] if gate != "" else []) + [activation_line(frame=a - 1)]
    log += toggle_log(*(toggles if toggles is not None else [t for t in (t1, t2, t3) if t < total]))
    run = {"images": sequence_images(a, t1, t2, t3, total), "trace": sequence_trace(a, t1, t2, total),
           "report": report if report is not None else report_of(allocations=21, deferred_draws=a - t1, deferred_frames_total=0), "log": log}
    return {"seq": run, **reference_runs()}


def reference_runs():
    return {f"ref-{state}": {"images": [state] * 8} for state in ("opaque", "blend", "absent")}


FAKE_RENDERER = """#!{python} -I
import json, os, pathlib, shutil, sys, time
here = pathlib.Path(__file__).resolve().parent
argv = sys.argv[1:]
with (here / "argv.jsonl").open("a") as record:
    record.write(json.dumps(argv) + "\\n")
case = json.loads((here / "case.json").read_text())

def after(option):
    return argv[argv.index(option) + 1] if option in argv else None

sequence = after("--capture-sequence")
key = pathlib.Path(sequence).name if sequence else "main"
if not sequence and after("--report") and pathlib.Path(after("--report")).parent.name in case.get("runs", {}):
    key = pathlib.Path(after("--report")).parent.name  # a rig with several runs without sequences (order-grow): the run's folder
if key == "seq" and after("--frames") == "720":
    key = "seq720"
run = dict(case.get("default", {}), **case.get("runs", {}).get(key, {}))
time.sleep(run.get("sleep", 0))
report = after("--report")
if report and run.get("report") is not None:
    pathlib.Path(report).write_text(json.dumps(run["report"]))
trace = after("--frame-trace")
if trace and run.get("trace") is not None:
    spec = run["trace"]
    lines = ["kind,index,bench,flags,frameMs,cpuMs,waitMs,gpuMs,toBench,totalMs,waitIdleMs,setupMs,textureUploadMs,geometryUploadMs,gcMs,"
             "pipelineRequestMs,renderThreadCompileMs,pipelinesRequested,eventMs"]
    for index in range(spec["frames"]):
        flags = spec["flags"].get(str(index), 0)
        cpu = spec.get("cpu", {}).get(str(index), 1.0)
        event = spec.get("event", {}).get(str(index), 0.0)
        lines.append("frame,%d,2,%d,1.0,%.4f,0.0,0.0,,,,,,,,,,,%.4f" % (index, flags, cpu, event))
    for index in spec["switches"]:
        lines.append("switch,%d,2,,,,,,2,0.1,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0," % index)
    pathlib.Path(trace).write_text("\\n".join(lines) + "\\n")
if sequence:
    folder = pathlib.Path(sequence)
    folder.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(run.get("images", [])):
        shutil.copyfile(here / "images" / (image + ".png"), folder / ("frame-%06d.png" % index))
for line in run.get("log", []):
    print(line)
exit_line = run.get("exit_line", run.get("exit", 0))
if exit_line is not None:
    print("EXIT " + str(exit_line))
sys.stdout.flush()
if run.get("abort"):
    os.abort()
sys.exit(run.get("exit", 0))
"""

FAKE_SCRIPT = """#!/bin/bash
here=$(cd "$(dirname "$0")" && pwd)
printf '%s\\n' "$@" >> "$here/argv.txt"
cat "$here/stdout.txt"
cat "$here/stderr.txt" >&2
printf 'kind,index\\n' > "$1/activation-trace.csv"
exit "$(cat "$here/code.txt")"
"""


class Env(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-activation-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.build = self.tmp / "build"
        self.build.mkdir()
        self.binary = self.build / "phosphor"
        self.binary.write_text(FAKE_RENDERER.replace("{python}", sys.executable))
        os.chmod(self.binary, 0o755)
        (self.build / "images").mkdir()
        self.out = self.tmp / "out"
        self.images = {"opaque": solid((10, 10, 10)), "blend": solid((200, 10, 10)), "absent": solid((10, 200, 10))}
        for index in range(8):
            self.images[f"neither{index}"] = solid((1, 2, 3 + index))
        self.images["twin-a"] = encode_png([[(0, 0, 0)] * 4 for _ in range(3)])
        differing = [[(0, 0, 0)] * 4 for _ in range(3)]
        differing[0][1] = (9, 9, 9)
        differing[2][3] = (9, 9, 9)
        self.images["twin-b"] = encode_png(differing)

    def run_rig(self, rig, case, control=None, env=None):
        for name, data in self.images.items():
            (self.build / "images" / f"{name}.png").write_bytes(data)
        (self.build / "case.json").write_text(json.dumps(case))
        argv = [str(self.binary), str(self.out), rig] + (["--control", control] if control else [])
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr), mock.patch.dict(os.environ, env or {}):
            code = act.main(argv)
        summary_path = self.out / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.is_file() else None
        self.stdout, self.stderr = stdout.getvalue(), stderr.getvalue()
        return code, summary

    def argv_records(self):
        path = self.build / "argv.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []

    def assert_verdict(self, code, summary, expected, text=None):
        self.assertEqual(code, expected, summary and summary.get("reasons"))
        self.assertEqual(summary["verdict"], expected)
        if text is not None:
            self.assertIn(text, " | ".join(summary["reasons"]))


# --- (a) the PNG module -----------------------------------------------------------------------------------------------------------------
class PngModule(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-png-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def write(self, name, data):
        path = self.tmp / name
        path.write_bytes(data)
        return path

    def test_decode_every_filter_type_and_both_colour_types(self):
        for color_type, pixels, bpp in ((2, PIXELS_RGB, 3), (6, PIXELS_RGBA, 4)):
            for filters in ([0, 1, 2, 3, 4], [4, 3, 2, 1, 0]):
                with self.subTest(color_type=color_type, filters=filters):
                    path = self.write("image.png", encode_png(pixels, color_type, filters))
                    width, height, decoded_bpp, rows = png.decode(path)
                    self.assertEqual((width, height, decoded_bpp), (3, 5, bpp))
                    self.assertEqual(list(rows), flat_rows(pixels))

    def test_a_truncated_idat_raises(self):
        data = encode_png(PIXELS_RGB, 2, [0, 1, 2, 3, 4])
        path = self.write("cut.png", data[:-20])
        with self.assertRaises(Exception):
            png.decode(path)
        with self.assertRaises(Exception):
            png.png_signature(path)

    def test_a_bad_magic_and_unsupported_formats_raise(self):
        data = encode_png(PIXELS_RGB, 2, [0])
        with self.assertRaises(Exception):
            png.png_signature(self.write("magic.png", b"\x88" + data[1:]))
        gray = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0)) + \
            chunk(b"IDAT", zlib.compress(b"\x00\x05")) + chunk(b"IEND", b"")
        with self.assertRaises(Exception):
            png.decode(self.write("gray.png", gray))

    def test_signature_is_the_ihdr_and_the_inflated_idat(self):
        path = self.write("a.png", encode_png(PIXELS_RGB, 2, [0, 1, 2, 3, 4]))
        header, data = png.png_signature(path)
        self.assertEqual(header, struct.pack(">IIBBBBB", 3, 5, 8, 2, 0, 0, 0))
        self.assertEqual(len(data), 5 * (1 + 3 * 3))
        self.assertEqual([data[row * 10] for row in range(5)], [0, 1, 2, 3, 4])

    def test_signature_equal_for_equal_pixels_different_otherwise(self):
        first = self.write("first.png", encode_png(PIXELS_RGB, 2, [0, 1, 2, 3, 4]))
        second = self.write("second.png", encode_png(PIXELS_RGB, 2, [0, 1, 2, 3, 4]))
        self.assertEqual(png.png_signature(first), png.png_signature(second))
        changed = [list(row) for row in PIXELS_RGB]
        changed[2][1] = (4, 5, 7)
        third = self.write("third.png", encode_png(changed, 2, [0, 1, 2, 3, 4]))
        self.assertNotEqual(png.png_signature(first), png.png_signature(third))
        rgba = self.write("rgba.png", encode_png([[(r, g, b, 255) for (r, g, b) in row] for row in PIXELS_RGB], 6, [0, 1, 2, 3, 4]))
        self.assertNotEqual(png.png_signature(first)[0], png.png_signature(rgba)[0])  # the control: the IHDR colour type differs

    def test_diff_box(self):
        a = (4, 3, 3, [bytes(12), bytes(12), bytes(12)])
        row_b = bytearray(12)
        row_b[3:6] = bytes((9, 9, 9))
        row_c = bytearray(12)
        row_c[9:12] = bytes((1, 0, 0))
        b = (4, 3, 3, [bytes(row_b), bytes(12), bytes(row_c)])
        self.assertEqual(png.diff_box(a, b), (2, (1, 0, 3, 2)))
        self.assertEqual(png.diff_box(a, a), (0, None))
        self.assertEqual(png.diff_box(a, (4, 3, 3, [bytes(12), bytes(row_b), bytes(12)])), (1, (1, 1, 1, 1)))


# --- (b) sequence -----------------------------------------------------------------------------------------------------------------------
class Sequence(Env):
    def test_a_scripted_good_run_is_met(self):
        code, summary = self.run_rig("sequence", {"runs": sequence_case()})
        self.assert_verdict(code, summary, 0)
        self.assertEqual(summary["rig"], "sequence")
        self.assertEqual(summary["published"]["toggle_frames"], [119, 239, 359])
        self.assertEqual(summary["published"]["first_unheld_frame"], 124)
        self.assertEqual(len(self.argv_records()), 4)

    def test_each_defect_fails_the_gate(self):
        def opaque_in_window(case):
            case["seq"]["images"][200] = "opaque"

        def held_after_a(case):
            case["seq"]["trace"]["flags"]["150"] = 32

        def deferred_off_by_one(case):
            case["seq"]["report"]["transparency"]["deferred_draws"] = 6

        def compile_inside(case):
            case["seq"]["trace"]["flags"]["180"] = 4

        def absent_frame(case):
            case["seq"]["images"][300] = "absent"

        def neither_frame(case):
            case["seq"]["images"][300] = "neither0"

        def deferred_total(case):
            case["seq"]["report"]["transparency"]["deferred_frames_total"] = 1

        def fallback(case):
            case["seq"]["report"]["pipelines"]["measured"]["fallbackDraws"] = 2

        def applied_absent(case):
            case["seq"]["log"][0] = gate_line(absent=1)

        def no_applies(case):
            case["seq"]["log"][0] = gate_line(applies=0)

        def blend_at_t3_missing(case):
            case["seq"]["images"][359] = "opaque"

        def no_compile_at_t2(case):
            del case["seq"]["trace"]["flags"]["239"]

        for defect in (opaque_in_window, held_after_a, deferred_off_by_one, compile_inside, absent_frame, neither_frame, deferred_total,
                       fallback, applied_absent, no_applies, blend_at_t3_missing, no_compile_at_t2):
            with self.subTest(defect=defect.__name__):
                shutil.rmtree(self.out, ignore_errors=True)
                case = sequence_case()
                defect(case)
                code, summary = self.run_rig("sequence", {"runs": case})
                self.assert_verdict(code, summary, 1)

    def test_neither_frames_decode_at_most_the_cap(self):
        case = sequence_case()
        for index in range(150, 156):
            case["seq"]["images"][index] = f"neither{index - 150}"
        decoded = []
        real = png.decode

        def counting(path):
            if pathlib.Path(path).parent.name == "seq":
                decoded.append(str(path))
            return real(path)

        with mock.patch.object(png, "decode", counting):
            code, summary = self.run_rig("sequence", {"runs": case})
        self.assert_verdict(code, summary, 1)
        self.assertEqual(act.NEITHER_DECODE_CAP, 4)
        self.assertEqual(len(decoded), 4)
        self.assertEqual(summary["published"]["neither_frames"], [150, 151, 152, 153, 154, 155])
        self.assertEqual(len(summary["published"]["neither_decoded"]), 4)

    def test_a_late_first_unheld_frame_reruns_once_with_the_doubled_interval(self):
        case = sequence_case(a=250)
        case["seq"]["trace"]["flags"].pop("250")
        late = case["seq"]
        good = {"images": sequence_images(a=244, t1=239, t2=479, t3=719, total=720), "trace": sequence_trace(a=244, t1=239, t2=479, total=720),
                "report": report_of(deferred_draws=5, deferred_frames_total=0),
                "log": [gate_line(), activation_line(frame=243), *toggle_log(239, 479, 719)]}
        late["trace"]["flags"] = {str(i): 32 for i in range(119, 250)}
        code, summary = self.run_rig("sequence", {"runs": {**case, "seq720": good}})
        self.assert_verdict(code, summary, 0)
        self.assertEqual(summary["published"]["toggle_frames"], [239, 479, 719])
        records = [record for record in self.argv_records() if "--frames" in record]
        self.assertEqual([r[r.index("--frames") + 1] for r in records if "--capture-sequence" in r and r[r.index("--capture-sequence") + 1].endswith("/seq")],
                         ["360", "720"])
        # still late after the rerun: invalid, and no third run
        shutil.rmtree(self.out, ignore_errors=True)
        (self.build / "argv.jsonl").unlink()
        still_late = dict(good, trace={"frames": 720, "flags": {str(i): 32 for i in range(239, 500)}, "switches": []})
        code, summary = self.run_rig("sequence", {"runs": {**case, "seq720": still_late}})
        # F16.46 (review 2, finding 3): a run still not evaluable after the rerun FAILS the gate (it was invalid before; a check that
        # cannot be evaluated is never a pass), and there is no third run
        self.assert_verdict(code, summary, 1, "the steady spans cannot be evaluated even with the doubled interval")
        self.assertEqual(len([r for r in self.argv_records() if "720" in r]), 1)

    def test_f16_46_a_deferred_flip_is_judged_on_the_logged_frames(self):
        # The first activation held until frame 258 (a slow compile): the OPAQUE flip due at 239 waited and the engine logged it at 270;
        # [A, T2) = [259, 270) holds 11 frames, [T2, T3) = [270, 359) 89: both can be judged, no rerun.
        case = sequence_case(a=259, t2=270)
        code, summary = self.run_rig("sequence", {"runs": case})
        self.assert_verdict(code, summary, 0)
        self.assertEqual(summary["published"]["toggle_frames"], [119, 270, 359])
        self.assertEqual(summary["published"]["period_frames"], [119, 239, 359])
        self.assertEqual(summary["published"]["first_unheld_frame"], 259)
        self.assertNotIn("rerun", summary["published"])
        # Negative control: the same run judged on the period (the old rule, T2 = 239) is a cut cycle -- rerun, no good rerun: not met.
        shutil.rmtree(self.out, ignore_errors=True)
        period = sequence_case(a=259, t2=270, toggles=(119, 239, 359))
        code, summary = self.run_rig("sequence", {"runs": period})
        self.assertNotEqual(code, 0)

    def test_f16_46_a_steady_span_too_short_to_evaluate_reruns_with_the_doubled_interval_and_never_passes(self):
        """Review 2, finding 3.  With the deferral the flip waits for the apply: T2 = A + 1 when the first activation outlasts the period,
        so [A, T2) is one frame, `a < i < t2` is empty and `first >= T2` can never be true -- the old judge passed such a run on one
        frame.  Failing first: `one-frame` and `catch-up` were met without a rerun (verdict 0)."""
        good = {"images": sequence_images(a=244, t1=239, t2=479, t3=719, total=720), "trace": sequence_trace(a=244, t1=239, t2=479, total=720),
                "report": report_of(deferred_draws=5, deferred_frames_total=0),
                "log": [gate_line(), activation_line(frame=243), *toggle_log(239, 479, 719)]}
        # (a) [A, T2) is one frame: A = 299, the flip due at 239 fired at 300
        one_frame = sequence_case(a=299, t2=300)
        code, summary = self.run_rig("sequence", {"runs": {**one_frame, "seq720": good}})
        self.assert_verdict(code, summary, 0)
        self.assertEqual(summary["published"]["toggle_frames"], [239, 479, 719])   # judged on the doubled interval's run
        self.assertEqual(summary["published"]["rerun"]["steady_shortfalls_of_first_run"],
                         ["[A, T2) = [299, 300) holds 1 frame(s), the judge needs 3"])
        self.assertEqual(summary["published"]["rerun"]["toggles_of_first_run"], [119, 300, 359])
        # (b) the catch-up: the held edit applied at 357, the overdue flips fired on consecutive updates (T2 = 358, T3 = 359): [T2, T3) = 1
        shutil.rmtree(self.out, ignore_errors=True)
        catch_up = sequence_case(a=357, t2=358, t3=359)
        code, summary = self.run_rig("sequence", {"runs": {**catch_up, "seq720": good}})
        self.assert_verdict(code, summary, 0)
        self.assertIn("[T2, T3) = [358, 359) holds 1 frame(s)", " ".join(summary["published"]["rerun"]["steady_shortfalls_of_first_run"]))
        # (c) still not evaluable after the rerun: the gate FAILS (not invalid, not met), with the shortfall named, and there is no third run
        shutil.rmtree(self.out, ignore_errors=True)
        (self.build / "argv.jsonl").unlink()
        again = dict(good, images=sequence_images(a=478, t1=239, t2=479, t3=719, total=720), trace=sequence_trace(a=478, t1=239, t2=479, total=720))
        code, summary = self.run_rig("sequence", {"runs": {**one_frame, "seq720": again}})
        self.assert_verdict(code, summary, 1, "the steady spans cannot be evaluated even with the doubled interval")
        self.assertIn("[A, T2) = [478, 479) holds 1 frame(s)", summary["reasons"][0])
        self.assertEqual(summary["published"]["rerun"]["steady_shortfalls_of_second_run"], ["[A, T2) = [478, 479) holds 1 frame(s), the judge needs 3"])
        self.assertEqual(len([r for r in self.argv_records() if "720" in r]), 1)
        # (d) the boundary: three frames are judged without a rerun, two are not
        for a, rerun in ((236, False), (237, True)):
            shutil.rmtree(self.out, ignore_errors=True)
            code, summary = self.run_rig("sequence", {"runs": {**sequence_case(a=a, t2=239), "seq720": good}})
            self.assert_verdict(code, summary, 0)
            self.assertEqual("rerun" in summary["published"], rerun, a)

    def test_f16_46_a_timeout_of_the_first_run_reruns_and_a_timeout_of_the_rerun_fails(self):
        case = sequence_case()
        case["seq"].update(log=[timeout_line()] + toggle_log(119), exit=1)
        good = {"images": sequence_images(a=244, t1=239, t2=479, t3=719, total=720), "trace": sequence_trace(a=244, t1=239, t2=479, total=720),
                "report": report_of(deferred_draws=5, deferred_frames_total=0),
                "log": [gate_line(), activation_line(frame=243), *toggle_log(239, 479, 719)]}
        code, summary = self.run_rig("sequence", {"runs": {**case, "seq720": good}})
        self.assert_verdict(code, summary, 0)
        self.assertIn("ACTIVATION RIG TIMEOUT key=sequence held=241", summary["published"]["rerun"]["timeout_of_first_run"])
        shutil.rmtree(self.out, ignore_errors=True)
        stuck = dict(good, log=[timeout_line(held=481, frame=719)] + toggle_log(239), exit=1)
        code, summary = self.run_rig("sequence", {"runs": {**case, "seq720": stuck}})
        self.assert_verdict(code, summary, 1, "ACTIVATION RIG TIMEOUT key=sequence held=481 (seq: the run ended with a flip still due)")
        # A timeout line the engine did not fail on is no valid run; a control with a timeout is invalid, never its designed failure.
        shutil.rmtree(self.out, ignore_errors=True)
        quiet = sequence_case()
        quiet["seq"]["log"].append(timeout_line())
        code, summary = self.run_rig("sequence", {"runs": quiet})
        self.assert_verdict(code, summary, 3, "an ACTIVATION RIG TIMEOUT line with the return code 0")
        shutil.rmtree(self.out, ignore_errors=True)
        control = sequence_case(gate=gate_line(absent=1))
        control["seq"].update(log=control["seq"]["log"] + [timeout_line()], exit=1)
        code, summary = self.run_rig("sequence-cold", {"runs": control}, control="gate-off")
        self.assert_verdict(code, summary, 3, "ACTIVATION RIG TIMEOUT key=sequence-cold/gate-off")

    def test_f16_46_fewer_than_three_logged_flips_rerun_then_invalid(self):
        case = sequence_case(toggles=(119, 239))
        code, summary = self.run_rig("sequence", {"runs": case})
        self.assert_verdict(code, summary, 3)
        self.assertEqual(summary["published"]["rerun"]["toggles_of_first_run"], None)
        shutil.rmtree(self.out, ignore_errors=True)
        declared_short = sequence_case(toggles=(119,))
        code, summary = self.run_rig("sequence-declared", {"runs": declared_short})
        self.assert_verdict(code, summary, 3, "fewer than three `Bench toggle (frame F)` lines")

    def test_the_allocation_sum_is_published_not_judged_on_the_sequence(self):
        case = sequence_case(report=report_of(allocations=999, deferred_draws=5, deferred_frames_total=0))
        code, summary = self.run_rig("sequence", {"runs": case})
        self.assert_verdict(code, summary, 0)
        self.assertEqual(summary["published"]["gpu_allocations"], 999)
        self.assertEqual(summary["published"]["activation_allocations_measured"], 21)

    def test_invalid_runs_exit_three(self):
        def missing_frame(case):
            case["seq"]["images"] = case["seq"]["images"][:-1]

        def short_trace(case):
            case["seq"]["trace"]["frames"] = 359

        def no_exit(case):
            case["seq"]["exit_line"] = None

        def same_references(case):
            case["ref-absent"]["images"] = ["blend"] * 8

        def bad_exit(case):
            case["ref-blend"]["exit"] = 1
            case["ref-blend"]["exit_line"] = 1

        for defect in (missing_frame, short_trace, no_exit, same_references, bad_exit):
            with self.subTest(defect=defect.__name__):
                shutil.rmtree(self.out, ignore_errors=True)
                case = sequence_case()
                defect(case)
                code, summary = self.run_rig("sequence", {"runs": case})
                self.assert_verdict(code, summary, 3)

    def test_gate_off_control(self):
        case = sequence_case(gate=gate_line(absent=1))
        code, summary = self.run_rig("sequence-cold", {"runs": case}, control="gate-off")
        self.assert_verdict(code, summary, 1)
        self.assertEqual(summary["control"], "gate-off")
        tail = ["--no-pipeline-archive", "--debug-transparency-corrupt", "blend-gate-off"]
        sequence_argv = next(r for r in self.argv_records() if "--capture-sequence" in r and r[r.index("--capture-sequence") + 1].endswith("/seq"))
        self.assertEqual(sequence_argv[-len(tail):], tail)
        for absent, expected in ((0, 0),):
            shutil.rmtree(self.out, ignore_errors=True)
            code, summary = self.run_rig("sequence-cold", {"runs": sequence_case(gate=gate_line(absent=absent))}, control="gate-off")
            self.assert_verdict(code, summary, expected)
        shutil.rmtree(self.out, ignore_errors=True)
        code, summary = self.run_rig("sequence-cold", {"runs": sequence_case(gate="")}, control="gate-off")
        self.assert_verdict(code, summary, 3)
        shutil.rmtree(self.out, ignore_errors=True)
        broken = sequence_case(gate=gate_line(absent=1))
        broken["seq"]["exit_line"] = None
        code, summary = self.run_rig("sequence-cold", {"runs": broken}, control="gate-off")
        self.assert_verdict(code, summary, 3)

    def test_the_cold_sequence_adds_only_no_pipeline_archive(self):
        code, summary = self.run_rig("sequence-cold", {"runs": sequence_case()})
        self.assert_verdict(code, summary, 0)
        sequence_argv = next(r for r in self.argv_records() if "--capture-sequence" in r and r[r.index("--capture-sequence") + 1].endswith("/seq"))
        self.assertEqual(sequence_argv[-1], "--no-pipeline-archive")
        self.assertNotIn("--debug-transparency-corrupt", sequence_argv)

    def test_declared_sequence(self):
        def declared(**changes):
            run = {"images": sequence_images(mode="declared"), "trace": {"frames": 360, "flags": {}, "switches": []},
                   "report": report_of(deferred_draws=0, deferred_frames_total=0), "log": toggle_log(T1, T2, T3)}
            run.update(changes)
            return {"seq": run, **reference_runs()}

        code, summary = self.run_rig("sequence-declared", {"runs": declared()})
        self.assert_verdict(code, summary, 0)
        scenario = next(r for r in self.argv_records() if "--material-scenario" in r)
        self.assertEqual(scenario[scenario.index("--material-scenario") + 1], "activation-toggle/declared=1")
        shutil.rmtree(self.out, ignore_errors=True)
        held = declared(trace={"frames": 360, "flags": {"130": 32}, "switches": []})
        code, summary = self.run_rig("sequence-declared", {"runs": held})
        self.assert_verdict(code, summary, 1)
        shutil.rmtree(self.out, ignore_errors=True)
        late = declared(images=["opaque"] * 125 + ["blend"] * 114 + ["opaque"] * 120 + ["blend"])
        code, summary = self.run_rig("sequence-declared", {"runs": late})
        self.assert_verdict(code, summary, 1)
        shutil.rmtree(self.out, ignore_errors=True)
        deferred = declared(report=report_of(deferred_draws=1, deferred_frames_total=0))
        code, summary = self.run_rig("sequence-declared", {"runs": deferred})
        self.assert_verdict(code, summary, 1)


# --- (c) hitch --------------------------------------------------------------------------------------------------------------------------
class Hitch(Env):
    def test_a_scripted_good_log_is_met(self):
        code, summary = self.run_rig("hitch", {"runs": {"main": hitch_run()}})
        self.assert_verdict(code, summary, 0)
        published = summary["published"]
        self.assertEqual(published["toggles_150"], [29, 179, 329, 479])
        self.assertEqual(published["apply_frames"][0]["index"], 31)
        self.assertEqual(published["apply_frames"][0]["cpu_minus_event_ms"], 2.0)
        self.assertEqual(published["gpu_allocations"], 21)
        self.assertEqual(published["activation_allocations_measured"], 21)
        self.assertEqual(published["gate_line"]["applies"], 1)
        self.assertEqual(published["activation_lines"], [{"frame": 149, "allocations": 21, "measured": 1, "measured_index": 29}])
        self.assertEqual(published["switch"]["hitches"], 0)

    def test_each_defect_fails_the_gate(self):
        defects = {"hitches 1": hitch_run(hitches=1), "applies 0": hitch_run(gate=gate_line(applies=0)),
                   "no gate line": hitch_run(gate=""), "applied-absent 1": hitch_run(gate=gate_line(absent=1)),
                   "sum plus one": hitch_run(report=report_of(allocations=22)),
                   "measured sum minus one": hitch_run(activations=[activation_line(allocations=20)])}
        for name, run in defects.items():
            with self.subTest(defect=name):
                shutil.rmtree(self.out, ignore_errors=True)
                code, summary = self.run_rig("hitch", {"runs": {"main": run}})
                self.assert_verdict(code, summary, 1)

    def test_invalid_runs_exit_three(self):
        no_switch = hitch_run()
        no_switch["log"] = [line for line in no_switch["log"] if not line.startswith("SWITCH")]
        unparsable = hitch_run()
        unparsable["log"][0] = "SWITCH n=x hitches y"
        no_report = hitch_run()
        no_report["report"] = None
        cases = {"no SWITCH line": no_switch, "no EXIT line": hitch_run(exit_line=None), "wrong EXIT code": hitch_run(exit_line=2),
                 "exit 1": hitch_run(exit=1, exit_line=1), "signal": hitch_run(abort=True), "unparsable SWITCH": unparsable,
                 "no report": no_report, "no trace": hitch_run(trace=None)}
        for name, run in cases.items():
            with self.subTest(case=name):
                shutil.rmtree(self.out, ignore_errors=True)
                code, summary = self.run_rig("hitch", {"runs": {"main": run}})
                self.assert_verdict(code, summary, 3)

    def test_a_timeout_is_invalid(self):
        with mock.patch.object(act, "RUN_TIMEOUT_SECONDS", 1):
            code, summary = self.run_rig("hitch", {"runs": {"main": hitch_run(sleep=6)}})
        self.assert_verdict(code, summary, 3, "timed out")

    def test_sync_cold_control(self):
        cases = ((hitch_run(hitches=1, compile_ms="12.50"), 1), (hitch_run(hitches=1, compile_ms="0.00"), 0),
                 (hitch_run(hitches=0, compile_ms="12.50"), 0))
        for number, (run, expected) in enumerate(cases):
            with self.subTest(case=number):
                shutil.rmtree(self.out, ignore_errors=True)
                code, summary = self.run_rig("hitch", {"runs": {"main": run}}, control="sync-cold")
                self.assert_verdict(code, summary, expected)
        argv = self.argv_records()[0]
        self.assertEqual(argv[-2:], ["--pipeline-sync", "--no-pipeline-archive"])
        no_switch = hitch_run()
        no_switch["log"] = no_switch["log"][1:]
        shutil.rmtree(self.out, ignore_errors=True)
        code, summary = self.run_rig("hitch", {"runs": {"main": no_switch}}, control="sync-cold")
        self.assert_verdict(code, summary, 3)

    def test_hitch_declared(self):
        def declared(log, allocations=0):
            return hitch_run(gate="", activations=[], extra_log=log, report=report_of(allocations=allocations))

        code, summary = self.run_rig("hitch-declared", {"runs": {"main": declared([])}})
        self.assert_verdict(code, summary, 0)
        scenario = self.argv_records()[0]
        self.assertEqual(scenario[scenario.index("--material-scenario") + 1], "activation-toggle/declared=1")
        self.assertEqual(scenario[scenario.index("--material-toggle-every") + 1], "20")
        checks = ((declared([activation_line(frame=20, allocations=3, measured=1)]), 1),
                  (declared([activation_line(frame=20, allocations=3, measured=0)]), 0),
                  (declared([gate_line(held=1)]), 1), (declared([gate_line(applies=0, held=0)]), 0),
                  (declared([]), 0), (declared([], allocations=1), 1))
        for run, expected in checks:
            with self.subTest(log=run["log"][-1][:60], allocations=run["report"]["gpu_allocations"]):
                shutil.rmtree(self.out, ignore_errors=True)
                code, summary = self.run_rig("hitch-declared", {"runs": {"main": run}})
                self.assert_verdict(code, summary, expected)


# --- (d) toggle-acceptance ----------------------------------------------------------------------------------------------------------------
class ToggleAcceptance(Env):
    def run_script(self, code, stdout, stderr, control=None):
        script_dir = self.tmp / "script"
        shutil.rmtree(script_dir, ignore_errors=True)
        script_dir.mkdir()
        script = script_dir / "f16_activation_check.sh"
        script.write_text(FAKE_SCRIPT)
        (script_dir / "code.txt").write_text(str(code))
        (script_dir / "stdout.txt").write_text(stdout)
        (script_dir / "stderr.txt").write_text(stderr)
        shutil.rmtree(self.out, ignore_errors=True)
        result = self.run_rig("toggle-acceptance", {}, control=control, env={"F16_ACTIVATION_SCRIPT": str(script)})
        self.script_argv = (script_dir / "argv.txt").read_text().splitlines()
        return result

    OK = switch_line(n=4) + "\nOK: 4 switch record(s), no hitches (trace: x)\n"

    def test_exit_zero_is_met(self):
        code, summary = self.run_script(0, self.OK, "")
        self.assert_verdict(code, summary, 0)
        self.assertEqual(self.script_argv, [str(self.build), "600", "--scene", "procedural", "--bench", "2", "--render-path", "visibility",
                                            "--geometry-path", "mesh", "--resolution", "1920x1080", "--fixed-timestep", "--lighting-seed", "1",
                                            "--material-scenario", "activation-toggle", "--material-toggle-every", "20"])
        self.assertTrue((self.out / "activation-trace.csv").is_file())

    def test_exit_one_with_hitches_fails_the_gate(self):
        code, summary = self.run_script(1, switch_line(n=4, hitches=2) + "\n", "FAIL: 2 switch(es) with hitches (trace: x)\n")
        self.assert_verdict(code, summary, 1)

    def test_the_app_failure_and_other_codes_are_invalid(self):
        for code_value, stdout, stderr in ((1, "", "FAIL: /b/phosphor exited with a failure\n"),
                                           (1, "", "FAIL: no switch record (no SWITCH line in the app output)\n"),
                                           (2, "", "usage: x\n"), (1, switch_line(n=4, hitches=1) + "\n", "FAIL: /b/phosphor exited with a failure\n")):
            with self.subTest(code=code_value, stderr=stderr[:30]):
                code, summary = self.run_script(code_value, stdout, stderr)
                self.assert_verdict(code, summary, 3)

    def test_no_toggle_control(self):
        message = "FAIL: no switch record (SWITCH n=0: the run toggled nothing; trace: x)\n"
        code, summary = self.run_script(1, switch_line(n=0) + "\n", message, control="no-toggle")
        self.assert_verdict(code, summary, 1)
        self.assertEqual(self.script_argv[-2:], ["--material-toggle-every", "0"])
        code, summary = self.run_script(0, self.OK, "", control="no-toggle")
        self.assert_verdict(code, summary, 0)
        code, summary = self.run_script(1, "", "FAIL: /b/phosphor exited with a failure\n", control="no-toggle")
        self.assert_verdict(code, summary, 3)
        code, summary = self.run_script(1, switch_line(n=4, hitches=1) + "\n", "FAIL: 1 switch(es) with hitches (trace: x)\n", control="no-toggle")
        self.assert_verdict(code, summary, 3)
        code, summary = self.run_script(1, switch_line(n=0) + "\n", "FAIL: something else\n", control="no-toggle")
        self.assert_verdict(code, summary, 3)


# --- (e) overflow, async and transients -----------------------------------------------------------------------------------------------
def overflow_run(extra=(), exit_code=1, **over):
    log = ["Validation Enabled"] + [f"MESHLETS frame {i} | FAIL | overflow list full" for i in range(3)]
    log += ["MESHLETS checks 120 | failures 120 | FAIL", gate_line(), activation_line(frame=29)] + list(extra)
    run = {"log": log, "exit": exit_code, "exit_line": exit_code,
           "report": {"meshlets": {"overflow_frames": 120}, "pipelines": {"measured": {"fallbackDraws": 0}}}}
    run.update(over)
    return run


class Overflow(Env):
    def test_a_valid_forced_overflow_log_is_met(self):
        code, summary = self.run_rig("matrix-overflow", {"runs": {"main": overflow_run()}})
        self.assert_verdict(code, summary, 0)
        argv = self.argv_records()[0]
        self.assertEqual(argv[-4:], ["--debug-meshlets", "1", "--debug-meshlets-corrupt", "count"])
        self.assertTrue((self.out / "overflow" / "engine.log").is_file())

    def test_a_validation_message_fails_the_gate(self):
        run = overflow_run(extra=["-[MTLDebugComputeCommandEncoder dispatchThreadgroups:] failed assertion `bad buffer'"])
        code, summary = self.run_rig("matrix-overflow", {"runs": {"main": run}})
        self.assert_verdict(code, summary, 1)

    def test_an_error_scan_line_or_a_non_overflow_failure_is_invalid(self):
        scan = overflow_run(extra=["-[MTLDebugDevice x] Metal Validation Error: something"])
        code, summary = self.run_rig("matrix-overflow", {"runs": {"main": scan}})
        self.assert_verdict(code, summary, 3)
        shutil.rmtree(self.out, ignore_errors=True)
        other = overflow_run()
        other["log"].insert(2, "MESHLETS frame 7 | FAIL | depth")
        code, summary = self.run_rig("matrix-overflow", {"runs": {"main": other}})
        self.assert_verdict(code, summary, 3)
        shutil.rmtree(self.out, ignore_errors=True)
        code, summary = self.run_rig("matrix-overflow", {"runs": {"main": overflow_run(exit_code=0)}})
        self.assert_verdict(code, summary, 3)

    def test_the_gate_line_is_required_with_applies(self):
        for gate in (gate_line(applies=0), gate_line(absent=1)):
            shutil.rmtree(self.out, ignore_errors=True)
            run = overflow_run()
            run["log"][-2] = gate
            code, summary = self.run_rig("matrix-overflow", {"runs": {"main": run}})
            self.assert_verdict(code, summary, 1)


def async_run(line, exit_code=0, gate=None, exit_line=None):
    return {"log": [line, gate_line() if gate is None else gate], "exit": exit_code, "exit_line": exit_code if exit_line is None else exit_line,
            "report": report_of()}


class AsyncAndTransients(Env):
    PASS = "ASYNC-COMPUTE frames=240 checked=240 mismatches=0 PASS"
    FAIL = "ASYNC-COMPUTE frames=240 checked=240 mismatches=3 FAIL"
    TRANSIENTS = "GRAPH-TRANSIENTS frames=240 checked=240 mismatches=0 heap=1048576 unaliased=9 aliased=4 PASS"

    def test_async_passes_and_fails(self):
        code, summary = self.run_rig("matrix-async", {"runs": {"main": async_run(self.PASS)}})
        self.assert_verdict(code, summary, 0)
        self.assertIn("--debug-async-compute", self.argv_records()[0])
        shutil.rmtree(self.out, ignore_errors=True)
        code, summary = self.run_rig("matrix-async", {"runs": {"main": async_run(self.FAIL, exit_code=1)}})
        self.assert_verdict(code, summary, 1)
        shutil.rmtree(self.out, ignore_errors=True)
        code, summary = self.run_rig("matrix-async", {"runs": {"main": async_run("PIPELINES requests 1", exit_code=1)}})
        self.assert_verdict(code, summary, 3)
        shutil.rmtree(self.out, ignore_errors=True)
        code, summary = self.run_rig("matrix-async", {"runs": {"main": async_run(self.PASS, gate=gate_line(applies=0))}})
        self.assert_verdict(code, summary, 1)

    def test_transients(self):
        code, summary = self.run_rig("matrix-transients", {"runs": {"main": async_run(self.TRANSIENTS)}})
        self.assert_verdict(code, summary, 0)
        self.assertIn("--debug-graph-transients", self.argv_records()[0])
        shutil.rmtree(self.out, ignore_errors=True)
        code, summary = self.run_rig("matrix-transients", {"runs": {"main": async_run(self.PASS)}})
        self.assert_verdict(code, summary, 1)


# --- (f) matrix-rt and the other matrix rows ----------------------------------------------------------------------------------------------
class Matrix(Env):
    def test_every_row_is_met_with_the_good_log(self):
        for rig in ("matrix-apple9", "matrix-csm", "matrix-temporal", "matrix-atmosphere"):
            with self.subTest(rig=rig):
                shutil.rmtree(self.out, ignore_errors=True)
                code, summary = self.run_rig(rig, {"runs": {"main": hitch_run()}})
                self.assert_verdict(code, summary, 0)

    def test_f16_46_a_timeout_fails_the_matrix_row_and_the_logged_flips_are_published(self):
        # The flip waited the bound (or the run ended with one due): the engine exits 1 with its line; the row FAILS with the rig's key.
        # Both (device run with --debug-pipeline-delay 1200 --frames 1200: the bound at frame 1199, then a flip still due at 1320).
        cases = (([timeout_line(held=900, frame=1049, ended=False)], "held=900 (csm: a flip waited the 900-update bound)"),
                 ([timeout_line(held=420, frame=719)], "held=420 (csm: the run ended with a flip still due)"),
                 ([timeout_line(held=900, frame=1199, ended=False), timeout_line(held=119, frame=1320)],
                  "held=900 (csm: a flip waited the 900-update bound; the run ended with a flip still due (held 119))"))
        for lines, text in cases:
            with self.subTest(lines=lines):
                shutil.rmtree(self.out, ignore_errors=True)
                code, summary = self.run_rig("matrix-csm", {"runs": {"main": hitch_run(extra_log=lines, exit=1)}})
                self.assert_verdict(code, summary, 1, f"ACTIVATION RIG TIMEOUT key=matrix-csm {text}")
        # A deferred flip: the warm row publishes the logged flips (measured indices), the period's stay beside them.  The trace's switch
        # rows are the flips the engine really made (review 2: the earlier fixture kept a switch at 179, the period's second flip, which
        # the deferral had moved to 266): 29, the apply at 31, the deferred flip at 266, then 329 and 479.
        shutil.rmtree(self.out, ignore_errors=True)
        moved = hitch_run(extra_log=toggle_log(149, 386, 449, 599),
                          trace={"frames": 600, "flags": {}, "switches": [29, 31, 266, 329, 479], "cpu": {"31": 2.5}, "event": {"31": 0.5}})
        code, summary = self.run_rig("matrix-csm", {"runs": {"main": moved}})
        self.assert_verdict(code, summary, 0)
        self.assertEqual(summary["published"]["toggles"], [29, 266, 329, 479])
        self.assertEqual(summary["published"]["toggles_150"], [29, 179, 329, 479])
        self.assertEqual([entry["index"] for entry in summary["published"]["apply_frames"]], [31])
        # Negative control: a switch row that is no logged flip is published as an apply frame (a switch at the period's 179 would be one)
        shutil.rmtree(self.out, ignore_errors=True)
        stray = hitch_run(extra_log=toggle_log(149, 386, 449, 599),
                          trace={"frames": 600, "flags": {}, "switches": [29, 31, 179, 266, 329, 479], "cpu": {"31": 2.5}, "event": {"31": 0.5}})
        code, summary = self.run_rig("matrix-csm", {"runs": {"main": stray}})
        self.assert_verdict(code, summary, 0)
        self.assertEqual([entry["index"] for entry in summary["published"]["apply_frames"]], [31, 179])

    def test_a_matrix_row_needs_no_fallback_draws_and_the_allocation_sum(self):
        for run in (hitch_run(report=report_of(fallback=3)), hitch_run(report=report_of(allocations=20)), hitch_run(gate=gate_line(applies=0))):
            shutil.rmtree(self.out, ignore_errors=True)
            code, summary = self.run_rig("matrix-apple9", {"runs": {"main": run}})
            self.assert_verdict(code, summary, 1)

    def test_matrix_rt_twin_difference_fails_with_the_first_frame(self):
        twin = {"twin-refit": {"images": ["twin-a"] * 48}, "twin-rebuild": {"images": ["twin-a"] * 48}}
        code, summary = self.run_rig("matrix-rt", {"runs": {"main": hitch_run(), **twin}})
        self.assert_verdict(code, summary, 0)
        shutil.rmtree(self.out, ignore_errors=True)
        different = {"twin-refit": {"images": ["twin-a"] * 48}, "twin-rebuild": {"images": ["twin-a"] * 20 + ["twin-b"] + ["twin-a"] * 27}}
        code, summary = self.run_rig("matrix-rt", {"runs": {"main": hitch_run(), **different}})
        self.assert_verdict(code, summary, 1)
        twin_summary = summary["published"]["twin"]
        self.assertEqual(twin_summary["first_differing_frame"], 20)
        self.assertEqual(twin_summary["differing_pixels"], 2)
        self.assertEqual(twin_summary["bbox"], [1, 0, 3, 2])

    def test_matrix_rt_frames_before_sixteen_are_not_judged_and_uncovered_blend_fails(self):
        early = {"twin-refit": {"images": ["twin-a"] * 48}, "twin-rebuild": {"images": ["twin-b"] * 10 + ["twin-a"] * 38}}
        code, summary = self.run_rig("matrix-rt", {"runs": {"main": hitch_run(), **early}})
        self.assert_verdict(code, summary, 0)
        shutil.rmtree(self.out, ignore_errors=True)
        same = {"twin-refit": {"images": ["twin-a"] * 48}, "twin-rebuild": {"images": ["twin-a"] * 48}}
        code, summary = self.run_rig("matrix-rt", {"runs": {"main": hitch_run(gate=gate_line(uncovered=1)), **same}})
        self.assert_verdict(code, summary, 1)
        shutil.rmtree(self.out, ignore_errors=True)
        short = {"twin-refit": {"images": ["twin-a"] * 48}, "twin-rebuild": {"images": ["twin-a"] * 47}}
        code, summary = self.run_rig("matrix-rt", {"runs": {"main": hitch_run(), **short}})
        self.assert_verdict(code, summary, 3)


# --- (n) F16 closure (OIT5, second review 1(e)): the order ICB's run-time growth -------------------------------------------------------
def order_icb_line(commands=64, frame=0, capacity=1, slots=209, grown=True):
    # src/platform/metal/mesh_renderer_transparent.cpp ensureTransparentOrderIcbs (LOG_INFO, src/core/log.h prefix)
    return (f"[INFO] [2026-12-06 10:00:00] mesh_renderer_transparent.cpp:204: Meshlet transparent order ICBs: {commands} commands per frame "
            f"slot (bound: {frame} transparent instances, {capacity} with held edits, {slots} slots)" + (" -- grown at run time (listed)" if grown else ""))


def grow_run(lines=None, report=None, sizes=None, gate=None):
    log = [switch_line(n=3), PIPELINES, gate_line(allocations=10) if gate is None else gate]
    log += [activation_line(149, 6), activation_line(300, 4)] if lines is None else lines
    log += [order_icb_line(64, 0, 1), order_icb_line(145, 1, 97)] if sizes is None else sizes
    return {"log": log, "report": report_of(allocations=10, order_shortfall_frames=0) if report is None else report,
            "trace": {"frames": 240, "flags": {}, "switches": [29, 179, 180], "cpu": {}, "event": {}}}


def grow_warm_run(report=None, lines=None, sizes=None):
    log = [PIPELINES, gate_line(allocations=10)]
    log += [activation_line(149, 6, 0), activation_line(300, 4, 0)] if lines is None else lines
    log += [order_icb_line(64, 0, 1), order_icb_line(145, 1, 97)] if sizes is None else sizes
    return {"log": log, "report": report_of(allocations=0, order_shortfall_frames=0) if report is None else report}


class OrderGrow(Env):
    def run_grow(self, grow=None, warm=None, control=None, nospawn=None):
        runs = {"order-grow": grow or grow_run(), "order-grow-warm": warm or grow_warm_run()}
        if nospawn is not None:
            runs["order-grow-nospawn"] = nospawn
        return self.run_rig("order-grow", {"runs": runs}, control=control)

    def test_the_listed_growth_with_no_allocation_after_the_window_meets_the_gate(self):
        code, summary = self.run_grow()
        self.assert_verdict(code, summary, 0)
        self.assertEqual(summary["published"]["edits"], {"blend": 149, "destroy": 299, "spawn": 300})
        self.assertEqual(summary["published"]["warm"]["gpu_allocations"], 0)

    def test_the_argv(self):
        self.run_grow()
        out = str(self.out)
        self.assertEqual(self.argv_records(), [
            ["--frames", "240", "--warmup", "120", "--no-vsync", "--no-ui", "--frame-trace", f"{out}/order-grow/trace.csv",
             "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--resolution", "1920x1080",
             "--fixed-timestep", "--lighting-seed", "1", "--material-scenario", "activation-toggle/grow=1", "--material-toggle-every", "150",
             "--report", f"{out}/order-grow/report.json"],
            ["--frames", "120", "--warmup", "360", "--no-vsync", "--no-ui",
             "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--resolution", "1920x1080",
             "--fixed-timestep", "--lighting-seed", "1", "--material-scenario", "activation-toggle/grow=1", "--material-toggle-every", "150",
             "--report", f"{out}/order-grow-warm/report.json"]])

    def test_an_unlisted_allocation_fails(self):
        code, summary = self.run_grow(grow=grow_run(report=report_of(allocations=12, order_shortfall_frames=0)))
        self.assert_verdict(code, summary, 1, "differs from the sum of the measured activation lines")

    def test_a_growth_without_a_line_on_the_spawn_frame_fails(self):
        code, summary = self.run_grow(grow=grow_run(lines=[activation_line(149, 6), activation_line(310, 4)]))
        self.assert_verdict(code, summary, 1, "no measured activation line on the spawn frame 300")

    def test_no_growth_fails(self):
        code, summary = self.run_grow(grow=grow_run(sizes=[order_icb_line(64, 0, 1, grown=False)]))
        self.assert_verdict(code, summary, 1, "no run-time growth of the transparent order ICB")
        # The run-time CREATION of the first ICB is marked like a growth by the engine; it is not one (device control, 2026-12-06).
        code, summary = self.run_grow(grow=grow_run(sizes=[order_icb_line(64, 0, 1)]))
        self.assert_verdict(code, summary, 1, "no run-time growth of the transparent order ICB")
        # Nor is a later run-time line that does not raise the commands.
        code, summary = self.run_grow(grow=grow_run(sizes=[order_icb_line(64, 0, 1), order_icb_line(64, 1, 1)]))
        self.assert_verdict(code, summary, 1, "no run-time growth of the transparent order ICB")

    def test_a_grown_icb_below_its_bound_or_above_the_slots_fails(self):
        code, summary = self.run_grow(grow=grow_run(sizes=[order_icb_line(64, 0, 1), order_icb_line(90, 1, 97)]))
        self.assert_verdict(code, summary, 1, "below its bound")
        code, summary = self.run_grow(grow=grow_run(sizes=[order_icb_line(64, 0, 1), order_icb_line(300, 1, 97, slots=209)]))
        self.assert_verdict(code, summary, 1, "exceeds the slot capacity")
        # Control: a bound above the slots is clamped -- the slot capacity is enough.
        code, summary = self.run_grow(grow=grow_run(sizes=[order_icb_line(64, 0, 1), order_icb_line(80, 1, 97, slots=80)]))
        self.assert_verdict(code, summary, 0)

    def test_a_short_frame_or_a_missing_count_fails(self):
        code, summary = self.run_grow(grow=grow_run(report=report_of(allocations=10, order_shortfall_frames=2)))
        self.assert_verdict(code, summary, 1, "order_shortfall_frames is 2")
        code, summary = self.run_grow(warm=grow_warm_run(report=report_of(allocations=0, pass_present=True)))
        self.assert_verdict(code, summary, 1, "warm: transparency.order_shortfall_frames is missing")
        code, summary = self.run_grow(warm=grow_warm_run(report=report_of(allocations=0)))
        self.assert_verdict(code, summary, 1, "warm: the report has no transparency object")

    def test_an_allocation_after_the_activation_window_fails(self):
        code, summary = self.run_grow(warm=grow_warm_run(report=report_of(allocations=4, order_shortfall_frames=0)))
        self.assert_verdict(code, summary, 1, "after the activation window, expected 0 (O7)")
        code, summary = self.run_grow(warm=grow_warm_run(lines=[activation_line(149, 6, 0), activation_line(400, 4, 1)]))
        self.assert_verdict(code, summary, 1, "a measured TRANSPARENCY-ACTIVATION line after the activation window")

    def test_a_dirty_gate_line_fails(self):
        code, summary = self.run_grow(grow=grow_run(gate=gate_line(absent=1, allocations=10)))
        self.assert_verdict(code, summary, 1, "applied-absent-frames")

    def test_the_no_spawn_control_fails_and_a_growing_control_run_passes(self):
        nospawn = {"log": [switch_line(n=1), PIPELINES, gate_line(allocations=37), activation_line(199, 36), activation_line(201, 1),
                           order_icb_line(64, 0, 1)]}  # the device control's log: the run-time creation only
        code, summary = self.run_grow(control="no-spawn", nospawn=nospawn)
        self.assert_verdict(code, summary, 1, "no run-time growth")
        out = str(self.out)
        self.assertEqual(self.argv_records()[-1][:8], ["--frames", "240", "--warmup", "120", "--no-vsync", "--no-ui", "--frame-trace",
                                                        f"{out}/order-grow-nospawn/trace.csv"])
        self.assertIn("200", self.argv_records()[-1])
        nospawn["log"].append(order_icb_line(145, 1, 97))
        code, summary = self.run_grow(control="no-spawn", nospawn=nospawn)
        self.assert_verdict(code, summary, 0)

    def test_a_crash_is_an_invalid_run(self):
        crashed = grow_run()
        crashed["abort"] = True
        code, summary = self.run_grow(grow=crashed)
        self.assert_verdict(code, summary, 3)


# --- (m) the argv equals the frozen lines of tests/test_blend_gate.cpp ------------------------------------------------------------------
class FrozenCommandLines(Env):
    def hitch_expected(self, folder, tail=()):
        out = str(self.out)
        return ["--frames", "600", "--warmup", "120", "--no-vsync", "--no-ui", "--frame-trace", f"{out}/{folder}/trace.csv",
                "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--resolution", "1920x1080",
                "--fixed-timestep", "--lighting-seed", "1", "--material-scenario", "activation-toggle", "--material-toggle-every", "150",
                "--report", f"{out}/{folder}/report.json", *tail]

    def test_hitch_argv(self):
        self.run_rig("hitch", {"runs": {"main": hitch_run()}})
        self.assertEqual(self.argv_records(), [self.hitch_expected("hitch")])

    def test_matrix_csm_argv(self):
        self.run_rig("matrix-csm", {"runs": {"main": hitch_run()}})
        self.assertEqual(self.argv_records(), [self.hitch_expected("csm", ["--rt", "off", "--shadows", "csm"])])

    def test_the_declared_argv_differs_from_the_hitch_list(self):
        self.run_rig("hitch-declared", {"runs": {"main": hitch_run(gate="", activations=[], report=report_of(allocations=0))}})
        self.assertNotEqual(self.argv_records()[0], self.hitch_expected("hitch"))
        self.assertNotEqual(self.argv_records()[0], self.hitch_expected("hitch-declared"))
        self.assertIn("activation-toggle/declared=1", self.argv_records()[0])

    def test_sequence_rerun_argv(self):
        late = sequence_case(a=250)
        late["seq"]["trace"]["flags"] = {str(i): 32 for i in range(119, 250)}
        good = {"images": sequence_images(a=244, t1=239, t2=479, t3=719, total=720), "trace": sequence_trace(a=244, t1=239, t2=479, total=720),
                "report": report_of(deferred_draws=5, deferred_frames_total=0), "log": [gate_line()]}
        self.run_rig("sequence", {"runs": {**late, "seq720": good}})
        out = str(self.out)
        expected = ["--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh",
                    "--resolution", "960x540", "--fixed-timestep", "--lighting-seed", "1", "--material-scenario", "activation-toggle",
                    "--frames", "720", "--warmup", "0", "--material-toggle-every", "240", "--no-ui", "--no-vsync", "--capture-sequence",
                    f"{out}/seq", "--frame-trace", f"{out}/trace.csv", "--report", f"{out}/report.json"]
        self.assertIn(expected, self.argv_records())
        first = [r for r in self.argv_records() if "--frames" in r and r[r.index("--frames") + 1] == "360"][0]
        self.assertEqual(first[first.index("--material-toggle-every") + 1], "120")

    def test_references_argv(self):
        self.run_rig("sequence", {"runs": sequence_case()})
        out = str(self.out)
        expected = ["--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh",
                    "--resolution", "960x540", "--fixed-timestep", "--lighting-seed", "1", "--material-scenario",
                    "activation-toggle/state=blend", "--frames", "8", "--warmup", "0", "--pipeline-sync", "--no-ui", "--no-vsync",
                    "--capture-sequence", f"{out}/ref-blend"]
        self.assertIn(expected, self.argv_records())

    def test_twin_rebuild_argv(self):
        twin = {"twin-refit": {"images": ["twin-a"] * 48}, "twin-rebuild": {"images": ["twin-a"] * 48}}
        self.run_rig("matrix-rt", {"runs": {"main": hitch_run(), **twin}})
        out = str(self.out)
        expected = ["--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh",
                    "--resolution", "960x540", "--fixed-timestep", "--lighting-seed", "1", "--material-scenario", "activation-toggle",
                    "--rt", "on", "--shadows", "rt", "--lighting", "restir", "--gi", "ddgi", "--frames", "48", "--warmup", "0",
                    "--material-toggle-every", "16", "--pipeline-sync", "--no-ui", "--no-vsync", "--capture-sequence", f"{out}/twin-rebuild",
                    "--rt-tlas-rebuild-every", "1"]
        self.assertIn(expected, self.argv_records())

    def test_the_line_patterns_match_the_typed_lines_only(self):
        self.assertIsNotNone(act.GATE_LINE.fullmatch(GATE_LITERAL))
        self.assertIsNotNone(act.ACTIVATION_LINE.fullmatch(ACTIVATION_LITERAL))
        self.assertEqual(act.ACTIVATION_LINE.fullmatch(ACTIVATION_LITERAL).groups(), ("149", "21", "1"))
        self.assertEqual(act.GATE_LINE.fullmatch(GATE_LITERAL).groups(), ("3", "1", "0", "0", "21"))
        for line in (ACTIVATION_LITERAL.replace("measured 1", "measured 2"), ACTIVATION_LITERAL + " ", GATE_LITERAL + " ",
                     GATE_LITERAL.replace("TRANSPARENCY-GATE", "TRANSPARENCY-GATEX")):
            self.assertIsNone(act.GATE_LINE.fullmatch(line) or act.ACTIVATION_LINE.fullmatch(line), line)

    def test_f16_46_the_timeout_and_toggle_patterns_match_the_engine_format(self):
        # The engine's own format strings (src/app/engine_f16_oit.cpp, src/app/engine.cpp), filled the way printf fills them.
        lane = (act.REPO / "src" / "app" / "engine_f16_oit.cpp").read_text()
        engine = (act.REPO / "src" / "app" / "engine.cpp").read_text()
        bound = '"ACTIVATION RIG TIMEOUT key=%s held=%u frame=%llu\\n"'
        ended = '"ACTIVATION RIG TIMEOUT key=%s held=%u frame=%llu (the run ended)\\n"'
        self.assertEqual(lane.count(bound), 1)
        self.assertEqual(lane.count(ended), 1)
        self.assertEqual(engine.count('LOG_INFO("Bench toggle (frame %llu)"'), 1)
        filled = bound.strip('"').replace("\\n", "").replace("%s", "activation-toggle").replace("%u", "900").replace("%llu", "1049")
        self.assertEqual(act.TIMEOUT_LINE.fullmatch(filled).groups(), ("activation-toggle", "900", "1049", None))
        filled = ended.strip('"').replace("\\n", "").replace("%s", "activation-toggle").replace("%u", "420").replace("%llu", "719")
        self.assertEqual(act.TIMEOUT_LINE.fullmatch(filled).group(4), " (the run ended)")
        self.assertEqual(act.toggle_lines("\n".join(toggle_log(149, 386))), [149, 386])
        for line in (timeout_line() + " ", "x" + timeout_line(), timeout_line().replace("held=241", "held=")):
            self.assertIsNone(act.TIMEOUT_LINE.fullmatch(line), line)


# --- (j) budget, usage -------------------------------------------------------------------------------------------------------------------
class BudgetAndUsage(Env):
    def test_an_exhausted_budget_is_invalid(self):
        with mock.patch.object(act, "BUDGET_SECONDS", 0):
            code, summary = self.run_rig("hitch", {"runs": {"main": hitch_run()}})
        self.assert_verdict(code, summary, 3, "budget")
        self.assertEqual(self.argv_records(), [])

    def test_runs_that_exceed_the_budget_are_invalid(self):
        with mock.patch.object(act, "BUDGET_SECONDS", 1):
            code, summary = self.run_rig("hitch", {"runs": {"main": hitch_run(sleep=3)}})
        self.assert_verdict(code, summary, 3)

    def test_usage_errors_exit_two(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(act.main([str(self.binary), str(self.out), "nope"]), 2)
            self.assertEqual(act.main([str(self.binary), str(self.out), "hitch", "--control", "gate-off"]), 2)
            self.assertEqual(act.main([str(self.binary)]), 2)

    def test_a_crash_of_the_backend_is_an_invalid_run_with_a_summary(self):
        with mock.patch.object(act, "judge_hitch", side_effect=RuntimeError("boom")):
            code, summary = self.run_rig("hitch", {"runs": {"main": hitch_run()}})
        self.assert_verdict(code, summary, 3, "boom")


# --- (k) the registry, (l) the allowlist ------------------------------------------------------------------------------------------------------
KEYS_22 = {"activation-hitch": ("tools/f16_activation_gate.sh", "hitch", ["sync-cold"]),
           "activation-hitch@declared": ("tools/f16_activation_gate.sh", "hitch-declared", []),
           "activation-toggle-acceptance": ("tools/f16_activation_gate.sh", "toggle-acceptance", ["no-toggle"]),
           "activation-sequence@cold": ("tools/f16_activation_gate.sh", "sequence-cold", ["gate-off"]),
           "activation-sequence@declared": ("tools/f16_activation_gate.sh", "sequence-declared", []),
           "activation-matrix@overflow": ("tools/f16_activation_gate.sh", "matrix-overflow", []),
           "activation-matrix@apple9": ("tools/f16_activation_gate.sh", "matrix-apple9", []),
           "activation-matrix@rt": ("tools/f16_activation_gate.sh", "matrix-rt", []),
           "activation-matrix@csm": ("tools/f16_activation_gate.sh", "matrix-csm", []),
           "activation-matrix@temporal": ("tools/f16_activation_gate.sh", "matrix-temporal", []),
           "activation-matrix@atmosphere": ("tools/f16_activation_gate.sh", "matrix-atmosphere", []),
           "activation-matrix@async": ("tools/f16_activation_gate.sh", "matrix-async", []),
           "activation-matrix@transients": ("tools/f16_activation_gate.sh", "matrix-transients", []),
           "absence@exact": ("tools/f16_absence.sh", "structural-exact", []),
           "absence@f15-sun": ("tools/f16_absence.sh", "structural-f15-sun", []),
           "absence@f15-rt": ("tools/f16_absence.sh", "structural-f15-rt", []),
           "absence@allocation": ("tools/f16_absence.sh", "allocation", ["always-present"]),
           "absence@backdrop": ("tools/f16_absence.sh", "backdrop", []),
           "tiny-quad@memory": ("tools/f16_absence.sh", "tiny-quad-memory", [])}
KEYS_04_OF_22 = {"activation-sequence": ("tools/f16_activation_gate.sh", "sequence", []),
                 "absence": ("tools/f16_absence.sh", "structural", ["always-present"])}


class Registry(unittest.TestCase):
    def setUp(self):
        self.registry = f16_check.load_registry()

    def test_every_key_of_the_ticket_is_a_gated_script_key_of_owner_22(self):
        for name, (script, rig, controls) in {**KEYS_22, **KEYS_04_OF_22}.items():
            with self.subTest(key=name):
                spec = self.registry.keys[name]
                self.assertEqual((spec["kind"], spec["owner"], spec["gate"], spec["scene"], spec["gated"]), ("script", "22", None, None, True))
                self.assertEqual((spec["script"], spec["rig"], spec["controls"]), (script, rig, controls))
                self.assertIn(name, self.registry.activated)

    def test_plan_mode_lists_the_21_names_as_active(self):
        out = pathlib.Path(tempfile.mkdtemp(prefix="f16-activation-plan-"))
        self.addCleanup(shutil.rmtree, out, ignore_errors=True)
        argv = ["--out", str(out), "--binary", BIN]
        for name in (*KEYS_22, *KEYS_04_OF_22):
            argv += ["--only", name]
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = f16_check.main(argv)
        self.assertEqual(code, 0)
        lines = stdout.getvalue().splitlines()
        self.assertEqual(len(KEYS_22) + len(KEYS_04_OF_22), 21)
        for name in (*KEYS_22, *KEYS_04_OF_22):
            self.assertIn(f"# {name}: active (ticket 22, gate None)", lines)


class Allowlist(unittest.TestCase):
    def test_the_two_engine_lines_are_allowlisted(self):
        patterns = f16_collect.load_allowlist()
        for line in (GATE_LITERAL, ACTIVATION_LITERAL):
            self.assertTrue(any(p.search(line) for p in patterns), line)

    def test_a_near_miss_is_not_allowlisted(self):
        patterns = f16_collect.load_allowlist()
        self.assertFalse(any(p.search(GATE_LITERAL.replace("TRANSPARENCY-GATE", "TRANSPARENCY-GATEX")) for p in patterns))
        self.assertFalse(any(p.search("x " + ACTIVATION_LITERAL) for p in patterns))

    def test_f16_46_the_timeout_line_is_never_allowlisted(self):
        # The log scan reports every line no pattern allows (f16_collect.collect_metal): the timeout stays visible there too.
        patterns = f16_collect.load_allowlist()
        for line in (timeout_line(held=900, frame=1049, ended=False), timeout_line()):
            self.assertFalse(any(p.search(line) for p in patterns), line)
        self.assertTrue(any(p.search(toggle_log(149)[0]) for p in patterns))  # the toggle line is an [INFO] line


class FirstActivationEnd(unittest.TestCase):
    """Review 2 of WP EXCL: the one rule of the first activation's end, shared by the O7 twin and the run-time allocation check."""

    def test_the_end_is_the_last_consecutive_held_frame_plus_one_with_a_trace(self):
        end = act.first_activation_end
        self.assertEqual(end(149, 301, 2, [299, 449], list(range(149, 200)) + list(range(450, 700)), 720), (200, None))
        self.assertEqual(end(149, 0, 0, [], [], 720), (149, None))                        # nothing held from T1 on
        self.assertEqual(end(149, 5, 1, [], [100, 101], 720), (149, None))                # held only before T1
        self.assertEqual(end(149, 2, 1, [], [149, 150, 152], 720), (151, None))           # a later gap is another edit
        end_cut = end(149, 571, 0, [], list(range(149, 720)), 720)
        self.assertIsNone(end_cut[0])
        self.assertIn("flagged held to the last frame of the run (720 frames)", end_cut[1])
        self.assertEqual(end(149, 571, 0, [], list(range(149, 719)), None)[0], 719)       # frames unknown: no run-end check

    def test_without_a_trace_it_is_t1_plus_held_capped_before_the_next_flip(self):
        end = act.first_activation_end
        self.assertEqual(end(149, 157, 1, [299], None, 720), (306, None))                 # one edit applied: the total is the first's
        self.assertEqual(end(149, 301, 2, [299, 449], None, 720), (298, None))            # several: the next flip fires after the apply
        self.assertEqual(end(149, 0, 0, [299], None, 720), (149, None))
        cut = end(149, 571, 1, [], None, 720)
        self.assertIsNone(cut[0])
        self.assertIn("reach the last frame 719 of the run", cut[1])
        self.assertEqual(end(149, 571, 1, [], None, None), (720, None))

    def test_held_frame_list_reads_the_flags_and_refuses_what_it_cannot(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "trace.csv"
            path.write_text("kind,index,bench,flags,frameMs\nframe,0,1,0,1\nframe,1,1,32,1\nframe,2,1,36,1\nswitch,2,1,0,0\nframe,3,1,4,1\n")
            self.assertEqual(act.held_frame_list(path), [1, 2])
            self.assertIsNone(act.held_frame_list(pathlib.Path(tmp) / "missing.csv"))
            path.write_text("kind,index,bench,flags,frameMs\nswitch,2,1,0,0\n")
            self.assertIsNone(act.held_frame_list(path))                                  # no frame rows
            path.write_text("kind,index\nframe,1\n")
            self.assertIsNone(act.held_frame_list(path))                                  # no flags column


if __name__ == "__main__":
    unittest.main()
