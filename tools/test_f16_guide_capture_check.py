#!/usr/bin/env python3
"""F16 ticket 38a: tests of tools/f16_guide_capture_check.py (stdlib only).  A `fake-renderer` shell script appends its argv and the value
of PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE to a calls file, then serves the canned PFM, `.bin.surfaces` readback, report, log and exit code of the
run named by the basename of its `--capture-linear` path; the backend's `main` runs in process on an 8x4 fixture.  No GPU process, no lock,
no wrapper through zsh."""
import contextlib
import io
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from array import array
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f16_check  # noqa: E402
import f16_guide_capture_check as backend  # noqa: E402

ORIGINAL_FIXTURE = backend.FIXTURE  # before any patch of the cases below

# The fixture of the ticket, in its order, typed here (the backend's own constant must equal it).
FIXTURE = ("--scene procedural --bench 2 --material-scenario specular-grid-sun --render-path visibility --geometry-path mesh --rt off "
           "--shadows off --lighting legacy --gi off --reflections ssr --ao off --lighting-denoise custom --lighting-seed 1 --post "
           "--upscaler native --resolution 640x360 --frames 64 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing "
           "--pipeline-sync")
ARM_LINES = {
    "meshlet": FIXTURE,
    "overflow": FIXTURE + " --debug-meshlets 1 --debug-meshlets-corrupt count",
    "apple9": FIXTURE + " --force-family apple9",
    "rt": FIXTURE.replace("--rt off --shadows off --lighting legacy", "--rt on --shadows rt --lighting restir"),
    "async": FIXTURE + " --debug-async-compute",
    "transients": FIXTURE + " --debug-graph-transients",
}
SIGNALS = ["guide-albedo", "guide-normal", "guide-material", "guide-emission", "resolve-normal"]
RIG_RUNS = {
    "meshlet": [("meshlet", s) for s in SIGNALS],
    "overflow": [("meshlet", "guide-albedo")] + [("overflow", s) for s in SIGNALS],
    "apple9": [("meshlet", "guide-albedo"), ("apple9", "guide-albedo")],
    "rt": [("rt", "guide-albedo")],
    "async": [("async", "guide-albedo")],
    "transients": [("transients", "guide-albedo")],
}
CONTROL_RUNS = [("overflow", "guide-albedo"), ("overflow", "guide-normal"), ("overflow", "guide-material")]

W, H = 8, 4
RECORD = 24
PIPELINES = "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2\n"
LOBE_PASS = "LOBE-GUIDE check frame 63 | pixels 30 extended 0 base 30 unverified 0 | PASS\n"
OVERFLOW_SUMMARY = "MESHLETS checks 64 | failures 64 | FAIL\n"

FAKE_RENDERER = """#!/bin/sh
here="$(dirname "$0")"
{ printf '%s\\n' "$@"; printf 'DIAGNOSTIC=%s\\n' "${PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE-unset}"; printf '===\\n'; } >> "$here/calls.txt"
previous=""
pfm=""
dump=""
report=""
for argument in "$@"; do
    case "$previous" in
        --capture-linear) pfm="$argument" ;;
        --debug-lobe-guide-dump) dump="$argument" ;;
        --report) report="$argument" ;;
    esac
    previous="$argument"
done
run="$(basename "$pfm" .pfm)"
canned="$here/canned/$run"
[ -f "$canned/capture.pfm" ] && cp "$canned/capture.pfm" "$pfm"
[ -f "$canned/surfaces" ] && cp "$canned/surfaces" "$dump.surfaces"
[ -f "$canned/report.json" ] && cp "$canned/report.json" "$report"
cat "$canned/log.txt"
exit "$(cat "$canned/exit.txt")"
"""


# --- the test's own data (independent of the backend's functions) ------------------------------------------------------------------

def f32_bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def bits_f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def make_words(invalid=(0, 31), slots=None):
    """W*H records: valid ones carry distinct non-zero fields, the `invalid` pixels are all zero except junk in the field words."""
    words = array("I", [0] * (W * H * RECORD))
    for i in range(W * H):
        base = i * RECORD
        if i in invalid:
            words[base + 12] = f32_bits(0.5)  # junk in an invalid record: the capture must still write zero
            continue
        words[base + 7] = f32_bits(0.25 + i / 100)
        words[base + 8:base + 11] = array("I", [f32_bits(0.1 + i / 200), f32_bits(0.2), f32_bits(0.9)])
        words[base + 11] = f32_bits(0.5 + i / 400)
        words[base + 12:base + 15] = array("I", [f32_bits(0.3 + i / 100), f32_bits(0.4), f32_bits(0.6)])
        words[base + 19] = (slots or {}).get(i, 1)
        words[base + 21] = 1
        words[base + 22] = f32_bits(0.75)
        words[base + 23] = 0x60050100 + (i % 3)
    return words


def expected(signal, words, i):
    base = i * RECORD
    if words[base + 21] == 0:
        return (0, 0, 0)
    if signal == "guide-albedo":
        return tuple(words[base + 12:base + 15])
    if signal in ("guide-normal", "resolve-normal"):
        return tuple(words[base + 8:base + 11])
    if signal == "guide-material":
        return (words[base + 7], words[base + 11], words[base + 22])
    word = words[base + 23]
    return tuple(f32_bits(((word >> (9 * c)) & 0x1FF) * 2.0 ** ((word >> 27) - 21)) for c in range(3))


def capture_bits(signal, words):
    """Top row first, as the engine's pixels are indexed."""
    out = []
    for i in range(W * H):
        out.extend(expected(signal, words, i))
    return out


def pfm_bytes(bits, width=W, height=H):
    header = f"PF\n{width} {height}\n-1.0\n".encode()
    rows = [bits[y * width * 3:(y + 1) * width * 3] for y in range(height)]
    body = array("I")
    for row in reversed(rows):  # the file stores the bottom row first
        body.extend(row)
    return header + body.tobytes()


class GuideCaptureCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-guide-capture-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.renderer = self.tmp / "fake-renderer"
        self.renderer.write_text(FAKE_RENDERER)
        os.chmod(self.renderer, 0o755)
        self.ps = self.tmp / "ps.txt"
        self.ps.write_text("")
        for patch in (mock.patch.dict(os.environ, {"F16_GPU_LOCK_PS_FILE": str(self.ps)}),
                      mock.patch.object(backend, "FIXTURE", FIXTURE.replace("640x360", f"{W}x{H}"))):
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop("PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE", None)
        self.outdir = self.tmp / "out"
        self.words = make_words()
        for arm, signal in {run for runs in RIG_RUNS.values() for run in runs}:
            self.canned(arm, signal)

    # --- canned renderer outputs --------------------------------------------------------------------------------------------

    def canned(self, arm, signal, words=None, capture=None, log=None, exit_code=None, report=None, pfm=None):
        words = self.words if words is None else words
        folder = self.tmp / "canned" / f"{arm}-{signal}"
        folder.mkdir(parents=True, exist_ok=True)
        bits = capture_bits(signal, words) if capture is None else capture
        (folder / "capture.pfm").write_bytes(pfm_bytes(bits) if pfm is None else pfm)
        (folder / "surfaces").write_bytes(words.tobytes())
        overflow = arm == "overflow"
        (folder / "log.txt").write_text(log if log is not None else
                                        (OVERFLOW_SUMMARY if overflow else "") + LOBE_PASS + PIPELINES + f"EXIT {1 if overflow else 0}\n")
        (folder / "exit.txt").write_text(str(exit_code if exit_code is not None else (1 if overflow else 0)))
        (folder / "report.json").write_text(json.dumps(report if report is not None else {
            "gpu_allocations": 0, "hardware": {"effective_capabilities": "apple9"}, "meshlets": {"overflow_frames": 64}}))

    def run_main(self, rig, control=None, patched_run=None, binary=None):
        argv = [str(binary or self.renderer), str(self.outdir), rig] + (["--control", control] if control else [])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            if patched_run is None:
                code = backend.main(argv)
            else:
                with mock.patch.object(backend.subprocess, "run", patched_run):
                    code = backend.main(argv)
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code

    def summary(self):
        return json.loads((self.outdir / "summary.json").read_text())

    def assert_verdict(self, code, expected_code):
        self.assertEqual(code, expected_code, self.stdout + self.stderr)
        self.assertEqual(self.summary()["exit"], expected_code)

    def calls(self):
        blocks = [b for b in (self.tmp / "calls.txt").read_text().split("===\n") if b]
        return [(b.splitlines()[:-1], b.splitlines()[-1].split("=", 1)[1]) for b in blocks]

    def fresh(self):
        shutil.rmtree(self.outdir, ignore_errors=True)
        (self.tmp / "calls.txt").unlink(missing_ok=True)

    # --- literals of the ticket and of R18 ----------------------------------------------------------------------------------

    def literal(self, arm, signal, width=640, height=360):
        run = f"{arm}-{signal}"
        out = self.outdir
        line = ARM_LINES[arm].replace("640x360", f"{width}x{height}")
        return [str(self.renderer)] + line.split() + [
            "--capture-linear", f"{out}/{run}.pfm", "--capture-linear-frame", "63", "--capture-linear-signal", signal,
            "--debug-lobe-guide", "64", "--debug-lobe-guide-dump", f"{out}/{run}.bin", "--report", f"{out}/{run}.json"]

    def test_the_unpatched_fixture_is_the_ticket_text(self):
        self.assertEqual(ORIGINAL_FIXTURE, FIXTURE)
        with mock.patch.object(backend, "FIXTURE", ORIGINAL_FIXTURE):
            self.assertEqual(backend.fixture_extent(), (640, 360))
            for rig, runs in RIG_RUNS.items():
                for arm, signal in runs:
                    with self.subTest(rig=rig, run=f"{arm}-{signal}"):
                        self.assertEqual(backend.build_command(self.renderer, self.outdir, arm, signal), self.literal(arm, signal))
            for arm, signal in CONTROL_RUNS:
                self.assertEqual(backend.build_command(self.renderer, self.outdir, arm, signal), self.literal(arm, signal))
        self.assertEqual(backend.RUNS, {rig: [tuple(r) for r in runs] for rig, runs in RIG_RUNS.items()})

    # --- pure functions -------------------------------------------------------------------------------------------------------

    def test_unpack_emission_literals(self):
        self.assertEqual([backend.unpack_emission(0x60050100, c) for c in range(3)], [0.5, 0.25, 0.001953125])
        self.assertEqual([backend.unpack_emission(0xFFFFFFFF, c) for c in range(3)], [523264.0] * 3)
        self.assertEqual([backend.unpack_emission(0x00000001, c) for c in range(3)], [4.76837158203125e-07, 0.0, 0.0])
        self.assertEqual([backend.unpack_emission(0, c) for c in range(3)], [0.0] * 3)

    def compare(self, signal, words, bits):
        return backend.compare(signal, array("I", bits), words, W, H)

    def test_comparison_on_a_tiny_image(self):
        for signal in backend.GUIDE_SIGNALS:
            with self.subTest(signal=signal):
                result = self.compare(signal, self.words, capture_bits(signal, self.words))
                self.assertEqual((result["mismatches"], result["valid"]), (0, W * H - 2))
                self.assertGreater(result["nonzero"], 0)
                flipped = capture_bits(signal, self.words)
                flipped[3 * 5] ^= 1  # the lowest bit of the first channel of pixel 5
                result = self.compare(signal, self.words, flipped)
                self.assertEqual(result["mismatches"], 1)
                self.assertEqual(result["first_mismatches"][0][:2], [5, 0])
        bits = capture_bits("guide-albedo", self.words)
        bits[0] = f32_bits(0.5)  # pixel 0 is an invalid record: it must capture as zero, not as its junk field
        self.assertEqual(self.compare("guide-albedo", self.words, bits)["mismatches"], 1)
        bits = capture_bits("guide-albedo", self.words)
        bits[0] = 0x80000000  # -0.0 against +0.0 differs bit for bit
        self.assertEqual(self.compare("guide-albedo", self.words, bits)["mismatches"], 1)

    def test_emission_goes_through_the_unpack(self):
        words = make_words()
        words[5 * RECORD + 23] = 0x60050100
        bits = capture_bits("guide-emission", words)
        self.assertEqual(bits[15:18], [f32_bits(0.5), f32_bits(0.25), f32_bits(0.001953125)])
        self.assertEqual(self.compare("guide-emission", words, bits)["mismatches"], 0)

    def test_the_silhouette_band(self):
        words = array("I", [0] * (5 * 5 * RECORD))
        for y in (1, 2, 3):
            for x in (1, 2, 3):
                words[(y * 5 + x) * RECORD + 21] = 1
                words[(y * 5 + x) * RECORD + 19] = 1
        band = backend.silhouette_band(words, 5, 5)
        self.assertEqual(band, {(1, 1), (2, 1), (3, 1), (1, 2), (3, 2), (1, 3), (2, 3), (3, 3)})
        other = array("I", words)
        other[(2 * 5 + 3) * RECORD + 19] = 2  # another instance on the right: its neighbours join the band
        self.assertEqual(backend.silhouette_band(other, 5, 5), band | {(2, 2)})
        full = array("I", [0] * (5 * 5 * RECORD))
        for i in range(25):
            full[i * RECORD + 21] = 1
            full[i * RECORD + 19] = 1
        self.assertEqual(backend.silhouette_band(full, 5, 5), set())  # neighbours outside the image do not count

    def test_the_resolve_bound(self):
        words = array("I", [0] * (5 * 5 * RECORD))
        for i in range(25):
            words[i * RECORD + 21] = 1
            words[i * RECORD + 19] = 1
        guide = array("I", [f32_bits(v) for _ in range(25) for v in (0.0, 0.0, 1.0)])
        resolve = array("I", guide)
        resolve[(2 * 5 + 2) * 3 + 2] = f32_bits(1.0 + 2.0 ** -10)
        error, compared, band = backend.resolve_normal_error(guide, resolve, words, 5, 5)
        self.assertEqual((error, compared, band), (2.0 ** -10, 25, 0))
        self.assertLessEqual(error, backend.RESOLVE_NORMAL_BOUND)
        resolve[(2 * 5 + 2) * 3 + 2] = f32_bits(1.0 + 2.0 ** -10 + 2.0 ** -20)
        error, _, _ = backend.resolve_normal_error(guide, resolve, words, 5, 5)
        self.assertGreater(error, backend.RESOLVE_NORMAL_BOUND)
        # A difference inside the band does not count.
        words[0 * RECORD + 21] = 0
        resolve = array("I", guide)
        resolve[1 * 3 + 2] = f32_bits(2.0)  # pixel (1, 0) neighbours the invalid pixel (0, 0): in the band
        error, compared, band = backend.resolve_normal_error(guide, resolve, words, 5, 5)
        self.assertEqual(error, 0.0)
        self.assertEqual(compared, 24 - band)

    def test_the_pfm_reader(self):
        bits = capture_bits("guide-albedo", self.words)
        self.assertEqual(list(backend.capture_words(pfm_bytes(bits), W, H)), bits)
        for bad in (pfm_bytes(bits)[:-4], pfm_bytes(bits) + b"\0", pfm_bytes(bits, W, H).replace(b"-1.0", b"1.0")):
            with self.assertRaises(ValueError):
                backend.capture_words(bad, W, H)

    # --- verdicts on the fake renderer ----------------------------------------------------------------------------------------

    def test_every_rig_is_met_with_the_recorded_argv(self):
        for rig, runs in RIG_RUNS.items():
            with self.subTest(rig=rig):
                self.fresh()
                self.assert_verdict(self.run_main(rig), 0)
                # argv[0] (the binary) is not part of the shell's "$@"
                self.assertEqual([argv for argv, _ in self.calls()], [self.literal(a, s, W, H)[1:] for a, s in runs])
                self.assertEqual({diag for _, diag in self.calls()}, {"unset"})
                summary = self.summary()
                self.assertEqual([r["name"] for r in summary["runs"]], [f"{a}-{s}" for a, s in runs])
                self.assertEqual(summary["rig"], rig)
                self.assertIsNone(summary["control"])
                self.assertEqual(summary["reason"], "")
                for record in summary["runs"]:
                    self.assertEqual((record["problems"], record["gpu_allocations"], record["valid"]), ([], 0, W * H - 2))
                    self.assertEqual(record["mismatches"], None if record["name"].endswith("resolve-normal") else 0)
        self.fresh()
        self.run_main("meshlet")
        self.assertIsNotNone(self.summary()["resolve_normal"])
        self.fresh()
        self.run_main("apple9")
        self.assertEqual(self.summary()["apple9"], {"pfm_identical": True, "word_mismatches": 0})

    def test_a_flipped_capture_bit_is_a_failed_gate(self):
        bits = capture_bits("guide-material", self.words)
        bits[3 * 9 + 1] ^= 1
        self.canned("meshlet", "guide-material", capture=bits)
        self.assert_verdict(self.run_main("meshlet"), 1)
        record = next(r for r in self.summary()["runs"] if r["name"] == "meshlet-guide-material")
        self.assertEqual(record["mismatches"], 1)
        self.assertEqual(record["first_mismatches"][0][:2], [1, 1])

    def test_a_resolve_normal_beyond_the_bound_is_a_failed_gate(self):
        bits = capture_bits("guide-normal", self.words)
        index = 3 * 11 + 2  # pixel (3, 1), the z channel: not in the band of this image (the invalid pixels are the corners)
        self.assertNotIn((3, 1), backend.silhouette_band(self.words, W, H))
        bits[index] = f32_bits(bits_f32(bits[index]) + 2.0 ** -10 + 2.0 ** -20)
        self.canned("meshlet", "resolve-normal", capture=bits)
        self.assert_verdict(self.run_main("meshlet"), 1)
        self.assertGreater(self.summary()["resolve_normal"]["max_abs_error"], 2.0 ** -10)

    def test_invalid_runs(self):
        cases = {
            "lobe frame 62": LOBE_PASS.replace("frame 63", "frame 62") + PIPELINES + "EXIT 0\n",
            "two lobe lines": LOBE_PASS + LOBE_PASS + PIPELINES + "EXIT 0\n",
            "no lobe line": PIPELINES + "EXIT 0\n",
            "lobe fail": LOBE_PASS.replace("| PASS", "| FAIL") + PIPELINES + "EXIT 0\n",
            "exit missing": LOBE_PASS + PIPELINES,
            "exit disagrees": LOBE_PASS + PIPELINES + "EXIT 1\n",
            "fallback draws": LOBE_PASS + "PIPELINES requests 120 | hits 118 | fallbacks 3 (draws 2) | compiled 2\n" + "EXIT 0\n",
            "no pipelines line": LOBE_PASS + "EXIT 0\n",
        }
        for name, log in cases.items():
            with self.subTest(case=name):
                self.fresh()
                self.canned("meshlet", "guide-albedo", log=log)
                self.assert_verdict(self.run_main("meshlet"), 3)
                self.assertEqual(len(self.calls()), 1)  # the rig stops at the first invalid run
        self.canned("meshlet", "guide-albedo")

    def test_a_signal_a_timeout_and_a_non_zero_exit_are_invalid(self):
        real = subprocess.run

        def killed(*args, **kwargs):
            done = real(*args, **kwargs)  # the fake renderer really runs; only its status is replaced by a signal
            return subprocess.CompletedProcess(done.args, -6)

        def hung(*args, **kwargs):
            raise subprocess.TimeoutExpired(args[0], 120)
        self.assert_verdict(self.run_main("meshlet", patched_run=killed), 3)
        self.assertEqual(self.summary()["runs"][0]["returncode"], -6)
        self.fresh()
        self.assert_verdict(self.run_main("meshlet", patched_run=hung), 3)
        self.assertIsNone(self.summary()["runs"][0]["returncode"])
        self.fresh()
        self.canned("meshlet", "guide-albedo", log=LOBE_PASS + PIPELINES + "EXIT 1\n", exit_code=1)
        self.assert_verdict(self.run_main("meshlet"), 3)

    def test_no_report_is_invalid(self):
        (self.tmp / "canned" / "meshlet-guide-albedo" / "report.json").unlink()
        self.assert_verdict(self.run_main("meshlet"), 3)

    def test_a_busy_gpu_is_invalid_and_starts_nothing(self):
        self.ps.write_text("999 1 phosphor\n")
        self.assert_verdict(self.run_main("meshlet"), 3)
        self.assertFalse((self.tmp / "calls.txt").exists())
        self.assertIn("another GPU process", self.summary()["reason"])

    def test_a_malformed_readback_is_invalid(self):
        self.canned("meshlet", "guide-albedo", pfm=pfm_bytes(capture_bits("guide-albedo", self.words))[:len(f"PF\n{W} {H}\n-1.0\n")])
        self.assert_verdict(self.run_main("meshlet"), 3)
        self.fresh()
        self.canned("meshlet", "guide-albedo")
        (self.tmp / "canned" / "meshlet-guide-albedo" / "surfaces").write_bytes(self.words.tobytes()[:-96])
        self.assert_verdict(self.run_main("meshlet"), 3)
        self.fresh()
        empty = make_words(invalid=range(W * H))
        self.canned("meshlet", "guide-albedo", words=empty)
        self.assert_verdict(self.run_main("meshlet"), 3)  # no valid record

    def test_overflow_with_different_valid_counts_is_a_failed_gate(self):
        fewer = make_words(invalid=(0, 31, 17))
        self.canned("overflow", "guide-normal", words=fewer)
        self.canned("overflow", "resolve-normal", words=fewer)
        self.assert_verdict(self.run_main("overflow"), 1)
        self.assertEqual(self.summary()["valid_counts"]["overflow-guide-normal"], W * H - 3)
        self.assertIn("valid records", self.summary()["reason"])

    def test_overflow_not_forced_is_invalid(self):
        self.canned("overflow", "guide-albedo", report={"gpu_allocations": 0, "meshlets": {"overflow_frames": 0}})
        self.assert_verdict(self.run_main("overflow"), 3)

    def test_apple9(self):
        self.canned("apple9", "guide-albedo", report={"gpu_allocations": 0, "hardware": {"effective_capabilities": "apple10"}})
        self.assert_verdict(self.run_main("apple9"), 3)
        self.fresh()
        self.canned("apple9", "guide-albedo", report={"gpu_allocations": 0, "hardware": {"effective_capabilities": "Apple9"}})
        self.assert_verdict(self.run_main("apple9"), 0)
        # A PFM byte that differs from the native one.
        self.fresh()
        bits = capture_bits("guide-albedo", self.words)
        bits[3 * 4] ^= 1
        self.canned("apple9", "guide-albedo", capture=bits)
        self.assert_verdict(self.run_main("apple9"), 1)
        self.assertEqual(self.summary()["apple9"]["pfm_identical"], False)
        # Different guide words (the capture follows them: only the identity rules fail).
        self.fresh()
        other = make_words()
        other[4 * RECORD + 12] ^= 1
        self.canned("apple9", "guide-albedo", words=other)
        self.assert_verdict(self.run_main("apple9"), 1)
        self.assertEqual(self.summary()["apple9"]["word_mismatches"], 1)

    def test_the_control(self):
        for run in CONTROL_RUNS:
            self.canned(*run, capture=[0] * (W * H * 3))
        self.assert_verdict(self.run_main("overflow", control="pre-pack"), 1)
        self.assertEqual({diag for _, diag in self.calls()}, {"pre-pack"})
        self.assertEqual([argv for argv, _ in self.calls()], [self.literal(a, s, W, H)[1:] for a, s in CONTROL_RUNS])
        self.assertTrue(all(f >= 0.01 for f in self.summary()["control_fractions"].values()))
        self.assertEqual(self.summary()["control"], "pre-pack")
        self.fresh()
        for run in CONTROL_RUNS:
            self.canned(*run)
        self.assert_verdict(self.run_main("overflow", control="pre-pack"), 0)
        self.assertIn("did not discriminate", self.summary()["reason"])

    def test_the_diagnostic_variable_never_leaks_into_a_gate_run(self):
        with mock.patch.dict(os.environ, {"PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE": "pre-pack"}):
            self.assert_verdict(self.run_main("overflow"), 0)
            self.assertEqual({diag for _, diag in self.calls()}, {"unset"})
            self.fresh()
            for run in CONTROL_RUNS:
                self.canned(*run, capture=[0] * (W * H * 3))
            self.assert_verdict(self.run_main("overflow", control="pre-pack"), 1)
            self.assertEqual({diag for _, diag in self.calls()}, {"pre-pack"})

    def test_a_crash_is_an_invalid_run_never_a_failed_gate(self):
        for error in (PermissionError("denied"), OSError("broken")):
            def broken(*args, **kwargs):
                raise error
            with self.subTest(error=type(error).__name__, control=False):
                self.fresh()
                self.assert_verdict(self.run_main("meshlet", patched_run=broken), 3)
                self.assertIn(type(error).__name__, self.summary()["reason"])
                self.assertIn("invalid run", self.stderr)
                self.assertNotIn("Traceback", self.stderr)
            with self.subTest(error=type(error).__name__, control=True):
                self.fresh()
                self.assert_verdict(self.run_main("overflow", control="pre-pack", patched_run=broken), 3)
                self.assertNotIn("Traceback", self.stderr)

    # --- usage ----------------------------------------------------------------------------------------------------------------

    def test_usage_errors_exit_2_without_a_run(self):
        self.assertEqual(self.run_main("nonsense"), 2)
        self.assertEqual(self.run_main("meshlet", control="pre-pack"), 2)
        self.assertEqual(self.run_main("overflow", control="other"), 2)
        self.assertEqual(self.run_main("meshlet", binary=self.tmp / "missing"), 2)
        self.assertFalse((self.tmp / "calls.txt").exists())
        self.assertFalse((self.outdir / "summary.json").exists())

    # --- the wrapper and the registry (static) --------------------------------------------------------------------------------

    def test_wrapper_text(self):
        text = (REPO / "tools" / "f16_guide_capture_check.sh").read_text()
        self.assertTrue(text.startswith("#!/bin/zsh"))
        self.assertIn('exec python3 -I "${0:A:h}/f16_guide_capture_check.py" "$@"', text)

    def test_registry_names_the_six_keys(self):
        registry = f16_check.load_registry()
        expected = {"guide-capture": "meshlet", "guide-capture@overflow": "overflow", "guide-capture@apple9": "apple9",
                    "guide-capture@rt": "rt", "guide-capture@async": "async", "guide-capture@transients": "transients"}
        ours = {name for name, spec in registry.keys.items() if spec["owner"] == "38a"}
        self.assertEqual(ours, set(expected))
        for name, rig in expected.items():
            spec = registry.keys[name]
            self.assertIn(name, registry.activated)
            self.assertEqual((spec["rig"], spec["kind"], spec["script"]), (rig, "script", "tools/f16_guide_capture_check.sh"))
            self.assertEqual(spec["controls"], ["pre-pack"] if name == "guide-capture@overflow" else [])
            self.assertFalse([v for v in spec.values() if isinstance(v, (int, float)) and not isinstance(v, bool)])


if __name__ == "__main__":
    unittest.main()
