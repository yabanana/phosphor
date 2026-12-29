#!/usr/bin/env python3
"""tools/overflow_check.py with a script in the place of the renderer (no GPU): what each run writes, prints and returns is a file."""
import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

TOOLS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import overflow_check as check  # noqa: E402
import pfm  # noqa: E402

GUIDE = "f15_lobe_guide_overflow_check"
IMAGES = [case for case in check.CASES if case != GUIDE]
RENDERER = """#!/bin/bash
here=$(dirname "$0"); run=normal
printf '%s\\n' "$@" > "$here/arguments"
while [ $# -gt 0 ]; do
  case $1 in --debug-meshlets-corrupt) run=overflow;; --capture-linear|--debug-lobe-guide-dump) file=$2;; esac
  shift
done
cp "$here/arguments" "$here/$run.arguments"
[ -f "$here/$run.data" ] && cp "$here/$run.data" "$file"
cat "$here/$run.log"
exit "$(cat "$here/$run.exit")"
"""


class OverflowCheck(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)
        self.out = self.root / "out"
        self.renderer = self.root / "phosphor"
        self.renderer.write_text(RENDERER)
        self.renderer.chmod(0o755)
        (self.root / "ps").write_text("")
        environment = {"F16_GPU_LOCK_FILE": str(self.root / "lock"), "F16_GPU_LOCK_PS_FILE": str(self.root / "ps")}
        patch = mock.patch.dict(os.environ, environment)
        patch.start()
        self.addCleanup(patch.stop)

    def prepare(self, run, data, code=None, draws=0, frames=None, extra=""):
        forced = run == "overflow"
        if data is None:
            (self.root / f"{run}.data").unlink(missing_ok=True)
        elif data.dtype == np.uint32:
            data.tofile(self.root / f"{run}.data")
        else:
            pfm.write(self.root / f"{run}.data", data.shape[1], data.shape[0], data.astype(np.float32).reshape(-1))
        (self.root / f"{run}.exit").write_text(str(int(forced) if code is None else code))
        (self.root / f"{run}.log").write_text(
            f"PIPELINES hits 9 | fallbacks 0 (draws {draws}) | x\n{extra}"
            f"MESHLET path mesh | overflow frames {(64 if forced else 0) if frames is None else frames} | history resets 0\n")

    def judge(self, case, *scenario):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            code = check.main([case, str(self.renderer), str(self.out), *scenario])
        return code, printed.getvalue()

    def image(self):
        return np.random.default_rng(1).uniform(0.1, 2.0, (36, 64, 3)).astype(np.float32)

    def prepare_images(self, difference=0.0):
        image = self.image()
        self.prepare("normal", image)
        self.prepare("overflow", image + np.float32(difference))

    def prepare_guides(self, change=lambda guide: None):
        line = "LOBE-GUIDE check frame 63 | pixels 9 extended 1 base 8 unverified 0 | PASS\n"
        guide = np.full((50, check.GUIDE_WORDS), 0x10001000, np.uint32)
        self.prepare("normal", guide, extra=line)
        change(guide)
        self.prepare("overflow", guide, extra=line)

    def test_equal_frames_pass(self):
        for case in check.CASES:
            with self.subTest(case=case):
                (self.prepare_guides if case == GUIDE else self.prepare_images)()
                code, text = self.judge(case)
                self.assertEqual((code, text.splitlines()[-1]), (0, "PASS"), text)
                self.assertRegex(text, rf"(?m)^{case}: PASS .*draws=0,0$")
                normal, overflow = ((self.root / f"{run}.arguments").read_text().split() for run in ("normal", "overflow"))
                self.assertEqual([word for word in overflow if not word.startswith(str(self.out))],
                                 [word for word in normal if not word.startswith(str(self.out))] + check.FORCED)

    def test_the_extra_options_go_to_both_runs(self):
        self.prepare_images()
        with mock.patch.dict(os.environ, EXTRA_ARGS="--force-family apple9"):
            self.assertEqual(self.judge(IMAGES[0])[0], 0)
        for run in ("normal", "overflow"):
            self.assertIn("--force-family\napple9\n", (self.root / f"{run}.arguments").read_text())

    def test_the_extra_options_win_over_the_case(self):
        """The renderer takes the last value of an option."""
        self.prepare_images()
        with mock.patch.dict(os.environ, EXTRA_ARGS="--reflections ssr"):
            self.assertEqual(self.judge("f16_overflow_environment_check")[0], 0)
        for run in ("normal", "overflow"):
            words = (self.root / f"{run}.arguments").read_text().split()
            self.assertEqual([words[k + 1] for k, word in enumerate(words) if word == "--reflections"][-1], "ssr")

    def test_the_limit_is_two_thousandths(self):
        for case in IMAGES:
            for sign in (1, -1):
                with self.subTest(case=case, sign=sign):
                    self.prepare_images(sign * 0.00199)
                    self.assertEqual(self.judge(case)[0], 0)
                    self.prepare_images(sign * 0.00201)
                    code, text = self.judge(case)
                    self.assertEqual((code, text.splitlines()[-1]), (1, "FAIL"), text)

    def test_a_local_difference_is_seen(self):
        """A region of the case fails while the mean of the frame passes."""
        regions = [("f13_overflow_emission_check", 28, 28), ("f13_overflow_emission_check", 28, 36), ("f15_transport_overflow_check", 18, 32),
                   ("f15_subsurface_overflow_check", 3, 3), ("f16_overflow_environment_check", 3, 3)]
        for case, y, x in regions:
            with self.subTest(case=case, x=x):
                image = np.zeros((36, 64, 3), np.float32) if (y, x) == (3, 3) else self.image()
                image[y, x] = 1.0
                self.prepare("normal", image)
                image[y, x] += 0.5
                self.prepare("overflow", image)
                code, text = self.judge(case)
                self.assertEqual(code, 1, text)

    def test_a_nan_in_both_images_fails(self):
        for case in IMAGES:
            with self.subTest(case=case):
                image = self.image()
                image[2, 3, 1] = np.nan
                self.prepare("normal", image)
                self.prepare("overflow", image)
                code, text = self.judge(case)
                self.assertEqual((code, text.splitlines()[-1]), (1, "FAIL"), text)

    def test_a_run_that_gives_no_result_is_not_compared_with_an_old_file(self):
        faults = {"a crash at start": dict(data=None, code=134), "an error before the capture": dict(data=None),
                  "no fallback frame": dict(frames=0), "a wrong exit": dict(code=0), "a signal": dict(code=139)}
        for case in check.CASES:
            for name, fault in faults.items():
                for run in ("normal", "overflow"):
                    if run == "normal" and name in ("no fallback frame", "a wrong exit"):
                        continue
                    with self.subTest(case=case, fault=name, run=run):
                        (self.prepare_guides if case == GUIDE else self.prepare_images)()
                        self.assertEqual(self.judge(case)[0], 0)
                        self.prepare(run, **{"data": self.image(), **fault})
                        code, text = self.judge(case)
                        self.assertEqual(code, 4, text)
                        self.assertNotIn("PASS", text.splitlines()[-1])

    def test_a_normal_run_that_overflows_is_not_a_reference(self):
        self.prepare_images()
        self.prepare("normal", self.image(), frames=64)
        self.assertEqual(self.judge(IMAGES[0])[0], 4)

    def test_fallback_draws_fail(self):
        for run in ("normal", "overflow"):
            with self.subTest(run=run):
                self.prepare_images()
                self.prepare(run, self.image(), draws=3)
                code, text = self.judge(IMAGES[0])
                self.assertEqual((code, "draws=0,0" in text), (1, False), text)

    def test_images_of_different_size_or_without_covered_pixels_fail(self):
        self.prepare("normal", np.zeros((36, 64, 3)))
        self.prepare("overflow", np.zeros((36, 64, 3)))
        with self.assertWarns(RuntimeWarning):
            self.assertEqual(self.judge("f15_subsurface_overflow_check")[0], 1)
        self.prepare("overflow", np.zeros((36, 32, 3)))
        with self.assertRaises(ValueError):
            self.judge("f15_subsurface_overflow_check")

    def test_guide_words(self):
        def direction(word, step):
            def change(guide):
                guide[:, word] = (guide[:, word] & 0xFFFF0000) | ((guide[:, word] + step) & 0xFFFF)
            return change

        def other(guide):
            guide[7, 0] ^= 1
        # 350 steps turn this direction by 0.93 degrees, 400 by 1.07
        for change, expected in ((direction(4, 350), 0), (direction(8, 350), 0), (direction(4, 400), 1), (direction(5, 1), 1), (other, 1)):
            self.prepare_guides(change)
            code, text = self.judge(GUIDE)
            self.assertEqual(code, expected, text)

    def test_the_guide_check_of_the_renderer_must_pass(self):
        for line in ("", "LOBE-GUIDE check frame 63 | FAIL (snapshot pass did not run)\n",
                     "LOBE-GUIDE check frame 62 | x | PASS\nLOBE-GUIDE check frame 63 | x | FAIL 3 mismatches\n"):
            for run in ("normal", "overflow"):
                with self.subTest(line=line, run=run):
                    self.prepare_guides()
                    self.prepare(run, np.fromfile(self.root / "normal.data", np.uint32), extra=line)
                    self.assertEqual(self.judge(GUIDE)[0], 1)

    def test_each_case_draws_its_fixture(self):
        fixtures = {
            ("f13_overflow_emission_check",): "--reflection-scene rough-emitter --rt on --shadows rt --lighting brute --gi ddgi --reflections ssr",
            ("f15_transport_overflow_check",): "--material-scenario specular-grid-env --rt off --reflections ssr",
            ("f15_subsurface_overflow_check",): "--material-scenario subsurface-volumetric-sun --rt off --reflections off",
            ("f16_overflow_environment_check",): "--material-scenario roughness-extremes --rt off --reflections off",
            ("f16_overflow_environment_check", "roughness-extremes-sun"): "--material-scenario roughness-extremes-sun",
            (GUIDE,): "--material-scenario specular-grid-sun --rt off --reflections ssr"}
        for arguments, options in fixtures.items():
            with self.subTest(arguments=arguments):
                (self.prepare_guides if arguments[0] == GUIDE else self.prepare_images)()
                self.assertEqual(self.judge(*arguments)[0], 0)
                words = (self.root / "overflow.arguments").read_text().split()
                self.assertIn("--pipeline-sync", words)  # no frame is drawn with a stand-in pipeline
                for name, value in zip(options.split()[::2], options.split()[1::2]):
                    self.assertEqual(words[words.index(name) + 1], value)
        with self.assertRaises(SystemExit) as usage:
            self.judge("f13_overflow_emission_check", "roughness-extremes")
        self.assertEqual(usage.exception.code, 2)
        self.renderer.chmod(0o644)
        with self.assertRaises(SystemExit) as usage:
            self.judge("f13_overflow_emission_check")
        self.assertEqual(usage.exception.code, 2)

    def test_the_recorded_battery_steps_name_the_cases(self):
        steps = json.loads((TOOLS / "f16_battery" / "46c.json").read_text())["steps"]
        text = json.dumps(steps)
        for case in check.CASES:
            self.assertIn(f"{case}.sh", text)
            self.assertIn("overflow_check.py", (TOOLS / f"{case}.sh").read_text())


if __name__ == "__main__":
    unittest.main()
