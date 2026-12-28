#!/usr/bin/env python3
"""Tests of tools/particle_run.py on written logs and stub programs: the PARTICLES lines, the runs that are no evidence, the renderer process
and the CLI."""
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gpu_lock  # noqa: E402
import particle_run  # noqa: E402
from capture_run import InvalidRun  # noqa: E402

FIELDS = "count ok (alive 3) | order ok | drops ok | state ok"
CHECK = f"PARTICLES frame 119 step 120 | {FIELDS} | sort ok (slices 3, control 2) | PASS"
SUMMARY = "PARTICLES checks 1 | failures 0 | PASS"
PIPELINES = "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2"
FALLBACKS = "PIPELINES requests 120 | hits 118 | fallbacks 1 (draws 8) | compiled 2"
LATE = ("phosphor", "--warmup", "64", "--debug-particles", "1")


def run_of(*lines, returncode=0, exit_line="EXIT 0", report=None, command=LATE):
    return particle_run.Run(returncode, "\n".join([*lines, exit_line]) + "\n", {} if report is None else report, command)


class CheckLines(unittest.TestCase):
    def test_a_line_gives_its_fields_its_sort_and_the_skipped_particles(self):
        checks, summaries, malformed = particle_run.parse_particles(
            f"other\n{CHECK}\nPARTICLES frame 5 step 6 | count ok | order ok | drops ok | state ok (7 skipped: depth collision) | PASS\n{SUMMARY}\n")
        self.assertEqual((summaries, malformed), ([(1, 0, "PASS")], []))
        self.assertEqual(checks[0], {"frame": 119, "step": 120, "skipped": 0, "verdict": "PASS",
                                     "fields": {"count": "ok", "order": "ok", "drops": "ok", "state": "ok", "sort": "ok"},
                                     "sort": {"state": "ok", "identity": False, "k": 3, "m": 2}})
        self.assertEqual((checks[1]["skipped"], checks[1]["sort"]), (7, None))

    def test_the_forms_of_the_sort_field(self):
        for text, expected in (("sort ok (identity)", ("ok", True, None, None)), ("sort FAIL (2 of 9, first 1; identity)", ("FAIL", True, None, None)),
                               ("sort FAIL (2 of 9, first 1; bounds gpu 1 2 cpu 3 4; slices 5, control 6)", ("FAIL", False, 5, 6))):
            with self.subTest(text=text):
                sort = particle_run.parse_check(f"PARTICLES frame 0 step 1 | {FIELDS} | {text} | FAIL")["sort"]
                self.assertEqual((sort["state"], sort["identity"], sort["k"], sort["m"]), expected)

    def test_malformed_lines(self):
        for line in ("PARTICLES garbage", f"PARTICLES frame x step 1 | {FIELDS} | PASS", f"PARTICLES frame 0 step 1 | {FIELDS} | DONE",
                     "PARTICLES frame 0 step 1 | count ok | order ok | drops ok | PASS", f"PARTICLES frame 0 step 1 | {FIELDS} | sort ok | PASS",
                     f"PARTICLES frame 0 step 1 | {FIELDS} | sort ok (identity) | sort ok (identity) | PASS",
                     f"PARTICLES frame 0 step 1 | {FIELDS} | lit maybe | PASS", f"PARTICLES frame 0 step 1 |  {FIELDS} | PASS",
                     f"PARTICLES frame 0 step 1  | {FIELDS} | PASS"):
            with self.subTest(line=line):
                self.assertEqual(particle_run.parse_particles(line + "\n"), ([], [], [line]))


class Evidence(unittest.TestCase):
    """The two rules agree on what is no evidence: `invalid_reason` for a run that may report a failure, `process_problems` for one that may not."""

    def problems(self, run):
        reason = particle_run.invalid_reason(run, 200)
        return reason or "", "; ".join(particle_run.process_problems(run))

    def test_a_clean_run_is_evidence(self):
        self.assertEqual(self.problems(run_of(CHECK, SUMMARY, PIPELINES)), ("", ""))

    def test_a_run_that_is_no_evidence(self):
        for run, text in ((run_of(PIPELINES, returncode=None), "timed out"), (run_of(PIPELINES, returncode=-6), "return code -6"),
                          (run_of(PIPELINES, returncode=2, exit_line="EXIT 2"), "return code 2"),
                          (run_of(PIPELINES, exit_line=""), "the last EXIT line (missing) differs from the return code 0"),
                          (run_of(PIPELINES, exit_line="EXIT 1"), "the last EXIT line (1) differs from the return code 0"),
                          (run_of(CHECK, SUMMARY), "fallback draws None"),
                          (run_of(CHECK, SUMMARY, report={"particles": {"first_step_frame": 70}, "pipelines": {"measured": {"fallbackDraws": 0}}}),
                           "fallback draws None"), (run_of(PIPELINES)._replace(report=None), "no readable report.json")):
            with self.subTest(text=text):
                for found in self.problems(run):
                    self.assertIn(text, found)

    def test_fallback_draws_count_from_the_first_step_or_the_warm_up(self):
        for first_step, last, counted in ((60, 59, False), (60, 60, True), (70, 63, False), (70, 64, True)):
            with self.subTest(first_step=first_step, last=last):
                report = {"particles": {"first_step_frame": first_step}, "pipelines": {"fallbackDraws": 8, "lastFallbackFrame": last}}
                for found in self.problems(run_of(FALLBACKS, report=report)):
                    self.assertEqual("fallback draws 8" in found, counted, found)
        for found in self.problems(run_of(FALLBACKS)):  # the report does not say when: every draw counts
            self.assertIn("fallback draws 8", found)

    def test_a_report_with_another_total_or_without_a_last_frame_excuses_no_draw(self):
        for pipelines in ({"fallbackDraws": 0, "lastFallbackFrame": None}, {"fallbackDraws": 7, "lastFallbackFrame": 3}, {"fallbackDraws": 8}):
            with self.subTest(pipelines=pipelines):
                report = {"particles": {"first_step_frame": 70}, "pipelines": {**pipelines, "measured": {"fallbackDraws": 0}}}
                for found in self.problems(run_of(FALLBACKS, report=report)):
                    self.assertIn("fallback draws 8", found)

    def test_a_measured_draw_counts_although_the_log_counts_none(self):
        report = {"particles": {"first_step_frame": 70}, "pipelines": {"measured": {"fallbackDraws": 3}}}
        for found in self.problems(run_of(PIPELINES, report=report)):
            self.assertIn("fallback draws 3", found)

    def test_a_particles_field_that_is_no_object_counts_as_absent(self):
        for particles in (1, "x", [1], True):
            with self.subTest(particles=particles):
                report = {"particles": particles, "pipelines": {"fallbackDraws": 8, "lastFallbackFrame": 3}}
                self.assertEqual(self.problems(run_of(CHECK, SUMMARY, PIPELINES, report=report)), ("", ""))
                for found in self.problems(run_of(FALLBACKS, report=report)):  # the first step is unknown: every frame is judged
                    self.assertIn("fallback draws 8", found)

    def test_a_signal_is_the_only_problem_of_the_process_it_ends(self):
        for overflow_frames, expected in ((None, 0), (120, 1)):
            with self.subTest(overflow_frames=overflow_frames):
                self.assertEqual(particle_run.process_problems(run_of(PIPELINES, returncode=-11), overflow_frames),
                                 [f"return code -11, expected {expected} (killed by signal 11)"])

    def test_a_failed_line_and_the_return_code_go_together(self):
        failed = CHECK.replace("PASS", "FAIL")
        reason = particle_run.invalid_reason
        self.assertIsNone(reason(run_of(failed, PIPELINES, returncode=1, exit_line="EXIT 1"), 200))
        self.assertIn("exit 0 although", reason(run_of(failed, PIPELINES), 200))
        self.assertIn("exit 0 although", reason(run_of(CHECK, "PARTICLES checks 1 | failures 1 | FAIL", PIPELINES), 200))
        self.assertIn("exit 1 without", reason(run_of(CHECK, PIPELINES, returncode=1, exit_line="EXIT 1"), 200))
        self.assertIn("malformed PARTICLES line: PARTICLES garbage", reason(run_of("PARTICLES garbage", PIPELINES), 200))
        self.assertIn("return code 1, expected 0", particle_run.process_problems(run_of(PIPELINES, returncode=1, exit_line="EXIT 1")))

    def test_one_summary_line_counts_the_checks(self):
        report = {"particles": {"checks": 1, "check_failures": 0, "sorted": True}}
        for problems in (particle_run.particles_problems, particle_run.late_particles_problems):
            for lines, found in (([SUMMARY], False), ([], True), ([SUMMARY, SUMMARY], True), ([SUMMARY.replace("1", "2")], True)):
                with self.subTest(rule=problems.__name__, lines=lines):
                    self.assertEqual("summary lines" in "; ".join(problems(run_of(CHECK, *lines, report=report), 119)), found)

    def test_a_failed_field_on_a_pass_line_is_a_problem(self):
        line = CHECK.replace("count ok (alive 3)", "count FAIL (gpu 3 cpu 4)")
        for problems in (particle_run.particles_problems, particle_run.late_particles_problems):
            with self.subTest(rule=problems.__name__):
                self.assertIn("the check at frame 119 reports FAIL", "; ".join(problems(run_of(line, SUMMARY), 119)))


class Processes(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="particle-run-")
        self.addCleanup(folder.cleanup)
        self.folder = pathlib.Path(folder.name)

    def program(self, name, text):
        path = self.folder / name
        path.write_text("#!/bin/sh\n" + text)
        os.chmod(path, 0o755)
        return str(path)

    def test_the_renderer_leaves_its_log_and_its_report_and_sees_no_diagnostic_switch_of_the_shell(self):
        renderer = self.program("renderer", 'echo "diagnostic ${PHOSPHOR_DIAGNOSTIC_X-unset}"; echo "{\\"particles\\": {\\"checks\\": 4}}" > "$1"; exit 3\n')
        with mock.patch.object(gpu_lock, "running_gpu_processes", return_value=[]), mock.patch.dict(os.environ, PHOSPHOR_DIAGNOSTIC_X="1"):
            run = particle_run.run_renderer([renderer, str(self.folder / "out" / "report.json")], self.folder / "out", 30)
        self.assertEqual((run.returncode, run.text, run.particles("checks"), run.particles("absent")), (3, "diagnostic unset\n", 4, None))

    def test_no_renderer_starts_while_another_gpu_process_runs(self):
        with mock.patch.object(gpu_lock, "running_gpu_processes", return_value=["phosphor"]), self.assertRaisesRegex(InvalidRun, "another GPU process"):
            particle_run.run_renderer([self.program("renderer", "exit 0\n")], self.folder / "out", 30)
        self.assertEqual(list((self.folder / "out").iterdir()), [])

    def test_a_background_run_that_did_not_end_by_itself_gives_that_reason_alone(self):
        for returncode, reason in ((None, "the renderer timed out"), (-11, "return code -11, expected 0 (killed by signal 11)")):
            with self.subTest(returncode=returncode), mock.patch.object(particle_run, "run_renderer", return_value=run_of(CHECK, returncode=returncode)):
                with self.assertRaises(InvalidRun) as stopped:
                    particle_run.background_process([], self.folder, particle_run.Deadline(60), 30, {"commands": [], "facts": {"process_seconds": []}})
                self.assertEqual(str(stopped.exception), f"background run: {reason}")

    def test_the_cli_gives_its_totals_or_no_evidence(self):
        cli = 'echo "TOTALS steps $4 capacity 9 alive 8 spawned 7 dropped 6 died 5"\n'
        self.program("particle_resim_cli", cli)
        self.assertEqual(particle_run.run_cli(self.folder / "phosphor", "scene", 12, self.folder / "cli"),
                         {"steps": 12, "capacity": 9, "alive": 8, "spawned": 7, "dropped": 6, "died": 5})
        for text, problem in ((cli.replace("$4", "11"), "no matching TOTALS"), ("echo nothing\n", "no matching TOTALS"), ("exit 2\n", "exited 2"),
                              ("sleep 5\n", "timed out")):
            with self.subTest(problem=problem, text=text), self.assertRaisesRegex(InvalidRun, problem):
                self.program("particle_resim_cli", text)
                particle_run.run_cli(self.folder / "phosphor", "scene", 12, self.folder / "cli", timeout=0.5)

    def test_an_exhausted_budget_starts_nothing(self):
        with self.assertRaisesRegex(InvalidRun, "the 0 s budget"):
            particle_run.Deadline(0).remaining(30)
        self.assertEqual(particle_run.Deadline(100).remaining(30), 30)
        self.assertLessEqual(particle_run.Deadline(20).remaining(30), 20)


class Options(unittest.TestCase):
    def test_an_option_goes_with_its_values_and_by_its_whole_name(self):
        command = ["phosphor", "--debug-particles", "1", "--debug-particles-dump", "folder", "--rt", "on", "--no-ui"]
        self.assertEqual(particle_run.remove_options(command, ("--debug-particles", "--rt")),
                         ["phosphor", "--debug-particles-dump", "folder", "--no-ui"])


if __name__ == "__main__":
    unittest.main()
