#!/usr/bin/env python3
"""F16 closure (rule O7): tests of tools/f16_o7_sweep.py.  No GPU process: the trace parser reads logs shaped on the engine form of
src/platform/metal/gpu_memory.cpp (`GPU allocation N (frame F): ...`), the command adaptation is checked on the frozen commands of
tools/decal_check.py and tools/f16_clip_check.py, and the sweep enumerates the same rig tables the runner keys name."""
import json
import pathlib
import re
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f16_o7_sweep as sweep  # noqa: E402

LOG = """\
GPU allocation 3 (frame 0): buffer 'Before the main loop' 64 bytes
Entering main loop
GPU allocation 4 (frame 0): buffer 'Shadow tiles' 128 bytes
GPU allocation 5 (frame 0): texture 'Transients' 256 bytes
GPU allocation 6 (frame 1): placement heap 4096 bytes
GPU allocation 7 (frame 60): buffer 'Decal tile rects' 512 bytes
GPU allocation 8 (frame 60): buffer 'Decal tile rects' 512 bytes
unrelated line
"""


class ParseTrace(unittest.TestCase):
    def test_counts_only_after_the_main_loop_and_splits_by_frame(self):
        total, frames, later = sweep.parse_trace(LOG)
        self.assertEqual(total, 5)
        self.assertEqual(frames, {0: 2, 1: 1, 60: 2})
        self.assertEqual(later["buffer 'Decal tile rects'"], 2)
        self.assertEqual(later["placement heap"], 1)

    def test_first_frame_labels_are_the_frame_0_allocations_after_the_main_loop(self):
        self.assertEqual(sweep.first_frame_labels(LOG), {"buffer 'Shadow tiles'": 1, "texture 'Transients'": 1})

    def test_a_binary_without_the_frame_index_counts_under_minus_one(self):
        total, frames, _ = sweep.parse_trace("Entering main loop\nGPU allocation 1: buffer 'x' 8 bytes\n")
        self.assertEqual((total, frames), (1, {-1: 1}))

    def test_no_main_loop_line_counts_nothing(self):
        self.assertEqual(sweep.parse_trace("GPU allocation 1 (frame 0): buffer 'x' 8 bytes\n"), (0, {}, {}))


class Window(unittest.TestCase):
    def result(self, log, **extra):
        report = sweep.window_report(log, 2)
        total, _, _ = sweep.parse_trace(log)
        return dict(report, gpu_allocations=total, traced_after_main_loop=total, **extra)

    def test_window_lists_the_labels_of_frames_0_and_1_and_the_late_frames_apart(self):
        report = sweep.window_report(LOG, 2)
        self.assertEqual(report["labels_window"], {"buffer 'Shadow tiles'": 1, "texture 'Transients'": 1, "placement heap": 1})
        self.assertEqual(report["late"], {"60": {"buffer 'Decal tile rects'": 2}})
        self.assertEqual(report["unknown_frame"], 0)

    def test_an_allocation_after_the_window_fails_the_run_and_names_frame_and_label(self):
        reasons = sweep.window_failures(self.result(LOG), 2)
        self.assertEqual(len(reasons), 1)
        self.assertIn("2 allocation(s) in frame 60", reasons[0])
        self.assertIn("buffer 'Decal tile rects' x2", reasons[0])

    def test_a_run_whose_allocations_all_sit_in_frames_0_and_1_passes(self):
        log = "Entering main loop\nGPU allocation 1 (frame 0): buffer 'a' 8 bytes\nGPU allocation 2 (frame 1): buffer 'b' 8 bytes\n"
        self.assertEqual(sweep.window_failures(self.result(log), 2), [])
        self.assertEqual(sweep.window_failures(self.result("Entering main loop\n"), 2), [])

    def test_the_window_edge_is_exclusive_frame_2_is_late(self):
        log = "Entering main loop\nGPU allocation 1 (frame 1): buffer 'a' 8 bytes\nGPU allocation 2 (frame 2): buffer 'b' 8 bytes\n"
        reasons = sweep.window_failures(self.result(log), 2)
        self.assertEqual(len(reasons), 1)
        self.assertIn("frame 2", reasons[0])

    def test_a_binary_without_frame_indices_cannot_pass(self):
        log = "Entering main loop\nGPU allocation 1: buffer 'a' 8 bytes\n"
        reasons = sweep.window_failures(self.result(log), 2)
        self.assertEqual(len(reasons), 1)
        self.assertIn("without a frame index", reasons[0])

    def test_a_trace_shorter_than_the_report_cannot_pass(self):
        base = self.result("Entering main loop\nGPU allocation 1 (frame 0): buffer 'a' 8 bytes\n")
        self.assertEqual(sweep.window_failures(base, 2), [])
        short = dict(base, gpu_allocations=3)
        self.assertIn("trace names 1 allocations, the report counts 3", sweep.window_failures(short, 2)[0])
        self.assertIn("no gpu_allocations", sweep.window_failures(dict(base, gpu_allocations=None), 2)[0])

    def test_window_belongs_to_frozen_mode(self):
        with self.assertRaises(SystemExit):
            sweep.main(["/bin/phosphor", "/tmp/o7-window-unused", "--mode", "warmed", "--window", "2"])


class Adapt(unittest.TestCase):
    def config(self, name):
        binary = pathlib.Path("/bin/phosphor")
        return next(c for c in sweep.rig_configs(binary, "/out") + sweep.clip_configs(binary, "/out") if c["name"] == name)

    def test_frozen_keeps_the_command_and_warmed_moves_the_warmup_out_of_the_frame_count(self):
        clip = self.config("clip.decal-custom")
        frozen = sweep.adapt(clip, "frozen", 8, False, False)
        self.assertEqual(frozen, clip["command"])
        warmed = sweep.adapt(clip, "warmed", 8, False, False)
        self.assertEqual(warmed[warmed.index("--warmup") + 1], "8")
        self.assertEqual(warmed[warmed.index("--frames") + 1], "232")
        self.assertIn("--capture-linear-sequence", warmed)

    def test_a_short_command_never_gets_zero_frames(self):
        config = {"command": ["/bin/phosphor", "--frames", "8", "--warmup", "0", "--report", "r.json"], "env": {}}
        for mode in ("warmed", "twin"):
            command = sweep.adapt(config, mode, 8, False, False)
            self.assertEqual((command[command.index("--warmup") + 1], command[command.index("--frames") + 1]), ("4", "4"))

    def test_twin_is_warmed_without_the_capture_outputs(self):
        for name, dropped in (("clip.decal-custom", ("--capture-linear-sequence", "--capture-linear-signal")),
                              ("rig.dc.footprint.FP-guide-albedo", ("--capture-linear", "--capture-linear-frame", "--capture-linear-signal",
                                                                    "--export-reference", "--export-reference-frame"))):
            config = self.config(name)
            twin = sweep.adapt(config, "twin", 8, False, False)
            warmed = sweep.adapt(config, "warmed", 8, False, False)
            for option in dropped:
                self.assertIn(option, config["command"], (name, option))
                self.assertNotIn(option, twin, (name, option))
            self.assertEqual(twin[twin.index("--warmup") + 1], "8")
            self.assertEqual(twin[twin.index("--frames") + 1], warmed[warmed.index("--frames") + 1])
            self.assertIn("--report", twin)

    def test_strip_sequence_drops_both_capture_options_and_their_values(self):
        stripped = sweep.adapt(self.config("clip.decal-custom"), "frozen", 8, True, False)
        self.assertNotIn("--capture-linear-sequence", stripped)
        self.assertNotIn("--capture-linear-signal", stripped)
        self.assertEqual(stripped[-1], "--offscreen")

    def test_validate_adds_the_archive_refusal_before_the_report(self):
        command = sweep.adapt(self.config("clip.decal-custom"), "frozen", 8, False, True)
        self.assertEqual(command.count("--no-pipeline-archive"), 1)
        self.assertLess(command.index("--no-pipeline-archive"), command.index("--report"))
        self.assertEqual(command.count("--pipeline-sync"), 1)

    def test_rig_commands_keep_the_capture_frame_inside_the_warmed_frame_total(self):
        rig = self.config("rig.dc.footprint.FP-guide-albedo")
        warmed = sweep.adapt(rig, "warmed", 8, False, False)
        self.assertEqual(int(warmed[warmed.index("--frames") + 1]) + int(warmed[warmed.index("--warmup") + 1]), 128)
        self.assertEqual(warmed[warmed.index("--capture-linear-frame") + 1], "127")


class Enumeration(unittest.TestCase):
    def test_every_ticket_names_at_least_one_configuration_and_the_names_are_unique(self):
        binary = pathlib.Path("/bin/phosphor")
        configs = sweep.rig_configs(binary, "/out") + sweep.clip_configs(binary, "/out")
        names = [c["name"] for c in configs]
        self.assertEqual(len(names), len(set(names)))
        for ticket, family in sweep.TICKETS.items():
            rigs = sweep.ticket_rigs(ticket)
            chosen = [c for c in configs if c["family"] == family and (rigs is None or c["rig"] in rigs)]
            self.assertTrue(chosen, ticket)

    def test_every_configuration_a_battery_step_selects_by_name_exists(self):
        binary = pathlib.Path("/bin/phosphor")
        names = {c["name"] for c in sweep.rig_configs(binary, "/out") + sweep.clip_configs(binary, "/out")}
        for manifest in (REPO / "tools" / "f16_battery").glob("*.json"):
            for name in re.findall(r"--only @([\w.-]+)", manifest.read_text()):
                self.assertIn(name, names, manifest.name)

    def test_the_decal_clip_cases_are_the_four_of_the_clip_group_plus_unlit_temporal_and_attached(self):
        binary = pathlib.Path("/bin/phosphor")
        names = {c["name"] for c in sweep.clip_configs(binary, "/out")}
        self.assertEqual(names, {"clip.decal-custom", "clip.decal-stale", "clip.decal-raw",
                                 "clip.decal-after-guides", "clip.decal-clip-unlit-temporal", "clip.decal-attached"})


class Compare(unittest.TestCase):
    def write(self, directory, name, captures):
        path = pathlib.Path(directory) / name
        path.write_text(json.dumps({"results": [{"name": "a", "captures": captures}]}))
        return str(path)

    def test_equal_captures_pass_and_a_changed_digest_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            a = self.write(directory, "a.json", {"x.pfm": "1"})
            b = self.write(directory, "b.json", {"x.pfm": "1"})
            c = self.write(directory, "c.json", {"x.pfm": "2"})
            self.assertEqual(sweep.compare(a, b), 0)
            self.assertEqual(sweep.compare(a, c), 1)


if __name__ == "__main__":
    unittest.main()
