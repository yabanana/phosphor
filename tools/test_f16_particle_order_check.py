#!/usr/bin/env python3
"""F16 ticket 32b: tests of tools/f16_particle_order_check.py (stdlib only).  A `fake-renderer` shell script records its argv, prints the
canned log of the case, copies the canned report after `--report`, the canned dump files into the folder after
`--debug-particles-dump` and the canned graph to the path after `--dump-graph`, and exits with the case's code; the backend's `main`
runs in process.  The rigs `rt` and `overflow` run the renderer twice (the plain `orbit` command first): the fake serves the canned
`base/` set to that first run and the canned `main/` set to every other run.  No GPU process, no lock, no wrapper through zsh."""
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
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f16_check  # noqa: E402
import f16_particle_order_check as backend  # noqa: E402

# The command of frozen (d) of brief 32b, before the rig tokens: SCENE, F (frames), W (warmup), N (check interval), DIR (the dump).
HEAD = ("--scene procedural --bench 2 --material-scenario {SCENE} --render-path visibility --geometry-path mesh --rt off --shadows off "
        "--lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native --resolution 1280x720 "
        "--frames {F} --warmup {W} --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync --transparency on "
        "--particle-capacity 4096 --particle-sort on --debug-particles {N} --debug-particles-dump {DIR}")

SPECS = {  # rig -> (scene, frames, warmup, interval)
    "orbit": ("particles-pool/orbit=1", 600, 0, 60),
    "still": ("particles-pool/orbit=1/pause=1", 630, 0, 10),
    "overflow": ("particles-pool/orbit=1", 600, 0, 60),
    "apple9": ("particles-pool/orbit=1", 600, 0, 60),
    "rt": ("particles-pool/orbit=1", 600, 0, 60),
    "async": ("particles-pool/orbit=1", 600, 0, 60),
    "transients": ("particles-pool/orbit=1", 600, 0, 60),
    "late": ("particles-pool-late", 472, 128, 1),
    "late-async": ("particles-pool-late", 472, 128, 60),
    "budget": ("particles-budget", 384, 128, 300),
    "sort-off": ("particles-pool", 600, 0, 600),
    "default": ("particles-pool", 600, 0, 600),
}
ALL_RIGS = list(SPECS)
TWO_RUN_RIGS = ("rt", "overflow")
KEYS = {  # key -> rig of brief 32b, item 1
    "particles-pool-orbit": "orbit", "particles-pool-orbit@still": "still", "particles-pool-orbit@overflow": "overflow",
    "particles-pool-orbit@apple9": "apple9", "particles-pool-orbit@rt": "rt", "particles-pool-orbit@async": "async",
    "particles-pool-orbit@transients": "transients", "particles-pool-late@sort": "late",
    "particles-pool-late@sort-async-compile": "late-async", "particles-budget@sort": "budget",
    "particles-pool@sort-off": "sort-off", "particles-pool@sort-default": "default",
}


def rig_line(rig, outdir):
    """The expected command of a rig after the binary, typed from frozen (d): tokens replace in place, new ones are appended."""
    scene, frames, warmup, interval = SPECS[rig]
    line = HEAD.format(SCENE=scene, F=frames, W=warmup, N=interval, DIR=outdir / "dump")
    graph = outdir / "graph.dot"
    if rig == "overflow":
        line += " --debug-meshlets 1 --debug-meshlets-corrupt count"
    elif rig == "apple9":
        line += " --force-family apple9"
    elif rig == "rt":
        line = line.replace("--rt off", "--rt on")
    elif rig == "async":
        line += " --debug-async-compute"
    elif rig == "transients":
        line += " --debug-graph-transients"
    elif rig == "late-async":
        line = line.replace(" --pipeline-sync", "")
    elif rig == "budget":
        line = line.replace("--resolution 1280x720", "--resolution 1920x1080").replace("--particle-capacity 4096", "--particle-capacity 65536")
    elif rig == "sort-off":
        line = line.replace("--particle-sort on", "--particle-sort off") + f" --dump-graph {graph}"
    elif rig == "default":
        line = line.replace(" --particle-sort on", "") + f" --dump-graph {graph}"
    return line + f" --report {outdir / 'report.json'}"


FAKE_RENDERER = """#!/bin/sh
here="$(dirname "$0")"
set=main
if [ -f "$here/base/log.txt" ]; then set=base; fi
previous=""
for argument in "$@"; do
    if [ "$argument" = "--debug-meshlets" ] || { [ "$previous" = "--rt" ] && [ "$argument" = "on" ]; }; then set=main; fi
    previous="$argument"
done
printf '%s\\n' "$@" > "$here/argv-$set.txt"
cat "$here/$set/log.txt"
previous=""
for argument in "$@"; do
    if [ "$previous" = "--report" ] && [ -f "$here/$set/report.json" ]; then
        cp "$here/$set/report.json" "$argument"
    fi
    if [ "$previous" = "--debug-particles-dump" ] && [ -d "$here/$set/dump" ]; then
        mkdir -p "$argument"
        cp "$here/$set/dump/"* "$argument/"
    fi
    if [ "$previous" = "--dump-graph" ] && [ -f "$here/$set/graph.dot" ]; then
        cp "$here/$set/graph.dot" "$argument"
    fi
    previous="$argument"
done
exit "$(cat "$here/$set/exit.txt")"
"""

PIPELINES = "PIPELINES requests 120 | hits 118 | fallbacks 0 (draws 0) | compiled 2\n"
SORTED_FIELD = "sort ok (slices 7, control 120)"
ALIVE = 16
WINDOW = (409, 419, 429)


def check_frames(rig, first=120):
    if rig == "still":
        return list(range(9, 630, 10))
    if rig == "budget":
        return [299]
    if rig in ("sort-off", "default"):
        return [599]
    if rig == "late":
        return list(range(first, 600))
    if rig == "late-async":
        return [f for f in range(first, 600) if (f + 1) % 60 == 0]
    return list(range(59, 600, 60))


def check_line(frame, sort=SORTED_FIELD, verdict="PASS"):
    parts = [f"PARTICLES frame {frame} step {frame + 1}", "count ok (alive 16)", "order ok", "drops ok", "state ok"]
    if sort:
        parts.append(sort)
    return " | ".join(parts + [verdict])


def order_words(frame, identity=False):
    if identity:
        return list(range(ALIVE))
    shift = 1 + frame % (ALIVE - 1)  # never the identity
    return [(i + shift) % ALIVE for i in range(ALIVE)]


def pack(words):
    return struct.pack(f"<{len(words)}I", *words)


def pool_bytes(frame):
    return bytes((frame + i) % 251 for i in range(48 * ALIVE))


def good(rig):
    """The canned run of a rig that meets the gate (a dict the cases mutate; `render` turns it into a log)."""
    frames = check_frames(rig)
    sorted_rig = rig != "sort-off"  # ticket 33b: `default` (no --particle-sort) is sorted since owner decision E3
    sort = {"sort-off": "sort ok (identity)"}.get(rig, SORTED_FIELD)  # ticket 33b
    first = 120 if rig.startswith("late") else 0
    case = {"frames": frames, "lines": [check_line(f, sort) for f in frames], "code": 0, "exit_line": None, "summary": None,
            "extra": "", "pipelines": PIPELINES, "dump": {}, "graph": None}
    for f in frames:
        key = WINDOW[0] if rig == "still" and f in WINDOW else f
        case["dump"][f"pool-{f}.bin"] = pool_bytes(key)
        case["dump"][f"order-{f}.bin"] = pack(order_words(key, identity=rig == "sort-off"))  # ticket 33b: every rig dumps its order
    case["report"] = {"particles": {"checks": len(frames), "check_failures": 0, "sorted": sorted_rig, "slices": 1024 if sorted_rig else 0,
                                    "deferred_frames_total": 1 if rig == "late-async" else 0, "first_step_frame": first},
                      "gpu_allocations": 0}
    if rig == "apple9":
        case["report"]["hardware"] = {"effective_capabilities": "apple9"}
    if rig == "overflow":
        case["code"] = 1
        case["extra"] = "MESHLETS checks 600 | failures 600 | FAIL\n"
        case["report"]["meshlets"] = {"overflow_frames": 600}
    if rig == "sort-off":
        case["graph"] = graph_text(passes=("Scene update", "Particle step"))
    if rig == "default":  # ticket 33b: the default run is sorted (owner decision E3)
        case["graph"] = graph_text(passes=("Scene update", "Particle step", "Particle order"))
    return case


def pass_node(index, name):
    """A pass node as src/rendergraph/graph_dump.cpp:280 writes it: `p<N> [shape=box, label="<name>\\n<type>, <queue>..."`."""
    return f'  p{index} [shape=box, label="{name}\\nCompute, graphics"];\n'


def resource_node(index, name):
    """A resource node as graph_dump.cpp:353 writes it: `r<N>_v<V> [shape=ellipse, label="<name>@<v>\\nbuffer ..."]`."""
    return f'  r{index}_v0 [shape=ellipse, label="{name}@0\\nbuffer 0.25 MiB"];\n'


def graph_text(passes=(), resources=()):
    body = "".join(pass_node(i, name) for i, name in enumerate(passes))
    body += "".join(resource_node(i, name) for i, name in enumerate(resources))
    return "digraph frame {\n" + body + "}\n"


def render(case):
    if case.get("log") is not None:
        return case["log"]
    summary = case["summary"] if case["summary"] is not None else f"PARTICLES checks {len(case['lines'])} | failures 0 | PASS\n"
    exit_line = case["code"] if case["exit_line"] is None else case["exit_line"]
    return "".join(line + "\n" for line in case["lines"]) + summary + case["extra"] + case["pipelines"] + f"EXIT {exit_line}\n"


class ParticleOrderCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="f16-particle-order-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.renderer = self.tmp / "fake-renderer"
        self.renderer.write_text(FAKE_RENDERER)
        os.chmod(self.renderer, 0o755)
        self.outdir = self.tmp / "out"
        self.stdout = self.stderr = ""

    def reset(self):
        for name in ("main", "base", "out"):
            shutil.rmtree(self.tmp / name, ignore_errors=True)
        for name in ("argv-main.txt", "argv-base.txt"):
            (self.tmp / name).unlink(missing_ok=True)

    def write_canned(self, folder, case):
        folder.mkdir(parents=True)
        (folder / "log.txt").write_text(render(case))
        (folder / "exit.txt").write_text(str(case["code"]))
        if case["report"] is not None:
            (folder / "report.json").write_text(json.dumps(case["report"]))
        if case["dump"]:
            (folder / "dump").mkdir()
            for name, data in case["dump"].items():
                (folder / "dump" / name).write_bytes(data)
        if case["graph"] is not None:
            (folder / "graph.dot").write_text(case["graph"])

    def run_case(self, rig, case=None, base=None, patched_run=None, arguments=None):
        """main([...]) in process on the canned `case` (default: the good run of the rig; rt / overflow get a good orbit base)."""
        self.reset()
        case = good(rig) if case is None else case
        if base is None and rig in TWO_RUN_RIGS:
            base = good("orbit")
        self.write_canned(self.tmp / "main", case)
        if base is not None:
            self.write_canned(self.tmp / "base", base)
        argv = [str(self.renderer), str(self.outdir), rig] if arguments is None else arguments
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

    def assert_verdict(self, code, expected):
        self.assertEqual(code, expected, self.stdout + self.stderr + (self.summary()["reason"] if (self.outdir / "summary.json").exists() else ""))
        self.assertEqual(self.summary()["exit"], expected)

    def recorded_argv(self, which="main"):
        return (self.tmp / f"argv-{which}.txt").read_text().splitlines()

    # --- the command -------------------------------------------------------------------------------------------------------

    def test_command_for_every_rig(self):
        for rig in ALL_RIGS:
            with self.subTest(rig=rig):
                expected = [str(self.renderer)] + rig_line(rig, self.outdir).split()
                self.assertEqual(backend.build_command(self.renderer, self.outdir, rig), expected)

    def test_rigs_table_names_every_rig(self):
        self.assertEqual(sorted(backend.RIGS), sorted(ALL_RIGS))

    # --- verdicts: met -----------------------------------------------------------------------------------------------------

    def test_orbit_passes_and_the_recorded_argv(self):
        code = self.run_case("orbit")
        self.assert_verdict(code, 0)
        self.assertEqual(self.recorded_argv(), rig_line("orbit", self.outdir).split())
        summary = self.summary()
        self.assertEqual(summary["rig"], "orbit")
        self.assertEqual(summary["returncode"], 0)
        self.assertEqual(summary["check_frames"], check_frames("orbit"))
        self.assertEqual(summary["sort_fields"], [[7, 120]] * 10)
        self.assertEqual(summary["failed_fields"], [])
        self.assertTrue(summary["summary_line"])
        self.assertEqual(summary["orders_compared"], [])
        self.assertEqual(summary["reason"], "")
        self.assertFalse((self.tmp / "argv-base.txt").exists())

    def test_every_rig_passes(self):
        for rig in ALL_RIGS:
            with self.subTest(rig=rig):
                self.assert_verdict(self.run_case(rig), 0)

    def test_identity_summary_fields(self):
        self.assert_verdict(self.run_case("sort-off"), 0)
        self.assertEqual(self.summary()["sort_fields"], ["identity"])
        self.assert_verdict(self.run_case("default"), 0)
        self.assertEqual(self.summary()["sort_fields"], [[7, 120]])  # ticket 33b: default is sorted (SORTED_FIELD)

    # --- verdicts: gate failed ---------------------------------------------------------------------------------------------

    def test_sort_fail_line_is_gate_failed(self):
        case = good("orbit")
        case["lines"][3] = check_line(239, "sort FAIL (2 of 4096, first 17; slices 7, control 120)", "FAIL")
        case["summary"] = "PARTICLES checks 10 | failures 1 | FAIL\n"
        case["code"] = 1
        case["report"]["particles"]["check_failures"] = 1
        self.assert_verdict(self.run_case("orbit", case), 1)
        self.assertEqual(self.summary()["failed_fields"], ["sort"])

    def test_control_zero_with_several_slices_is_gate_failed(self):
        case = good("orbit")
        case["lines"][4] = check_line(299, "sort ok (slices 7, control 0)")
        self.assert_verdict(self.run_case("orbit", case), 1)

    def test_order_file_of_the_wrong_size_is_gate_failed(self):
        case = good("orbit")
        case["dump"]["order-119.bin"] = case["dump"]["order-119.bin"][:-4]
        self.assert_verdict(self.run_case("orbit", case), 1)

    def test_order_that_is_not_a_permutation_is_gate_failed(self):
        case = good("orbit")
        words = order_words(119)
        words[5] = words[6]
        case["dump"]["order-119.bin"] = pack(words)
        self.assert_verdict(self.run_case("orbit", case), 1)

    def test_missing_order_file_is_gate_failed(self):
        case = good("orbit")
        del case["dump"]["order-119.bin"]
        self.assert_verdict(self.run_case("orbit", case), 1)

    def test_missing_check_frame_is_gate_failed(self):
        case = good("orbit")
        del case["lines"][2]
        self.assert_verdict(self.run_case("orbit", case), 1)

    def test_other_check_frames_are_gate_failed(self):
        case = good("orbit")
        case["lines"][9] = check_line(598)
        self.assert_verdict(self.run_case("orbit", case), 1)

    def test_summary_line_absent_or_doubled_is_gate_failed(self):
        case = good("orbit")
        case["summary"] = ""
        self.assert_verdict(self.run_case("orbit", case), 1)
        self.assertFalse(self.summary()["summary_line"])
        case = good("orbit")
        case["summary"] = "PARTICLES checks 10 | failures 0 | PASS\n" * 2
        self.assert_verdict(self.run_case("orbit", case), 1)

    def test_report_disagreeing_with_the_checks_is_gate_failed(self):
        for field, value in (("checks", 9), ("check_failures", 1), ("sorted", False), ("slices", 0)):
            with self.subTest(field=field):
                case = good("orbit")
                case["report"]["particles"][field] = value
                self.assert_verdict(self.run_case("orbit", case), 1)

    def test_sort_field_missing_on_a_sorted_rig_is_gate_failed(self):
        case = good("orbit")
        case["lines"][1] = check_line(119, None)
        self.assert_verdict(self.run_case("orbit", case), 1)

    def test_identity_field_on_a_sorted_rig_is_gate_failed(self):
        case = good("orbit")
        case["lines"][1] = check_line(119, "sort ok (identity)")
        self.assert_verdict(self.run_case("orbit", case), 1)

    def test_other_field_fail_is_gate_failed(self):
        case = good("orbit")
        case["lines"][1] = case["lines"][1].replace("drops ok", "drops FAIL")
        case["code"] = 1
        case["lines"][1] = case["lines"][1].replace("| PASS", "| FAIL")
        case["summary"] = "PARTICLES checks 10 | failures 1 | FAIL\n"
        self.assert_verdict(self.run_case("orbit", case), 1)
        self.assertEqual(self.summary()["failed_fields"], ["drops"])

    # --- still -------------------------------------------------------------------------------------------------------------

    def test_still_with_identical_window_files_passes(self):
        self.assert_verdict(self.run_case("still"), 0)

    def test_still_with_one_window_order_differing_is_gate_failed(self):
        case = good("still")
        case["dump"]["order-419.bin"] = pack(order_words(7))
        self.assert_verdict(self.run_case("still", case), 1)

    def test_still_with_one_window_pool_differing_is_gate_failed(self):
        case = good("still")
        case["dump"]["pool-429.bin"] = pool_bytes(7)
        self.assert_verdict(self.run_case("still", case), 1)

    # --- rt and overflow ---------------------------------------------------------------------------------------------------

    def test_rt_equal_to_base_passes_with_two_runs(self):
        self.assert_verdict(self.run_case("rt"), 0)
        self.assertEqual(self.recorded_argv("main"), rig_line("rt", self.outdir).split())
        self.assertEqual(self.recorded_argv("base"), rig_line("orbit", self.outdir / "base").split())
        self.assertEqual(self.summary()["orders_compared"], [f"order-{f}.bin" for f in check_frames("rt")])
        self.assertTrue((self.outdir / "base" / "engine.log").is_file())
        self.assertTrue((self.outdir / "base" / "report.json").is_file())
        self.assertTrue((self.outdir / "base" / "dump" / "order-59.bin").is_file())

    def test_rt_with_one_differing_order_is_gate_failed(self):
        case = good("rt")
        case["dump"]["order-299.bin"] = pack(order_words(1))
        self.assert_verdict(self.run_case("rt", case), 1)

    def test_rt_with_an_invalid_base_run_is_invalid(self):
        base = good("orbit")
        base["exit_line"] = 1
        self.assert_verdict(self.run_case("rt", base=base), 3)
        self.assertIn("base", self.summary()["reason"])

    def test_overflow_with_the_evidence_passes_although_the_exit_is_1(self):
        case = good("overflow")
        self.assertEqual(case["code"], 1)
        self.assert_verdict(self.run_case("overflow", case), 0)
        self.assertEqual(self.recorded_argv("main"), rig_line("overflow", self.outdir).split())
        self.assertEqual(self.summary()["returncode"], 1)

    def test_overflow_without_the_forced_overflow_is_invalid(self):
        case = good("overflow")
        case["report"]["meshlets"]["overflow_frames"] = 0
        self.assert_verdict(self.run_case("overflow", case), 3)

    def test_overflow_with_a_differing_order_is_gate_failed(self):
        case = good("overflow")
        case["dump"]["order-179.bin"] = pack(order_words(2))
        self.assert_verdict(self.run_case("overflow", case), 1)

    def test_orbit_with_exit_1_and_pass_lines_is_invalid(self):
        case = good("orbit")
        case["code"] = 1
        self.assert_verdict(self.run_case("orbit", case), 3)

    # --- apple9, late, late-async, budget ----------------------------------------------------------------------------------

    def test_apple9_needs_the_effective_capability(self):
        case = good("apple9")
        case["report"]["hardware"]["effective_capabilities"] = "apple10"
        self.assert_verdict(self.run_case("apple9", case), 3)

    def test_late_with_a_gap_is_gate_failed(self):
        case = good("late")
        del case["lines"][180]
        self.assert_verdict(self.run_case("late", case), 1)

    def test_late_starting_before_the_first_step_is_gate_failed(self):
        case = good("late")
        case["report"]["particles"]["first_step_frame"] = 130
        self.assert_verdict(self.run_case("late", case), 1)

    def test_late_async_without_deferred_frames_is_gate_failed(self):
        case = good("late-async")
        case["report"]["particles"]["deferred_frames_total"] = 0
        self.assert_verdict(self.run_case("late-async", case), 1)

    def test_budget_with_an_allocation_is_gate_failed(self):
        case = good("budget")
        case["report"]["gpu_allocations"] = 1
        self.assert_verdict(self.run_case("budget", case), 1)

    # --- sort-off and default ----------------------------------------------------------------------------------------------

    def test_sort_off_with_a_graph_that_has_the_order_pass_is_gate_failed(self):
        case = good("sort-off")
        case["graph"] = graph_text(passes=("Scene update", "Particle step", "Particle order"))
        self.assert_verdict(self.run_case("sort-off", case), 1)

    def test_order_resource_without_the_order_pass_is_accepted(self):
        for rig in ("sort-off",):  # ticket 33b: `default` holds the order pass now
            with self.subTest(rig=rig):
                case = good(rig)
                case["graph"] = graph_text(passes=("Scene update", "Particle step"), resources=("Particle order lists",))
                self.assert_verdict(self.run_case(rig, case), 0)

    def test_particle_step_only_as_a_resource_name_prefix_is_gate_failed(self):
        for rig in ("sort-off", "default"):
            with self.subTest(rig=rig):
                case = good(rig)
                case["graph"] = graph_text(passes=("Scene update", "Particle step lists"), resources=("Particle step lists",))
                self.assert_verdict(self.run_case(rig, case), 1)

    def test_pass_name_that_only_starts_with_the_wanted_name_does_not_count(self):
        case = good("sort-off")
        case["graph"] = graph_text(passes=("Particle step", "Particle order lists"))
        self.assert_verdict(self.run_case("sort-off", case), 0)

    def test_sort_off_without_a_graph_is_gate_failed(self):
        case = good("sort-off")
        case["graph"] = None
        self.assert_verdict(self.run_case("sort-off", case), 1)

    def test_sort_off_with_a_non_identity_list_is_gate_failed(self):
        case = good("sort-off")
        case["dump"]["order-599.bin"] = pack(order_words(3))
        self.assert_verdict(self.run_case("sort-off", case), 1)

    def test_default_without_a_sort_field_is_gate_failed(self):  # ticket 33b: the default run is sorted (owner decision E3)
        case = good("default")
        case["lines"][0] = check_line(599, None)
        self.assert_verdict(self.run_case("default", case), 1)

    def test_default_without_an_order_file_is_gate_failed(self):
        case = good("default")
        del case["dump"]["order-599.bin"]
        self.assert_verdict(self.run_case("default", case), 1)

    def test_default_without_the_order_pass_in_the_graph_is_gate_failed(self):
        case = good("default")
        case["graph"] = graph_text(passes=("Scene update", "Particle step"))
        self.assert_verdict(self.run_case("default", case), 1)

    # --- invalid runs ------------------------------------------------------------------------------------------------------

    def test_signal_is_invalid(self):
        real = subprocess.run

        def killed(*args, **kwargs):
            done = real(*args, **kwargs)  # the fake renderer really runs; only its status is replaced by a signal
            return subprocess.CompletedProcess(done.args, -6)
        self.assert_verdict(self.run_case("orbit", patched_run=killed), 3)
        self.assertEqual(self.summary()["returncode"], -6)

    def test_timeout_is_invalid(self):
        def hung(*args, **kwargs):
            raise subprocess.TimeoutExpired(args[0], backend.TIMEOUT_SECONDS)
        self.assert_verdict(self.run_case("orbit", patched_run=hung), 3)
        self.assertIsNone(self.summary()["returncode"])

    def test_exit_line_disagreeing_with_the_return_code_is_invalid(self):
        case = good("orbit")
        case["exit_line"] = 1
        self.assert_verdict(self.run_case("orbit", case), 3)

    def test_missing_exit_line_is_invalid(self):
        case = good("orbit")
        case["log"] = render(case).replace("EXIT 0\n", "")
        self.assert_verdict(self.run_case("orbit", case), 3)

    def test_malformed_sort_field_is_invalid(self):
        for text in ("sort ok (slices x)", "sort maybe (slices 7, control 120)", "sort ok (slices 7)", "sort ok"):
            with self.subTest(text=text):
                case = good("orbit")
                case["lines"][2] = check_line(179, text)
                self.assert_verdict(self.run_case("orbit", case), 3)

    def test_malformed_particles_line_is_invalid(self):
        case = good("orbit")
        case["lines"][2] = "PARTICLES frame 179 step 180 | count ok | order ok | state ok | " + SORTED_FIELD + " | PASS"
        self.assert_verdict(self.run_case("orbit", case), 3)
        case = good("orbit")
        case["extra"] = "PARTICLES something else\n"
        self.assert_verdict(self.run_case("orbit", case), 3)

    def test_exit_0_with_a_fail_line_is_invalid(self):
        case = good("orbit")
        case["lines"][2] = check_line(179, "sort FAIL (2 of 16, first 3; slices 7, control 120)", "FAIL")
        self.assert_verdict(self.run_case("orbit", case), 3)

    def test_exit_0_with_a_failing_summary_is_invalid(self):
        case = good("orbit")
        case["summary"] = "PARTICLES checks 10 | failures 1 | FAIL\n"
        self.assert_verdict(self.run_case("orbit", case), 3)

    def test_every_k_equal_to_one_is_invalid(self):
        case = good("orbit")
        case["lines"] = [check_line(f, "sort ok (slices 1, control 0)") for f in case["frames"]]
        self.assert_verdict(self.run_case("orbit", case), 3)

    def test_fallback_draws_are_invalid(self):
        case = good("orbit")
        case["pipelines"] = "PIPELINES requests 120 | hits 118 | fallbacks 3 (draws 2) | compiled 2\n"
        self.assert_verdict(self.run_case("orbit", case), 3)

    def test_missing_pipelines_line_is_invalid(self):
        case = good("orbit")
        case["pipelines"] = ""
        self.assert_verdict(self.run_case("orbit", case), 3)

    def test_no_report_is_invalid(self):
        case = good("orbit")
        case["report"] = None
        self.assert_verdict(self.run_case("orbit", case), 3)

    def test_exit_1_without_a_fail_line_is_invalid_on_every_other_rig(self):
        for rig in ("still", "sort-off", "budget"):
            with self.subTest(rig=rig):
                case = good(rig)
                case["code"] = 1
                self.assert_verdict(self.run_case(rig, case), 3)

    # --- crashes of the backend --------------------------------------------------------------------------------------------

    def test_crash_of_the_renderer_start_is_invalid(self):
        def broken(*args, **kwargs):
            raise PermissionError(13, "Permission denied")
        for rig in ("orbit", "rt", "overflow", "default"):
            with self.subTest(rig=rig):
                self.assert_verdict(self.run_case(rig, patched_run=broken), 3)
                self.assertIn("PermissionError", self.summary()["reason"])
                self.assertIsNone(self.summary()["returncode"])
                self.assertEqual(len(self.stderr.strip().splitlines()), 1)

    def test_unwritable_summary_is_invalid_with_one_stderr_line(self):
        with mock.patch.object(backend, "write_summary", side_effect=OSError(28, "No space left on device")):
            code = self.run_case("orbit")
        self.assertEqual(code, 3)
        self.assertEqual(len(self.stderr.strip().splitlines()), 1)
        self.assertIn("No space left on device", self.stderr)

    def test_unwritable_summary_and_a_crash_carry_both_reasons_on_one_line(self):
        def broken(*args, **kwargs):
            raise PermissionError(13, "Permission denied")
        with mock.patch.object(backend, "write_summary", side_effect=OSError(28, "No space left on device")):
            code = self.run_case("orbit", patched_run=broken)
        self.assertEqual(code, 3)
        lines = self.stderr.strip().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertIn("PermissionError", lines[0])
        self.assertIn("No space left on device", lines[0])

    # --- usage -------------------------------------------------------------------------------------------------------------

    def test_usage_errors_exit_2_without_a_run_or_a_summary(self):
        binary, outdir = str(self.renderer), str(self.outdir)
        for arguments in ([binary, outdir], [binary, outdir, "nonsense"], [binary, outdir, "orbit", "extra"],
                          [binary, outdir, "orbit", "--control", "order"], [], [binary, outdir, "orbit", "rt"]):
            with self.subTest(arguments=arguments):
                self.assertEqual(self.run_case("orbit", arguments=arguments), 2)
                self.assertFalse((self.tmp / "argv-main.txt").exists())
                self.assertFalse((self.outdir / "summary.json").exists())

    # --- the wrapper and the registry --------------------------------------------------------------------------------------

    def test_wrapper_text(self):
        text = (REPO / "tools" / "f16_particle_order_check.sh").read_text()
        self.assertTrue(text.startswith("#!/bin/zsh"))
        self.assertIn('exec python3 -I "${0:A:h}/f16_particle_order_check.py" "$@"', text)
        self.assertFalse(os.access(REPO / "tools" / "f16_particle_order_check.sh", os.X_OK))

    def test_registry_lists_the_twelve_keys(self):
        registry = f16_check.load_registry()
        owned = {name for name, spec in registry.keys.items() if spec["owner"] == "32"}
        self.assertEqual(owned, set(KEYS))
        for name, rig in KEYS.items():
            with self.subTest(key=name):
                spec = registry.keys[name]
                self.assertIn(name, registry.activated)
                self.assertEqual(spec["module"], "32")
                self.assertEqual(spec["kind"], "script")
                self.assertIsNone(spec["gate"])
                self.assertIsNone(spec["threshold"])
                self.assertIsNone(spec["scene"])
                self.assertEqual(spec["controls"], [])
                self.assertTrue(spec["gated"])
                self.assertEqual(spec["script"], "tools/f16_particle_order_check.sh")
                self.assertEqual(spec["rig"], rig)
                self.assertIn(rig, backend.RIGS)
        self.assertEqual(sorted(KEYS.values()), sorted(backend.RIGS))


class JudgedFrameFallbacks(unittest.TestCase):
    """Closure attempt 7 (WP EXCL, task 2): the late-async rig omits --pipeline-sync, so its first frame draws with the generic pipeline (F3);
    the fallback draws are judged from the first checked step (report pipelines.lastFallbackFrame), not from start-up.  Failing first:
    the start-up total condemned every such run; a fallback draw in the first checked step still fails."""

    def reason(self, last):
        command = backend.build_command("/bin/phosphor", "/tmp/x", "late-async")
        report = {"particles": {"first_step_frame": 60}, "pipelines": {"fallbackDraws": 8, "lastFallbackFrame": last}}
        return backend.invalid_reason("late-async", False, 0, "PIPELINES requests 120 | hits 118 | fallbacks 1 (draws 8) | compiled 2\nEXIT 0\n", report, ([], [], []), command) or ""

    def test_the_first_frame_draws_pass_and_a_draw_in_a_checked_frame_fails(self):
        self.assertNotIn("fallback", self.reason(0))
        self.assertIn("fallback pipelines served", self.reason(60))
        self.assertNotIn("--pipeline-sync", backend.build_command("/bin/phosphor", "/tmp/x", "late-async"))


if __name__ == "__main__":
    unittest.main()
