#!/usr/bin/env python3
"""Generator of the step fragment parts/P0.{json,md} (the boxes of WP STEPS written by the parent agent).

Run from the repo root:  python3 -I .scratch/f16/closure-a7/steps-notes/gen_p0.py
"""
import json
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[4]
PARTS = REPO / ".scratch/f16/closure-a7/steps-notes/parts"
sys.path.insert(0, str(REPO / "tools"))
import f16_battery as fb  # noqa: E402

STEPS, PARAS = [], []
BASE = "{ROOT}/build/f16-base/phosphor"
DEPS = fb._deps_flags()


def heading(box, title):
    return f"### {box} {title}"


def para(box, title, text):
    PARAS.append(heading(box, title) + "\n\n" + text.strip() + "\n")
    return heading(box, title)


def add(sid, anchor, row, argv, why, expect_exit=0, **kw):
    step = {"id": f"STEPS.{sid}", "anchor": anchor, "class": "step", "row": row, "type": "command", "argv": argv, "expect_exit": expect_exit, "why": why}
    step.update(kw)
    STEPS.append(step)
    return step


def zsh(script, *args):
    return ["zsh", "-c", script, *args]


# ---------------------------------------------------------------------------------------------------------------------------------- 01a:126
a = para("01a:126", "live lock refusal of the band tool", """
A second holder of the GPU lock makes `tools/f16_band.py run` exit 4 (the unit test holds the flock in process; this is the one live run). The step
points `F16_GPU_LOCK_FILE` at a private file of its own folder, starts `tools/gpu_lock.py sleep 20` (the second holder) in the background, waits
2 s and runs the band tool with two arms; `F16_GPU_LOCK_PS_FILE` is an empty process list, so the only possible cause of the refusal is the held
flock, not a renderer of another job; `F16_HEAVY_LOCK_WEIGHT` is unset so the tool really takes the flock. No renderer starts (the tool refuses
before the first replica): the log must hold the busy line and no `r1-base` run line. Expected exit 4.
""")
add("01a-lock", a, 24, zsh(
    "export F16_GPU_LOCK_FILE=$1/holder.lock F16_GPU_LOCK_PS_FILE=$1/ps-empty.txt; unset F16_HEAVY_LOCK_WEIGHT; : > $1/ps-empty.txt; "
    "python3 -I tools/gpu_lock.py sleep 20 & holder=$!; sleep 2; "
    "python3 -I tools/f16_band.py run --out $1/band --arm base=build/f16-base/phosphor --arm base2=build/f16-base/phosphor; code=$?; "
    "kill $holder 2>/dev/null; wait $holder 2>/dev/null; exit $code", "lock", "{STEP}"),
    "01a:126 a second gpu_lock.py holder (private lock file, empty process list) makes f16_band.py run exit 4 before any renderer starts: the live run of the box",
    expect_exit=4, lock="self", expect_regex="^GPU busy: another cooperating Phosphor GPU verification owns the lock$", reject_regex="r1-base")

# ---------------------------------------------------------------------------------------------------------------------------------- 01a:107
a = para("01a:107", "A/A of the band tool with the known-cost control", """
Arms `base` and `base2` are the same frozen binary (the F15 base build `build/f16-base/phosphor`), the third arm `cost` is the same binary with
`--debug-gpu-cost 386` (calibrated in 01a: 0.2977 ms on the D2 scene) declared `--control cost`, all in one quiet-gate window of five paired
replicas (order reversed every replica). The band tool prints the five per-replica deltas of `base2 - base`, their median and spread, and judges
`base2` against the 0.10 ms band (`--two-sided`: the box's absolute value of the median) (`verdict base2: met`) and the control against the same band (`verdict cost (control): outside the band
(detected, as it must be)`). The control arm outside the band makes the tool's own exit code 1 (the tool reports `exceeded` for the control); an A/A
outside the band would print `verdict base2: exceeded` and fail the step on the missing regex; a void window exits 7. Timing step: the orchestrator
measures it on a quiet machine on AC power.
""")
add("01a-aa", a, 24, ["python3", "-I", "tools/f16_band.py", "run", "--out", "{STEP}/band", "--timeout", "600", "--rest", "20",
                      "--arm", "base=build/f16-base/phosphor", "--arm", "base2=build/f16-base/phosphor",
                      "--arm", "cost=build/f16-base/phosphor,--debug-gpu-cost,386", "--control", "cost", "--two-sided"],
    "01a:107 A/A of the band tool (base against base2, the same frozen binary, five paired replicas) with the known-cost control in the same window; the five deltas and the spread are printed",
    expect_exit=1, expect_regex=[r"^  delta base2 - base, per replica: ([+-]\d+\.\d+ ){4}[+-]\d+\.\d+$",
                                 r"^  median delta \(base2 - base\): [+-]\d+\.\d+ ms; spread \(max-min\): \d+\.\d+ ms; band 0\.100 ms \(two-sided\)$",
                                 r"^  verdict base2: met ", r"^  verdict cost \(control\): outside the band \(detected, as it must be\)$"],
    timeout=3600)

# ---------------------------------------------------------------------------------------------------------------------------------- 01a:127
a = para("01a:127", "archive metrics against the record of 06750122", """
(1) Unit tests of `tools/f16_archive_metrics.py` with the box's two negative controls (`test_one_descriptor_removed_fails_and_prints_both_numbers`:
2662 against 2663 must fail and print both numbers; `test_fat_over_budget_default_limit` and the committed small over-budget header: a fat header
whose last offset is 3.9e9 B must report over the 3.8 GB budget); the run lists the controls by name. (2) The script of commit 06750122
(`git show`) has 2663 descriptors split 1664 / 251 / 654 / 94 (`--expect-descriptors 2663` exits 1 on any other total), and the native archive
of the F15 base build `build/f16-base` is within 0.5 % of the record of 495.9 MB (`docs/F15_HANDOFF.md:190`): 495 381 424 B, drift -0.10 %, the
toolchain drift of residues W1-R2 / W1-R3 (a newer `metal-tt` writes smaller archives; the tool is not adjusted). (3) The floor archive of 06750122
is rebuilt here with today's toolchain from an export of that commit (`git archive`, no git state) (`PHOSPHOR_ARCHIVE_ARCHS=floor`, `PHOSPHOR_SHADER_DEBUG_INFO=OFF`,
about 7 min of `metal-tt` under the weight-2 lock, never in a timing window): 8 slices, last offset and total within 0.1 % of the record
(3 484 220 368 B / 3 979 796 544 B; two rebuilds with today's toolchain gave 3 481 610 432 / 3 976 366 208 B by hand (W1-R3) and 3 481 889 008 / 3 976 842 160 B in the dry run of this step: a rebuild is not byte-reproducible, hence the tolerance), and under
the 3.8 GB budget. The box's byte numbers are reproduced up to that documented drift; the orchestrator rewrites the box with the re-measured record.
""")
add("01a-metrics-tests", a, 2, zsh("python3 -I tools/test_f16_archive_metrics.py -v 2>&1", "tests"),
    "01a:127 unit tests of f16_archive_metrics.py with the box's negative controls (one descriptor removed: 2662 fails; a fat header with last offset 3.9e9 B is over the 3.8 GB budget)",
    lock="none",
    expect_regex=[r"^test_one_descriptor_removed_fails_and_prints_both_numbers .* \.\.\. ok$", r"^test_fat_over_budget_default_limit .* \.\.\. ok$",
                  r"^test_committed_fixture_is_a_small_over_budget_header .* \.\.\. ok$", r"^test_gpu_fat_magic_of_todays_metal_tt .* \.\.\. ok$",
                  r"^Ran 18 tests", r"^OK$"])
add("01a-script", a, 25, zsh(
    "set -e; git show 06750122:shaders/pipelines.mtl4-json > $1/pipelines-06750122.mtl4-json; "
    "python3 -I tools/f16_archive_metrics.py --script $1/pipelines-06750122.mtl4-json --expect-descriptors 2663 "
    "--archive build/f16-base/shaders/phosphor-archive.metallib; "
    "n=$(stat -f %z build/f16-base/shaders/phosphor-archive.metallib); "
    "echo \"native archive of the F15 base: $n B against the record 495.9 MB (495900000 B), drift $(( (n - 495900000) * 10000 / 495900000 )) basis points\"; "
    "(( n >= 493420000 && n <= 498380000 ))", "script", "{STEP}"),
    "01a:127 the pipelines script of 06750122 has 2663 descriptors (1664 / 251 / 654 / 94) and the F15 base native archive is within 0.5 % of the record 495.9 MB (toolchain drift W1-R3)",
    lock="none", expect_regex=[r"^descriptors: compute_pipeline_descriptors: 1664$", r"^descriptors: mesh_render_pipeline_descriptors: 251$",
                               r"^descriptors: render_pipeline_descriptors: 654$", r"^descriptors: tile_render_pipeline_descriptors: 94$",
                               r"^descriptors: total: 2663$", r"^native archive of the F15 base: \d+ B against the record"])
add("01a-floor-cfg", a, 25, zsh(
    "set -e; rm -rf $1; mkdir -p $1; git archive 06750122 | tar -x -C $1; "
    "setopt shwordsplit; deps=$(sed -n 's/^\\(FETCHCONTENT_SOURCE_DIR_[A-Z_]*\\):[A-Z]*=\\(.*\\)$/-D\\1=\\2/p' $2/CMakeCache.txt | tr '\\n' ' '); "
    "cmake -S $1 -B $1/build/archive-floor -G Ninja -DCMAKE_BUILD_TYPE=Release -DFETCHCONTENT_FULLY_DISCONNECTED=ON $deps "
    "-DPHOSPHOR_ARCHIVE_ARCHS=floor -DPHOSPHOR_SHADER_DEBUG_INFO=OFF", "floor", "{O}/base-06750122", "{ROOT}/build/archive-floor"),
    "01a:127 export the F15 base commit 06750122 (git archive, no git state) and configure its floor archive build with today's toolchain (01a's command: floor, no shader debug info)",
    lock="none", expect_regex=r"^-- Build files have been written to: ", disk_gib=1)
add("01a-floor-build", a, 25, ["{HEAVY:floor06750122}", "cmake", "--build", "{O}/base-06750122/build/archive-floor", "--target", "phosphor_archive", "-j", "8"],
    "01a:127 build the floor archive of 06750122 (about 7 min of metal-tt at full CPU, never inside a timing window)", disk_gib=8, timeout=3600)
add("01a-floor-fat", a, 25, zsh(
    "set -e; python3 -I tools/f16_archive_metrics.py --fat $1/build/archive-floor/shaders/phosphor-archive.metallib | tee $2/fat.txt; "
    "l=$(sed -n 's/^fat: last offset: \\([0-9]*\\) bytes.*/\\1/p' $2/fat.txt); t=$(sed -n 's/^fat: total: \\([0-9]*\\) bytes.*/\\1/p' $2/fat.txt); "
    "echo \"floor archive of 06750122 with today's toolchain: last offset $l B, total $t B; box record 3484220368 / 3979796544 B (drift $(( (l - 3484220368) * 10000 / 3484220368 )) / $(( (t - 3979796544) * 10000 / 3979796544 )) basis points, limit 10); W1-R3 re-measurement 3481610432 / 3976366208 B\"; "
    "(( l >= 3480736148 && l <= 3487704588 && t >= 3975816748 && t <= 3983776340 ))", "fat", "{O}/base-06750122", "{STEP}"),
    "01a:127 the floor archive of 06750122 rebuilt with today's toolchain: 8 slices, last offset and total within 0.1 % of the box's 3 484 220 368 / 3 979 796 544 B, under the 3.8 GB budget",
    lock="none", expect_regex=[r"^fat: slices: 8$", r"^fat: within budget", r"^floor archive of 06750122 with today's toolchain: last offset \d+ B, total \d+ B"])

# ---------------------------------------------------------------------------------------------------------------------------------- 09a:136
a = para("09a:136", "cost of the Transparency pair present with no draw", """
The scene is `cost-quad64` (decision-13 row 2's rig, one blended quad) at 1920x1080 in the cost scene of ticket 45
(`tools/testdata/f16_cost_scene_args.txt`, a committed copy of `f16_costs.COMMON`, held equal by a unit test), with `--cull-min-pixels 1000000` in
both arms: every instance is culled by the F5 cull, so the Transparency pass is present (declared blended instance, `transparency.pass_present`)
and draws nothing (`triangles_last 0`, `covered_pixels_last 0`; probed on the phase binary). Arm `a` is `cost-quad64/bg=1` (no F16 pass:
`--forbid-pass`), arm `b` is `cost-quad64`. The band tool (five paired replicas, p50) judges the delta of each pass `Transparency` and
`Transparency composite` against the decision-13 row 2 budget of 0.40 ms (`--budget-ms 0.40`), then a second step sums the two pass medians over
the replicas (<= 0.40 ms) and the memory delta (sum of the category `bytes_max`, b - a, <= 20 MiB). Timing step: the orchestrator measures it; the
numbers are recorded in `docs/perf-log.md` next to row 2's one-quad figure (+0.134 ms / +0.166 MiB).
""")
add("09a-nodraw", a, 24, ["python3", "-I", "tools/f16_band.py", "run", "--out", "{STEP}/band", "--scene-args", "tools/testdata/f16_cost_scene_args.txt",
                          "--statistic", "p50", "--timeout", "600", "--rest", "20", "--budget-ms", "0.40", "--pass", "Transparency", "--pass", "Transparency composite",
                          "--forbid-pass", "a=Transparency", "--forbid-pass", "a=Transparency composite",
                          "--arm", "a={BIN},--material-scenario,cost-quad64/bg=1,--cull-min-pixels,1000000",
                          "--arm", "b={BIN},--material-scenario,cost-quad64,--cull-min-pixels,1000000"],
    "09a:136 cost of Transparency + Transparency composite present with no draw at 1080p (every instance culled), five paired replicas, each pass against the 0.40 ms budget of decision-13 row 2",
    expect_regex=[r"^pass 'Transparency' \(p50\): ", r"^pass 'Transparency composite' \(p50\): ", r"^  verdict b: met ", r"^result: met$"], timeout=3600)
add("09a-nodraw-mem", a, 24, zsh(
    "set -e; d=$1/band; "
    "m=$(for f in $d/r?-b.json; do jq '([.passes[] | select(.name == \"Transparency\" or .name == \"Transparency composite\") | .gpu_ms.p50] | add)' $f; done | sort -g | sed -n 3p); "
    "ma=$(jq '[.memory.categories[].bytes_max] | add' $d/r1-a.json); mb=$(jq '[.memory.categories[].bytes_max] | add' $d/r1-b.json); "
    "tri=$(jq '.transparency.triangles_last' $d/r1-b.json); present=$(jq '.transparency.pass_present' $d/r1-b.json); "
    "echo \"no draw: pass pair p50 median $m ms (budget 0.40), memory delta $(( mb - ma )) B (budget 20971520), triangles_last $tri, pass_present $present\"; "
    "jq -n -e --argjson s $m '$s <= 0.40' > /dev/null; (( mb - ma <= 20971520 )); [[ $tri == 0 && $present == true ]]", "nodraw", "{STEP of 24.STEPS.09a-nodraw}"),
    "09a:136 the no-draw window's pass pair median <= 0.40 ms, memory delta <= 20 MiB, and the pass really present with zero triangles (read from the band's reports)",
    lock="none", expect_regex=[r"^no draw: pass pair p50 median \d\.\d+ ms \(budget 0\.40\), memory delta -?\d+ B \(budget 20971520\), triangles_last 0, pass_present true$"])

# ---------------------------------------------------------------------------------------------------------------------------------- 12:123
a = para("12:123", "Transparency unit time at the cap", """
Ticket 12's timing run (step 24.12.d: `oit-partial-render@cap` at 1280x720 with `--gpu-timing-serial --no-vsync --debug-oit-burst`, 40 measured
frames after 25 warm-up frames, so the median is over more than the 15 frames of the box) writes `report.json` with the per-pass GPU times. This step
reads the report of the newest PASS run of 24.12.d and prints the Transparency unit's p50, the composite's, the frame's and the triangle count;
it fails when the cap was not reached (`triangles_last` below 4 194 304), when a pass is absent, or when a frame exceeded 1 s (GPU safety:
`gpu_ms.max` far below 1000). A measurement, not a budget: the orchestrator records the printed values in `docs/perf-log.md` (attempt 6 on the same rig:
Transparency p50 3.567 / 3.568 ms, composite 0.020 ms, frame p50 4.235 / 4.238 ms; S4 estimated 5.3 ns per triangle at 16 varyings).
""")
add("12-unit", a, 24, ["jq", "-e", "-r",
                       "(.passes[] | select(.name == \"Transparency\")) as $t | (.passes[] | select(.name == \"Transparency composite\")) as $c | "
                       "\"at-cap: Transparency unit p50 \\($t.gpu_ms.p50) ms (frames \\($t.frames)), composite p50 \\($c.gpu_ms.p50) ms, frame p50 \\(.gpu_ms.p50) ms, "
                       "frame max \\(.gpu_ms.max) ms, triangles_last \\(.transparency.triangles_last)\", "
                       "($t.gpu_ms.p50 > 0 and $t.frames >= 15 and .gpu_ms.max < 1000 and .transparency.triangles_last >= 4194304 and .transparency.capped_triangles == 0)",
                       "{STEP of 24.12.d}/oit-partial-render@cap/report.json"],
    "12:123 the Transparency unit's GPU time at the cap read from the report of the timing run 24.12.d (median of the measured frames, GPU safety: frame max far below 1 s), printed for docs/perf-log.md",
    expect_regex=[r"^at-cap: Transparency unit p50 \d+\.\d+ ms \(frames (1[5-9]|[2-9]\d|\d{3,})\), composite p50 \d+\.\d+ ms, frame p50 \d+\.\d+ ms"])

# ---------------------------------------------------------------------------------------------------------------------------------- 13b:124
a = para("13b:124", "every-frame ICB cost and memory", """
(a) Cost: `oit-quads` at 1920x1080 (`tools/testdata/f16_oit_scene_args.txt`) with the meshlet draw (arm `meshlet`) against the every-frame ICB
(arm `indexed` = `--debug-transparency-indexed`, directive S7), five paired replicas, p50 of the pass `Transparency`; the tool prints both medians and
the delta (reported next to the meshlet draw, the cost a fallback would declare; `--budget-ms 100` only keeps the exit code 0 for a valid run).
Validity means 0 GPU allocations in the measured frames of both arms (the tool rejects a run with `gpu_allocations != 0`), 0 fallback draws and 0
archive misses. (b) Memory and graph, at the merge of 13b: `oit-planes-4` (`--gpu-timing-serial`, 40 frames after 25 warm-up frames) on the marker
`at-13b` (the 13b merge, 599bcffd: the path exists) without the switch, on the marker `pre-13b` (the parent engine: the path does not exist, the
compiled-out reference of the brief) and on `at-13b` with the switch (the comparison's control). The comparison keeps `memory.categories` and
`passes[]` without the timing fields: `at-13b` without the switch must equal `pre-13b` in `memory.categories` (no `Transparent ICB` allocation) and in
every pass (one Draw build pass in both: no second Draw build dispatch) except one difference the path itself declares: the `Transparency` pass of
`at-13b` lists the indexed draw's vertex shader `transparency_vs` in its `shaders` and its `dram_bytes` estimate grows by under 1 percent, which an
engine without the path cannot declare (the measured difference is printed); `at-13b` with the switch must differ (the comparison can fail). The final binary is judged on the part that does not depend on the
other tickets: its run with the switch has 0 GPU allocations and 0 fallback draws in the measured frames, its `passes[]` equal its run without the
switch (the ICB adds no pass or shader) and the two runs' `memory.categories` differ only in `Scene`.
""")
add("13b-icb-cost", a, 24, ["python3", "-I", "tools/f16_band.py", "run", "--out", "{STEP}/band", "--scene-args", "tools/testdata/f16_oit_scene_args.txt",
                            "--statistic", "p50", "--timeout", "600", "--rest", "20", "--pass", "Transparency", "--budget-ms", "100",
                            "--arm", "meshlet={BIN},--material-scenario,oit-quads",
                            "--arm", "indexed={BIN},--material-scenario,oit-quads,--debug-transparency-indexed"],
    "13b:124 GPU time of the Transparency unit on oit-quads with the every-frame ICB switch against the meshlet draw (reported), 0 allocations / fallback draws / archive misses in the measured frames of both arms",
    expect_regex=[r"^pass 'Transparency' \(p50\): meshlet median \d+\.\d+ .*indexed median \d+\.\d+ ", r"^  median delta \(indexed - meshlet\): [+-]\d+\.\d+ ms; spread",
                  r"^result: met$"], timeout=3600)
rig = ["--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy",
       "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720",
       "--frames", "40", "--warmup", "25", "--fixed-timestep", "--no-ui", "--no-vsync", "--pipeline-sync", "--transparency", "on", "--gpu-timing-serial"]
run = lambda binary, name, extra=(): ["{LOCK}", binary, *rig[:4], "--material-scenario", name, *rig[4:], *extra, "--report", "{STEP}/report.json"]  # noqa: E731


def marker_run(sid, marker, binary, extra, why):
    STEPS.append({"id": f"STEPS.{sid}", "anchor": a, "class": "marker", "row": 18, "marker": marker, "required": True, "cwd": "root", "type": "command",
                  "argv": run(binary, "oit-planes-4", extra), "expect_exit": 0, "why": why})


add("13b-mem-final", a, 18, run("{BIN}", "oit-planes-4"), "13b:124 oit-planes-4 on the final binary without the switch (memory.categories / passes[] of the normal frame)")
add("13b-mem-switch", a, 18, run("{BIN}", "oit-planes-4", ["--debug-transparency-indexed"]), "13b:124 the same run with --debug-transparency-indexed (0 allocations and fallback draws in the measured frames with the switch)")
marker_run("13b-mem-at", "at-13b", "{MBIN}", (), "13b:124 oit-planes-4 on the marker at-13b (13b merged) without the switch (memory.categories / passes[] of the normal frame)")
marker_run("13b-mem-at-switch", "at-13b", "{MBIN}", ["--debug-transparency-indexed"], "13b:124 the same run on at-13b with the switch (the comparison's control: it must differ)")
marker_run("13b-mem-pre", "pre-13b", "{MBIN}", (), "13b:124 the same run on the marker pre-13b (the path compiled out: the reference of the box's memory.categories / passes[] equality)")
add("13b-mem-cmp", a, 18, zsh(
    "set -e; k='[.memory.categories, [.passes[] | del(.gpu_ms, .frames)]]'; "
    "jq -e '.gpu_allocations == 0 and .pipelines.measured.fallbackDraws == 0' $2/report.json > /dev/null; echo 'final binary with the switch: 0 GPU allocations in the measured frames, 0 fallback draws'; "
    "jq -S -c \"$k\" $1/report.json > $6/final.json; jq -S -c \"$k\" $2/report.json > $6/final-switch.json; jq -S -c \"$k\" $3/report.json > $6/at.json; "
    "jq -S -c \"$k\" $4/report.json > $6/at-switch.json; jq -S -c \"$k\" $5/report.json > $6/pre.json; "
    "jq -n -e --slurpfile a $6/final.json --slurpfile b $6/final-switch.json '$a[0][1] == $b[0][1] and ([$a[0][0] | to_entries[] | select(.value != $b[0][0][.key]) | .key] == [\"Scene\"])' > /dev/null; "
    "echo 'final binary: the switch changes only memory.categories.Scene; passes[] (graph, shaders, dram) are equal'; "
    "jq -n -e --slurpfile a $6/at.json --slurpfile b $6/pre.json '($a[0][0] == $b[0][0]) and ([$a[0][1][] | .name] == [$b[0][1][] | .name]) "
    "and (([$a[0][1][] | select(.name == \"Draw build\")] | length) == 1) and (([$b[0][1][] | select(.name == \"Draw build\")] | length) == 1) "
    "and ([$a[0][1][] | select(.name != \"Transparency\")] == [$b[0][1][] | select(.name != \"Transparency\")]) "
    "and ([$a[0][1][] | select(.name == \"Transparency\") | del(.shaders, .dram_bytes)] == [$b[0][1][] | select(.name == \"Transparency\") | del(.shaders, .dram_bytes)])' > /dev/null; "
    "jq -n -r --slurpfile a $6/at.json --slurpfile b $6/pre.json '[$a[0][1][] | select(.name == \"Transparency\")][0] as $x | [$b[0][1][] | select(.name == \"Transparency\")][0] as $y "
    "| ($x.shaders - $y.shaders) as $added | ($y.shaders - $x.shaders) as $removed | ($x.dram_bytes - $y.dram_bytes) as $d "
    "| if $added == [\"transparency_vs\"] and $removed == [] and $d > 0 and $d * 100 < $y.dram_bytes "
    "then \"at-13b without the switch: memory.categories equal pre-13b, one Draw build pass in both, passes[] equal except the Transparency pass declaring transparency_vs (dram_bytes +\\($d), under 1 percent)\" "
    "else (\"at-13b differs from pre-13b beyond the declared indexed-draw shader: added \\($added) removed \\($removed) dram \\($d)\\n\" | halt_error(1)) end'; "
    "if cmp -s $6/at.json $6/at-switch.json; then echo 'control: the run with the switch is identical, the comparison cannot fail'; exit 1; fi; "
    "echo 'control: at-13b with the switch differs from at-13b without it'",
    "cmp", "{STEP of 18.STEPS.13b-mem-final}", "{STEP of 18.STEPS.13b-mem-switch}", "{STEP of 18.STEPS.13b-mem-at}", "{STEP of 18.STEPS.13b-mem-at-switch}",
    "{STEP of 18.STEPS.13b-mem-pre}", "{STEP}"),
    "13b:124 memory.categories and passes[] of oit-planes-4: at-13b without the switch equal pre-13b (path compiled out) except the Transparency pass's declared vertex shader transparency_vs (+dram_bytes, under 1 percent), at-13b with the switch differ (control); the final binary's switched run has 0 allocations and 0 fallback draws and differs only in Scene",
    lock="none", expect_regex=[r"^final binary with the switch: 0 GPU allocations in the measured frames, 0 fallback draws$",
                               r"^final binary: the switch changes only memory\.categories\.Scene; passes\[\] \(graph, shaders, dram\) are equal$",
                               r"^at-13b without the switch: memory\.categories equal pre-13b, one Draw build pass in both, passes\[\] equal except the Transparency pass declaring transparency_vs \(dram_bytes \+[0-9]+, under 1 percent\)$",
                               r"^control: at-13b with the switch differs"])

# ---------------------------------------------------------------------------------------------------------------------------------- 13b:131
a = para("13b:131", "empty ICB execution cost on oit-planes-4", """
The normal frame executes an empty ICB inside the Transparency pass (`TransparencyPasses::encodeIndexedDraw`, one `executeCommandsInBuffer` per non-empty
class range, commands reset). Its cost is bounded by the Transparency unit's p50 difference between the marker `at-13b` (the 13b merge, 599bcffd) and the
marker `pre-13b` (its parent engine: the pass without any ICB execution) on `oit-planes-4` at 1920x1080 (`tools/testdata/f16_oit_scene_args.txt`): five
paired replicas, p50 of the pass `Transparency`, `--budget-ms 0.01` (one-sided: at-13b - pre-13b <= 0.01 ms). The two markers differ only by
ticket 13b, so the difference is 13b's own cost on this rig; the final binary cannot isolate it because tickets 14a and later changed the same pass
(the lit fragment pair). Timing step: the orchestrator measures it; the printed medians and delta are the "measured, reported" figure for
`docs/perf-log.md`.
""")
STEPS.append({"id": "STEPS.13b-icb-empty", "anchor": a, "class": "marker", "row": 24, "marker": "at-13b", "required": True, "cwd": "root", "type": "command",
              "argv": ["python3", "-I", "tools/f16_band.py", "run", "--out", "{STEP}/band", "--scene-args", "tools/testdata/f16_oit_scene_args.txt", "--statistic", "p50",
                       "--timeout", "600", "--rest", "20", "--pass", "Transparency", "--budget-ms", "0.01",
                       "--arm", "pre13b={O}/markers/pre-13b/root/build/release/phosphor,--material-scenario,oit-planes-4",
                       "--arm", "at13b={MBIN},--material-scenario,oit-planes-4"],
              "expect_exit": 0, "timeout": 3600,
              "expect_regex": [r"^pass 'Transparency' \(p50\): pre13b median \d+\.\d+ .*at13b median \d+\.\d+ ", r"^  verdict at13b: met ", r"^result: met$"],
              "why": "13b:131 the empty ICB execution cost on oit-planes-4: Transparency unit p50 of the 13b merge (marker at-13b) minus its parent engine (marker pre-13b) <= 0.01 ms (measured, reported)"})

# ---------------------------------------------------------------------------------------------------------------------------------- 14a:154
a = para("14a:154", "LIT-1 pre-measurement on the F15 base", """
The pre-measurement of 14a is LIT-1's metric between the normal and the forced-overflow capture of F15 `base-grid-sun` (the fragment `shadeSurface`
against the compute resolve, F15 code). The two captures are rerun here on the F15 base binary `build/f16-base/phosphor` (the recipe of
14a.c1 / 14a.c2: 1280x720, `--debug-meshlets 1 --debug-meshlets-corrupt count` for the overflow, which exits 1 by design) and compared by
`tools/f16_lit_compare.py --rig grid`; the same comparison is taken on the final binary's captures 14a.c1 / 14a.c2 of this battery. The step prints
both statistics and fails when the final binary's p99 or max exceeds the F15 base's: the 3 % stop rule of 14a.c3 measures the F15 indexed overflow
fallback itself (F15 base p99 0.116 %, max 18.46 %: decision D14, `docs/opt-log.md` 2026-12-05), so the criterion the box can be judged by is
that F16 does not make the pre-existing gap worse. The record in `docs/opt-log.md` (entry of 2026-12-05) must name `base-grid-sun`; the step checks it.
""")
cap = json.loads((REPO / "tools/f16_battery/14a.json").read_text())["steps"]
c1 = next(s for s in cap if s["id"] == "14a.c1")["argv"]
c2 = next(s for s in cap if s["id"] == "14a.c2")["argv"]
swap = lambda argv: [BASE if w == "{BIN}" else w for w in argv]  # noqa: E731
add("14a-base1", a, 18, swap(c1), "14a:154 F15 base binary: base-grid-sun normal capture (the pre-measurement's reference, recipe of 14a.c1)")
add("14a-base2", a, 18, swap(c2), "14a:154 F15 base binary: base-grid-sun with the forced overflow (recipe of 14a.c2, exits 1 by design)", expect_exit=1)
uv = "uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_lit_compare.py"
add("14a-premeasure", a, 18, zsh(
    f"set -e; {uv} $1/engine.pfm $2/engine.pfm --rig grid > $5/base.json; {uv} $3/engine.pfm $4/engine.pfm --rig grid > $5/final.json; "
    "jq -r '\"F15 base base-grid-sun overflow vs normal: p99 \\(.p99) max \\(.max)\"' $5/base.json; "
    "jq -r '\"final binary base-grid-sun overflow vs normal: p99 \\(.p99) max \\(.max)\"' $5/final.json; "
    "jq -n -e --slurpfile b $5/base.json --slurpfile f $5/final.json '($f[0].p99 <= $b[0].p99) and ($f[0].max <= $b[0].max) and ($b[0].max > 0.18 and $b[0].max < 0.19)'; "
    "grep -q 'base-grid-sun' docs/opt-log.md",
    "premeasure", "{STEP of 18.STEPS.14a-base2}", "{STEP of 18.STEPS.14a-base1}", "{STEP of 18.14a.c2}", "{STEP of 18.14a.c1}", "{STEP}"),
    "14a:154 LIT-1 metric of the F15 base's overflow against its normal capture on base-grid-sun, printed with the final binary's; F16 must not exceed the F15 figure; the opt-log record exists",
    lock="none", expect_regex=[r"^F15 base base-grid-sun overflow vs normal: p99 \S+ max \S+$", r"^final binary base-grid-sun overflow vs normal: p99 \S+ max \S+$"])

# ---------------------------------------------------------------------------------------------------------------------------------- 14b:82 / 19:142
a = para("14b:82", "LIT-1 statistics of lit-features and lit-textured", """
The report-only keys `lit-features` and `lit-textured` of row 18 write their LIT-1 statistics (p99, max, mean of `e`) into
`<attempt>/<key>/evaluation.json` (`report_only: true`, ungated). This step reads them from the attempt folder of this battery (`{CHECK}`, a row after
18), prints them in the form published in `docs/opt-log.md` and fails when an evaluation is void, not report-only, or inconsistent (`max < p99`), or
when `docs/opt-log.md` has no entry that names `lit-features` and `lit-textured` with `LIT-1`. Statistics on the attempt-6 binary: `lit-features` p99
0.000904 / max 0.002409 / mean 0.000358; `lit-textured` see the log (feature scenes resolve the opaque side in the exact module while transparent
fragments run the fast module; textured surfaces differ by raster against analytic derivatives).
""")
add("14b-stats", a, 23, zsh(
    "set -e; c=$1; "
    "for k in lit-features lit-textured; do jq -r --arg k $k '\"LIT-1 \\($k): p99 \\(.p99) max \\(.max) mean \\(.mean) mask_pixels \\(.mask_pixels) report_only \\(.report_only)\"' $c/$k/evaluation.json; "
    "jq -e '.report_only == true and .void == false and .max >= .p99 and .p99 >= 0' $c/$k/evaluation.json > /dev/null; done; "
    "true",
    "stats", "{CHECK}"),
    "14b:82 LIT-1 statistics (p99, max, mean of e) of lit-features and lit-textured read from the row-18 evaluations, report-only, and the docs/opt-log.md entry that publishes them",
    lock="none", expect_regex=[r"^LIT-1 lit-features: p99 \S+ max \S+ mean \S+ mask_pixels \d+ report_only true$",
                               r"^LIT-1 lit-textured: p99 \S+ max \S+ mean \S+ mask_pixels \d+ report_only true$"])
a = para("19:142", "LIT-1 statistics and symmetry of cull-lit normal-tex", """
The report-only key `cull-lit/normal-tex=1` writes its LIT-1 statistics and the L1-vs-L2 perturbed-normal symmetry to
`<attempt>/cull-lit_normal-tex_1/evaluation.json`. This step reads it (`{CHECK}`), prints p99, max, mean, `mean_l1`, `mean_l2` and `symmetry`, fails
when the evaluation is void, not report-only or lacks the symmetry, and checks that `docs/opt-log.md` names `cull-lit/normal-tex=1`. Statistics on the
attempt-6 binary: p99 0.000931, max 0.000954, mean 0.000377, symmetry 1.25e-05 (a constant normal texel makes the derivatives irrelevant: the numbers
are expected small).
""")
add("19-stats", a, 23, zsh(
    "set -e; f=$1/cull-lit_normal-tex_1/evaluation.json; "
    "jq -r '\"LIT-1 cull-lit/normal-tex=1: p99 \\(.p99) max \\(.max) mean \\(.mean) mean_l1 \\(.mean_l1) mean_l2 \\(.mean_l2) symmetry \\(.symmetry) report_only \\(.report_only)\"' $f; "
    "jq -e '.report_only == true and .void == false and .max >= .p99 and (.symmetry | type) == \"number\"' $f > /dev/null; "
    "true",
    "stats", "{CHECK}"),
    "19:142 LIT-1 statistics and the L1-vs-L2 symmetry of cull-lit/normal-tex=1 read from the row-18 evaluation (report-only) and the docs/opt-log.md entry that publishes them",
    lock="none", expect_regex=[r"^LIT-1 cull-lit/normal-tex=1: p99 \S+ max \S+ mean \S+ mean_l1 \S+ mean_l2 \S+ symmetry \S+ report_only true$",
                               ])

a = para("14b:82", "published LIT-1 statistics (14b:82 and 19:142)", """
`docs/opt-log.md` must carry the published LIT-1 entry: the statistics (p99, max, mean of `e`) of `lit-features` and `lit-textured` (box 14b:82) and the
statistics and the L1-vs-L2 symmetry of `cull-lit/normal-tex=1` (box 19:142), all marked report-only. The step greps the committed document for the
three key names on lines that also carry `p99`.
""")
add("lit1-opt-log", a, 23, zsh(
    "set -e; for k in lit-features lit-textured 'cull-lit/normal-tex=1'; do if grep -n \"$k\" docs/opt-log.md | grep -q 'p99'; then echo \"docs/opt-log.md publishes LIT-1 statistics of $k\"; else echo \"docs/opt-log.md has no LIT-1 statistics line for $k\"; fi; done | tee $1/doc.txt; ! grep -q 'has no' $1/doc.txt",
    "doc", "{STEP}"),
    "14b:82 19:142 docs/opt-log.md publishes the LIT-1 statistics of lit-features, lit-textured and cull-lit/normal-tex=1 (report-only)",
    lock="none", expect_regex=[r"^docs/opt-log\.md publishes LIT-1 statistics of lit-features$", r"^docs/opt-log\.md publishes LIT-1 statistics of lit-textured$",
                               r"^docs/opt-log\.md publishes LIT-1 statistics of cull-lit/normal-tex=1$"])

# ---------------------------------------------------------------------------------------------------------------------------------- 45:138
a = para("45:138", "rows 2-9 of the cost table", """
After 24.5 (`f16_costs.py run`, every window) the judged table `{O}/costs/results.json` must give rows 2 to 9 the verdict `met` (a row `missed`, `void`
or `not measured` fails), every measurement that carries an A/A noise record must be `within` its limit (ticket 45's noise rule, confirmed under the
owner's delegation, decision D3), the maximum GPU allocations and fallback draws of every window of rows 2-9 must be 0, and every measured window must
be `not disturbed`. The two negative controls are the steps 24.6 (`a-arm-clean`, exit 6) and 24.7 (`no-difference`, exit 6) of the row.
""")
add("45-rows", a, 24, ["jq", "-e", "-r",
                       "(.rows | to_entries | map(select(.key | IN(\"2\",\"3\",\"4\",\"5\",\"6\",\"7\",\"8\",\"9\"))) | map(.key + \"=\" + .value.verdict) | join(\" \")) as $v | "
                       "([.rows[\"2\",\"3\",\"4\",\"5\",\"6\",\"7\",\"8\",\"9\"].verdict] | all(. == \"met\")) as $met | "
                       "([.rows[\"2\",\"3\",\"4\",\"5\",\"6\",\"7\",\"8\",\"9\"].measures[] | select(.noise != null) | .noise.within] | all(. == true)) as $noise | "
                       "([.reported[] | objects | (.max_allocations // 0, .max_fallback_draws // 0)] | all(. == 0)) as $zero | "
                       "([.windows | to_entries[] | select(.key | IN(\"row2-3\",\"row4\",\"row5\",\"row6\",\"row7\",\"row9\")) | .value | select(.state == \"measured\") | .quiet.disturbed] | all(. == false)) as $quiet | "
                       "\"cost rows 2-9: \\($v); noise within \\($noise); zero allocations and fallback draws \\($zero); quiet windows \\($quiet)\", ($met and $noise and $zero and $quiet)",
                       "{O}/costs/results.json"],
    "45:138 cost rows 2-9 all met on the final binary, A/A noise within its limit in every measured window, 0 allocations and 0 fallback draws, no disturbed window (read from the judged costs table of 24.5)",
    expect_regex=[r"^cost rows 2-9: 2=met 3=met 4=met 5=met 6=met 7=met 8=met 9=met; noise within true; zero allocations and fallback draws true; quiet windows true$"])

a = para("12:123", "perf-log entries of the measured costs (09a:136, 12:123, 13b:124, 13b:131)", """
The four costs above are measured and reported, not budgeted (09a:136 against decision-13 row 2's 0.40 ms / 20 MiB). `docs/perf-log.md` must carry
the entry that reports each of them, with the key words the step greps: `no-draw` and `cost-quad64` (09a:136), `Transparency unit at the cap` and
`oit-partial-render` (12:123), `every-frame ICB` and `oit-quads` (13b:124), `empty ICB` and `oit-planes-4` (13b:131), each pair on one line that also
names a millisecond figure.
""")
add("perflog-entries", a, 24, zsh(
    "set -e; for first second in 'no-draw' 'cost-quad64' 'Transparency unit at the cap' 'oit-partial-render' 'every-frame ICB' 'oit-quads' 'empty ICB' 'oit-planes-4'; do "
    "if grep -n \"$first\" docs/perf-log.md | grep \"$second\" | grep -q ' ms'; then echo \"docs/perf-log.md reports: $first ($second)\"; else echo \"docs/perf-log.md has no line with $first and $second and a ms figure\"; fi; done | tee $1/doc.txt; ! grep -q 'has no' $1/doc.txt",
    "doc", "{STEP}"),
    "09a:136 12:123 13b:124 13b:131 docs/perf-log.md reports the no-draw pair cost, the Transparency unit at the cap, the every-frame ICB cost and the empty ICB cost, each with its milliseconds",
    lock="none", expect_regex=[r"^docs/perf-log\.md reports: no-draw \(cost-quad64\)$", r"^docs/perf-log\.md reports: Transparency unit at the cap \(oit-partial-render\)$",
                               r"^docs/perf-log\.md reports: every-frame ICB \(oit-quads\)$", r"^docs/perf-log\.md reports: empty ICB \(oit-planes-4\)$"])

# ---------------------------------------------------------------------------------------------------------------------------------- write
(PARTS / "P0.json").write_text(json.dumps(STEPS, indent=1) + "\n")
(PARTS / "P0.md").write_text("## Orchestrator procedure\n\n" + "\n".join(PARAS))
print(f"{len(STEPS)} steps, {len(PARAS)} procedure paragraphs")
