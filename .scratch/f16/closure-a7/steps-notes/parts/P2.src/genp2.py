"""Generate P2.json (steps) and P2.md (procedure) of the closure fragment of fork P2 from p2lib's snippets."""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p2lib as L  # noqa: E402

PARTS = HERE.parent   # steps-notes/parts of this tree

STEPS = []
HEADINGS = {}   # "<ticket>:<line>" -> (title, paragraph)


def anchor_of(box):
    return "### " + box + " " + HEADINGS[box][0]


def add(box, label, row, type_, why, **fields):
    step = {"id": "STEPS." + label, "anchor": anchor_of(box), "class": "step", "row": row, "type": type_}
    step.update(fields)
    step["why"] = box + " " + why
    STEPS.append(step)
    return step["id"]


def cmd_gpu(box, label, script, why, expect_regex=None, reject=True, env=None, timeout=900, async_why=None):
    fields = {"argv": ["{LOCK}", "zsh", "-c", script], "lock": "gpu_lock", "expect_exit": 0, "expect_regex": expect_regex or ["^EXIT 0$"], "timeout": timeout}
    if env:
        fields["env"] = env
    if async_why:   # decision D1 refined: shader validation without --pipeline-sync on a run whose judge reads no image
        fields.update({"async": True, "async_why": async_why})
    if reject:
        fields["reject_regex"] = L.REJECT_VALIDATION
    return add(box, label, 18, "command", why, **fields)


def cmd_cpu(box, label, script, why, row=18, expect_exit=0, expect_regex=None, timeout=300):
    return add(box, label, row, "command", why, argv=["zsh", "-c", script], lock="none", expect_exit=expect_exit, expect_regex=expect_regex or [], timeout=timeout)


def clean(step):
    if step.get("expect_regex") == []:
        del step["expect_regex"]
    return step


# ============================================================ headings (title + procedure paragraph), the anchors quote the titles
HEADINGS["23:169"] = ("pyramid presence run without --pipeline-sync", (
    "Run `STEPS.23-169-run`, `STEPS.23-169-first` and `STEPS.23-169-ctl` (GPU, one process each under the gpu lock), then `STEPS.23-169-judge` (CPU). "
    "The run is the `pyr-checker` fixture of tools/f16_pyramid_check.py (1280x720, visibility, mesh, legacy lighting) with `--debug-opaque-pyramid` and "
    "`--no-pipeline-archive`, WITHOUT `--pipeline-sync`, 120 frames (the ticket says 60: the claims are frame-count independent and the judge needs "
    "deferred < frames, so the run is longer than the minimum), API + shader validation (an `async: true` step under decision D1 as refined: shader "
    "validation without `--pipeline-sync` is allowed because the judge reads counts, compile indices and graph dumps, never an image), with `--report`, "
    "`--frame-trace` and `--dump-graph`. "
    "`STEPS.23-169-first` is a one-frame run whose dump is the graph of frame 0; `STEPS.23-169-ctl` is the same 120-frame run WITH `--pipeline-sync` (the "
    "ticket's negative control). The judge requires: 0 < `pyramid_deferred_frames_total` < frames; exactly ONE FrameGraphCompile row after frame 0 "
    "(frame-trace flag bit 2) and its frame index equal to the deferred count; positive `pyramid_bytes`; the pass node of the final dump present and "
    "absent from the first-frame dump; and in the control `pyramid_deferred_frames_total` 0, no compile row after frame 0 and the pass present. The "
    "renderer steps reject any `Validation Error`, `Invalid Metal usage`, `GPU feedback failure`, `GPU timeout`, `command buffers failed` or `[ERROR]` "
    "line and need the last line `EXIT 0`. Expected verdict PASS. The 'one extra compile' claim is the ticket's; if the dry run shows another graph-key "
    "change (the judge prints the compile frames), report it as a finding instead of loosening the judge."))
HEADINGS["23:174"] = ("pyramid absence on the visibility-path set", (
    "Run `STEPS.23-174-absence` (CPU, after the row-18 absence rigs have run: it reads `{CHECK}/absence`, `absence@exact`, `absence@f15-sun` and "
    "`absence@f15-rt` and the F13/F14 subset `{STEP of 9.22b.c3}`): in each of the 10 rig cases the new binary's `transparency.pyramid_bytes` is 0, "
    "its graph dump has no `Opaque colour pyramid` pass node and `pipelines.requests` equals the base binary's; in each of the 5 F13/F14 cases "
    "`pyramid_bytes` is 0. The Sponza D2 dump is `absence/sponza-d2-new.dot` (and the 8-frame `sponza-d2-short-new.dot`). The negative control is "
    "`STEPS.23-174-ctl-run` (the same Sponza D2 command at 1080p, 8 frames, with `--debug-opaque-pyramid`, GPU) followed by `STEPS.23-174-ctl-neg`, "
    "which applies the SAME per-case predicate to the flagged run and must exit 1 (`ABSENCE-FAIL ... the flagged run has the pass`, "
    "`pyramid_bytes` 22117240). The remaining clauses of the box are covered by existing steps and need no new step: `visual_check` 8 benches 0 px "
    "= row 4 step 4.1; `archive_check` full (no miss, no compiler call) = row 6 step 6.1; exactness against 01b = row 7 step 7.2. Expected verdict PASS."))
HEADINGS["23:178"] = ("level capture path and hdr identity", (
    "Run `STEPS.23-178-levels` (CPU): reads the row-18 folder `{CHECK}/pyr-checker@levels` and checks that `summary.json` is a pass (exit 0, every "
    "renderer return code 0, the repeat identity equal), that `script-result.json` records the `box` control as failing (1), and that the PFM header "
    "of every level 0..10 of both arms has the size `max(W >> l, 1) x max(H >> l, 1)` (1280x720 -> 640x360 -> ... -> 40x22 -> ... -> 1x1; "
    "1920x1080 -> ... -> 120x67 -> ... -> 1x1: the odd sizes 45 -> 22 and 135 -> 67 included) without the size exception. The `hdr` identity cannot "
    "be run on the `pyr-checker` scene before ticket 23 (the scene does not exist there, brief 23 R11): `STEPS.23-178-hdr` runs tools/f16_exact.sh "
    "with `EXTRA=--debug-opaque-pyramid` (the five F15 exactness captures, hdr signal, the pyramid ON), `STEPS.23-178-hdr-cmp` requires the five PFMs "
    "to be byte-identical to 01b's `build/f16-baseline/exact`, and `STEPS.23-178-hdr-neg` is the control that `cmp` can tell two scenes apart (exit "
    "1). The patched negative control of the box (the level-1 slot left at the render size, a local patch that must throw `invalid_argument` and "
    "exit 1) is closed by WP CTRL's patch-run step for ticket 23, not here. Expected verdict PASS (levels, hdr-cmp) and PASS with exit 1 (hdr-neg)."))
HEADINGS["23b:132"] = ("depth copy absence on the visibility-path set", (
    "Run `STEPS.23b-132-absence` (CPU, same sweep as 23:174 with the depth-copy fields): in the 10 rig cases and 5 F13/F14 cases "
    "`transparency.opaque_depth_bytes` is 0, no `Opaque depth copy` and no `Opaque depth copy check` pass node exists in the new binary's dump and "
    "the PIPELINES request count equals the base binary's. Negative control: `STEPS.23b-132-ctl-run` (the Sponza D2 command at 1080p, 8 frames, with "
    "`--debug-opaque-depth 1000`, GPU) and `STEPS.23b-132-ctl-neg`, which applies the same predicate to the flagged run and must exit 1. Existing "
    "steps cover `visual_check` 8 benches 0 px (4.1) and 0 px against 01b (7.2). Expected verdict PASS."))
HEADINGS["23b:136"] = ("depth copy presence runs without --pipeline-sync", (
    "Run `STEPS.23b-136-run` (a: the Sponza fixture of tools/f16_depth_copy_check.py, 1280x720, `--debug-opaque-depth 1000 --no-pipeline-archive`, no "
    "`--pipeline-sync`, 240 frames, API + shader validation: an `async: true` step under decision D1 as refined, the judge reads no image), "
    "`STEPS.23b-136-first` (one frame, the dump of frame 0), `STEPS.23b-136-ctl` (a with "
    "`--pipeline-sync`, the negative control) and `STEPS.23b-136-check` (b: `--debug-opaque-depth 4`, no `--pipeline-sync`, 240 frames, API + shader validation, `async: true`: the judge reads the engine's DEPTHCOPY lines, no image), then "
    "`STEPS.23b-136-judge` (CPU). The ticket says 60 frames; 240 keeps the run long enough for the Sponza pipelines to finish compiling while the copy "
    "is pending (the judge needs deferred < frames). Judged: (a) 0 < `opaque_depth_deferred_frames_total` < frames, exactly one FrameGraphCompile "
    "after frame 0 at the deferred index, the pass node in the final dump and not in the first-frame dump, no DEPTHCOPY line at all; control: deferred "
    "0 and no compile after frame 0; (b) one DEPTHCOPY line per check frame (frames / 4), each either `| PASS` (mismatches 0) or `| absent`, no FAIL, "
    "at least one PASS, and exactly deferred / 4 `absent` lines (the check frames before the copy exists). Expected verdict PASS; the last assertion "
    "is derived (a check frame f < deferred has no copy): if the dry run is off by one, relax it to the ticket's wording, not the others."))
HEADINGS["26b:106"] = ("published F15 raster table of ticket 26b", (
    "Run `STEPS.26b-106-table` (CPU, row 8, after `8.26b.f`): it requires the four sections `transmission-thin-volume`, `transmission-thin-rough`, "
    "`transmission-roughness-ior`, `transmission-glass-behind-glass` in `{STEP of 8.26b.f}/summary.md`, four `worst object mean` and four `pooled glass "
    "mask` lines and at least four per-object rows, and prints them (per-object mean and p95 against Mitsuba, published not gated). The numbers go "
    "into `docs/F16_HANDOFF.md` (text drafted in P2.notes.md with the attempt-5 values; replace them with the values this step prints). Expected "
    "verdict PASS (the published runs end EXPECTED_RED_CONFIRMED, exit 0)."))
HEADINGS["27:119"] = ("published F15 raster table and analytic slab gap of ticket 27", (
    "Run `STEPS.27-119-table` (CPU, row 8, after `8.27.h`): the three sections `transmission-roughness-ior`, `transmission-attenuation`, "
    "`transmission-single-sided` of `{STEP of 8.27.h}/summary.md`, worst / pooled lines and per-object rows printed. Run `STEPS.27-119-s3` (CPU, "
    "mitsuba under uv): `tools/f16_raster_reference.py selftest --only S3` prints ticket 25's analytic slab gap (declared model against the exact "
    "two-refraction slab; attempt-7 dry-run value on this binary: mean 2.70e-02, max 7.38e-02, published, not asserted). Expected verdict PASS for both."))
HEADINGS["31a:150"] = ("counts of the late-async-compile run", (
    "Run `STEPS.31a-150-late-async` (f16-run, own folder): the key `particles-pool-late@async-compile` (late scene, no `--pipeline-sync`, "
    "`particles-counts-held` kind) compares `alive_last`, `spawned_total`, `dropped_total` and capacity at the last frame with `particle_resim_cli` "
    "at `steps_total`, needs `deferred_frames_total` > 0 and `gpu_allocations` 0, and its control `seed-plus-one` must differ. The row-18 partition "
    "excludes this key (rows.json exclusions 18 / 19 / 22): the exclusion reason was a tool-rule defect, fixed in tools/f16_check.py "
    "(`capture_window_measured`: a capture frame inside the warm-up of a key that omits `--pipeline-sync` is judged on the report's measured "
    "fallback draws, as the engine waits for the final pipelines before every capture frame). The seven other runs of the box (meshlet, overflow, "
    "Apple9, `--rt on`, async, transients, late) are met in attempt 6 (`f16-check/a1/results.json`: counts equal, `seed-plus-one` fails the gate). "
    "Expected verdict green; if `deferred_frames_total` is 0 on the device the key's own held check fails and the box stays open."))
HEADINGS["31a:154"] = ("held frames of the late-async-compile run", (
    "Run `STEPS.31a-154-creation-run` (GPU: the late fixture stopped on the creation frame, `--frames 121`, report + graph dump) and "
    "`STEPS.31a-154-creation-judge` (CPU): the graph of frame 120 has no `Particle step` pass node, `deferred_frames_total` >= 1, `steps_total` 0, "
    "`spawned_total` 0. Run `STEPS.31a-154-held` (CPU) on `STEPS.31a-150-late-async`'s report: every frame from the emitters' frame (120) to the end "
    "is either held (no step: `deferred_frames_total`) or steps, i.e. `first_step_frame` = 120 + deferred and `steps_total` = 600 - "
    "`first_step_frame`, with `gpu_allocations` 0 and 0 measured fallback draws; the counts equal the CLI at `steps_total` in 31a:150's step. The "
    "patched negative control `step-on-held` (the emit clocks advance during held frames; the counts must differ from the CLI) is closed by WP CTRL's "
    "patch-run step, not here. Expected verdict PASS."))
HEADINGS["31b:82"] = ("pause rig positive half", (
    "Run `STEPS.31b-82-pause` (CPU, row 18, after the partition): on `{CHECK}/particles-pool-pause`, `summary.json` is exit 0 with `steps_total` 600, "
    "0 ULP, 630 check frames each with an empty `failed_fields` and 32 dumps compared (the 31 dumps of frames 399-429 and `pool-629.bin`); the 31 "
    "dumps `pool-399..429.bin` are byte-identical to each other (`cmp`), every `pool-N.json` of them says `\"step\": 400`, and `pool-629.bin` is "
    "byte-identical to the un-paused `particles-pool`'s `pool-599.bin`. The patched negative control `pause-kills` (E1 destroyed at frame 410) is "
    "closed by CTRL's step for manual id 26.31c.e. Expected verdict PASS (verified on the attempt-6 evidence)."))
HEADINGS["32:124"] = ("histogram reset positive half", (
    "Run `STEPS.32-124-still` (CPU, row 18): on `{CHECK}/particles-pool-orbit@still`, `summary.json` is exit 0, 63 check frames, no failed field; the "
    "three consecutive check frames 409, 419, 429 of the held camera (STILL_WINDOW of tools/f16_particle_order_check.py) have byte-identical "
    "`order-N.bin` and `pool-N.bin`. The patched negative control `no-clear` (`particle_order_clear` not dispatched, the run must exit 1) is closed by "
    "CTRL's step for manual id 26.32.c. Expected verdict PASS (verified on the attempt-6 evidence)."))
HEADINGS["34:148"] = ("resting contact positive half", (
    "Run `STEPS.34-148-rest` (CPU, row 18): on `{CHECK}/particles-bounce`, `summary.json` is exit 0 with `min_y_m` >= -kRestTolerance (the value of "
    "`PARTICLE_REST_TOLERANCE` read from src/renderer/gpu_types.h: 0.001 m; the attempt-6 minimum is +9.96e-05 m), `collided_total` > 0 (2779) and "
    "255 compared steps. The patched negative control `rest-strict` (rule 4 with `d0 >= 0` and no clamp: at least one particle below y = -0.1 m) "
    "is closed by CTRL's step for manual id 26.34.c. Expected verdict PASS (verified on the attempt-6 evidence)."))

# ============================================================ steps
# ---- 23:169
PYR_RUN = L.gpu_run("{BIN} " + L.PYR_FIXTURE + " --frames 120 " + L.PYR_TAIL + " --no-pipeline-archive --debug-opaque-pyramid "
                    "--report {STEP}/report.json --frame-trace {STEP}/trace.csv --dump-graph {STEP}/final.dot")
cmd_gpu("23:169", "23-169-run", PYR_RUN, "the pyr-checker fixture with --debug-opaque-pyramid and --no-pipeline-archive, WITHOUT --pipeline-sync, 120 frames, API + shader validation (async: decision D1 refined) (the ticket: 60 frames)",
        env=L.VALIDATE_ENV, async_why="box 23:169 wants this run without --pipeline-sync and with 0 validation messages; the judge reads deferred-frame counts, "
                                    "compile indices and graph dumps, never an image")
cmd_gpu("23:169", "23-169-first", L.gpu_run("{BIN} " + L.PYR_FIXTURE + " --frames 1 " + L.PYR_TAIL + " --no-pipeline-archive --debug-opaque-pyramid "
                                              "--report {STEP}/report.json --dump-graph {STEP}/first.dot"),
        "the same fixture stopped after frame 0: the graph dump of the first frame (the pass is absent on the first frames)", reject=False)
cmd_gpu("23:169", "23-169-ctl", L.gpu_run("{BIN} " + L.PYR_FIXTURE + " --frames 120 " + L.PYR_TAIL + " --no-pipeline-archive --pipeline-sync --debug-opaque-pyramid "
                                            "--report {STEP}/report.json --frame-trace {STEP}/trace.csv --dump-graph {STEP}/final.dot"),
        "negative control of the presence run: the same run with --pipeline-sync reports pyramid_deferred_frames_total 0 and no extra compile", reject=False)
cmd_cpu("23:169", "23-169-judge",
        L.presence_judge("STEPS.23-169-run", "STEPS.23-169-first", "STEPS.23-169-ctl", "pyramid", L.PYRAMID_LABEL, "pyramid") + L.PRESENCE_TAIL.replace("@NAME@", "pyramid"),
        "judges the three runs: deferred > 0 and < frames, exactly one FrameGraphCompile after frame 0 at the deferred index, pass absent in the first graph and present in the final one, control deferred 0 without an extra compile",
        expect_regex=["^PRESENCE-OK pyramid: "])

# ---- 23:174
cmd_cpu("23:174", "23-174-absence", L.absence_sweep("pyramid_bytes", [L.PYRAMID_LABEL], "pyramid"),
        "absence on the visibility-path set: 10 row-18 absence-rig cases (Sponza D2, the exact cases, the F15 sun and RT cases) and the 5 F13/F14 cases: pyramid_bytes 0, no pyramid pass node, PIPELINES requests equal to the base binary's",
        expect_regex=["^ABSENCE-OK pyramid: 10 rig cases and 5 F13/F14 cases"])
cmd_gpu("23:174", "23-174-ctl-run", L.sponza_gpu_run("{BIN} " + L.D2_SHORT + " --debug-opaque-pyramid --report {STEP}/flagged.json --dump-graph {STEP}/flagged.dot"),
        "negative control run: the Sponza D2 command (1080p, 8 frames) with --debug-opaque-pyramid, report and graph dump", reject=False)
cmd_cpu("23:174", "23-174-ctl-neg", L.absence_flagged("pyramid_bytes", [L.PYRAMID_LABEL], "pyramid", "STEPS.23-174-ctl-run"),
        "negative control: the absence predicate applied to the flagged Sponza D2 run must FAIL (exit 1) because the pass node and 22117240 pyramid bytes are present",
        expect_exit=1, expect_regex=["^ABSENCE-FAIL pyramid \\(the check can fail\\)", "pyramid_bytes [1-9][0-9]* pass_nodes [1-9]"])

# ---- 23:178
cmd_cpu("23:178", "23-178-levels", L.LEVELS_JUDGE,
        "pyr-checker@levels: every level 0..10 of 1280x720 and 1920x1080 captured at its own size (45 -> 22, 135 -> 67 included), no size exception, the box control fails",
        expect_regex=["^LEVELS-OK 11 levels at their own size on both arms"])
add("23:178", "23-178-hdr", 18, "command", "the five F15 exactness captures (hdr signal) with --debug-opaque-pyramid on: the pyramid must not touch the hdr capture (brief 23 R11: an existing scene against 01b)",
    argv=["{LOCK}", "env", "EXTRA=--debug-opaque-pyramid", "zsh", "tools/f16_exact.sh", "{B}", "{STEP}"], expect_exit=0, timeout=1800,
    expect_regex=["^sponza-d2 ok ", "^cornell-restir ok ", "^cornell-clustered-ssr ok ", "^manylights-restir ok ", "^grid-sky ok "], reject_regex=["FAILED \\(exit"])
cmd_cpu("23:178", "23-178-hdr-cmp", L.HDR_CMP.replace("@HDR@", "STEPS.23-178-hdr"),
        "the five flagged captures are byte-identical to 01b's build/f16-baseline/exact",
        expect_regex=["^HDR-OK 5 captures byte-identical"])
add("23:178", "23-178-hdr-neg", 18, "command", "negative control of the identity comparison: cmp must report two different scenes as different",
    argv=["cmp", "{STEP of 18.STEPS.23-178-hdr}/grid-sky.pfm", "{ROOT}/build/f16-baseline/exact/cornell-restir.pfm"], expect_exit=1, expect_regex=["differ"])

# ---- 23b:132
cmd_cpu("23b:132", "23b-132-absence", L.absence_sweep("opaque_depth_bytes", [L.DEPTH_LABEL, L.DEPTH_CHECK_LABEL], "depth copy"),
        "absence on the visibility-path set: 10 row-18 absence-rig cases and the 5 F13/F14 cases: opaque_depth_bytes 0, no depth-copy pass node, PIPELINES requests equal to the base binary's",
        expect_regex=["^ABSENCE-OK depth copy: 10 rig cases and 5 F13/F14 cases"])
cmd_gpu("23b:132", "23b-132-ctl-run", L.sponza_gpu_run("{BIN} " + L.D2_SHORT + " --debug-opaque-depth 1000 --report {STEP}/flagged.json --dump-graph {STEP}/flagged.dot"),
        "negative control run: the Sponza D2 command (1080p, 8 frames) with --debug-opaque-depth 1000, report and graph dump", reject=False)
cmd_cpu("23b:132", "23b-132-ctl-neg", L.absence_flagged("opaque_depth_bytes", [L.DEPTH_LABEL, L.DEPTH_CHECK_LABEL], "depth copy", "STEPS.23b-132-ctl-run"),
        "negative control: the absence predicate applied to the flagged Sponza D2 run must FAIL (exit 1) because the depth-copy pass node and its 8294400 bytes are present",
        expect_exit=1, expect_regex=["^ABSENCE-FAIL depth copy \\(the check can fail\\)", "opaque_depth_bytes [1-9][0-9]* pass_nodes [1-9]"])

# ---- 23b:136
D_FRAMES = "--frames 240 "
D_TAIL = " " + L.PYR_TAIL + " --no-pipeline-archive"
cmd_gpu("23b:136", "23b-136-run", L.sponza_gpu_run("{BIN} " + L.DEPTH_FIXTURE + " " + D_FRAMES + L.PYR_TAIL + " --no-pipeline-archive --debug-opaque-depth 1000 "
                                                      "--report {STEP}/report.json --frame-trace {STEP}/trace.csv --dump-graph {STEP}/final.dot"),
        "(a) the depth-copy fixture (Sponza 1280x720) with --debug-opaque-depth 1000 --no-pipeline-archive, no --pipeline-sync, 240 frames, API + shader validation (async: decision D1 refined) (the ticket: 60 frames)",
        env=L.VALIDATE_ENV, async_why="box 23b:136 wants this run without --pipeline-sync and with 0 validation messages; the judge reads deferred-frame counts, "
                                    "compile indices and graph dumps, never an image")
cmd_gpu("23b:136", "23b-136-first", L.sponza_gpu_run("{BIN} " + L.DEPTH_FIXTURE + " --frames 1 " + L.PYR_TAIL + " --no-pipeline-archive --debug-opaque-depth 1000 "
                                                        "--report {STEP}/report.json --dump-graph {STEP}/first.dot"),
        "(a) the same fixture stopped after frame 0: the graph dump of the first frame (the pass is absent on the first frames)", reject=False)
cmd_gpu("23b:136", "23b-136-ctl", L.sponza_gpu_run("{BIN} " + L.DEPTH_FIXTURE + " " + D_FRAMES + L.PYR_TAIL + " --no-pipeline-archive --pipeline-sync --debug-opaque-depth 1000 "
                                                      "--report {STEP}/report.json --frame-trace {STEP}/trace.csv --dump-graph {STEP}/final.dot"),
        "negative control of (a): the same run with --pipeline-sync reports opaque_depth_deferred_frames_total 0 and no extra compile", reject=False)
cmd_gpu("23b:136", "23b-136-check", L.sponza_gpu_run("{BIN} " + L.DEPTH_FIXTURE + " " + D_FRAMES + L.PYR_TAIL + " --no-pipeline-archive --debug-opaque-depth 4 "
                                                        "--report {STEP}/report.json --dump-graph {STEP}/final.dot"),
        "(b) the same run with --debug-opaque-depth 4 (check frames 3, 7, ...), no --pipeline-sync: every check frame prints PASS or absent; API + shader validation (async: decision D1 refined)", env=L.VALIDATE_ENV,
        async_why="box 23b:136 (b) wants this run without --pipeline-sync; the judge reads the engine's own DEPTHCOPY lines (an in-frame depth "
                  "comparison, PASS or absent), never an image")
judge = (L.presence_judge("STEPS.23b-136-run", "STEPS.23b-136-first", "STEPS.23b-136-ctl", "opaque_depth", L.DEPTH_LABEL, "depth copy")
         + "RL=$(grep -c '^DEPTHCOPY' $R/engine.log)\n"
         + "if (( RL != 0 )); then bad=1; print -r -- \"FAIL run: $RL DEPTHCOPY lines on a run whose first check frame is beyond its end\"; fi\n"
         + L.DEPTH_CHECK_PART.replace("@CHECKRUN@", "STEPS.23b-136-check") + L.PRESENCE_TAIL.replace("@NAME@", "depth copy"))
cmd_cpu("23b:136", "23b-136-judge", judge,
        "judges (a) deferred > 0 and < frames with one compile at the deferred index, pass absent first and present last, no check lines; the control; (b) every DEPTHCOPY line PASS or absent, none FAIL, absent lines = check frames before the copy exists",
        expect_regex=["^PRESENCE-OK depth copy: "])

# ---- 26b:106 and 27:119 (row 8, after 8.26b.f and 8.27.h)
cmd_cpu("26b:106", "26b-106-table", L.table_judge("8.26b.f", ["transmission-thin-volume", "transmission-thin-rough", "transmission-roughness-ior", "transmission-glass-behind-glass"], "26b"),
        "prints and checks the published per-object mean and p95 of the four F15 keys run with --transmission raster (step 8.26b.f), for docs/F16_HANDOFF.md", row=8,
        expect_regex=["^TABLE-OK 26b: 4 scenarios"])
cmd_cpu("27:119", "27-119-table", L.table_judge("8.27.h", ["transmission-roughness-ior", "transmission-attenuation", "transmission-single-sided"], "27"),
        "prints and checks the published per-object mean and p95 of the three F15 keys run with --transmission raster (step 8.27.h), for docs/F16_HANDOFF.md", row=8,
        expect_regex=["^TABLE-OK 27: 3 scenarios"])
cmd_cpu("27:119", "27-119-s3", "setopt pipefail; " + L.S3_SCRIPT,
        "prints ticket 25's analytic slab gap (declared model against the exact two-refraction slab, S3 of tools/f16_raster_reference.py selftest)", row=8,
        expect_regex=["^S3 PASS .*declared vs exact two-refraction slab \\(30 deg, 0[.]3 m, ior 1[.]5\\): mean [0-9.e+-]+ max [0-9.e+-]+ \\(published, not asserted\\)", "^selftest: PASS$"], timeout=900)

# ---- 31a
add("31a:150", "31a-150-late-async", 18, "f16-run", "the late-async-compile run of the counts comparison (excluded from the row-18 partition; the tool-rule defect is fixed in tools/f16_check.py)",
    only=["particles-pool-late@async-compile"], out="own", expect="green")
cmd_cpu("31a:154", "31a-154-held", L.HELD_JUDGE.replace("@LATE@", "STEPS.31a-150-late-async"),
        "no frame steps before the pipelines are ready: first_step_frame = 120 + deferred_frames_total and steps_total = 600 - first_step_frame on the late-async-compile run",
        expect_regex=["^HELD-OK "])
cmd_gpu("31a:154", "31a-154-creation-run", L.gpu_run("{BIN} --scene procedural --bench 2 --material-scenario particles-pool-late --render-path visibility --geometry-path mesh "
                                                       "--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off --post --upscaler native "
                                                       "--resolution 1280x720 --frames 121 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --transparency on "
                                                       "--particle-capacity 4096 --report {STEP}/report.json --dump-graph {STEP}/creation.dot"),
        "the late fixture without --pipeline-sync stopped on its creation frame (frame 120): the graph dump of the first creation frame", reject=False)
cmd_cpu("31a:154", "31a-154-creation-judge", L.CREATION_JUDGE.replace("@CREATION@", "STEPS.31a-154-creation-run"),
        "the graph of the creation frame has no Particle step pass node and the report shows a held frame, no step, nothing spawned",
        expect_regex=["^CREATION-OK "])

# ---- 31b:82, 32:124, 34:148
cmd_cpu("31b:82", "31b-82-pause", L.PAUSE_JUDGE, "particles-pool-pause: PASS on 630 frames, 31 dumps of frames 399-429 byte-identical at step 400, pool-629 equal to the un-paused pool-599",
        expect_regex=["^PAUSE-OK "])
cmd_cpu("32:124", "32-124-still", L.STILL_JUDGE, "particles-pool-orbit@still: the order and pool lists of the check frames 409 / 419 / 429 (camera held) are byte-identical",
        expect_regex=["^STILL-OK "])
cmd_cpu("34:148", "34-148-rest", L.REST_JUDGE, "particles-bounce: no evaluated particle more than kRestTolerance (0.001 m) below y = 0 in any compared dump, collisions occurred",
        expect_regex=["^REST-OK "])

# ============================================================ write
STEPS[:] = [clean(s) for s in STEPS]
PARTS.mkdir(parents=True, exist_ok=True)
(PARTS / "P2.json").write_text(json.dumps(STEPS, indent=1, ensure_ascii=False) + "\n")
md = ["## Orchestrator procedure", "",
      "Fragment of fork P2 (WP STEPS, closure round attempt 7). Row 18 steps run after the row-18 partition (they read `{CHECK}`); rows 8 steps after "
      "`8.26b.f` / `8.27.h`. GPU steps are `zsh -c` under the gpu lock with the renderer's output tee'd to the step folder; CPU judges are `zsh -c` with no lock.", ""]
for box in HEADINGS:
    md += ["### " + box + " " + HEADINGS[box][0], "", HEADINGS[box][1], ""]
(PARTS / "P2.md").write_text("\n".join(md))
print(len(STEPS), "steps written")
