## Orchestrator procedure

### 01a:126 live lock refusal of the band tool

A second holder of the GPU lock makes `tools/f16_band.py run` exit 4 (the unit test holds the flock in process; this is the one live run). The step
points `F16_GPU_LOCK_FILE` at a private file of its own folder, starts `tools/gpu_lock.py sleep 20` (the second holder) in the background, waits
2 s and runs the band tool with two arms; `F16_GPU_LOCK_PS_FILE` is an empty process list, so the only possible cause of the refusal is the held
flock, not a renderer of another job; `F16_HEAVY_LOCK_WEIGHT` is unset so the tool really takes the flock. No renderer starts (the tool refuses
before the first replica): the log must hold the busy line and no `r1-base` run line. Expected exit 4.

### 01a:107 A/A of the band tool with the known-cost control

Arms `base` and `base2` are the same frozen binary (the F15 base build `build/f16-base/phosphor`), the third arm `cost` is the same binary with
`--debug-gpu-cost 386` (calibrated in 01a: 0.2977 ms on the D2 scene) declared `--control cost`, all in one quiet-gate window of five paired
replicas (order reversed every replica). The band tool prints the five per-replica deltas of `base2 - base`, their median and spread, and judges
`base2` against the 0.10 ms band (`--two-sided`: the box's absolute value of the median) (`verdict base2: met`) and the control against the same band (`verdict cost (control): outside the band
(detected, as it must be)`). The control arm outside the band makes the tool's own exit code 1 (the tool reports `exceeded` for the control); an A/A
outside the band would print `verdict base2: exceeded` and fail the step on the missing regex; a void window exits 7. Timing step: the orchestrator
measures it on a quiet machine on AC power.

### 01a:127 archive metrics against the record of 06750122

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

### 09a:136 cost of the Transparency pair present with no draw

The scene is `cost-quad64` (decision-13 row 2's rig, one blended quad) at 1920x1080 in the cost scene of ticket 45
(`tools/testdata/f16_cost_scene_args.txt`, a committed copy of `f16_costs.COMMON`, held equal by a unit test), with `--cull-min-pixels 1000000` in
both arms: every instance is culled by the F5 cull, so the Transparency pass is present (declared blended instance, `transparency.pass_present`)
and draws nothing (`triangles_last 0`, `covered_pixels_last 0`; probed on the phase binary). Arm `a` is `cost-quad64/bg=1` (no F16 pass:
`--forbid-pass`), arm `b` is `cost-quad64`. The band tool (five paired replicas, p50) judges the delta of each pass `Transparency` and
`Transparency composite` against the decision-13 row 2 budget of 0.40 ms (`--budget-ms 0.40`), then a second step sums the two pass medians over
the replicas (<= 0.40 ms) and the memory delta (sum of the category `bytes_max`, b - a, <= 20 MiB). Timing step: the orchestrator measures it; the
numbers are recorded in `docs/perf-log.md` next to row 2's one-quad figure (+0.134 ms / +0.166 MiB).

### 12:123 Transparency unit time at the cap

Ticket 12's timing run (step 24.12.d: `oit-partial-render@cap` at 1280x720 with `--gpu-timing-serial --no-vsync --debug-oit-burst`, 40 measured
frames after 25 warm-up frames, so the median is over more than the 15 frames of the box) writes `report.json` with the per-pass GPU times. This step
reads the report of the newest PASS run of 24.12.d and prints the Transparency unit's p50, the composite's, the frame's and the triangle count;
it fails when the cap was not reached (`triangles_last` below 4 194 304), when a pass is absent, or when a frame exceeded 1 s (GPU safety:
`gpu_ms.max` far below 1000). A measurement, not a budget: the orchestrator records the printed values in `docs/perf-log.md` (attempt 6 on the same rig:
Transparency p50 3.567 / 3.568 ms, composite 0.020 ms, frame p50 4.235 / 4.238 ms; S4 estimated 5.3 ns per triangle at 16 varyings).

### 13b:124 every-frame ICB cost and memory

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

### 13b:131 empty ICB execution cost on oit-planes-4

The normal frame executes an empty ICB inside the Transparency pass (`TransparencyPasses::encodeIndexedDraw`, one `executeCommandsInBuffer` per non-empty
class range, commands reset). Its cost is bounded by the Transparency unit's p50 difference between the marker `at-13b` (the 13b merge, 599bcffd) and the
marker `pre-13b` (its parent engine: the pass without any ICB execution) on `oit-planes-4` at 1920x1080 (`tools/testdata/f16_oit_scene_args.txt`): five
paired replicas, p50 of the pass `Transparency`, `--budget-ms 0.01` (one-sided: at-13b - pre-13b <= 0.01 ms). The two markers differ only by
ticket 13b, so the difference is 13b's own cost on this rig; the final binary cannot isolate it because tickets 14a and later changed the same pass
(the lit fragment pair). Timing step: the orchestrator measures it; the printed medians and delta are the "measured, reported" figure for
`docs/perf-log.md`.

### 14a:154 LIT-1 pre-measurement on the F15 base

The pre-measurement of 14a is LIT-1's metric between the normal and the forced-overflow capture of F15 `base-grid-sun` (the fragment `shadeSurface`
against the compute resolve, F15 code). The two captures are rerun here on the F15 base binary `build/f16-base/phosphor` (the recipe of
14a.c1 / 14a.c2: 1280x720, `--debug-meshlets 1 --debug-meshlets-corrupt count` for the overflow, which exits 1 by design) and compared by
`tools/f16_lit_compare.py --rig grid`; the same comparison is taken on the final binary's captures 14a.c1 / 14a.c2 of this battery. The step prints
both statistics and fails when the final binary's p99 or max exceeds the F15 base's: the 3 % stop rule of 14a.c3 measures the F15 indexed overflow
fallback itself (F15 base p99 0.116 %, max 18.46 %: decision D14, `docs/opt-log.md` 2026-12-05), so the criterion the box can be judged by is
that F16 does not make the pre-existing gap worse. The record in `docs/opt-log.md` (entry of 2026-12-05) must name `base-grid-sun`; the step checks it.

### 14b:82 LIT-1 statistics of lit-features and lit-textured

The report-only keys `lit-features` and `lit-textured` of row 18 write their LIT-1 statistics (p99, max, mean of `e`) into
`<attempt>/<key>/evaluation.json` (`report_only: true`, ungated). This step reads them from the attempt folder of this battery (`{CHECK}`, a row after
18), prints them in the form published in `docs/opt-log.md` and fails when an evaluation is void, not report-only, or inconsistent (`max < p99`), or
when `docs/opt-log.md` has no entry that names `lit-features` and `lit-textured` with `LIT-1`. Statistics on the attempt-6 binary: `lit-features` p99
0.000904 / max 0.002409 / mean 0.000358; `lit-textured` see the log (feature scenes resolve the opaque side in the exact module while transparent
fragments run the fast module; textured surfaces differ by raster against analytic derivatives).

### 19:142 LIT-1 statistics and symmetry of cull-lit normal-tex

The report-only key `cull-lit/normal-tex=1` writes its LIT-1 statistics and the L1-vs-L2 perturbed-normal symmetry to
`<attempt>/cull-lit_normal-tex_1/evaluation.json`. This step reads it (`{CHECK}`), prints p99, max, mean, `mean_l1`, `mean_l2` and `symmetry`, fails
when the evaluation is void, not report-only or lacks the symmetry, and checks that `docs/opt-log.md` names `cull-lit/normal-tex=1`. Statistics on the
attempt-6 binary: p99 0.000931, max 0.000954, mean 0.000377, symmetry 1.25e-05 (a constant normal texel makes the derivatives irrelevant: the numbers
are expected small).

### 14b:82 published LIT-1 statistics (14b:82 and 19:142)

`docs/opt-log.md` must carry the published LIT-1 entry: the statistics (p99, max, mean of `e`) of `lit-features` and `lit-textured` (box 14b:82) and the
statistics and the L1-vs-L2 symmetry of `cull-lit/normal-tex=1` (box 19:142), all marked report-only. The step greps the committed document for the
three key names on lines that also carry `p99`.

### 45:138 rows 2-9 of the cost table

After 24.5 (`f16_costs.py run`, every window) the judged table `{O}/costs/results.json` must give rows 2 to 9 the verdict `met` (a row `missed`, `void`
or `not measured` fails), every measurement that carries an A/A noise record must be `within` its limit (ticket 45's noise rule, confirmed under the
owner's delegation, decision D3), the maximum GPU allocations and fallback draws of every window of rows 2-9 must be 0, and every measured window must
be `not disturbed`. The two negative controls are the steps 24.6 (`a-arm-clean`, exit 6) and 24.7 (`no-difference`, exit 6) of the row.

### 12:123 perf-log entries of the measured costs (09a:136, 12:123, 13b:124, 13b:131)

The four costs above are measured and reported, not budgeted (09a:136 against decision-13 row 2's 0.40 ms / 20 MiB). `docs/perf-log.md` must carry
the entry that reports each of them, with the key words the step greps: `no-draw` and `cost-quad64` (09a:136), `Transparency unit at the cap` and
`oit-partial-render` (12:123), `every-frame ICB` and `oit-quads` (13b:124), `empty ICB` and `oit-planes-4` (13b:131), each pair on one line that also
names a millisecond figure.

Steps of fork P1 of work package STEPS (closure round, attempt 7). Every step id is `a7s.<label>`; each step's `why` starts with the box it closes.

### 04:267 toggle event (GPU, seconds)

Run the literal command of the box: `bash tools/f16_activation_check.sh <build> 300 --scene procedural --bench 2 --material-scenario specular-grid-env --material-toggle-every 20 --render-path visibility --rt on --lighting clustered --reflections ssr --lighting-denoise custom` under the GPU lock: exit 0, a `SWITCH n=<N>` line with N > 0 (one record per toggle) and the `OK:` line. Negative control: the same command without `--material-toggle-every 20` exits 1 with `FAIL: no switch record`. The launcher half of the box (`--material-toggle-every 20 --material-scenario oit-planes-4` is refused, no toggle target) is run on the product binary: exit 1 and the `Invalid arguments` fatal line, before any Metal object exists.

### 04:272 the 23 OIT captures: green run, validation, red-state control

The 23 captures of ticket 04 are the ten gated OIT keys with a capture (`oit-planes-1..4`, `oit-occluded`, `oit-absorbers` x3 orders, `oit-quads`, `oit-quads/order=sorted`) and the thirteen support keys (`oit-backdrop`, `oit-planes-6`, `oit-planes-8`, `oit-quads/order=front`, `oit-occluded/bg=1`, `oit-planes-4@order-reversed`, `@order-shuffle-1..5`, `oit-planes-4/dup=1`, `oit-planes-4@transparency-off`). On the final binary every key is active, so the red mode of the pre-09 state becomes: (1) one runner run `--expect green` on the 23 keys: exit 0, every capture valid with 0 fallback draws (the runner exits 6 otherwise); (2) the same 23 captures with `--validate` (API + shader validation, 0 messages); (3) negative control, the original one on the pre-09b marker (planes not blended there): `oit-planes-4` and `oit-planes-4@transparency-off` captured by the marker build are byte-identical (blended surfaces still drawn opaque: the keys are red for the right reason, the run itself exits 1 RED); (4) its mirror on the final binary: the same two captures differ.

### 06:143 `--transparency off` identity of the four blended corpus models

Capture the four corpus models with blended materials (ClearCoatTest, DiffuseTransmissionTest, IridescenceDielectricSpheres, IridescenceMetallicSpheres) on the final binary with `tools/f15_corpus.py --run --engine-arg=--transparency --engine-arg=off` (one process per model, the tool takes the GPU lock itself), then `cmp` each `captures/<model>/engine.png` against `build/f16-baseline/corpus` (byte-identical PNG = 0 px) and read each report: `transparency.blended_instances_last == 0` and `transparency.held_blend_materials_last > 0`. Control: ClearCoatTest captured without the two `--engine-arg` reports `blended_instances_last > 0` (the field can be non-zero, so the zero above is read from a live counter) and its image differs from the baseline (bit 4 is applied when the gate is open).

### 06:155 the engine warning: three runs of four frames and the Sponza counter

Four short runs of the product binary under the GPU lock, the scene `build/khronos-corpus/ClearCoatTest/glTF/ClearCoatTest.gltf` (`--bench 4 --scene <gltf> ... --frames 4 --offscreen --no-ui --pipeline-sync`, no lighting flag; the box text omits `--bench 4`, without which the default bench is the torus demo and `--scene` is ignored): (a) visibility path with `--transparency off`: the warning `blended materials rendered opaque: N instance(s) (--transparency off)` appears exactly once, no other form; (b) visibility path with no `--transparency` argument (default on): no warning and `transparency.blended_instances_last > 0`; (c) forward path (no `--render-path`): the warning with cause `legacy forward path` exactly once; (d) Sponza on the visibility path with transparency on: `blended_instances_last == 0` and no warning. Every run exits 0.

### 18a:119 `--transparency off` identity of BLEND scenes, image half (RT rig)

06's capture of the four blended corpus models with `--engine-arg=--transparency --engine-arg=off` (step a7s.06-off: the corpus rig traces RT shadows and RT reflections, the systems 18a changes) is compared by `cmp` of `engine.png` with `build/f16-baseline/corpus`: 0 px on the four. Control: ClearCoatTest captured without the two `--engine-arg` (step a7s.06-on) must differ (bit 4 applied: its blended materials are drawn by the Transparency pass and follow 18a's ray rules).

### 18b:72 `--transparency off` identity of BLEND scenes, image half (CSM casters)

(a) 06's comparison as written: the four `--transparency off` captures (step a7s.06-off) against `build/f16-baseline/corpus`, 0 px. (b) The same four models with `--engine-arg=--shadows --engine-arg=csm` (the last `--shadows` wins): the final binary with `--transparency off` against the F15 base binary `build/f16-base/phosphor` with only the two `--shadows csm` arguments, 0 px per model (byte-identical PNG). Control: ClearCoatTest with `--shadows csm` and transparency on (final binary) must differ from the base binary's capture (bit 4 applied: the blended casters leave the depth maps).

### 17:109 fog kernels after the move

Brief 17 item (2): `tools/f13_f14_check.py --run --only fog-slicing --only fog-slicing-height --only fog-homogeneous-oracle` on the pre-17 marker build and on the final binary (each into its own folder, the tool takes the GPU lock itself, the frozen defaults 300 frames at 640x360): exit 0 on both (selected evidence complete), the `<case>/linear` PFM sequences identical (`diff -rq` empty) and the per-case states of `summary.json` (name, state, functional_passed, gating_passed) equal. `fog-pane-bg` (17b's rig) does not exist on the pre-17 build (brief 17 item 2), its fog use is read by the row-18 keys FOG-1 / FOG-2 (see the notes file); the AIR identity of `fog.metal` is the CPU gate 17-BASE-AIR of the merge.

### 20a:80 `reactive-pane-denoised`: void unless the MetalFX denoised scaler is ready

The backend `tools/f16_reactive_check.sh <binary> <out> pane-denoised` (and its `--control reactive-off`) reads the report's denoised status first: with the MetalFX denoised scaler not ready (`lighting.denoise_effective custom`, `denoise_native_encoded_frames 0`) it exits 3 with `invalid run: void: the MetalFX denoised scaler is not ready`, never a pass. Both runs are steps that expect exactly that exit and line, so the void cannot turn into a pass unnoticed; the case becomes judgeable (and these steps fail) only when the scaler is ready. A third step reads the void run's own `report.json`: `lighting.denoise_requested metalfx`, `denoise_effective custom`, `denoise_native_factory_requests 0`, `denoise_native_encoded_frames 0`, `denoise_native_production_qualified false` and the fallback text `PipelineCache denoised gateway is not installed; custom fallback`. Whether a void case closes the box is the orchestrator's ruling (ticket 21 is out of F16, decision B3).

### 09a:121 `oit-planes-4` and `oit-quads` equal their `/bg=1` captures: the temporal and MetalFX columns

The columns `--upscaler temporal` and `--lighting-denoise metalfx` of the pre-09b identity (`oit-planes-4` and `oit-quads` against their `/bg=1` twins, `--debug-meshlets 1`, 0 ULP) cannot run on the plain pre-09b marker (its MetalFX lifetime table does not know framework 41.1; its reflection probe box aborts flat scenes). They run on the marker `pre-09b-fix` = pre-09b plus the two commits of the final tree that remove exactly those device blockers (ee95ed08 lists framework 41.1, 948abeb1 gives the probe box an extent) and nothing that touches the transparency path. Each column is one runner call expected RED by design (the feature is absent there, as 09a.a1) and two `cmp` of the PFMs: each rig equals its `/bg=1` twin. The other columns and the `--oit-debug rows` control are the existing steps 09a.a1-a26.

### 09a:128 requests and readiness: the positive half on the final binary

Read from the row-18 attempt: (1) `oit-planes-4` (declared at load, `--pipeline-sync`, `--debug-meshlets 1` by the key) reports `transparency.pass_present true`, `transparency.rows 4`, `transparency.deferred_frames_total 0` and `pipelines.fallbackDraws 0`; (2) the absence keys `absence`, `absence@exact` (the five exactness cases), `absence@f15-sun`, `absence@f15-rt` (`specular-grid-env@rt` and `transmission-thin-volume`), `absence@allocation` and `absence@backdrop` hold their `summary.json` verdict 0 with no reason (no Transparency pass node, `pipelines.requests` and every `memory.categories` entry equal to the base binary's). The patched negative control (`requestAll(false)`, 09a.d3) is the CTRL work package's step.

### 09b:118 mesh-path raster order: positive half (existing steps) and control (CTRL)

The positive half (`oit-planes-4 --debug-oit-skew 2000` drawn by the mesh pipeline equals the plain capture, 0 ULP) is the existing steps 09b1.d1 (capture) and 09b1.d2 (byte comparison), row 18. The nested-struct negative control (manual step 09b1.d3) is the CTRL work package's patch-run step; no step of this file duplicates it.

### 09b:127 render state (R10): positive half (existing steps) and control (CTRL)

The positive half (API validation 0 messages with the state sequence, no redundant-state message) is the existing row-22 validation steps 13b.e1 / 13b.e2 and the validation partition of row 22. The `setCullMode(CullModeNone)` negative control (manual step 09b1.e2) is the CTRL work package's patch-run step; no step of this file duplicates it.

Fragment of fork P2 (WP STEPS, closure round attempt 7). Row 18 steps run after the row-18 partition (they read `{CHECK}`); rows 8 steps after `8.26b.f` / `8.27.h`. GPU steps are `zsh -c` under the gpu lock with the renderer's output tee'd to the step folder; CPU judges are `zsh -c` with no lock.

### 23:169 pyramid presence run without --pipeline-sync

Run `a7s.23-169-run`, `a7s.23-169-first` and `a7s.23-169-ctl` (GPU, one process each under the gpu lock), then `a7s.23-169-judge` (CPU). The run is the `pyr-checker` fixture of tools/f16_pyramid_check.py (1280x720, visibility, mesh, legacy lighting) with `--debug-opaque-pyramid` and `--no-pipeline-archive`, WITHOUT `--pipeline-sync`, 120 frames (the ticket says 60: the claims are frame-count independent and the judge needs deferred < frames, so the run is longer than the minimum), API + shader validation (an `async: true` step under decision D1 as refined: shader validation without `--pipeline-sync` is allowed because the judge reads counts, compile indices and graph dumps, never an image), with `--report`, `--frame-trace` and `--dump-graph`. `a7s.23-169-first` is a one-frame run whose dump is the graph of frame 0; `a7s.23-169-ctl` is the same 120-frame run WITH `--pipeline-sync` (the ticket's negative control). The judge requires: 0 < `pyramid_deferred_frames_total` < frames; exactly ONE FrameGraphCompile row after frame 0 (frame-trace flag bit 2) and its frame index equal to the deferred count; positive `pyramid_bytes`; the pass node of the final dump present and absent from the first-frame dump; and in the control `pyramid_deferred_frames_total` 0, no compile row after frame 0 and the pass present. The renderer steps reject any `Validation Error`, `Invalid Metal usage`, `GPU feedback failure`, `GPU timeout`, `command buffers failed` or `[ERROR]` line and need the last line `EXIT 0`. Expected verdict PASS. The 'one extra compile' claim is the ticket's; if the dry run shows another graph-key change (the judge prints the compile frames), report it as a finding instead of loosening the judge.

### 23:174 pyramid absence on the visibility-path set

Run `a7s.23-174-absence` (CPU, after the row-18 absence rigs have run: it reads `{CHECK}/absence`, `absence@exact`, `absence@f15-sun` and `absence@f15-rt` and the F13/F14 subset `{STEP of 9.22b.c3}`): in each of the 10 rig cases the new binary's `transparency.pyramid_bytes` is 0, its graph dump has no `Opaque colour pyramid` pass node and `pipelines.requests` equals the base binary's; in each of the 5 F13/F14 cases `pyramid_bytes` is 0. The Sponza D2 dump is `absence/sponza-d2-new.dot` (and the 8-frame `sponza-d2-short-new.dot`). The negative control is `a7s.23-174-ctl-run` (the same Sponza D2 command at 1080p, 8 frames, with `--debug-opaque-pyramid`, GPU) followed by `a7s.23-174-ctl-neg`, which applies the SAME per-case predicate to the flagged run and must exit 1 (`ABSENCE-FAIL ... the flagged run has the pass`, `pyramid_bytes` 22117240). The remaining clauses of the box are covered by existing steps and need no new step: `visual_check` 8 benches 0 px = row 4 step 4.1; `archive_check` full (no miss, no compiler call) = row 6 step 6.1; exactness against 01b = row 7 step 7.2. Expected verdict PASS.

### 23:178 level capture path and hdr identity

Run `a7s.23-178-levels` (CPU): reads the row-18 folder `{CHECK}/pyr-checker@levels` and checks that `summary.json` is a pass (exit 0, every renderer return code 0, the repeat identity equal), that `script-result.json` records the `box` control as failing (1), and that the PFM header of every level 0..10 of both arms has the size `max(W >> l, 1) x max(H >> l, 1)` (1280x720 -> 640x360 -> ... -> 40x22 -> ... -> 1x1; 1920x1080 -> ... -> 120x67 -> ... -> 1x1: the odd sizes 45 -> 22 and 135 -> 67 included) without the size exception. The `hdr` identity cannot be run on the `pyr-checker` scene before ticket 23 (the scene does not exist there, brief 23 R11): `a7s.23-178-hdr` runs tools/f16_exact.sh with `EXTRA=--debug-opaque-pyramid` (the five F15 exactness captures, hdr signal, the pyramid ON), `a7s.23-178-hdr-cmp` requires the five PFMs to be byte-identical to 01b's `build/f16-baseline/exact`, and `a7s.23-178-hdr-neg` is the control that `cmp` can tell two scenes apart (exit 1). The patched negative control of the box (the level-1 slot left at the render size, a local patch that must throw `invalid_argument` and exit 1) is closed by WP CTRL's patch-run step for ticket 23, not here. Expected verdict PASS (levels, hdr-cmp) and PASS with exit 1 (hdr-neg).

### 23b:132 depth copy absence on the visibility-path set

Run `a7s.23b-132-absence` (CPU, same sweep as 23:174 with the depth-copy fields): in the 10 rig cases and 5 F13/F14 cases `transparency.opaque_depth_bytes` is 0, no `Opaque depth copy` and no `Opaque depth copy check` pass node exists in the new binary's dump and the PIPELINES request count equals the base binary's. Negative control: `a7s.23b-132-ctl-run` (the Sponza D2 command at 1080p, 8 frames, with `--debug-opaque-depth 1000`, GPU) and `a7s.23b-132-ctl-neg`, which applies the same predicate to the flagged run and must exit 1. Existing steps cover `visual_check` 8 benches 0 px (4.1) and 0 px against 01b (7.2). Expected verdict PASS.

### 23b:136 depth copy presence runs without --pipeline-sync

Run `a7s.23b-136-run` (a: the Sponza fixture of tools/f16_depth_copy_check.py, 1280x720, `--debug-opaque-depth 1000 --no-pipeline-archive`, no `--pipeline-sync`, 240 frames, API + shader validation: an `async: true` step under decision D1 as refined, the judge reads no image), `a7s.23b-136-first` (one frame, the dump of frame 0), `a7s.23b-136-ctl` (a with `--pipeline-sync`, the negative control) and `a7s.23b-136-check` (b: `--debug-opaque-depth 4`, no `--pipeline-sync`, 240 frames, API + shader validation, `async: true`: the judge reads the engine's DEPTHCOPY lines, no image), then `a7s.23b-136-judge` (CPU). The ticket says 60 frames; 240 keeps the run long enough for the Sponza pipelines to finish compiling while the copy is pending (the judge needs deferred < frames). Judged: (a) 0 < `opaque_depth_deferred_frames_total` < frames, exactly one FrameGraphCompile after frame 0 at the deferred index, the pass node in the final dump and not in the first-frame dump, no DEPTHCOPY line at all; control: deferred 0 and no compile after frame 0; (b) one DEPTHCOPY line per check frame (frames / 4), each either `| PASS` (mismatches 0) or `| absent`, no FAIL, at least one PASS, and exactly deferred / 4 `absent` lines (the check frames before the copy exists). Expected verdict PASS; the last assertion is derived (a check frame f < deferred has no copy): if the dry run is off by one, relax it to the ticket's wording, not the others.

### 26b:106 published F15 raster table of ticket 26b

Run `a7s.26b-106-table` (CPU, row 8, after `8.26b.f`): it requires the four sections `transmission-thin-volume`, `transmission-thin-rough`, `transmission-roughness-ior`, `transmission-glass-behind-glass` in `{STEP of 8.26b.f}/summary.md`, four `worst object mean` and four `pooled glass mask` lines and at least four per-object rows, and prints them (per-object mean and p95 against Mitsuba, published not gated). The numbers go into `docs/F16_HANDOFF.md` (text drafted in P2.notes.md with the attempt-5 values; replace them with the values this step prints). Expected verdict PASS (the published runs end EXPECTED_RED_CONFIRMED, exit 0).

### 27:119 published F15 raster table and analytic slab gap of ticket 27

Run `a7s.27-119-table` (CPU, row 8, after `8.27.h`): the three sections `transmission-roughness-ior`, `transmission-attenuation`, `transmission-single-sided` of `{STEP of 8.27.h}/summary.md`, worst / pooled lines and per-object rows printed. Run `a7s.27-119-s3` (CPU, mitsuba under uv): `tools/f16_raster_reference.py selftest --only S3` prints ticket 25's analytic slab gap (declared model against the exact two-refraction slab; attempt-7 dry-run value on this binary: mean 2.70e-02, max 7.38e-02, published, not asserted). Expected verdict PASS for both.

### 31a:150 counts of the late-async-compile run

Run `a7s.31a-150-late-async` (f16-run, own folder): the key `particles-pool-late@async-compile` (late scene, no `--pipeline-sync`, `particles-counts-held` kind) compares `alive_last`, `spawned_total`, `dropped_total` and capacity at the last frame with `particle_resim_cli` at `steps_total`, needs `deferred_frames_total` > 0 and `gpu_allocations` 0, and its control `seed-plus-one` must differ. The row-18 partition excludes this key (rows.json exclusions 18 / 19 / 22): the exclusion reason was a tool-rule defect, fixed in tools/f16_check.py (`capture_window_measured`: a capture frame inside the warm-up of a key that omits `--pipeline-sync` is judged on the report's measured fallback draws, as the engine waits for the final pipelines before every capture frame). The seven other runs of the box (meshlet, overflow, Apple9, `--rt on`, async, transients, late) are met in attempt 6 (`f16-check/a1/results.json`: counts equal, `seed-plus-one` fails the gate). Expected verdict green; if `deferred_frames_total` is 0 on the device the key's own held check fails and the box stays open.

### 31a:154 held frames of the late-async-compile run

Run `a7s.31a-154-creation-run` (GPU: the late fixture stopped on the creation frame, `--frames 121`, report + graph dump) and `a7s.31a-154-creation-judge` (CPU): the graph of frame 120 has no `Particle step` pass node, `deferred_frames_total` >= 1, `steps_total` 0, `spawned_total` 0. Run `a7s.31a-154-held` (CPU) on `a7s.31a-150-late-async`'s report: every frame from the emitters' frame (120) to the end is either held (no step: `deferred_frames_total`) or steps, i.e. `first_step_frame` = 120 + deferred and `steps_total` = 600 - `first_step_frame`, with `gpu_allocations` 0 and 0 measured fallback draws; the counts equal the CLI at `steps_total` in 31a:150's step. The patched negative control `step-on-held` (the emit clocks advance during held frames; the counts must differ from the CLI) is closed by WP CTRL's patch-run step, not here. Expected verdict PASS.

### 31b:82 pause rig positive half

Run `a7s.31b-82-pause` (CPU, row 18, after the partition): on `{CHECK}/particles-pool-pause`, `summary.json` is exit 0 with `steps_total` 600, 0 ULP, 630 check frames each with an empty `failed_fields` and 32 dumps compared (the 31 dumps of frames 399-429 and `pool-629.bin`); the 31 dumps `pool-399..429.bin` are byte-identical to each other (`cmp`), every `pool-N.json` of them says `"step": 400`, and `pool-629.bin` is byte-identical to the un-paused `particles-pool`'s `pool-599.bin`. The patched negative control `pause-kills` (E1 destroyed at frame 410) is closed by CTRL's step for manual id 26.31c.e. Expected verdict PASS (verified on the attempt-6 evidence).

### 32:124 histogram reset positive half

Run `a7s.32-124-still` (CPU, row 18): on `{CHECK}/particles-pool-orbit@still`, `summary.json` is exit 0, 63 check frames, no failed field; the three consecutive check frames 409, 419, 429 of the held camera (STILL_WINDOW of tools/f16_particle_order_check.py) have byte-identical `order-N.bin` and `pool-N.bin`. The patched negative control `no-clear` (`particle_order_clear` not dispatched, the run must exit 1) is closed by CTRL's step for manual id 26.32.c. Expected verdict PASS (verified on the attempt-6 evidence).

### 34:148 resting contact positive half

Run `a7s.34-148-rest` (CPU, row 18): on `{CHECK}/particles-bounce`, `summary.json` is exit 0 with `min_y_m` >= -kRestTolerance (the value of `PARTICLE_REST_TOLERANCE` read from src/renderer/gpu_types.h: 0.001 m; the attempt-6 minimum is +9.96e-05 m), `collided_total` > 0 (2779) and 255 compared steps. The patched negative control `rest-strict` (rule 4 with `d0 >= 0` and no clamp: at least one particle below y = -0.1 m) is closed by CTRL's step for manual id 26.34.c. Expected verdict PASS (verified on the attempt-6 evidence).

Fork P3 of WP STEPS (closure round, attempt 7).  Every step below is a `command` step of the closure manifest (ids `a7s.<label>`); CPU steps
run with `lock: none`, device steps under `{LOCK}` (gpu_lock).  Nothing here edits source except the one launch option of `14a.d12`
(`--switch-sequence`, the unified diff is in `P3.notes.md`, owned by the orchestrator).  The jq programs contain no brace: the driver reads
every `{NAME}` of an argv word as a placeholder.

### 38b2:128 archive diff and six product runs

CPU, row 25: `a7s.38b2-archive-diff` extracts the F15 base script (`git show 067501229cba08ea9c08a4c234613ff8e1ea6996:shaders/pipelines.mtl4-json`,
the commit of `build/f16-base`) and compares it with the committed `shaders/pipelines.mtl4-json` by semantic key (function names, constants
and state in place of the metallib labels, the identity of `tools/filter_pipeline_harvest.py`): no base descriptor is removed, the additions
that carry constant 29 are all `phx_decal::` / `phx_exact_decal::` and nothing else carries 29, every one has 29 = 1, none has 22 = 511, a
constant 24 or a `visibility_adaptive` / `visibility_tile` function, and the compute additions are the five resolve kernels of the table.
`a7s.38b2-archive-diff-ctl` edits six copies of the script (22 = 511, constant 24, a renamed adaptive kernel, a base pipeline removed, 29 = 2,
29 stripped) and must see the named check fail each time (exit 1 with `CONTROL detected 6/6`).  Device, row 25: `a7s.38b2-product-runs`
runs the six product runs of the harvest table (U, R, R binned, U binned, feature R, feature U) once each, without `--pipeline-sync`,
`--frames 32 --warmup 32`, `--report`, and judges `pipelines.archiveMisses == 0`, `pipelines.measured.archiveMisses == 0`,
`archiveHits > 0` on every report; `a7s.38b2-product-runs-noarchive` repeats them with `--no-pipeline-archive` and requires no hit, archive lookups
unavailable and compiler calls above zero (the misses as compiles).  The other clauses of the box (`f16_archive_metrics.py --script`
<= 2876, `material_class_archive.py check`, `archive_check.sh`, `tests/test_pipeline_script`) are rows 25, 6 and 2 and keep their steps.

### 38c:210 receiver descriptors unchanged and the archive diff

CPU, row 25: `a7s.38c-archive-receivers` runs the same diff with the 38c reading of the box: no base (F15) descriptor is removed or changed, so
the receiver descriptors of scenes without decals are as at the base; constant 29 is exactly the decal module (24 additions: 16 compute
resolve kernels and 8 render pipelines of the `phx_decal::forward_*` family, none outside it); the decal set carries no constant 28; every
29 is 1.  The other additions of the final script (constants 28 / 27 / 26 and kernels of other tickets) are reported as `other_added=N`,
not judged.  `a7s.38c-archive-receivers-ctl` edits four copies (render pipelines removed, 29 stripped, 25 -> 28, a forward function renamed
out of the family) and requires each named check to fail.  `f15_texture_transform_check.py` / `f15_vertex_color_check.py` (row 12) and the
pipeline ctests (row 2) keep their steps.

### 38c:214 overflow frames equal frames

CPU, row 22 (reads row 18's attempt folder `{CHECK}`): `a7s.38c-overflow-frames` reads `meshlets.overflow_frames` and `frames` of every
`O-hdr.json` of the 38c overflow keys (`dec-overflow` rigs and `decal-overflow-*`) and requires them equal and non-zero;
`a7s.38c-overflow-frames-ctl` applies the same predicate to the normal runs (`M-hdr.json`) of the same keys, which must satisfy it for
none (exit 1).  The activation pair (`6.38c.d1` / `6.38c.d2`) keeps its steps; the validation and the 0 GPU allocations are WP O7DEC.

### 40:152 doctests, exact identity and the earlier decal gates

CPU: `a7s.40-doctests` (row 2) runs `{B}/tests/phosphor_tests -sf=*test_decal_*.cpp` (every decal test file, among them the doctests of
`decal_math.h`) and then the cases named `control` on their own (the in-suite negative controls); both must pass.  `a7s.40-dec-gates`
(row 22, `{CHECK}`) judges every key of DEC-1, DEC-2, DEC-3 and DEC-5 in row 18's `results.json` on its `script-result.json`: exit 0 and every
recorded control failing (1); `a7s.40-dec-gates-ctl` shows the predicate rejects a gate run that exited 1 and a control that did not fail.
The five-PFM identity of `f16_exact.sh` is rows 7.1 / 7.2 (byte comparison against `build/f16-baseline/exact`) and keeps them; validation and
GPU allocations 0 are WP O7DEC.

### 41:196 earlier decal gates unchanged

CPU, row 22: `a7s.41-dec-gates` is the same judgement of the four DEC gates as `a7s.40-dec-gates` (the box says "DEC-1/2/3 of 38b1 re-run" and
the keys are the runner's own re-run of them in row 18), `a7s.41-dec-gates-ctl` its control.  Validation and GPU allocations 0 on
`decal-attached` are WP O7DEC.

### 44c:76 the sun variant, before and after

Device, row 16: `a7s.44c-sun-variant` runs `tools/f16_overflow_environment_check.sh` with the scenario `roughness-extremes-sun` on the F15 base binary
(`{ROOT}/build/f16-base/phosphor`) and on the final binary, accepting exit 0 or 1 (the item is reported, not gated), and prints both
`frame_mean` / `covered_mean` / draws and their difference (`SUN-DELTA`).  It fails only when a run produces no result line (a crash or a
usage error).

### 44c:78 the four overflow scripts keep their verdict, means do not grow

Device, row 16: `a7s.44c-four-scripts` runs `f13_overflow_emission_check.sh`, `f15_lobe_guide_overflow_check.sh`,
`f15_subsurface_overflow_check.sh` and `f15_transport_overflow_check.sh` on the F15 base binary and on the final binary, requires exit 0 and a last
line PASS for each, extracts one number per script (largest absolute mean difference of the emission rig; 0 or 1 for the identical /
different lobe-guide dumps; the `worst` of the subsurface and transport scripts) and requires after <= before + 1e-5.
`a7s.44c-four-scripts-ctl` raises every recorded after-value by 1e-3 and the comparator must reject all four (exit 1).

### 46:133 rows 1-26 as expected on one set of hashes

CPU, row 26 (last): `a7s.46-rows-expected` reads `{O}/steps.txt` (the union of every invocation), keeps the newest line per step id, computes the row
verdicts as the driver does and requires rows 1-26 present and PASS (MANUAL allowed in rows 6 and 26), `1.7` battery-self-test PASS, and
`shasum -a 256 -c {O}/binary.sha256` to match its four files; it ignores its own and the other `a7s.46-` steps.  `a7s.46-rows-expected-ctl`
turns row 4 of a copy into FAIL and the same judgement must name `ROW 4 FAIL UNEXPECTED` (exit 1).

### 46:141 identity rows and the corpus C0 column

CPU, row 26: `a7s.46-identity` requires rows 4, 7, 8, 9 and 11 PASS in the newest steps and, in the log of the newest `gate 43-RUN` of row 17, at
least one PASS and no FAIL line for each of `C0-IDENTITY`, `C1-UNCHANGED`, `C1-BLEND` and `C3-IDENTITY` (the only changed images are the four
blended corpus baselines judged inside their masks and the 44a images judged by the gate); `a7s.46-identity-ctl` injects one `GATE C1-BLEND FAIL`
line in a copy of that log and the scan must fail.

### 14a.d12 bench switch from a declared to a routed scene, 1 to 3

Replaces the manual step `6.14a.d12` (decision D5); needs the launch option `--switch-sequence A,B,...` (patch in `P3.notes.md`: the benches
`--switch-every` visits, in order, cyclic; `2,4` alternates the declared scene `oit-planes-4`, list bits 1, and the routed Khronos
`TransmissionTest` under `--transmission raster`, bits 3, so every switch is literally 1 -> 3 or 3 -> 1).  Device, row 6:
`a7s.14a-d12-hitch` runs `tools/hitch_check.sh` for 600 frames (hitches 0) and counts the switch rows of its trace (at least five each way, none
other); `a7s.14a-d12-pairs-ctl` rewrites the 3 -> x rows of that trace and the count must fail.  `a7s.14a-d12-measured` runs the pair twice with
`--pipeline-sync`, the loads of every switch inside the warm-up (`--switch-every 64`, run a ends on the declared scene after a 3 -> 1 switch,
run b on the routed one after a 1 -> 3 switch) and judges the 40 measured frames: `gpu_allocations == 0`, `pipelines.measured.fallbackDraws == 0`,
`transparency.deferred_draws == 0` and `deferred_frames_total == 0` (no skipped draw at the load, R23), `raster_transport_instances == 0` in a and
`> 0` in b; `a7s.14a-d12-measured-ctl` puts the loads inside the measured window and the predicate must fail on the allocations.
