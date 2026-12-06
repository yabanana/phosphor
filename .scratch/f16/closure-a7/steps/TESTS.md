# Closure round (attempt 7), writer TESTS: procedure text of the step fragments

The `anchor` of every step in `TESTS.json` quotes a sentence of this file.  Every step is a correctness run (no timing); the device steps run
inside the GPU lock the battery holds (`{LOCK}`), one renderer process at a time.  Boxes are the ledger items of
`.scratch/f16/closure-a7/handoff-open.md` (the OPEN coverage gaps of battery attempt 4 and the open residues W9-W11).

## (1) Direct readout of the threadgroup limits (box: 46 "maxTotalThreadsPerThreadgroup of the 1024-thread and collision kernels")

(1a) readout gate: `python3 -I tools/f16_threadgroup_limits.py BINARY OUTDIR` runs four short rigs with `PHOSPHOR_LOG_COMPUTE_LIMITS=1` (oit-quads,
particles-bounce with the order sort, decal-mask-64, and decal-attached for the rows kernel that exists only with an attached row) and requires, for every kernel of the 1024-thread and collision profiles, that each logged
pipeline reports `maxThreads` at or above the group size its dispatch uses (the group sizes are read from the layout headers).  Exit 0.

(1b) control no-collision: `python3 -I tools/f16_threadgroup_limits.py BINARY OUTDIR --control no-collision` runs the particle rig on a scene without
depth collision; the collision kernel is never logged, so the gate must fail (exit 1).

(1c) control double-need: `python3 -I tools/f16_threadgroup_limits.py BINARY OUTDIR --control double-need` doubles every requirement; a correct
1024 limit must then fail the comparison (exit 1).

## (2) The legacy forward-path half of row (6) of brief 28 (box: 28.j4 "the legacy forward path on `ras-liquid-flat-bed`")

(2a) forward path report: `python3 -I tools/f16_forward_path_check.py BINARY OUTDIR` runs `ras-liquid-flat-bed` on `--render-path forward` under
API and shader validation and requires the report to say `transparency.requested` true, `transparency.effective` false and `transparency.reason`
"forward path".  Exit 0.  (The forward path takes no linear capture: the launcher refuses `--capture-linear` without `--render-path visibility`.)

(2b) control visibility: `python3 -I tools/f16_forward_path_check.py BINARY OUTDIR --control visibility` runs the same scenario on the visibility
path, whose report says effective true and an empty reason; the check must fail (exit 1).

## (3) The asynchronous lit hold of late particles (box: 35a decision D9 coverage gap)

(3a) `particles-lit-sun-late@async-compile`: the late-emitter run without `--pipeline-sync` (the lit kernels compile in the background), with
the control `pipeline-sync` run by the runner (the held-frame count must disappear).  `--expect green`.

## (4) A routed volume beside a SOFT emitter in one frame (box: 27c final-battery row (4), case (iv))

(4a) `ras-foreground@emitter-soft`: RAS-1 on the slab of `ras-foreground/emitter=soft` against the reference fed with the rig's own opaque
capture, with the `particles.drawn_last >= 1` evidence, and the soft fade of the emitter over its footprint (the ratio of |soft - plain| to
|hard - plain| strictly between 0.2 and 0.8); controls `no-foreground-test` and `no-fade` must fail.  `--expect green`.

## (5) The CSM froxel source with a ghost pane (box: 18b decision D12 coverage gap)

(5a) `blend-ghost@csm-fog`: the open scenes `blend-ghost-open` and `blend-ghost-open-none` with F14 on (`--atmosphere on --atmo-freeze-clock --fog on`)
in the CSM set, pane against none 0 ULP; the control `caster-opaque` (the pane in the CSM depth maps the froxel fog reads) must change more than 1 %
of the pixels.  `--expect green`.  The pane of `blend-ghost-open` (center (0, 5.7, 0.5), y in [3.7, 7.7]) stands 30.9 degrees above the eye at its lower edge against a
view top of 24 degrees (60 degree field of view, 6 degrees of pitch): no part of it is in direct view, so the froxel source is the only image path (review of D12).
Measured: pane against none 0 of 921,600 pixels differ (max ulp 0); the control changes 921,600 of 921,600.

## (6) The 20b lag target: presence gaps, scene epochs and render regions (box: 20b W10-R10 and the review of the reset)

The lag switch (`--debug-transparency-corrupt lag --temporal-views 1`) reads the previous frame's accumulation; the engine resets it
(`TransparencyPasses::updateLag`): the composite reads the identity in the first frame after a presence gap, a scene epoch change (`sceneEpoch_`) or a
render-region change, and the target is reallocated only when its backing size really changes.  The report lists the first 64 frames of the resets
(`transparency.lag_resets`, a cap of the module: `LagResetListMax`) and counts all of them (`transparency.lag_reset_count`).
`python3 -I tools/f16_lag_resets.py BINARY OUTDIR RIG` runs one rig under API and shader validation and judges the report by EXACT equality of the list
and the count with the frames the rig's schedule predicts (a reset-every-frame rule fails every rig).

(6a) switch: `oit-quads`, `--switch-every 20`, 200 frames: the resets equal the frames at which the module's bench is current, [0, 160], and the run comes
back to the oit bench (two `Switching to test bench: Transparency validation` lines).  Exit 0.  The reset at 160 has two causes at once (a presence gap and
a scene epoch change), so this rig alone cannot tell the terms of the rule apart: (6g) and (6i) do.

(6b) control no-reset: the same run with `--debug-transparency-corrupt lag-no-reset` lists no reset after the first allocation; the check must fail (exit 1).

(6c) presence toggle: `activation-toggle` with `--material-toggle-every 40` over 400 frames (warm-up 100): the transparency pass has a presence gap every
other 40 frames at an unchanged size; the resets are identity reads and the measured frames allocate nothing (`gpu_allocations` 0, rule O7).  The list is
exactly [40, 119, 199, 279, 359, 439] (count 6).  The flag flips at the engine updates 40, 80, 120, ... (`TransparencyValidation::update`: `++updates_ %
toggleEvery_`; update u runs in frame u - 1) and the pane starts opaque, so the odd flips (40, 120, 200, ...) bring it back: frames 119, 199, ... for the
returns.  The FIRST activation is held one frame: `SceneStore` keeps a BLEND edit back until `Engine::f16BlendGateOpen` says every pipeline of the new gate
bits is final (ticket 22), the first activation of the run requests them, and the held frame is counted in `transparency.deferred_draws` (the rig requires
1); the pane is listed at frame 40, not 39.  Later returns find every pipeline final and are not held.  Hence the first interval is 79 frames
(119 - 40) and the others 80.  Exit 0.

(6d) control no-reset on the toggle rig: the check must fail (exit 1).

(6e) render-scale change: `--post --resolution-script 30` at a fixed 1280x720 output over 180 frames: the backing size of the target stays, the region
changes at frames 30, 60, 90, 120 and 150; the resets are [0, 30, 60, 90, 120, 150].  Exit 0.

(6f) control no-reset on the region rig: the check must fail (exit 1).

(6g) epoch only: `python3 -I tools/f16_lag_resets.py BINARY OUTDIR epoch`.  `oit-quads` on ONE bench (no `--switch-every`, no toggle, no resolution script)
with `--debug-hot-reload <build>/shaders/hot-reload-probe.metallib`: once the engine has presented 5 frames the probe library is swapped in through the
hot-reload path, every pipeline of the new generation is recompiled, and when all are final `Engine::frame` increments `sceneEpoch_` (a shader
generation).  Nothing else changes: the pass is present from frame 0 and never deferred (`deferred_frames_total` 0), the size and the render region are
fixed.  The reset list must hold exactly two frames, the first allocation (0) and one after the reload request, and the log exactly one `Shader reload:
recompiling` and one `Shaders reloaded: generation` line.  The option makes the app exit 1 by itself (its own self-test wants a capture and prints
`HOT-RELOAD FAIL: needs --capture`): that line is required and is the only accepted reason of the status 1, any validation message is an invalid run.  The
hot reload is refused under `--pipeline-sync`, so the rig runs asynchronously (nothing in it is an image).  Exit 0.  Measured (M5 Max, binary of
`f860c8c5`): three runs `lag_resets` [0, 6], count 2, `deferred_frames_total` 0, the two reload lines, exit 1 with the one HOT-RELOAD line; the reload
lands at frame 6 with the Metal shader cache warm (79 pipelines in 0.2 s of compiler time) and at frame 2766 of a 5 ms-per-frame run when the same
library was compiled cold (about 14 s), which is why the rig delays every frame by 20 ms (`--debug-frame-delay-ms`, about 60 s for 2400 frames): the
run outlasts a cold reload by a wide margin and the judge accepts any frame after the request.

(6h) control no-reset on the epoch rig: the check must fail (exit 1).

(6i) patched control: `tools/f16_battery/patches/20b.epoch-term.patch` removes the `last.epoch != epoch` term of `transparencyLagAction`
(`src/renderer/transparency_pass_rules.h:579`).  The switch, toggle and region rigs still pass on that binary (a presence gap or a region change resets
anyway; measured on the switch rig in the review round); the epoch rig must FAIL with the one-reset message (`patch-run`, expect red, exit 1).  Measured on the patched binary: epoch rig `lag_resets` [0]
(count 1, exit 1, "expected the first allocation and ONE reset at the scene epoch change"); switch rig [0, 160] (gate met, exit 0).

(6j) list cap: `python3 -I tools/f16_lag_resets.py BINARY OUTDIR cap`: the switch rig with `--switch-every 1` over 600 frames brings the first bench back
every 8 frames, 75 resets: the report lists the first 64 (the module's cap) and counts all 75.  Exit 0.  Measured: first 64 frames [0, 8, ..., 504],
`lag_reset_count` 75.

(6k) control no-reset on the cap rig: the check must fail (exit 1).

## (7) The transformed twin of the lit texture transform (box: 14b decision D10)

(7a) `lit-textured-xf`: the candidate `lit-textured-alpha1/xf-candidate=1` (a checker under scale 2, a quarter turn and an offset) against the twin
`xf-twin=1` (the same sampled image from a pre-baked texture under an offset-only transform); mip selection depends on the transformed gradients, so a
gradient defect in the transformed branch moves only the candidate.  The control `tt-gradient` (`--debug-transparency-corrupt tt-gradient`: record 0's
bit 31, a runtime flag, no function constant) feeds the untransformed gradient and must leave the candidate outside the bound.  Under API and shader
validation (the runner's `--validate`: `--no-pipeline-archive`, MTL_DEBUG_LAYER and MTL_SHADER_VALIDATION).  `--expect green`.  Measured (M5 Max, column 0, 35,996
pixels): clean twin max abs 1.953e-3 (2^-9, one half-precision step, one pixel; p99.9 2.4e-4) against the bound 2^-8; control max abs 54.0, 38.8 % of the
region over the bound (needs 25 %).  Without `--validate` the capture fails on the archive misses of these scenes ("Failed with error" INFO lines, the
same for the existing `lit-textured-tt` on the baseline binary), so the step must use `--validate`.
