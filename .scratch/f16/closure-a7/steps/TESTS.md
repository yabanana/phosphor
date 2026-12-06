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
render-region change, and the target is reallocated only when its backing size really changes.  The report lists the frames of the resets
(`transparency.lag_resets`).  `python3 -I tools/f16_lag_resets.py BINARY OUTDIR RIG` runs one rig under API and shader validation and judges the report.

(6a) switch: `oit-quads`, `--switch-every 20`, 200 frames: the resets equal the frames at which the module's bench is current, [0, 160], and the run comes
back to the oit bench (two `Switching to test bench: Transparency validation` lines).  Exit 0.

(6b) control no-reset: the same run with `--debug-transparency-corrupt lag-no-reset` lists no reset after the first allocation; the check must fail (exit 1).

(6c) presence toggle: `activation-toggle` with `--material-toggle-every 40` over 400 frames (warm-up 100): the transparency pass has a presence gap every
other 40 frames at an unchanged size; the resets are identity reads and the measured frames allocate nothing (`gpu_allocations` 0, rule O7).  Exit 0.

(6d) control no-reset on the toggle rig: the check must fail (exit 1).

(6e) render-scale change: `--post --resolution-script 30` at a fixed 1280x720 output over 180 frames: the backing size of the target stays, the region
changes at frames 30, 60, 90, 120 and 150; the resets are [0, 30, 60, 90, 120, 150].  Exit 0.

(6f) control no-reset on the region rig: the check must fail (exit 1).

## (7) The transformed twin of the lit texture transform (box: 14b decision D10)

(7a) `lit-textured-xf`: the candidate `lit-textured-alpha1/xf-candidate=1` (a checker under scale 2, a quarter turn and an offset) against the twin
`xf-twin=1` (the same sampled image from a pre-baked texture under an offset-only transform); mip selection depends on the transformed gradients, so a
gradient defect in the transformed branch moves only the candidate.  The control `tt-gradient` (`--debug-transparency-corrupt tt-gradient`: record 0's
bit 31, a runtime flag, no function constant) feeds the untransformed gradient and must leave the candidate outside the bound.  Under API and shader
validation (the runner's `--validate`: `--no-pipeline-archive`, MTL_DEBUG_LAYER and MTL_SHADER_VALIDATION).  `--expect green`.  Measured (M5 Max, column 0, 35,996
pixels): clean twin max abs 1.953e-3 (2^-9, one half-precision step, one pixel; p99.9 2.4e-4) against the bound 2^-8; control max abs 54.0, 38.8 % of the
region over the bound (needs 25 %).  Without `--validate` the capture fails on the archive misses of these scenes ("Failed with error" INFO lines, the
same for the existing `lit-textured-tt` on the baseline binary), so the step must use `--validate`.
