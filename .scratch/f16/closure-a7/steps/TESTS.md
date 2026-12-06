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
the control `pipeline-sync` run by the runner (the held-frame count must disappear).  `--expect green`.  Run by row 18.1 (a registered script key in tools/f16_keys/35a.py), not by a separate step.

## (4) A routed volume beside a SOFT emitter in one frame (box: 27c final-battery row (4), case (iv))

(4a) `ras-foreground@emitter-soft`: RAS-1 on the slab of `ras-foreground/emitter=soft` against the reference fed with the rig's own opaque
capture, with the `particles.drawn_last >= 1` evidence, and the soft fade of the emitter over its footprint (the ratio of |soft - plain| to
|hard - plain| strictly between 0.2 and 0.8); controls `no-foreground-test` and `no-fade` must fail.  `--expect green`.  Run by row 18.1 (a registered key in tools/f16_keys/27c.py), not by a separate step.

## (5) The CSM froxel source with a ghost pane (box: 18b decision D12 coverage gap)

(5a) `blend-ghost@csm-fog`: the open scenes `blend-ghost-open` and `blend-ghost-open-none` with F14 on (`--atmosphere on --atmo-freeze-clock --fog on`)
in the CSM set, pane against none 0 ULP; the control `caster-opaque` (the pane in the CSM depth maps the froxel fog reads) must change more than 1 %
of the pixels.  `--expect green`.  The pane of `blend-ghost-open` (center (0, 5.7, 0.5), y in [3.7, 7.7]) stands 30.9 degrees above the eye at its lower edge against a
view top of 24 degrees (60 degree field of view, 6 degrees of pitch): no part of it is in direct view, so the froxel source is the only image path (review of D12).
Measured: pane against none 0 of 921,600 pixels differ (max ulp 0); the control changes 921,600 of 921,600.  Run by row 18.1 (a registered key in tools/f16_keys/18c.py), not by a separate step.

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
recompiling` and one `Shaders reloaded: generation` line.  The clean run EXITS 0: `--debug-hot-reload` has a self-test of its own
(`Engine::checkHotReloadCapture`) that reads a capture, and without `--capture` it prints `HOT-RELOAD FAIL: needs --capture` and makes the app exit 1 (the
first version of this rig accepted that status; a real failure could have hidden behind it).  The rig now passes `--capture <outdir>/epoch-capture.png`
(the last frame; the probe `post_fs` writes magenta over the whole frame, so the self-test sees only probe pixels) and requires the exit 0, the EXIT
marker 0 and exactly one line `HOT-RELOAD reloads 1 | probe pixels N | other pixels M in 0/1 colours | PASS` (missing, FAIL or a second line: invalid run,
exit 3).  No image is compared.  The hot reload is refused under `--pipeline-sync`, so the rig runs asynchronously.  Exit 0.  Measured (M5 Max, binary of
`f860c8c5`, API and shader validation): clean run `lag_resets` [0, 6], count 2, `deferred_frames_total` 0, the two reload lines, app exit 0 and `HOT-RELOAD
reloads 1 | probe pixels 921600 | other pixels 0 in 0 colours | PASS` (three runs of the earlier exit-1 version gave the same [0, 6]).  The reload lands at
frame 6 with the Metal shader cache warm (79 pipelines in 0.2 s of compiler time).

Cold-cache margin: the first run of the rig, with the shader cache cold, compiled the 79 pipelines from scratch (about 14 s of wall time) and the reload
landed at frame 2766 of a 3000-frame run at 4.85 ms per frame (13.4 s of 14.5 s: a margin of 1.2 s, too thin).  The rig now delays every frame by 20 ms
(`--debug-frame-delay-ms`): 2400 frames at about 23 ms (measured 22.95-23.15 ms) are about 56 s, and a cold reload of about 13.4 s lands near frame 575,
a margin of about 42 s and a factor 4 of the compile time; the judge takes any frame after the request (frame 5).  The cold case itself was measured once
(the 5 ms run); the Metal shader cache cannot be cleared without touching the system, so the final rig was measured warm.

(6h) control no-reset on the epoch rig: the check must fail (exit 1) on the lag list alone: the app still exits 0 and prints its PASS line.  Measured:
`lag_resets` [0], count 1, "gate failed: transparency.lag_resets is [0] (count 1), expected the first allocation and ONE reset at the scene epoch change".

(6i) patched control: `tools/f16_battery/patches/20b.epoch-term.patch` removes the `last.epoch != epoch` term of `transparencyLagAction`
(`src/renderer/transparency_pass_rules.h:579`).  The switch, toggle and region rigs still pass on that binary (a presence gap or a region change resets
anyway; measured on the switch rig in the review round); the epoch rig must FAIL with the one-reset message (`patch-run`, expect red, exit 1: the gate's, not the app's).  Measured on the patched binary: epoch
rig `lag_resets` [0] (count 1, gate failed, "expected the first allocation and ONE reset at the scene epoch change"; the app itself exits 0 with its
PASS line); switch rig [0, 160] (gate met, exit 0).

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
same for the existing `lit-textured-tt` on the baseline binary), so the step must use `--validate`.  Run by row 18.1 (a registered key in tools/f16_keys/14b.py; its `--validate` form runs in row 22), not by a separate step.

Option-off identity of the D10 change against the BASELINE binary (evidence of the review round, not a battery step: the baseline is the parent of
`856d469f` plus only the two testbench files of the D10 scenes, built in a separate worktree; `tests-batch-r3.sh`).  Every comparison is SHA-256 of the
image files (pfm, png) of both binaries, option off:

(7b) the non-identity texture-transform scene, `lit-textured-alpha1/xf-candidate=1` and `xf-twin=1` (key `lit-textured-xf`, `--validate`, API and shader
validation): 29 + 49 = 78 files, 78 identical.

(7c) the layer sub-material scenes of F15.4 (`tools/f15_texture_transform_layers.py --run`, archive on, no shader validation): cases layer-tex,
layer-mask, layer-height and stack-visibility, 9 image files, 9 identical; every case valid on both binaries with the same agreement numbers.

(7d) one comparison WITHOUT shader validation and WITH the pipeline archive, both binaries (`tests-noval-capture.py`: `f16_check.capture_command`, the
runner's own command without `--validate`; the images are judged directly): `lit-textured-alpha1` at `xf-candidate=1`, `xf-twin=1`, `tt-twin=1` and
`tt-plain=1`, four captures, all four images identical (sha256 1f7ffcbf75b6, eaf4b25dca36, 782e4bbc97e9, 141dea376274), every process exit 0.  The
archive-miss INFO lines ("Pipeline archive miss ... Failed with error") are the reason the runner refuses these captures without `--validate`; they come from
three of the four scenes (not `tt-plain`) and name the SAME pipelines on both binaries: `Forward v6` ("Specialized function forward_fs was not found in
archive"), `Visibility raster` ("Failed to find fragment function visibility_alpha_tt_fs") and four `visibility_resolve` ("Specialized function
visibility_resolve was not found in archive").  They are not engine failures: the committed archive has no entry for the textured-alpha variants.

(7e) the existing keys re-measured with the same method: `lit-textured-tt` (107 files), `lit-textured` (58) and `lit-features` (18) are 183 files, all
identical; the F15 texture-transform fixture (`tools/f15_texture_transform_check.py`, 1 file) and `decal-normal-plane` (1 file) add 2: 185 files in all, all
identical.  The commit messages of `9465c34d` and `7eb21183` use both numbers (183 for the three keys, 185 with the two extra files); they cannot be
rewritten, this is the breakdown.

(7f) `terrain_materials_verify` is skipped by ctest in this worktree because the CC0 terrain texture sets it verifies are never committed (they are
fetched into `build/terrain-materials`, absent here): it is a missing input, not a skipped check.  With `TERRAIN_MATERIALS_DIR` pointing at a fetched copy
(the f15-plan worktree) it runs and passes (0.07 s).

(7g) the pure OIT identity batch that was withdrawn (60 minutes in the GPU-lock queue) was run in one hold after `7eb21183` touched the composite shader:
16 keys (oit-planes-1..4, oit-occluded, cull-classes, oit-absorbers and its order=sorted / order=front arms, oit-quads and order=sorted,
cull-mixed-overflow, blend-fog, oit-partial-render, lit-grid-half, reactive-pane) under API and shader validation, option off, one process per key, 169
image files, 169 identical.  The runner exited 1 for 12 of the 16 keys on BOTH binaries (the same 12: a key run alone lacks the partner captures its
evaluation reads, verified on `oit-planes-1`: "missing oit-backdrop@validate/engine.pfm"; a partial selection, not an engine fault; the images are the
evidence).  A second hold then captured the 53 remaining capture keys of the OIT and cull families (`tests-oit-rest.keys`: backdrop, 6 and 8 planes, order
shuffles and reversals, overflow views and opaque twins, the sort-limit pair, the cull and partial-render variants, the RT and normal-texture cull
variants) in ONE `f16_check` process per binary: GREEN (exit 0) on both, 452 image files, 452 identical, 0 differing, 0 missing.  Together 621 images of
the pure OIT family are bit for bit equal to the baseline binary.
