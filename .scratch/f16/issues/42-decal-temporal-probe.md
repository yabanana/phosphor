# 42: Decal temporal probe (early, timebox)
Roadmap: F16.4 / F8.7 (the decal clip joins the motion-quality suite)   Blocked by: 38b — the decal function at the resolve and
guides sites; 04 — bench class (the clip rig)   Blocks: 20 (shares the clip runner), 45, 46
Status: ready once 38b lands (early probe of decision 04, owner item K2: one day)

Objective: one decision, backed by a clip: do the lighting histories recover within the F13.6 gates when a decal appears, moves and
disappears, with the product code of 38b (outcome A: nothing to add), or only with the fixed fallback, a per-pixel decal revision
folded into `materialRevision` of the guide (outcome B: implemented and gated here). Either outcome closes the ticket.

## Contracts touched
- New `tools/f16_clip_check.py` (`--plan | --run | --evaluate`, `--group decal`, `--only`, `--control-seeds N`, `--gpu-lock`), the
  structure of `tools/f15_clip_check.py` (`:729-738`), reusing unchanged `tools/temporal_light_metrics.py` (`analyse_clips`), the
  thresholds object `tools/f13_f14_check.py:28-29` (imported, never copied) and the control-noise-corrected judge
  `tools/f15_clip_bias.py`. Ticket 20 adds its groups to this file later (one owner per group).
- Clip rig `decal-clip` in `TransparencyValidation` (04; `--bench 2 --material-scenario decal-clip`) with a scripted decal (below);
  the script is part of the rig (pattern `--transmission-motion`, `src/core/launch_options.h:511`, if an option is needed: 03).
  The key `clip-decal` that 04 reserves in `tools/f16_check.py` (pending until 42) reads the verdict of this runner's `--evaluate`.
- Outcome A: no renderer change.
- Outcome B (only if A fails), renderer changes:
  - `shaders/decal_apply.h`: the loop also returns `decalKey` = a 32-bit hash over (row index, the 32 words of the row) of every
    row that passed the box test with w > 0; 0 when none. `GPUDecal` has no spare word for a CPU revision counter (02), so the
    content hash is the revision. For a row with `DECAL_FLAG_ATTACHED` the hash skips the 12 matrix words (after 41 they change
    with the instance, whose motion the motion vectors already describe): an attached decal keeps its key while its instance
    moves; a change of its LOCAL transform is then not a revision (declared).
  - `shaders/material_shading.h`: `ShadingResult` gains `uint decalKey` (shader-only struct, `:53-72`).
  - `shaders/visibility_resolve.metal:515`: `guide.materialRevision = di.historyEpoch ^ value.decalKey` (today the global epoch).
  - `shaders/lighting_guides.metal:95`: the overflow pack writes `p.historyEpoch` and has no per-pixel channel from the receivers
    (five MRTs, all used: `src/platform/metal/direct_lighting_passes.cpp:67-70`); it recomputes the key from the world-position
    texture it already reads (texture 5) with the same loop (mask word of the pixel, box tests), behind `DECALS` on the pack kernel
    (one more descriptor, constant 29).
  - Readers of `GPUDISurface::materialRevision`, all "not equal -> reject": `shaders/denoise.metal:122` (compare) and `:214` (store),
    `shaders/restir_common.h:447-450` (temporal reuse); CPU twins `src/renderer/denoise_settings.cpp:54, 109`,
    `src/renderer/reservoir.h:106` (unchanged: they compare the stored word). GI reservoirs and the radiance cache use the global
    `p.materialRevision` of their own parameter blocks, not the guide: unaffected.
  - A pixel without a decal keeps `historyEpoch ^ 0`: bit-identical guides for every scene and pixel without decals.
- Structs: none frozen changes (`GPUDISurface` stays 96 B: the word already exists, `src/renderer/gpu_types.h:1011-1023`).
  Function constant: `DECALS` only. Graph passes, barriers, graph key: unchanged in both outcomes.
- Consumers proven: custom denoiser (DI, GI, specular, AO signals), ReSTIR DI temporal — by the clip metrics per ROI.

## F16 path matrix
- meshlet: the clip. indexed overflow: outcome B only — `tools/f16_decal_overflow_check.sh decal-footprint` with a raw dump of
  `materialRevision` (38a's capture gains the word as a debug signal): equal words in both paths on every valid pixel.
- forced Apple9: N/A for the probe (same kernels; reduced presets change the GI grid, not the history tests); stated, not run.
- `--rt on/off`: the clip needs `--rt on` (DI, GI, RT reflections have histories); with `--rt off` no lighting history exists.
- reconstruction: native (the product path, D2). MetalFX temporal (unlit path): case `decal-clip-unlit-temporal`, reported as
  information — decision 04 defines no reactive rule for a moving decal (proposed addition). MetalFX denoised: not run (owner item B3).
- fog / atmosphere / clouds: on in the clip configuration (they are part of D2); no separate test.
- mirrored instances: N/A — history keys do not depend on handedness.
- runtime activation: the clip itself: the decal entity is created at frame 60 and destroyed at frame 180, `--pipeline-sync`.
- partial render: N/A. async-compute and graph-transients: N/A for a temporal metric (covered by 38b on the same code).
- scenes without the feature: outcome A changes nothing; outcome B: `materialRevision` equals `historyEpoch` on every pixel
  (guide dump of `specular-grid-sun` byte-identical to the 38a baseline).

## Fixture
`decal-clip`: stage of 38b (floor, wall, sun, point light, environment 0.5) plus a sphere radius 0.5 at (-2.0, 0.5, -0.5), stage grey;
camera fixed (0, 2.5, 4.0) -> (0, 0.5, 0), fovY 60 deg. 1280x720, 240 frames, fixed timestep 1/60 s, `--lighting-seed 1`.
Configuration (the D2 feature set at this resolution): `--render-path visibility --geometry-path mesh --rt on --shadows rt
--lighting restir --gi ddgi --reflections rt --ao rtao --lighting-denoise custom --atmosphere on --fog on --clouds on --post
--upscaler native --fixed-timestep --pipeline-sync`.
Decal script: frames 0-59 no decal; frame 60 one decal appears, centre (-1.0, 0, 0.6), size (1.0, 1.0, 0.6), R_x(-90 deg), colour
(0.9, 0.1, 0.1), roughness 0.2, metallic 0, channels colour | roughness, opacity 1; frames 60-179 the centre moves by +1/60 m per
frame along x (to (1.0, 0, 0.6): about 3 pixels per frame); frame 180 the entity is destroyed; frames 180-239 nothing.
Events for the recovery gate: 60 (appear), 180 (disappear). ROIs, declared now: R_path = pixels the footprint ever covers plus 4
pixels; R_wall = the wall strip that reflects the path (RT reflections); R_far = the sphere (must be unaffected).
Cases: `decal-raw` (1 spp, denoiser off), `decal-custom` (product), `decal-control` (per-frame mean of N independent 8 spp runs,
seeds 1000 + k, default N = 16, halves A / B), `decal-after-guides` (control), `decal-stale` (judged against the control delayed by
5 frames), `decal-attached` (after 41: the decal attached to a moving panel, information).

## Reference
The per-frame converged control of the same configuration and script (decision 04, item 5). Noise: the control's self-test judges
half A against half B with the clip metrics on the gated ROIs and must be at most one third of each gate (`CONTROL_FRACTION` of
`f15_clip_check.py`); otherwise the runner refuses to judge (exit 5) and N is raised. Modelled approximations: none (same renderer,
more samples, same decal). Independent validation: `decal-raw` (no history at all) must sit at the control's mean with only
sampling noise (bias check through `tools/f15_clip_bias.py`).

## Gates (frozen before measurement; verbatim from decisions/12 "Temporal" and decisions/04 item 5)
- [ ] F13.6 thresholds unchanged (`tools/f13_f14_check.py:28-29`): linear RMSE p95 <= 0.06, max <= 0.15, residual flicker mean
      <= 0.02, ghost fraction <= 0.25, recovery <= 4 frames — on R_path and R_wall of `decal-custom`, for "a decal that appears,
      moves and disappears (history recovery <= 4 frames, residual flicker <= 0.02)".
      Negative control (decision 04): decal applied after the guides instead of before (`--debug-decals-corrupt after-guides`):
      ghost fraction must exceed the bound.
      Second control (the F15 "stale control" pattern, not a new gate): `decal-stale` must FAIL the recovery gate.
Ticket acceptance:
- [ ] R_far: the same metrics hold (the decal must not disturb a surface it does not touch).
- [ ] The decision is recorded in `docs/opt-log.md` (entry "F16 ticket 42: decal histories", ADOPTED or DISCARDED for the
      fallback) with the table of metrics per case and ROI.
- [ ] Outcome B only: the gates hold with the fallback; the no-decal identity above; DEC-1/2/3 of 38b unchanged; forced-overflow
      revision words equal.
- [ ] Validation layers clean on `decal-custom`; `GPU allocations` 0 in measured frames.

## Feasibility
Outcome A can pass: the denoiser already rejects history on a normal change, but a colour / roughness decal changes neither normal,
slot nor depth (`shaders/denoise.metal:120-131`), and the DI signal is not demodulated by albedo, so the old albedo stays in the
history until the blend factor washes it out; whether that is within 4 frames and 0.06 is exactly what the probe measures (the
footprint moves 3 pixels per frame: every frame has a leading and a trailing strip). Outcome B resets those strips: recovery is
immediate by construction (history length 0), at the price of 1 spp noise in a moving footprint; if the flicker bound then fails
on R_path, the ticket is partial and goes back to the owner with the numbers (K2), no threshold moves.
The named control is not guaranteed to discriminate: with the decal applied after the guides the error is a steady bias (DI
computed with the grey albedo under a red decal) rather than a trail, and the ghost metric measures attraction to the old frame
(`tools/temporal_light_metrics.py:150-153`). If it stays below 0.25 the runner reports exit 3 and the fixture is redesigned (rule
of decision 12), with `decal-stale` as the control that is known to fail by construction.

## Identity
Not an identity ticket: statistical gates. Outcome B: 0 ULP on guides of pixels without decals. Module: the featureless rig runs
the fast module.

## Determinism
Each case is bit-reproducible for its seed (fixed timestep, scripted decal, `--pipeline-sync`); the judgement is statistical
(declared: control mean of N seeds, noise bound one third of the gate).

## Cost
Renderer: outcome A none; outcome B one hash per covering decal in the guides kernel and the box tests again in the overflow pack
(exception path): estimate < 0.02 ms on `decal-cost-64`, inside "resolve + guides delta <= 0.6 ms" (re-measured if adopted).
D2 band: N/A (code behind `kDecals`). Verification cost: 240 frames x (3 product cases + 2 controls + N control seeds at 8 spp):
about 25 GPU-minutes for N = 16; run in blocks with battery pacing. Struct growth: `ShadingResult` (shader only) in outcome B.

## Commands (one GPU process under the shared lock; every capture uses `--pipeline-sync`)
```
CLIP="uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_clip_check.py --out build/f16-clip"
$CLIP --plan --group decal                                  # commands only, no GPU
$CLIP --run --group control --control-seeds 16              # ~15 min, resumable; exit 5 = control not converged: raise N
python3 tools/battery_pause.py --rest 120 --low 40 --high 60
$CLIP --run --group decal                                   # raw, custom, after-guides: ~6 min
$CLIP --evaluate --group decal                              # no GPU: metrics per ROI, decision line A or B
```
Exit codes as `tools/f15_clip_check.py`: 0 met, 1 failed, 2 usage, 3 GPU busy, 4 capture failed, 5 control not converged.

## Timebox and fallback
One day (owner item K2). Fallback fixed in advance (decision 04, item 6): the per-pixel decal revision described under outcome B.
If outcome B also misses a gate within the day: status partial, numbers to the owner; decals stay usable with the declared
limitation "lighting histories lag behind a moving decal" only by an owner decision.

## Effect on existing checks
Outcome A: none (no renderer change). Outcome B: `materialRevision` unchanged for pixels without decals, so `visual_check`, the
F13/F14 corpus (its temporal clips included), `f15_check` and `tools/f15_clip_check.py` keep their images and verdicts; proof: the
guide dump identity above and one re-run of `tools/f15_clip_check.py --evaluate`-able cases named by the ticket (`clip-custom`).

## Out of this ticket
Clips for blended surfaces and particles (ticket 20). Normal-channel decals in the clip (re-run after 40: a normal change is already
a history key). A reactive-mask rule for the MetalFX temporal path.

## Proposed additions (for the planner)
- A reactive-mask rule (or a declared limitation) for moving decals on the unlit MetalFX temporal path: decision 04 covers
  transparents only.
- Decision 04's control "decal applied after the guides -> ghost fraction must exceed" may not discriminate; name `decal-stale`
  as the guaranteed control.
- If a CPU revision counter is preferred to the content hash, `GPUDecal` needs a word that 02 does not have.
