# 42: Decal temporal probe (early, timebox)
Roadmap: F16.4 / F8.7 (the decal clip joins the motion-quality suite, `docs/ROADMAP.md:458`)
Blocked by: 04 — `tools/f16_clip_check.py` (plan / run / evaluate, GPU lock, `tools/temporal_light_metrics.py`, the F13.6 thresholds)
and the bench class `TransparencyValidation` that holds the clip rig (directive N4); 38b1 — the decal function at the resolve and
guides sites (the code under test); 03 — `--debug-decals-corrupt stale | after-guides`. Ticket 01a (GPU lock) is reached through 04
and 38b1 (transitive, no separate edge).
Blocks: 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device (wave 9, 2026-11-26: engine side ab13d6bf, runner side 42b merged later, eeb64ee4; residues W5-R2, W9-R3): doctests, MSL syntax and the base-AIR gate green; no box is ticked — the clip measurement (outcome A / B) is the orchestrator's device session. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): `clip-decal` 1/1 met, outcome A (controls `stale-clip` and `decal-stale` 2/2 fail; the history fallback is DISCARDED, `docs/opt-log.md` entry 2026-12-05 "F16 ticket 42: decal histories"); 18.42b.b1-b4 and 22.42b.d (API layer, RT kernels run) PASS; the clip runs report 149-159 GPU allocations under the frozen `--warmup 0` (declared O7 deviation); the outcome-B step 42.g does not apply; PARTIAL: device gates met; open boxes: GPU allocations not 0 in the clip runs (149-159 under the frozen --warmup 0). Planning status before writing: ready (round 3 corrected) — one agent-day (owner item K2, timeboxed), one result (the A / B decision backed by a clip), one
owner. Nothing run yet.

Orchestrator note (2026-11-25, brief 38b1, reviewed; binding for this ticket's brief): 38b1 applies decals through `#ifdef PHOSPHOR_DECAL_MODULE` blocks compiled only in a NEW shader module (`shaders/material_passes_decals.metal`, functions `phx_decal::…`, plus function constant 29), not through `if (kDecals)` branches in existing functions, so the existing modules' AIR stays byte-identical (gate 38B1-BASE-AIR). The decal arithmetic lives in `src/renderer/decal_apply.h` (C++ / MSL, `PHOSPHOR_FP_STRICT`); `shaders/decal_hook.h` only copies values (a doctest forbids arithmetic there). Where this ticket's text below says otherwise, this note wins: `ShadingResult` gaining `decalKey` and the modified `visibility_resolve.metal` line must be `#ifdef` / `#else` blocks (not pure additions): 38b1's "additions only" hunk counts change through `allow_test_change`, and the base-AIR gate must still hold for the existing modules.

Objective: one decision, backed by a clip: do the lighting histories recover within the F13.6 gates when a decal appears, moves and
disappears, with the product code of 38b1 (outcome A: nothing to add), or only with the fixed fallback, a per-pixel decal revision
folded into `materialRevision` of the guide (outcome B: implemented and gated here)? Either outcome closes the ticket. One agent-day
(owner item K2).

## Contracts touched
- `tools/f16_clip_check.py` is created and owned by ticket 04 (N4); this ticket adds only the group `decal` (its cases, its ROIs, its
  control seeds) and nothing else to that file. Ticket 20 adds its own groups there independently (no edge between 20 and 42).
  The group reuses unchanged `analyse_clips` (`tools/temporal_light_metrics.py:127`), `f13_f14_check.THRESHOLDS`
  (`tools/f13_f14_check.py:28-29`, imported, never copied), the control-noise rule `CONTROL_FRACTION = 1/3`
  (`tools/f15_clip_check.py:240`) and the bias check `tools/f15_clip_bias.py`. The key `clip-decal` that 04 reserves in
  `tools/f16_check.py` (pending until 42) reads the verdict of `f16_clip_check.py --evaluate --group decal`.
- Clip rig `decal-clip` in `TransparencyValidation` (04; `--bench 2 --material-scenario decal-clip`) with the scripted decal below;
  the script is part of the rig (no new option).
- Negative-control switch (decision 04 item 5, review M7): `--debug-decals-corrupt stale` (kind owned by 03, N15): in frame n the
  decal table of frame n-1 is uploaded and the tile mask built from it (a preallocated 64 x 128 B CPU copy in `DecalPasses` of 37,
  `src/platform/metal/decal_passes.cpp`; no allocation per frame). Host side only; no shader or descriptor.
- Outcome A: no renderer change.
- Outcome B (only if A fails), renderer changes:
  - `shaders/decal_apply.h` (38b1): the row loop also returns `decalKey` = a 32-bit hash over (row index, the 32 words of the row) of
    every row that passed the box test with w > 0; 0 when none. `GPUDecal` has no spare word for a CPU revision counter (02;
    `reserved[2]` stays 0, A10), so the content hash is the revision. For a row with `DECAL_FLAG_ATTACHED` (ticket 41) the hash skips
    the 12 matrix words (they change with the instance, whose motion the motion vectors already describe): an attached decal keeps its
    key while its instance moves; a change of its LOCAL transform is then not a revision (declared).
  - `shaders/material_shading.h`: `ShadingResult` (`:53`) gains `uint decalKey` (shader-only struct).
  - `shaders/visibility_resolve.metal:515`: `guide.materialRevision = di.historyEpoch ^ value.decalKey` (today the global epoch).
  - `shaders/lighting_guides.metal:95` (`di_receiver_pack`, `:82`): the overflow pack writes `p.historyEpoch` and has no per-pixel
    channel from the receivers (five MRTs, all used: `receiverDesc`, `src/platform/metal/direct_lighting_passes.cpp:67-70`); it would
    recompute the key from the world-position texture it already reads (texture 5, `lighting_guides.metal:83`) and the slot of the keys
    texture (texture 10) with the same loop, behind `DECALS` on the pack kernel (one more descriptor, constant 29). This part is needed
    only once overflow-drawn pixels are decorated (38c): before 38c those pixels are undecorated (38b1's interim rule, directive R28),
    so `historyEpoch` is the right word for them. It is implemented here if 38c has landed; otherwise see Proposed additions.
  - Readers of `GPUDISurface::materialRevision` (`src/renderer/gpu_types.h:1016`), all "not equal -> reject":
    `shaders/denoise.metal:121-122` (history compatibility) and `:214` (store), `shaders/denoise.metal:514`, `shaders/restir_common.h:
    447-450` (temporal reuse); CPU twins `src/renderer/denoise_settings.cpp:54, 109`, `src/renderer/reservoir.h:106` (unchanged: they
    compare the stored word). GI reservoirs and the radiance cache use the global `materialRevision` of their own parameter blocks
    (`gpu_types.h:1093, 1117, 1132`), not the guide: unaffected.
  - A pixel without a decal keeps `historyEpoch ^ 0`: bit-identical guides for every scene and pixel without decals.
- Structs: no frozen change (`GPUDISurface` stays 96 B: the word exists). Function constant: `DECALS` only. Graph passes, barriers,
  graph key: unchanged in both outcomes.
- Consumers proven: custom denoiser (DI, GI, specular, AO signals) and ReSTIR DI temporal reuse, by the clip metrics per ROI.
- Relation to 39 / 40 / 41 (review m17): none of them reads `materialRevision` or depends on the outcome, so none is blocked by this
  ticket. Outcome B edits the row loop of `decal_apply.h`, `ShadingResult`, `visibility_resolve.metal:515` and
  `lighting_guides.metal:95`; a ticket that lands later and edits the loop keeps the key accumulation over the rows that pass the box
  test with w > 0 (39's texture alpha enters through w; 41's slot test precedes the box test, so rows of a foreign slot add nothing),
  and applies the attached-row rule above.

## F16 path matrix
- meshlet: the clip.
- indexed overflow: outcome A: N/A (no change). Outcome B, after 38c: `tools/f16_decal_overflow_check.sh` (38c) on `decal-footprint`
  with `--debug-lobe-guide-dump`-style raw dump of `GPUDISurface` (38a's capture seam): equal `materialRevision` words in the meshlet and
  forced-overflow runs on every valid pixel.
- forced Apple9: N/A for the clip (N2): its configuration runs preset-dependent passes (custom denoiser `denoise_passes.cpp:82`, ReSTIR
  `direct_lighting_passes.cpp:95,174`, DDGI grid `gi_passes.cpp:57`, fog grid `atmosphere_passes.cpp:119`, RTAO rays
  `reflection_passes.cpp:121`) and main cannot render decals, so no baseline exists; the decal code is the same under Apple9. Outcome B
  only: the guide dump of the 38a fixture with `--force-family apple9 --pipeline-sync` byte-identical to the native dump (guides are
  written before every preset-dependent pass).
- `--rt on/off`: the clip needs `--rt on` (DI, GI, RT reflections and RTAO have histories); with `--rt off` no lighting history exists.
- reconstruction: native (the product path, D2). MetalFX temporal (N10, unlit path U + `--post --upscaler temporal`): case
  `decal-clip-unlit-temporal`, reported as information — no reactive rule for moving decals (declared support id
  `no_reactive_rule_for_moving_decals_metalfx_temporal`, ticket 03). MetalFX denoised: excluded from F16 (owner B3), not run.
- fog / atmosphere / clouds: on in the clip configuration (they are part of D2); no separate test.
- mirrored instances: N/A — history keys do not depend on handedness.
- runtime activation: the clip itself: the decal entity is created at frame 60 and destroyed at frame 180, with `--pipeline-sync`
  (activation hitches: 38c).
- partial render: N/A. async-compute and graph-transients: N/A for a temporal metric (38b1 runs them on the same code).
- scenes without the feature: outcome A changes nothing; outcome B: `materialRevision == historyEpoch` on every pixel (guide dump of
  the 38a fixture `specular-grid-sun` byte-identical to the dump on the tree before the change).

## Fixture
`decal-clip`: the decal stage of 38b1 (floor, wall, sun, camera (0, 2.5, 4.0) -> (0, 0.5, 0), fovY 60 deg, environment 0) plus a
sphere of radius 0.5 at (-2.0, 0.5, -0.5), stage grey, and ONE point light at (1.5, 2.0, 1.0), colour (1.0, 0.9, 0.8), intensity 20,
range 10. Deviation from the decal-rig convention (no local light, N1), stated: N1 governs the DEC-1 identity gates; the clip probes
the ReSTIR DI temporal history, which holds reservoirs only for local lights, so the point light is needed. Environment 0 (choice, not
a launcher constraint: with `--reflections rt --lighting-denoise custom` the rule of `src/core/launch_options.cpp:1391` does not
apply; with `--atmosphere on` the sky comes from the atmosphere). 1280x720, 240 frames, `--warmup 0`, fixed timestep 1/60 s,
`--lighting-seed 1`.
Configuration (the D2 feature set at this resolution): `--scene procedural --bench 2 --material-scenario decal-clip --render-path
visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi ddgi --reflections rt --ao rtao --lighting-denoise custom
--atmosphere on --fog on --clouds on --post --upscaler native --resolution 1280x720 --frames 240 --warmup 0 --fixed-timestep
--no-ui --no-vsync --no-gpu-timing --debug-lighting 1 --pipeline-sync --capture-linear-sequence <case>/linear
--capture-linear-signal hdr --report <case>/report.json`.
Decal script: frames 0-59 no decal; frame 60 one decal appears, centre (-1.0, 0, 0.6), size (1.0, 1.0, 0.6), R_x(-90 deg), colour
(0.9, 0.1, 0.1), roughness 0.2, metallic 0, channels colour | roughness, opacity 1; frames 60-179 the centre moves by +1/60 m per
frame along x (to (1.0, 0, 0.6): about 3 pixels per frame); frame 180 the entity is destroyed; frames 180-239 nothing. 1 decal.
Events for the recovery gate: 60 (appear), 180 (disappear). ROIs, declared now (frozen before any run), each with
`"ghost_metric": "error-change"` (the F13.6 D4 metric, as the F15 clip ROIs, `tools/f15_clip_check.py:159`): R_path = pixels the
footprint ever covers (from the analytic projection of the swept box) plus 4 pixels; R_far = the sphere's pixels minus a 2-pixel
silhouette band (must be unaffected); R_wall = the wall strip x in [-2.0, 2.0], y in [0.0, 1.0] at z = -2, a STABILITY ROI only
(review round 3 m10, directive S13): decals are absent at secondary RT hits and in DDGI (owner D3 / F4, decision 10, support id
`absent_at_secondary_rt_hits`), so the RT reflection of the path on the wall shows no decal change; R_wall carries no decal evidence and
is not part of the gate (it is reported with R_far as a surface the decal must not disturb).
Cases: `decal-raw` (1 spp, `--lighting-denoise off`), `decal-custom` (the product configuration; gated), `decal-stale`
(`decal-custom` + `--debug-decals-corrupt stale`; the negative control), `decal-after-guides` (`decal-custom` +
`--debug-decals-corrupt after-guides`; information only), `decal-control` (per-frame mean of N independent runs with
`--lighting-denoise off --reflection-samples 8 --lighting-seed 1000+k`, default N = 16, halves A / B for the self-test; ReSTIR temporal
reuse stays on: it redistributes light samples but re-evaluates their contribution at the current surface), `decal-clip-unlit-temporal`
(information), `decal-attached` (after 41: the decal attached to the `decal-attached` panel of 41, information).

## Reference
The per-frame converged control of the same configuration and script (decision 04, item 5). Noise: the control's self-test judges half A
against half B with the clip metrics on the gated ROIs, every gate scaled by `CONTROL_FRACTION` (1/3) on linear RMSE p95, max and flicker
(`tools/f15_clip_check.py:240-242`); otherwise the runner refuses to judge (exit 5) and N is raised (16 -> 32 -> 64). Modelled
approximations: none (same renderer, more samples, same decal). Independent validation: `decal-raw` (no denoiser history) must sit at
the control's mean with only sampling noise (`tools/f15_clip_bias.py`).

## Gates (frozen before measurement; verbatim from decisions/12 "Temporal" and decisions/04 item 5)
- [x] F13.6 thresholds unchanged (`tools/f13_f14_check.py:28-29`): linear RMSE p95 <= 0.06, max <= 0.15, residual flicker mean <= 0.02,
      ghost fraction <= 0.25, recovery <= 4 frames — on R_path of `decal-custom`, for "a decal that appears, moves and
      disappears (history recovery <= 4 frames, residual flicker <= 0.02)" — negative control (decision 04): "a stale decal (the previous
      frame's decal row applied) (ghost fraction must exceed)": `decal-stale`, error-change ghost fraction on R_path must exceed 0.25
      (expected about 1: a one-frame delay gives 1, `tools/temporal_light_metrics.py:155-160`); runner exit 3 if it does not.
Ticket acceptance:
- [x] R_far and R_wall: the same metrics hold on `decal-custom` (the decal must not disturb a surface it does not touch; R_wall sees no
      decal through RT reflections, so it is a stability check, not decal evidence).
- [x] `decal-after-guides` reported (information, review M7: a steady bias, which the error-change ghost cancels by design,
      `temporal_light_metrics.py:155-158`; not a control).
- [x] The decision is recorded in `docs/opt-log.md` (entry "F16 ticket 42: decal histories", ADOPTED or DISCARDED for the fallback) with
      the table of metrics per case and ROI.
- [ ] Outcome B only: the gates hold with the fallback; the no-decal identity above; DEC-1/2/3 of 38b1 unchanged; (after 38c)
      forced-overflow revision words equal. — open at the final battery (attempt 6): not applicable (outcome B did not occur: outcome A, the history fallback is DISCARDED)
- [ ] Validation layers clean on `decal-custom` (API validation; RT kernels run, so no shader validation, as the F15 clips); `GPU
      allocations` 0 in measured frames; `fallbackDraws == 0`. — open at the final battery (attempt 6): GPU allocations 0 not met: the clip runs report 149-159 under the frozen `--warmup 0` (declared O7 deviation, class CLIP in 23.1); API validation 22.42b.d PASS

## Feasibility
Outcome A can pass: the denoiser already rejects history on a normal change, but a colour / roughness decal changes neither normal,
slot nor depth (`shaders/denoise.metal:121-131`), and the DI signal is not demodulated by albedo, so the old albedo stays in the history
until the blend factor washes it out; whether that is within 4 frames and 0.06 is exactly what the probe measures (the footprint moves 3
pixels per frame: every frame has a leading and a trailing strip). Outcome B resets more than those strips (review round 2 m15): the key
hashes all 32 words of a free row, matrix included, so a moving free decal changes the key of EVERY pixel it covers in EVERY frame:
the lighting histories of the whole footprint are reset each frame of the motion (history length 0 on the 1.0 m x 1.0 m footprint,
of the order of 15 000-25 000 pixels at 1280x720, for frames 60-179), not only the leading and trailing strips. Recovery after the stop (frame 180) is
immediate by construction, but during the motion the footprint shows the 1 spp noise of `decal-raw` with the denoiser's spatial pass
only: the residual-flicker gate on R_path (mean <= 0.02) is the expected failure mode of outcome B, and the expected flicker is of
the order of `decal-raw`'s on that ROI (reported next to it). If the flicker bound then fails on R_path, the ticket is partial and goes
back to the owner with the numbers (K2), no threshold moves. An attached decal (41) keeps its key while its instance moves (the
matrix words are skipped), so the full-footprint reset concerns free moving decals only.
The control discriminates by construction: in the strips the stale decal shows exactly the previous frame's reference, so the error E
equals the reference change D there and the error-change ghost is 1 on those pixels (`temporal_light_metrics.py:146-160`); R_path is
the swept footprint plus 4 px, so the strips are a large share of its change energy.

## Identity
Not an identity ticket: statistical gates. Outcome B: 0 ULP on guides of pixels without decals. Module: the featureless rig runs the
fast module.

## Determinism
Each case is bit-reproducible for its seed (fixed timestep, scripted decal, `--pipeline-sync`); the judgement is statistical (declared:
control mean of N seeds, noise bound one third of the gate).

## Cost
Renderer: outcome A none; outcome B one hash per covering decal in the resolve and guides and (after 38c) the box tests again in the
overflow pack (exception path): estimate < 0.02 ms on `cost-decals` (37), inside "resolve + guides delta <= 0.6 ms" (re-measured on
`cost-decals` if adopted). D2 band: N/A (code behind `kDecals`; Sponza's pipelines unchanged). Verification cost: 240 frames x (4
product / information cases + N control seeds): about 25 GPU-minutes for N = 16; run in blocks with battery pacing. Struct growth:
`ShadingResult` (shader only) in outcome B.

## Commands (one GPU process; the clip tool takes the lock itself; every capture uses `--pipeline-sync`)
```
CLIP="uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_clip_check.py --out build/f16-clip"
$CLIP --plan --group decal                                  # commands only, no GPU
$CLIP --run --group control --control-seeds 16              # ~15 min, resumable; exit 5 = control not converged: raise N
python3 tools/battery_pause.py --rest 120 --low 40 --high 60
$CLIP --run --group decal                                   # raw, custom, stale, after-guides, unlit-temporal: ~8 min
$CLIP --evaluate --group decal                              # no GPU: metrics per ROI, control verdict, decision line A or B
uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --out build/f16-check --evaluate --only clip-decal
```
Exit codes as `tools/f15_clip_check.py:55`: 0 met, 1 failed, 2 usage, 3 GPU busy (or a control that passes), 4 capture failed, 5 control
not converged. Outcome B adds: `tools/f16_guide_capture_check.sh` of 38a (identity of the no-decal dump, ~1 min), `visual_check` (3 min),
the 38b1 key set (`dec-equal`, `dec-footprint`, `dec-outside`, ~8 min), `tools/archive_check.sh` (pack descriptor, ~5 min).

## Timebox and fallback
One day (owner item K2). Fallback fixed in advance (decision 04, item 6): the per-pixel decal revision described under outcome B. If
outcome B also misses a gate within the day: status partial, numbers to the owner; decals stay usable with the declared limitation
"lighting histories lag behind a moving decal" only by an owner decision.

## Effect on existing checks
Outcome A: none (no renderer change; the `stale` switch is host-side debug code). Outcome B: `materialRevision` unchanged for pixels
without decals, so `visual_check`, the F13/F14 corpus (its temporal clips included), `f15_check` and `tools/f15_clip_check.py` keep their
images and verdicts; proof: the guide dump identity above and one re-run of `tools/f15_clip_check.py --run --group transmission` (the
case that reads denoiser histories through the same compatibility test).

## Out of this ticket
Clips for blended surfaces and particles (tickets 20, 35); the clip tool itself (04). Normal-channel decals in the clip (a normal change
is already a history key). A reactive-mask rule for the MetalFX temporal path (declared limitation).

## Names cited from 03 (review round 2 m5)
- Fallback-only support id `attached_decal_local_transform_change_not_a_history_revision` (03, `decals` entry): added to the entry and
  to 03's literal test list in the same commit as outcome B, never otherwise (outcome A has no rule to declare).

## Proposed additions (for the planner)
- If outcome B is adopted before 38c lands, 38c must carry the overflow-pack key recompute (`lighting_guides.metal:95`) and the
  forced-overflow revision-word check; the planner should record that conditional item on 38c.
- A reactive-mask rule for moving decals on the unlit MetalFX temporal path stays a declared limitation unless the owner wants a gate.

## Round 1 changes
- M6, N4: `tools/f16_clip_check.py` is owned by 04; this ticket adds only the `decal` group; "Blocks: 20" and every ownership claim
  removed; Blocked by 04 and 38b1 only (01 transitively).
- M7: the gated negative control is decision 04's stale decal (`--debug-decals-corrupt stale`, engine switch, error-change ghost must
  exceed 0.25, discriminating by construction); after-guides kept as information.
- B1, N1: the clip rig uses the decal stage of 38b1 with environment 0; the one point light is kept and the deviation stated (the clip
  probes the ReSTIR DI history); the launcher accepts it (reflections rt + custom denoise).
- m17: 39 / 40 / 41 do not depend on the outcome; outcome B's edit regions and the rebase rule stated.
- N10: MetalFX temporal case on the unlit path, information, declared limitation (03 support id).
- N2: forced Apple9 N/A for the clip with the preset-dependent passes named; outcome-B guide identity under Apple9.
- M3, N15: `stale` and `after-guides` kinds from 03.
- m5: decal cost re-measured on the single rig `cost-decals` (37).
- Citations re-verified: `temporal_light_metrics.py:127, 146-160`, `f13_f14_check.py:28-29`, `f15_clip_check.py:55, 159, 240-242`,
  `denoise.metal:121-122, 214, 514`, `restir_common.h:447-450`, `visibility_resolve.metal:515`, `lighting_guides.metal:82-95`.

## Round 2 changes
- Review round 2 m15: outcome B's feasibility states the full-footprint history reset of a moving free decal (all 32 words hashed),
  its 1 spp cost over the whole footprint during the motion and the expected flicker (of the order of `decal-raw`), not only the strips.
- Review round 2 m5: the attached-row exception of outcome B cites 03's fallback-only id
  `attached_decal_local_transform_change_not_a_history_revision`.
- Directive R28: the pre-38c overflow statement follows 38b1's interim rule (overflow-drawn pixels undecorated), not "DECALS-free
  frames".
- Dependencies: 03 named (control kinds); 01a reached through 04 / 38b1 (stated). R19: the clip configuration (`--rt on`, RT
  reflections and RTAO with `--rt on`, `src/core/launch_options.cpp:1364,1371-1372`; `--debug-lighting 1` with a lighting path; GI with
  ReSTIR, `:1424-1425`) and the control arm (`--lighting-denoise off` with `--reflections rt`: no environment rule applies, `:1391`
  concerns reflections off only) are accepted.

## Round 3 changes
- Review round 3 m10 / directive S13: R_wall is removed from the gated ROIs: decals are absent at secondary RT hits and in DDGI, so the
  wall's RT reflection of the path never shows the decal; R_wall stays a reported stability ROI next to R_far (acceptance), and the
  gate is R_path with its stale-decal control. No threshold changes.
- Review round 3 m8 / directive S13: Blocks = 45, 46; 41 no longer lists 42 (the `decal-attached` case is information).
- Checklist re-run: (2) citations unchanged (`temporal_light_metrics.py:127,146-160`, `f13_f14_check.py:28-29`,
  `f15_clip_check.py:55,159,240-242`, `denoise.metal:121-131,214,514`, `restir_common.h:447-450`, `visibility_resolve.metal:515`,
  `lighting_guides.metal:82-95`); (5)/(6) R_path gate with the `stale` control; (11) the clip configuration is accepted
  (`src/core/launch_options.cpp:1364,1371-1372,1391,1424-1425`; R19); (13) Blocked by 04, 38b1, 03.
