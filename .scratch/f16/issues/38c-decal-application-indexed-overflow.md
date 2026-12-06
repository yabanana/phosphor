# 38c: Decal application in the indexed overflow fallback and the DI receivers (DEC-6, constant decals), runtime activation
Roadmap: F16.4   Split from index ticket 38 (38a capture seam, 38b1 / 38b2 compute sites, 38c indexed-overflow sites).
Blocked by: 01a — GPU lock, `tools/f16_exact.sh`; 01b — `build/reference-f16-base`, `build/f16-baseline/exact`, base binary; 03 —
`--debug-decals-corrupt no-overflow`, the `decals` report fields (`deferred_frames_total`, `unapplied_overflow_frames_total`) and the
`--material-toggle-every` option row; 04 — bench class (rigs `decal-toggle`, `decal-footprint-vc`), the DEC-6 runner keys `dec-overflow`
(constant form, bound here), `dec-overflow-textured` and `dec-overflow-normal` that 04 defines (directive S3: this ticket supplies
their backend `tools/f16_decal_overflow_check.sh` with its comparator `tools/f16_decal_overflow.py`; key parameter `/rig=`), and the generic activation machinery (`tools/f16_activation_check.sh`, the toggle event -> `SwitchRecord` and the `--material-toggle-every`
acceptance list, directive R26 and its planner extension); 38a — the `guide-*` captures the gate reads; 38b1 — the hook, `DECALS`,
`decalsReady`, the decal stage and rigs; 38b2 — the targeted archive already holds the resolve / guides `DECALS` descriptors (the
activation run must miss nothing but this ticket's pipelines, which it adds) and the lobe-guide rig `decal-features-restir`; 44c —
D07: the lit overflow fragment passes a zero sun angular radius (`shaders/forward_surface.inc:190`), so the lit HDR comparison of this
ticket would measure D07, not decals. (No edge to 22: directive R26 moves the activation script to 04.)
Blocks: 39, 40, 41, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device before the final battery (merges: f34bd0c9, 38c1 9290a7be; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): DEC-6 6/6 (6/6 controls `no-overflow` fail, judged in 18.3 on the forced overflow path), 19/19 keys; 6.38c.d1 (n=4, hitches 0) with its control 6.38c.d2 (1 hitch, exit 1 as designed) and 22.38c.e1 / e2 PASS; PARTIAL: device gates met; open boxes: archive-diff check without step; GPU allocations 0 not evidenced on the capture rigs. Planning status before writing: ready (round 3 corrected) — about 1.5 agent-days, argued exception to the one-day rule (directive S14, review round 3 m11): the
four overflow sites, the two serving rules and the receiver lambda are one contract (DEC-6 cannot pass with a subset: an overflow frame
mixes the colour fragments and the receivers), and the DEC-6 backend is what every later decal ticket calls. Named split point if the
day is exceeded: 38c-i = shader sites, serving and readiness, receiver lambda, `tools/f16_decal_overflow.py` with its unit test, DEC-6
and the overflow acceptance items; 38c-ii = the `decal-toggle` rig, the activation / hitch check and the targeted archive update of the
raster `DECALS` descriptors. Nothing built yet.

Orchestrator note (2026-11-25, brief 38b1, reviewed; binding for this ticket's brief): 38b1 applies decals through `#ifdef PHOSPHOR_DECAL_MODULE` blocks compiled only in a NEW shader module (`shaders/material_passes_decals.metal`, functions `phx_decal::…`, plus function constant 29), not through `if (kDecals)` branches in existing functions, so the existing modules' AIR stays byte-identical (gate 38B1-BASE-AIR). The decal arithmetic lives in `src/renderer/decal_apply.h` (C++ / MSL, `PHOSPHOR_FP_STRICT`); `shaders/decal_hook.h` only copies values (a doctest forbids arithmetic there). Where this ticket's text below says otherwise, this note wins: the `forward_surface.inc` statements "behind `kDecals`" become `#ifdef PHOSPHOR_DECAL_MODULE` blocks; `forward.metal` enters the decal module and the render pipelines take vertex AND fragment from that same module (F7 / F8 metal-tt relocation hazard across modules); the pipeline mapping must rename `functions[0]` and `[1]`; the "base-module fast maths" wording of the feasibility section changes accordingly. 13a adds twin vertex functions for the overflow skip in its own module: check its merged form before fixing this ticket's descriptor table.

Orchestrator note (2026-11-25, after the merges of 09a 3cbc05bb and 13a a2cc7557; binding for this ticket's brief): 13a derives each overflow pass's skip pipeline from the descriptor that pass served (`overflowSkipDesc`, `src/renderer/overflow_skip.{h,cpp}`), recognising the vertex stage `forward_surface_vs`. This ticket renames `functions[0]` into the decal module, so `overflowSkipDesc` returns `nullopt` for it: this ticket extends `overflowSkipDesc` with its decal-module vertex stage and adds the matching skip twin (the constants, 29 included, are copied automatically). Without that, a blended decal scene's overflow frame warns and fails the meshlet check.

Objective: a frame drawn through the indexed overflow fallback applies the same decals as the meshlet path: `applyDecals` runs in the
overflow colour fragments and in the DI receiver fragments (and their `_vc` twins); the forced-overflow guides match the meshlet guides
under DEC-6 (constant decals); the interim limitation of 38b1 (overflow-drawn pixels undecorated, R28) disappears; a decal that
appears and disappears at runtime causes no hitch.

## Contracts touched
- `shaders/forward_surface.inc` (instantiated twice by `shaders/forward.metal:79-89`, `SFV_VC` 0 / 1, so the `_vc` entry points get the
  same text): after each `SurfaceInput` construction — `forward_surface_fs` (`:128`, construction `:134-143`), `forward_surface_lit_fs`
  (`:165`, construction `:173-182`), `diReceiverResolve` (`:209`, construction `:212-213`; body of `forward_di_receiver_fs` `:226`,
  `forward_di_receiver_guide_fs` `:257` and the `--debug-lobe-guide-no-rog` twin `:269`) — statements behind `kDecals`:
  `surface.pixel = uint2(in.position.xy)` (render pixels, the indexing these fragments already use for the lighting textures,
  `:187-190`), `surface.instanceSlot = in.instanceSlot` (flat interpolant `:16`, written at `:53`), `surface.geometricNormal =
  cross(dfdx(in.worldPos), dfdy(in.worldPos))` (the construction of the receiver prepass `:89`: both differences lie in the plane of the
  triangle, helper lanes stay on the same primitive, so the direction is the triangle normal; the hook orients it to the eye as `:92`
  does); three statements, nothing else (how the hook recognises a site from 02's default values is 38b1's rule). Member names are
  02's (`SurfaceInput::pixel`, `instanceSlot`, `geometricNormal`); no other statement of the file moves (the generated code of pipelines
  without `DECALS` must not change). `forward_shadow_receiver_fs` / `_tt_fs` (`:70-124`) do not call `shadeSurface`: unchanged (decals
  never change coverage).
- DEVIATION from decision 09, recorded by 03's support id `overflow_fragments_plane_from_triangle_derivatives` (entry `decals`), by
  audit R27 and by the decision-09 sentence amended in this round: the overflow fragments take the PLANE normal from
  `cross(dfdx(worldPos), dfdy(worldPos))`, a raster derivative of an interpolant of one triangle. It never crosses a depth
  discontinuity (helper lanes of a quad run the same primitive), and decal UV gradients are still computed analytically from the pixel
  ray and that plane (39).
- `src/platform/metal/visibility_renderer.cpp`: the overflow fallback handle (`fallbackDesc` `:124-136`, served at `:254-255`, slots
  112 + subsurface) takes 38b1's `FEATURE_UNION_DECALS` marker in its served mask once `decalsReady`.
- `src/platform/metal/direct_lighting_passes.cpp`: the receiver handle (`receiverDesc` `:67-70`, requested at `:78`, served at `:129`,
  slot 201) gets the marker in `shadeUnion` (`:127`) once `decalsReady`. Trap: the lambda at `:129` always builds
  `forward_di_receiver_guide_fs` (the `norog` twin under its debug flag), which declares the raster-order-group buffer 11
  (`shaders/forward_surface.inc:257-262`) that a featureless scene does not reserve. Fix restricted to decal masks (directive R27,
  review round 2 m7): the lambda builds `forward_di_receiver_fs` only when the served mask's ONLY bit is `FEATURE_UNION_DECALS`
  (`(shadeUnion & ~FEATURE_UNION_DECALS) == 0`); every other mask — lobes, `FEATURE_UNION_TEXTURE_TRANSFORM`, `FEATURE_UNION_VERTEX_COLOR`
  with or without the decal marker — keeps today's choice. Every receiver descriptor of a scene without decals is therefore
  byte-identical (the F15 texture-transform and vertex-colour receivers included); proof below (`tools/f15_texture_transform_check.py`,
  `tools/f15_vertex_color_check.py`, the archive diff with additions only, `tests/test_pipeline_script`).
- Readiness (38b1's `decalsReady`, directive R20) now also requires the fallback and receiver handles with `DECALS` final
  (`PipelineCache::isFinal`, requested through `FeaturePipelines::request`): a render pipeline that is not final would be drawn with
  its flexible fallback object, which is unspecialised, i.e. has no `DECALS` (`direct_lighting_passes.cpp:121-123`, the reason of
  `guideValid` at `:142`). Until both are final, decals are not applied anywhere in the frame and `decals.deferred_frames_total` counts
  it. From this ticket on, `decals.unapplied_overflow_frames_total` (38b1, R28) stays 0: an overflow frame with `decalsReady` is
  decorated on every path.
- No all-lobes `DECALS` twin (review round 3 M3, directive S4): the fallback and receiver handles join `decalsReady`, so the marker
  reaches their `serve` calls only once the specialised handle is final, and `serve` returns it (`feature_pipelines.h:43`) without
  asking for an all-lobes handle (`:44-47`). No harvest-only request is added (the block at `visibility_renderer.cpp:241-247` and
  `requestBoth`, `feature_pipelines.h:63-68`, are unchanged); the archive holds what the product runs below request.
- Graph: "Visibility overflow fallback" (`visibility_renderer.cpp:616-626`) and "Indexed overflow material receivers"
  (`direct_lighting_passes.cpp:258`) add `b.read(decals.masksRef(), Usage::ShaderRead, StageFragment)` while `decalsReady` (the rows
  and frame block are upload-ring memory, 37): a Fragment consumer of a queue barrier is legal; nothing in the encoder produces the
  mask. No new pass; graph key unchanged (37 / 38b1's `decalResources`).
- Function constant: `DECALS` (29) on the descriptors below; with 02's limit of 12 the overflow fragment carries at most 3 axes + salt +
  22, 23, 25, 26, 27, 28, 29 = 11 (02's figure, review round 3 m3: `TRANSPARENCY` (28) is set by 13a on the same overflow pipelines when
  the scene has declared or held blended materials, so a scene with blended materials and decals carries both), <= 12.
- Pipeline descriptors added (existing descriptor + constant 29 = 1): the archive receives THE HARVESTED SET of the product runs below
  (directive S4: the count is the harvest's result; the phase budget is the gate, 45 row 10). Expected descriptors per harvested rig,
  derived from `fallbackDesc` (`visibility_renderer.cpp:124-136`: vertex stage `forward_surface_vs` in both modes, fragment
  `forward_surface_fs` / `forward_surface_lit_fs`), `receiverDesc` (`direct_lighting_passes.cpp:67-70`: `forward_surface_vs` + the
  lambda's fragment) and the `_vc` renaming of `applyVertexColorTwins` (`src/pipeline/forward_variants.cpp:134-160`):
  | rig (mode) | expected descriptors (review round 3 m2) |
  |---|---|
  | `decal-footprint-unlit` (U) | "Visibility indexed overflow fallback" `forward_surface_vs` / `forward_surface_fs` (no receiver: no module in U) |
  | `decal-footprint` (R) | fallback `forward_surface_vs` / `forward_surface_lit_fs`; "Indexed overflow DI guides" `forward_surface_vs` / `forward_di_receiver_fs` (the decal-only mask, lambda rule above) |
  | `decal-footprint-vc` (R, COLOR_0) | fallback `forward_surface_vs_vc` / `forward_surface_lit_fs_vc`; receiver `forward_surface_vs_vc` / `forward_di_receiver_guide_fs_vc` (the mask carries the vertex-colour marker, so the lambda keeps today's guide receiver, `direct_lighting_passes.cpp:129`) |
  | `decal-features-restir` (R, clearcoat) | fallback lit and receiver `forward_di_receiver_guide_fs`, each specialised with constant 22 = 2 (no all-lobes twin) |
  Not archived (compiled on demand; their first use is counted in `deferred_frames_total`, off the render thread): the `_vc` twin of
  `forward_surface_fs` (unlit COLOR_0 decal scenes, no rig) and feature unions other than the rig's. Targeted archive update of this
  ticket (38b2 owns the resolve / guides ones): `build/release/phosphor <each rig above> --harvest-pipelines build/t38c/raw-<rig>.json`,
  normalised as `tools/harvest_pipelines.sh`, `python3 -I tools/filter_pipeline_harvest.py build/t38c/raw-<rig>.json --constant 29
  --skip-present shaders/pipelines.mtl4-json --output build/t38c/kept-<rig>.json`, `python3 -I tools/merge_pipeline_harvests.py
  --output build/t38c/merged.json shaders/pipelines.mtl4-json build/t38c/kept-*.json`, `jq -S . build/t38c/merged.json >
  shaders/pipelines.mtl4-json`.
- Runtime activation: the generic machinery is 04's (directive R26, as 22 states it: `tools/f16_activation_check.sh BUILD FRAMES [app
  args…]`, `TestBench::takeToggleEvent()`, the toggle-event `SwitchRecord`s, `src/diagnostics/frame_trace.h:52`, so `analyzeHitches`
  applies unchanged, `TransparencyValidation::toggleTarget(name)` and, by the planner's extension of R26 (round 2), the
  `--material-toggle-every` acceptance list `activation-toggle`, `route-toggle`, `ras-volume-toggle`, `decal-toggle`); 03 keeps the
  option row and its refusal text. 38c therefore depends on 04, not on 22, for its activation runs.
  This ticket only adds the rig `decal-toggle` to 04's bench with its toggle target (decal entities): the three decal entities of
  `decal-footprint` are created at the first toggle and destroyed at the next, every N frames (bench parameter path
  `src/app/engine.cpp:1242`).
- Consumers of the changed data: the overflow colour fragments write the resolve outputs as attachments (`forward_surface.inc:150-162`,
  `:193-205`); the receivers write the MRTs that `di_receiver_pack` (`shaders/lighting_guides.metal:82-96`) turns into `GPUDISurface`:
  normal + roughness (RGBA16F), albedo + metallic (RGBA16F), motion, occlusion (R16F), packed emission (`forward_surface.inc:221-225`).
  Every `GPUDISurface` reader listed in 38b1 then sees the decal; proof = DEC-6 on the `guide-*` captures (taken after the pack, 38a)
  and the HDR acceptance below.
- Overflow comparison backend (review round 2 M3 and round 3 M2, directives R22, S3, and the 01–13 lane's binding of 04's `script` key
  kind): `tools/f16_decal_overflow_check.sh BINARY OUTDIR RIG [--control no-overflow]` is the backend of 04's `script` keys
  `dec-overflow`, `dec-overflow-textured`, `dec-overflow-normal` (defined by 04, directive S3; the rig is the key parameter `/rig=`, e.g.
  `dec-overflow/rig=decal-footprint`) and of the overflow acceptance keys registered here. It takes NO lock of its own (the runner holds
  the GPU lock for the key), accepts `--control no-overflow` (the red control keys), and writes a summary JSON (`summary.json`: rig,
  mode, signals, per-signal metric and verdict, valid-pixel counts, the `EXIT` codes of both runs) into the key's directory, which the
  runner reads as the verdict. It runs a normal run and a run with `--debug-meshlets 1 --debug-meshlets-corrupt count` (pattern
  `tools/f15_lobe_guide_overflow_check.sh:13-21`; the forced run's exit code 1 is by design; the `EXIT` marker is checked; extra app
  arguments through `$EXTRA_ARGS`, as `tools/hitch_check.sh` takes them; the runner's `--pipeline-sync` and `fallbackDraws == 0` rule
  apply). Its plan and comparison live in the new `tools/f16_decal_overflow.py` (plan + compare; the command builder and the comparator
  table of 38c, 39, 40 and 41), which the shell script calls. This ticket binds `dec-overflow` to the rigs `decal-footprint`,
  `decal-footprint-half`, `decal-footprint-mirrored`, `decal-equals-material-restir` (`/rig=` values) and removes its `pending`; 39
  binds `dec-overflow-textured` (`/rig=decal-textured`), 40 `dec-overflow-normal` (`/rig=decal-normal-plane`, `/rig=decal-normal-sphere`),
  41 adds `/rig=decal-attached` and `/rig=decal-order` to `dec-overflow`. The builder takes the mode from the rig's suffix (38b1 conventions:
  `-unlit` U, `-clustered` C, no suffix or `-restir` R, `-ddgi` D, `-rtrefl` X) and chooses the signal set from the mode, one capture
  per signal per run (frame 127):
  | mode | signals |
  |---|---|
  | U (no lighting module: no guides, `src/app/engine.cpp:365`) | `hdr` (the only signal any U acceptance item reads, R22), `resolve-normal` and `reactive` (reported; 03 accepts id 20 and id 12 in U) |
  | C, R, D, X (module present) | `hdr`, `guide-albedo`, `guide-material`, `guide-normal`, `guide-emission`, `resolve-normal` |
  Comparator table (the form that applies to each signal; ROI = pixels valid in both captures (alpha = `valid` for guides; covered
  pixels for HDR) minus the 1-pixel footprint band of 38b1's DEC-2 reference; void below 90 % of the valid pixels):
  | signal | constant decals (38c) | textured (39) | normals (40) |
  |---|---|---|---|
  | `guide-albedo` (rgb) | DEC-6: max abs <= 2e-3 (gate) | DEC-6: mean abs <= 2e-3 (gate) | reported |
  | `guide-material` R roughness | DEC-6: max abs <= 2e-3 (gate) | DEC-6: mean abs <= 2e-3 (gate) | reported |
  | `guide-material` G metallic, B occlusion | max abs <= 2e-3 (acceptance) | mean abs <= 2e-3 (gate) | reported |
  | `guide-normal` | reported | reported | DEC-6: angle <= 0.2 deg (gate) |
  | `guide-emission`, `resolve-normal` (lit modes; `resolve-normal` also in U, reported) | reported | reported | `resolve-normal` angle reported |
  | `hdr` | mean abs <= 2e-3 over the frame and inside each footprint (acceptance, the form of `tools/f15_transport_overflow_check.sh:7`) | same | same (E4 of 40 uses its own E1 form) |
  | `reactive` (U) | 0 ULP between the A and B rigs of a pair, reported per run | — | — |
  The wrapper never requests a `guide-*` capture in mode U (the launcher refuses ids 16-19 without the module, 03).
  Unit test `tools/test_f16_decal_overflow.py` (numpy, through the uv probe of `tests/CMakeLists.txt:150-156`: registered by this
  ticket in the `foreach` list at `:152`, directive R27): the plan of `decal-footprint-unlit` (U) has exactly `hdr`, `resolve-normal`
  and `reactive` and no `guide-` signal, and its verdict reads `hdr` only; the plan of `decal-footprint` (R) has the six signals and the R flags; every planned command's mode flags equal a
  literal copy of the U / R mode strings of 38b1 written in the test (whose launcher acceptance 38b1 checked, R19); the comparator on synthetic arrays returns the forms of the table — negative
  control: a planner that ignores the mode (six signals for U) must fail the test.
- Negative-control switch `--debug-decals-corrupt no-overflow` (03's table): the host serves the two raster handles without the marker.
  Registered as the red key `dec-overflow-no-overflow` (rig `decal-footprint`) in the same commit as `dec-overflow`.
- Runner keys registered by this ticket (acceptance, not decision-12 ids; all through the backend above): `decal-overflow-hdr-unlit`
  (U HDR on `decal-footprint-unlit`), `decal-overflow-hdr-restir` (R HDR on `decal-footprint`, valid after 44c),
  `decal-overflow-material` (metallic / occlusion channels), `decal-overflow-vc`, `decal-overflow-features` (with the lobe-guide check),
  `decal-overflow-equal-unlit`, `decal-overflow-equal-restir` (the DEC-1 pairs under forced overflow), `decal-overflow-away` (the
  reference validation), and the path-matrix variants `decal-overflow-apple9`, `-fog`, `-async`, `-transients`, `-temporal`.

## F16 path matrix
- meshlet: 38b1. indexed overflow: this ticket (DEC-6 on `decal-footprint`, `-half`, `-mirrored`, `decal-equals-material-restir`).
- forced Apple9 (N2): the overflow check on `decal-footprint` with `--force-family apple9 --pipeline-sync` in both runs: DEC-6 verdict
  re-evaluated on the Apple9 pair; the guide captures (no preset dependency: receivers, pack and guides kernel do not read the ReSTIR
  preset) 0 ULP between native and Apple9; `fallbackDraws == 0`, `hardware.effective_capabilities == apple9`. The HDR of the R mode is
  preset dependent (`src/platform/metal/direct_lighting_passes.cpp:95,174`): not compared across families.
- `--rt on/off`: `decal-footprint-unlit` runs `--rt off` (HDR acceptance, `forward_surface_fs`); `decal-footprint` and
  `decal-equals-material-restir` run `--rt on` (R mode: receivers feed ReSTIR).
- reconstruction: native everywhere. MetalFX temporal (N10: unlit path, accepted without lighting flags,
  `src/core/launch_options.cpp:1360`): forced-overflow `decal-equals-material-unlit` A / B with `--post --upscaler temporal`: HDR 0 px
  between A and B (same argument as DEC-1: identical pipelines and inputs); `reactive` equal between A and B. MetalFX denoised:
  excluded (owner B3).
- fog / atmosphere / clouds: the overflow check on `decal-footprint` with `--atmosphere on --fog on --clouds on`: DEC-6 on the guides
  (written before them), HDR reported.
- mirrored instances: `decal-footprint-mirrored` under forced overflow: DEC-6 (the mirrored cull class draws through its own ICB range).
- runtime activation: `decal-toggle` through 04's `tools/f16_activation_check.sh` (archive on, no `--pipeline-sync`, decision 11):
  0 hitches; `decals.deferred_frames_total` reported; `archiveMisses == 0`.
- partial render: N/A — the overflow passes draw the same triangles as before; decals add no geometry.
- async-compute and graph-transients: forced-overflow `decal-footprint` with each flag: self-checks green, same DEC-6 verdict. Split
  encoding: N/A (acts only on the indexed Forward pass, `src/app/engine.cpp:2476`).
- scenes without the feature: fallback and receiver descriptors byte-identical (including texture-transform and vertex-colour
  receivers); `visual_check` 0 px; the four existing overflow scripts pass.

## Fixture
Decal stage of 38b1 (floor, wall, sun, no local light, environment 0); 1280x720, 128 frames, capture of frame 127, seed 1,
`--fixed-timestep`, `--pipeline-sync` (base command and mode flags in 38b1; R = `--rt on --shadows rt --lighting restir --gi off
--reflections off --ao off --lighting-denoise off`; U = `--rt off --shadows off --lighting legacy --gi off --reflections off --ao off
--lighting-denoise off`). Rigs of 38b1: `decal-footprint` (R, 3 constant decals), `-half`, `-mirrored`, `-away`,
`decal-footprint-unlit` and `-away-unlit` (U), `decal-equals-material-restir` A / B (1 decal), `decal-equals-material-unlit` A / B;
of 38b2: `decal-features-restir` (lobe-guide receiver). New here (added to 04's bench, names frozen now):
- `decal-footprint-vc`: `decal-footprint` whose floor mesh carries COLOR_0 = (1, 1, 1, 1) on every vertex (selects the `_vc` entry points
  without changing a value).
- `decal-toggle`: `decal-footprint` at 1920x1080 whose three decal entities are created / destroyed every N frames under
  `--material-toggle-every N` (absent at frame 0); toggle target declared for 03's / 04's generic rule.
Forced overflow: `--debug-meshlets 1 --debug-meshlets-corrupt count` (A11).

## Reference
The meshlet capture of the same rig and frame (38b1, itself gated by DEC-1..3). Deterministic, no noise. Modelled approximations: the
overflow receivers store normal, albedo, roughness and metallic in half floats and occlusion in R16F; the pack converts them.
Independent validation: the `-away` twin under forced overflow must meet the same bound against its meshlet capture (the comparison
passes without decals), and the existing `tools/f15_lobe_guide_overflow_check.sh` still passes.

## Gates (frozen before measurement; verbatim from decisions/12)
- [x] DEC-6 overflow | meshlet capture vs forced indexed overflow capture | constant decals: max abs on the albedo / roughness guides
      minus a 1-pixel footprint band | <= 2e-3 — negative control: decal hook removed from the overflow fragment
      (`--debug-decals-corrupt no-overflow`); expected max abs on `guide-albedo` >= 0.3 inside the footprints (decal colour against
      grey 0.5). Rigs: `decal-footprint`, `-half`, `-mirrored`, `decal-equals-material-restir` (all lit: the guides exist, R22).
      Signals: `guide-albedo` (rgb) and the roughness channel of `guide-material`. ROI as the comparator table; the count of pixels
      valid in only one capture is reported. Realised as the runner key `dec-overflow` (directive S3) with the red control key
      `dec-overflow-no-overflow`.
Ticket acceptance (no decision-12 id; bounds of the F15 overflow rule, not new thresholds):
- [x] Metallic and occlusion channels of `guide-material`: max abs <= 2e-3 on the same ROI (reported per channel).
- [x] HDR: mean |overflow − meshlet| <= 2e-3 over the frame and inside each footprint, on `decal-footprint-unlit` (U: HDR only, R22;
      both sides fast module, no D07 exposure) and on `decal-footprint` (R; valid after 44c).
- [x] `decal-features-restir`: `--debug-lobe-guide 1` PASS in both runs (the guide receiver with `DECALS`).
- [x] `decal-footprint-vc`: same verdict as `decal-footprint` (the `_vc` twins carry the hook).
- [x] DEC-1 pair A / B under forced overflow, `-unlit` (HDR) and `-restir` (HDR and guides): 0 px between A and B.
- [x] R28 closed: under forced overflow `decals.unapplied_overflow_frames_total == 0` while `meshlets.overflow_frames > 0`.
- [ ] Receiver descriptors of scenes without decals unchanged (R27): `tools/f15_texture_transform_check.py` and
      `tools/f15_vertex_color_check.py` keep their verdicts, the archive diff has additions with constant 29 only, `tests/test_pipeline_script`
      green. — open at the final battery (attempt 6): the archive-diff check (additions with constant 29 only) has no battery step; receiver checks (row 12, attempt 5 carried) and ctest pipelines PASS
- [x] `tools/test_f16_decal_overflow.py` green inside ctest, with its mode-blind negative control failing.
- [ ] `tools/f16_activation_check.sh` on `decal-toggle`: 0 hitches — negative control: the same run with `--pipeline-sync` (compiles on
      the render thread by definition, decision 11) must report hitches > 0; API + shader validation clean in both runs of
      `decal-footprint`; `GPU allocations` 0 in measured frames; the overflow run reports `overflow frames == frames`. — open at the final battery (attempt 6): GPU allocations 0 not evidenced (capture runs report 84-87 one-shot readback allocations, no warmed twin) and shader validation API layer only (RT rig, 22.38c.e1 / e2); the activation pair 6.38c.d1 / d2 PASS

## Feasibility
Inside a footprint both paths compute the decal value from the same row: `guide-albedo` differs only by the half-float storage of the
receiver MRT (relative 2^-11: <= 4.9e-4 for values <= 1), roughness and metallic alike, occlusion by R16F: all below 2e-3. A pixel whose
inside test flips (the resolve reconstructs the world position from barycentrics, `shaders/visibility_resolve.metal:159`, the fragment
gets the rasteriser's interpolation) lies within float error of a box face, i.e. inside the 1-pixel band. Pixels where the two paths show
a different surface at a silhouette carry the same grey albedo and roughness in the stage (floor and wall share the material) unless a
footprint covers them, which the band handles; their count is reported. The control changes whole footprints by >= 0.3. HDR on U: both
sides shade with `forward_surface_fs` / `visibility_resolve`, fast module, the difference is the half-float target rounding.

## Identity
Declared bound (2e-3), not an identity, between the two geometry paths; 0 px between rigs A and B inside the overflow path. Resolve
module: the overflow fragments are base-module (fast maths) code in every scene; the meshlet side of `decal-features-restir` runs the
exact module — the bound, not bit equality, is what F15 established for that pair.

## Determinism
Bit-reproducible per path (same seed, same order); between paths the declared bound.

## Cost
Overflow frames are an exception path: no decision-13 budget names them. Estimate: the fragment cost of the hook equals the resolve's per
shaded fragment (overdraw applies: the fallback shades every fragment that passes the depth test). D2 band: N/A by construction for
Sponza (its fallback and receiver descriptors are unchanged, its ICB is empty in normal frames); proof: archive diff with additions only
and `tools/f16_exact.sh` 5 PFM byte-identical. Struct growth: none beyond 38b1.

## Commands (one GPU process under the shared lock; every capture uses `--pipeline-sync` except the activation run)
```
G="python3 tools/gpu_lock.py"; B=build/release/phosphor
F16="uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --out build/f16-check"
uv run --offline --no-project --python 3.13 --with numpy python -I tools/test_f16_decal_overflow.py                 # seconds, no GPU
$F16 --run --expect green --only dec-overflow                       # DEC-6 constant form, 4 rigs x 2 runs x 6 signals, ~8 min
$F16 --run --expect red   --only dec-overflow-no-overflow           # control: must FAIL (runner exit 3 if it passes)
$F16 --run --expect green --only decal-overflow-hdr-unlit --only decal-overflow-hdr-restir --only decal-overflow-material \
     --only decal-overflow-vc --only decal-overflow-features --only decal-overflow-equal-unlit --only decal-overflow-equal-restir \
     --only decal-overflow-away                                     # ~14 min
$F16 --run --expect green --only decal-overflow-apple9 --only decal-overflow-fog --only decal-overflow-async \
     --only decal-overflow-transients --only decal-overflow-temporal   # ~10 min (apple9: the runner appends --force-family apple9)
$G tools/f16_activation_check.sh build/release 600 --scene procedural --bench 2 --material-scenario decal-toggle --material-toggle-every 20 \
   --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi off --reflections off --ao off \
   --lighting-denoise off --resolution 1920x1080                                                                  # 20 s
$G tools/f16_activation_check.sh build/release 600 --scene procedural --bench 2 --material-scenario decal-toggle --material-toggle-every 20 \
   --render-path visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi off --reflections off --ao off \
   --lighting-denoise off --resolution 1920x1080 --pipeline-sync                                                  # control: hitches > 0
$G tools/archive_check.sh build/release build/reference-f16-base; $G tools/hitch_check.sh build/release
for S in f13_overflow_emission_check f15_lobe_guide_overflow_check f15_subsurface_overflow_check f15_transport_overflow_check; do
  $G zsh tools/$S.sh $B build/f16-regress/$S; done                                                             # ~4 min
$G uv run --offline --no-project --python 3.13 --with numpy python -I tools/f15_texture_transform_check.py --run --binary $B --out build/f16-regress/tt   # ~5 min (`--run` expects the lock wrapper, its help text)
$G uv run --offline --no-project --python 3.13 --with numpy python -I tools/f15_vertex_color_check.py run build/f16-regress/vc $B                     # ~5 min
$G tools/visual_check.sh build/release build/reference-f16-base   # also EXTRA_ARGS=--debug-async-compute and --debug-graph-transients, ~9 min
$G zsh tools/f16_exact.sh build/release build/f16-exact-38c && for f in build/f16-baseline/exact/*.pfm; do cmp $f build/f16-exact-38c/${f:t}; done  # 5 cases
python3 tools/battery_pause.py --rest 120 --low 40 --high 60    # between blocks
```
Launcher check (R19): U has no lighting flag (`--upscaler temporal` accepted, `src/core/launch_options.cpp:1360`); R carries `--rt on`
(`:1371-1372`); every rig has environment 0 (`:1391`); `--material-toggle-every` is accepted for `decal-toggle` only once 03's row
replaces the specular-grid rule at `:1385` (04's generic toggle machinery). The two F15 checks are run with their own argument forms
(`tools/f15_texture_transform_check.py:446-449`, `tools/f15_vertex_color_check.py:533-535`).
Total about 60 min of GPU in short runs; battery pacing between blocks.

## Timebox and fallback
One day. If DEC-6 fails on pixels outside the declared band, the cause is found (expected candidates: the orientation of the plane
normal, the pixel-to-tile mapping under a viewport offset) and fixed; the bound is not widened. If a receiver format (half float) alone
exceeded 2e-3, the fixture keeps decal values in [0, 1] (it does). If 44c has not landed, the R-mode HDR acceptance stays unticked
(reported) and the ticket is partial for that box only.

## Effect on existing checks
`visual_check`, the F13/F14 corpus, `f15_check`, the four existing overflow scripts, Sponza D2: descriptors without constant 29 are
unchanged (the receiver lambda changes only the decal-only mask, R27); the fragments' new statements are behind `kDecals`; 0 px.
Proof: the commands above, the archive diff (additions only) and `tools/f16_exact.sh` byte-identical. The F13/F14 corpus and
`f15_check` are not re-run here (no shader or descriptor they use changes); their evidence of record is 46 rows 8-9.

## Out of this ticket
Textured decals under overflow (DEC-6 textured form: 39). Normals and emission under overflow (DEC-6 normal form, E4: 40). Attachment
(41). The archive entries of the resolve / guides kernels (38b2).

## Proposed additions (for the planner)
- A hitch gate id for the first decal of a scene (user story 25 implies it; today it is ticket acceptance reusing the generic rule).
- None for 04: the 01–13 lane defined the three DEC-6 keys as `script` keys with this ticket's shell backend (round 3).

## Round 1 changes
- B1: `decal-footprint` runs the R guide mode; HDR acceptance moved to the U twin; no `-legacy` arm; modes per N1.
- B2: blocked by 44c (D07) for the R-mode HDR acceptance; U-mode HDR acceptance has no D07 exposure.
- M4 / N17: blockers 01, 03, 04, 38a, 38b1, 38b2, 22, 44c with reasons.
- M5: activation through 22's `tools/f16_activation_check.sh` on the new `decal-toggle` rig with exact arguments, no `--pipeline-sync`,
  `--pipeline-sync` run as negative control; placeholder removed.
- DEC-6: copied verbatim (constant form; ROI declared; `no-overflow` control).
- m11: the per-triangle plane-normal derivative recorded as a deviation (03 support id `overflow_fragments_plane_from_triangle_derivatives`, handoff).
- N2: forced Apple9 compares guides (preset-free) and the verdict, not the preset-dependent HDR.
- A11 forced overflow, N10 MetalFX temporal on the unlit path, 02's `SurfaceInput` member names.

## Round 2 changes
- Review round 2 M3 / directive R22: the overflow tool chooses its signal set from the mode (U: `hdr` read by the acceptance,
  `resolve-normal` and `reactive` reported; lit modes: six signals), the comparator table states which form applies to which signal and ticket, and a unit test of the command builder for one U
  and one R rig (with a mode-blind negative control) is registered in ctest (R27).
- Review round 2 m7 / directive R27: the receiver fragment switch applies only to the decal-only mask; every existing receiver
  descriptor (texture-transform and vertex-colour receivers included) stays byte-identical, proven by the two F15 checks, the archive
  diff and the pipelines script test.
- Review round 2 m8: descriptors listed per harvested rig (9), the phase budget is the gate; the all-lobes twins are harvested through
  `requestBoth` only for decal masks.
- Directive R26 and its planner extension: the activation script, the toggle event, `toggleTarget` and the `--material-toggle-every`
  acceptance list are 04's; the 38c ← 22 edge is removed; the activation command now carries `--material-toggle-every 20` (it was missing).
- Directive R28: 38c closes the interim overflow limitation of 38b1 (`decals.unapplied_overflow_frames_total == 0` under forced
  overflow). Directive R20: the raster handles join `decalsReady` through `FeaturePipelines::request` + `isFinal`.
- Directive R4 / R6: Blocked by 01a and 01b. R19: every command checked against `src/core/launch_options.cpp` (`:1360`, `:1371-1372`,
  `:1385`, `:1391`).
- The decision-09 sentence on raster derivatives is amended in this round (audit R27 and decision 09 now agree with this deviation).

## Round 3 changes
- Review round 3 M2 / directive S3: DEC-6 is evaluated through the runner keys `dec-overflow` (bound here; control
  `dec-overflow-no-overflow`), `dec-overflow-textured` (39) and `dec-overflow-normal` (40), defined by 04 as `script` keys with the
  parameter `/rig=`; per the 01–13 lane's binding, `tools/f16_decal_overflow_check.sh` is their backend (no lock of its own, accepts
  `--control no-overflow`, writes a summary JSON into the key's directory) and calls `tools/f16_decal_overflow.py` for plan and
  comparison; every overflow command of this ticket is a runner key; the Blocked-by line cites 04 for keys 04 defines.
- Review round 3 M3 / directive S4: the harvest-only `requestBoth` of the fallback and receiver slots and the all-lobes `DECALS` rows of
  `decal-features-restir` are dropped (the marker reaches `serve` only when the specialised handle is final, `feature_pipelines.h:43`);
  the archive receives the harvested set of the product runs.
- Review round 3 m2: the descriptor table follows the code: the U fallback's vertex stage is `forward_surface_vs`
  (`visibility_renderer.cpp:127`), and with the vertex-colour marker the receiver stays `forward_di_receiver_guide_fs_vc` (the lambda
  keeps today's choice for any mask other than the decal-only one).
- Review round 3 m3: constant count 11 with `TRANSPARENCY` (28), 02's figure.
- Review round 3 m11 / directive S14: the size is argued in the Status line (about 1.5 days, split point 38c-i / 38c-ii named).
- Review round 3 m8 / directive S13: Blocks = the reverse of the Blocked-by lines (39, 40, 41, 45, 46).
- Checklist re-run: (2) `forward_surface.inc:128,134-143,165,173-182,209,212-213,226,257,269`, `visibility_renderer.cpp:124-136,
  241-247,254-255`, `direct_lighting_passes.cpp:67-70,78,127-129`, `forward_variants.cpp:134-160` re-verified; (5) DEC-6 has a runner
  key; (11) commands accepted (`src/core/launch_options.cpp:1360,1371-1372,1385,1391`; R19); (13) Blocked by unchanged in ids
  (01a, 01b, 03, 04, 38a, 38b1, 38b2, 44c), 04's reason updated.
