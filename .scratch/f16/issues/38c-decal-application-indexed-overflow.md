# 38c: Decal application in the indexed overflow fallback and the DI receivers (DEC-6, constant decals), runtime activation
Roadmap: F16.4   Split from index ticket 38 (38a capture seam, 38b1 / 38b2 compute sites, 38c indexed-overflow sites).
Blocked by: 01 — GPU lock, `build/reference-f16-base`, `tools/f16_exact.sh`, base binary; 03 — `--debug-decals-corrupt no-overflow`
and the `decals` report fields; 04 — bench class (rigs `decal-toggle`, `decal-footprint-vc`) and the runner key `dec-overflow`;
38a — the `guide-*` captures the gate reads; 38b1 — the hook, `DECALS`, the readiness rule, the decal stage and rigs; 38b2 — the
targeted archive already holds the resolve / guides `DECALS` descriptors (the activation run must miss nothing but this ticket's
pipelines, which it adds) and the lobe-guide rig `decal-features-restir`; 22 — `tools/f16_activation_check.sh` and the toggle ->
`SwitchRecord` hook; 44c — D07: the lit overflow fragment passes a zero sun angular radius (`shaders/forward_surface.inc:190`), so
the lit HDR comparison of this ticket would measure D07, not decals.
Blocks: the indexed-overflow column (DEC-6 textured / normals) of 39, 40, 41; 45, 46
Status: ready (round 1 corrected)

Objective: a frame drawn through the indexed overflow fallback applies the same decals as the meshlet path: `applyDecals` runs in the
overflow colour fragments and in the DI receiver fragments (and their `_vc` twins); the forced-overflow guides match the meshlet guides
under DEC-6 (constant decals); a decal that appears and disappears at runtime causes no hitch. One agent-day.

## Contracts touched
- `shaders/forward_surface.inc` (instantiated twice by `shaders/forward.metal:79-89`, `SFV_VC` 0 / 1, so the `_vc` entry points get the
  same text): after each `SurfaceInput` construction — `forward_surface_fs` (`:128`, construction `:134-143`), `forward_surface_lit_fs`
  (`:165`, construction `:173-182`), `diReceiverResolve` (`:209`, construction `:212-213`; body of `forward_di_receiver_fs` `:226`,
  `forward_di_receiver_guide_fs` `:257` and the `--debug-lobe-guide-no-rog` twin `:269`) — statements behind `kDecals`:
  `surface.pixel = uint2(in.position.xy)` (render pixels, the indexing these fragments already use for the lighting textures,
  `:187-190`), `surface.instanceSlot = in.instanceSlot` (flat interpolant `:16`, written at `:53`), `surface.geometricNormal =
  cross(dfdx(in.worldPos), dfdy(in.worldPos))` (the construction of the receiver prepass `:89`: both differences lie in the plane of the
  triangle, helper lanes stay on the same primitive, so the direction is the triangle normal; the hook orients it to the eye as `:92`
  does); three statements, nothing else (how the hook recognises a site from 02's default values is 38b1's rule). Member names are 02's (`SurfaceInput::pixel`, `instanceSlot`, `geometricNormal`); no other statement
  of the file moves (the generated code of pipelines without `DECALS` must not change). `forward_shadow_receiver_fs` / `_tt_fs`
  (`:70-124`) do not call `shadeSurface`: unchanged (decals never change coverage).
- DEVIATION from decision 09 (review m11), recorded in the support table entry `decals` (proposed id below) and in the handoff: the
  overflow fragments take the PLANE normal from `cross(dfdx(worldPos), dfdy(worldPos))`, a raster derivative of an interpolant of one
  triangle. It never crosses a depth discontinuity (helper lanes of a quad run the same primitive), and decal UV gradients are still
  computed analytically from the pixel ray and that plane (39); but decision 09's sentence "no raster derivative" is not literally true
  at this site, and audit R27's disposition must say so.
- `src/platform/metal/visibility_renderer.cpp`: the overflow fallback handle (`fallbackDesc` `:124-136`, served at `:254-255`, slots
  112 + subsurface) takes the `FEATURE_UNION_DECALS` marker of 38b1 in its served mask.
  `src/platform/metal/direct_lighting_passes.cpp`: the receiver handle (`receiverDesc` `:67-70`, requested at `:78`, served at `:129`,
  slot 201) gets the marker in `shadeUnion` (`:127`). Trap: the lambda at `:129` always builds the lobe-guide fragment, which declares the
  raster-order-group buffer 11 (`shaders/forward_surface.inc:257-262`); a featureless decal scene must get `forward_di_receiver_fs` +
  `DECALS`, so the lambda chooses the fragment by `featureUnion != 0` (the lobe union, `:127` comment), not by the served mask.
- Readiness (38b1's all-or-nothing rule) now also includes the two render pipelines and requires `PipelineCache::isFinal` for them, the
  rule `guideValid` already applies to the receiver (`direct_lighting_passes.cpp:142`; reason at `:121-123`: a flexible fallback object of
  a render pipeline is unspecialised, i.e. has no `DECALS`). Until both are final, decals are not applied anywhere in the frame and
  `decals.deferred_frames_total` counts it.
- Graph: "Visibility overflow fallback" (`visibility_renderer.cpp:616-626`) and "Indexed overflow material receivers"
  (`direct_lighting_passes.cpp:258`) add `b.read(decals.masksRef(), Usage::ShaderRead, StageFragment)` while decals are active (the
  rows and frame block are upload-ring memory, 37): a Fragment consumer of a queue barrier is legal; nothing in the encoder produces the
  mask. No new pass; graph key unchanged (37 / 38b1's `decalResources`).
- Function constant: `DECALS` (29) on four more descriptors; with 02's limit of 12 the overflow fragment carries at most 3 axes + salt +
  22, 23, 25, 26, 27, 29 (10).
- Pipeline descriptors added (existing descriptor + constant 29 = 1): "Visibility indexed overflow fallback" with
  `forward_surface_lit_fs` and with `forward_surface_fs`; "Indexed overflow DI guides" with `forward_di_receiver_fs` and (feature rig)
  `forward_di_receiver_guide_fs`. `_vc` twins only for a scene with COLOR_0 (rig `decal-footprint-vc`). Targeted archive update of this
  ticket (38b2 owns the resolve / guides ones): `build/release/phosphor <each rig below> --harvest-pipelines build/t38c/raw-<rig>.json`,
  `python3 -I tools/filter_pipeline_harvest.py build/t38c/raw-<rig>.json --constant 29 --skip-present shaders/pipelines.mtl4-json
  --output build/t38c/kept-<rig>.json`, `python3 -I tools/merge_pipeline_harvests.py --output shaders/pipelines.mtl4-json
  shaders/pipelines.mtl4-json build/t38c/kept-*.json`, `jq -S`; expected <= 6 descriptors (phase budget 2663 -> <= 2876).
- Runtime activation hook: 22 extends `--material-toggle-every N` (`src/core/launch_options.cpp:666-667`, validation `:1385`) to its
  scenario `activation-toggle`; this ticket adds `decal-toggle` to the same validation and to the Transparency bench (04): the three
  decal entities of `decal-footprint` are created at the first toggle and destroyed at the next, every N frames, each event recorded as a
  `SwitchRecord` (`src/diagnostics/frame_trace.h:52`) so `analyzeHitches` applies unchanged (bench parameter path
  `src/app/engine.cpp:1242`).
- Consumers of the changed data: the overflow colour fragments write the resolve outputs as attachments (`forward_surface.inc:150-162`,
  `:193-205`); the receivers write the MRTs that `di_receiver_pack` (`shaders/lighting_guides.metal:82-96`) turns into `GPUDISurface`:
  normal + roughness (RGBA16F), albedo + metallic (RGBA16F), motion, occlusion (R16F), packed emission (`forward_surface.inc:221-225`).
  Every `GPUDISurface` reader listed in 38b1 then sees the decal; proof = DEC-6 on the `guide-*` captures (taken after the pack, 38a)
  and the HDR acceptance below.
- Runner key `dec-overflow` (reserved by 04) = the verdict of the script below on `decal-footprint`.
- New `tools/f16_decal_overflow_check.sh BINARY OUTDIR RIG [--control no-overflow]` (pattern `tools/f15_lobe_guide_overflow_check.sh:13-21`:
  a normal run and a run with `--debug-meshlets 1 --debug-meshlets-corrupt count`, whose exit code 1 is by design; `pgrep -x phosphor`
  guard; `EXIT` marker checked; extra app arguments through `$EXTRA_ARGS`, as `tools/hitch_check.sh` takes them): per run six captures of frame 127 (`hdr`, `guide-albedo`, `guide-material`, `guide-normal`,
  `guide-emission`, `resolve-normal`) and the report; a Python comparator (numpy, `uv run --offline`) implements the DEC-6 forms of this
  ticket (constant), 39 (textured) and 40 (normals) from one table. 39, 40 and 41 reuse it.
- Negative-control switch `--debug-decals-corrupt no-overflow` (03's table): the host serves the two raster handles without the marker.

## F16 path matrix
- meshlet: 38b1. indexed overflow: this ticket (DEC-6 on `decal-footprint`, `-half`, `-mirrored`, `decal-equals-material-restir`).
- forced Apple9 (N2): the overflow check on `decal-footprint` with `--force-family apple9 --pipeline-sync` in both runs: DEC-6 verdict
  re-evaluated on the Apple9 pair; the guide captures (no preset dependency: receivers, pack and guides kernel do not read the ReSTIR
  preset) 0 ULP between native and Apple9; `fallbackDraws == 0`, `hardware.effective_capabilities == apple9`. The HDR of the R mode is
  preset dependent (`src/platform/metal/direct_lighting_passes.cpp:95,174`): not compared across families.
- `--rt on/off`: `decal-footprint-unlit` runs `--rt off` (HDR acceptance, forward_surface_fs); `decal-footprint` and
  `decal-equals-material-restir` run `--rt on` (R mode: receivers feed ReSTIR).
- reconstruction: native everywhere. MetalFX temporal (N10: unlit path): forced-overflow `decal-equals-material-unlit` A / B with
  `--post --upscaler temporal`: 0 px between A and B (same argument as DEC-1: identical pipelines and inputs); reactive capture
  (`--capture-linear-signal reactive`) equal with and without the decal. MetalFX denoised: excluded (owner B3).
- fog / atmosphere / clouds: the overflow check on `decal-footprint` with `--atmosphere on --fog on --clouds on`: DEC-6 on the guides
  (written before them), HDR reported.
- mirrored instances: `decal-footprint-mirrored` under forced overflow: DEC-6 (the mirrored cull class draws through its own ICB range).
- runtime activation: `decal-toggle` through `tools/f16_activation_check.sh` (archive on, no `--pipeline-sync`, decision 11): 0 hitches;
  `decals.deferred_frames_total` reported; `archiveMisses == 0`.
- partial render: N/A — the overflow passes draw the same triangles as before; decals add no geometry.
- async-compute and graph-transients: forced-overflow `decal-footprint` with each flag: self-checks green, same DEC-6 verdict. Split
  encoding: N/A (acts only on the indexed Forward pass, `src/app/engine.cpp:2476`).
- scenes without the feature: fallback and receiver descriptors byte-identical; `visual_check` 0 px; the four existing overflow scripts
  pass.

## Fixture
Decal stage of 38b1 (floor, wall, sun, no local light, environment 0); 1280x720, 128 frames, capture of frame 127, seed 1,
`--fixed-timestep`, `--pipeline-sync` (base command and mode flags in the lane conventions; R = `--rt on --shadows rt --lighting
restir --gi off --reflections off --ao off --lighting-denoise off`; U = `--rt off --shadows off --lighting legacy --gi off
--reflections off --ao off --lighting-denoise off`). Rigs of 38b1: `decal-footprint` (R, 3 constant decals), `-half`, `-mirrored`,
`-away`, `decal-footprint-unlit` and `-away-unlit` (U), `decal-equals-material-restir` A / B (1 decal), `decal-equals-material-unlit`
A / B; of 38b2: `decal-features-restir` (lobe-guide receiver). New here (added to 04's bench, names frozen now):
- `decal-footprint-vc`: `decal-footprint` whose floor mesh carries COLOR_0 = (1, 1, 1, 1) on every vertex (selects the `_vc` entry points
  without changing a value).
- `decal-toggle`: `decal-footprint` at 1920x1080 whose three decal entities are created / destroyed every N frames under
  `--material-toggle-every N` (absent at frame 0).
Forced overflow: `--debug-meshlets 1 --debug-meshlets-corrupt count` (A11).

## Reference
The meshlet capture of the same rig and frame (38b1, itself gated by DEC-1..3). Deterministic, no noise. Modelled approximations: the
overflow receivers store normal, albedo, roughness and metallic in half floats and occlusion in R16F; the pack converts them.
Independent validation: the `-away` twin under forced overflow must meet the same bound against its meshlet capture (the comparison
passes without decals), and the existing `tools/f15_lobe_guide_overflow_check.sh` still passes.

## Gates (frozen before measurement; verbatim from decisions/12)
- [ ] DEC-6 overflow | meshlet capture vs forced indexed overflow capture | constant decals: max abs on the albedo / roughness guides
      minus a 1-pixel footprint band | <= 2e-3 — negative control: decal hook removed from the overflow fragment
      (`--debug-decals-corrupt no-overflow`); expected max abs on `guide-albedo` >= 0.3 inside the footprints (decal colour against
      grey 0.5). Rigs: `decal-footprint`, `-half`, `-mirrored`, `decal-equals-material-restir`. Signals: `guide-albedo` (rgb) and the
      roughness channel of `guide-material`. ROI (declared now): pixels valid in both captures (alpha = `valid`) minus the 1-pixel band at
      footprint boundaries (the band mask of 38b1's DEC-2 reference); the count of pixels valid in only one capture is reported; the gate
      is void when the ROI keeps less than 90 % of the valid pixels (decision 12 common rule).
Ticket acceptance (no decision-12 id; bounds of the F15 overflow rule, not new thresholds):
- [ ] Metallic and occlusion channels of `guide-material`: max abs <= 2e-3 on the same ROI (reported per channel).
- [ ] HDR: mean |overflow − meshlet| <= 2e-3 over the frame and inside each footprint (the form of
      `tools/f15_transport_overflow_check.sh:7`), on `decal-footprint-unlit` (U, both sides fast module, no D07 exposure) and on
      `decal-footprint` (R; valid only after 44c, see Blocked by).
- [ ] `decal-features-restir`: `--debug-lobe-guide 1` PASS in both runs (the guide receiver with `DECALS`).
- [ ] `decal-footprint-vc`: same verdict as `decal-footprint` (the `_vc` twins carry the hook).
- [ ] DEC-1 pair A / B under forced overflow, `-unlit` and `-restir`: 0 px between A and B.
- [ ] `tools/f16_activation_check.sh` on `decal-toggle`: 0 hitches — negative control: the same run with `--pipeline-sync` (compiles on
      the render thread by definition, decision 11) must report hitches > 0; API + shader validation clean in both runs of
      `decal-footprint`; `GPU allocations` 0 in measured frames; the overflow run reports `overflow frames == frames`.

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
$G zsh tools/f16_decal_overflow_check.sh $B build/f16-decal-overflow/footprint decal-footprint                  # 12 captures, ~2 min
for R in decal-footprint-half decal-footprint-mirrored decal-footprint-away decal-footprint-unlit decal-footprint-vc \
         decal-equals-material-restir decal-equals-material-restir-ref decal-equals-material-unlit decal-equals-material-unlit-ref \
         decal-features-restir; do
  $G zsh tools/f16_decal_overflow_check.sh $B build/f16-decal-overflow/$R $R; done                             # ~20 min
$G zsh tools/f16_decal_overflow_check.sh $B build/f16-decal-overflow/control decal-footprint --control no-overflow   # must FAIL (exit 1)
EXTRA_ARGS="--force-family apple9" $G zsh tools/f16_decal_overflow_check.sh $B build/f16-decal-overflow/apple9 decal-footprint
EXTRA_ARGS="--atmosphere on --fog on --clouds on" $G zsh tools/f16_decal_overflow_check.sh $B build/f16-decal-overflow/fog decal-footprint
for F in --debug-async-compute --debug-graph-transients; do
  EXTRA_ARGS=$F $G zsh tools/f16_decal_overflow_check.sh $B build/f16-decal-overflow/${F#--} decal-footprint; done   # ~6 min
EXTRA_ARGS="--post --upscaler temporal" $G zsh tools/f16_decal_overflow_check.sh $B build/f16-decal-overflow/temporal decal-equals-material-unlit
$G tools/f16_activation_check.sh build/release 600 --scene procedural --bench 2 --material-scenario decal-toggle --render-path visibility \
   --geometry-path mesh --rt on --shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise off --resolution 1920x1080   # 20 s
$G tools/f16_activation_check.sh build/release 600 --scene procedural --bench 2 --material-scenario decal-toggle --render-path visibility \
   --geometry-path mesh --rt on --shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise off --resolution 1920x1080 \
   --pipeline-sync                                                                                              # control: hitches > 0
$G tools/archive_check.sh build/release build/reference-f16-base; $G tools/hitch_check.sh build/release
for S in f13_overflow_emission_check f15_lobe_guide_overflow_check f15_subsurface_overflow_check f15_transport_overflow_check; do
  $G zsh tools/$S.sh $B build/f16-regress/$S; done                                                             # ~4 min
$G tools/visual_check.sh build/release build/reference-f16-base   # also EXTRA_ARGS=--debug-async-compute and --debug-graph-transients, ~9 min
$G zsh tools/f16_exact.sh build/release build/f16-exact-38c && cmp build/f16-exact-38c/<case>.pfm build/f16-baseline/exact/<case>.pfm  # 5 cases
python3 tools/battery_pause.py --rest 120 --low 40 --high 60    # between blocks
```
Total about 50 min of GPU in short runs; battery pacing between blocks.

## Timebox and fallback
One day. If DEC-6 fails on pixels outside the declared band, the cause is found (expected candidates: the orientation of the plane
normal, the pixel-to-tile mapping under a viewport offset) and fixed; the bound is not widened. If a receiver format (half float) alone
exceeded 2e-3, the fixture keeps decal values in [0, 1] (it does). If 44c has not landed, the R-mode HDR acceptance stays unticked
(reported) and the ticket is partial for that box only.

## Effect on existing checks
`visual_check`, the F13/F14 corpus, `f15_check`, the four existing overflow scripts, Sponza D2: descriptors without constant 29 are
unchanged; the fragments' new statements are behind `kDecals`; 0 px. Proof: the commands above, the archive diff (additions only) and
`tools/f16_exact.sh` byte-identical.

## Out of this ticket
Textured decals under overflow (DEC-6 textured form: 39). Normals and emission under overflow (DEC-6 normal form, E4: 40). Attachment
(41). The archive entries of the resolve / guides kernels (38b2).

## Proposed additions (for the planner)
- The m11 deviation is declared by 03's support id `overflow_fragments_plane_from_triangle_derivatives` (no new id); the matching
  sentence still has to be added to decision 09 (audit R27 is corrected in this round).
- A hitch gate id for the first decal of a scene (user story 25 implies it; today it is ticket acceptance reusing 22's rule).

## Round 1 changes
- B1: `decal-footprint` runs the R guide mode; HDR acceptance moved to the U twin; no `-legacy` arm; modes per N1.
- B2: blocked by 44c (D07) for the R-mode HDR acceptance; U-mode HDR acceptance has no D07 exposure.
- M4 / N17: blockers 01, 03, 04, 38a, 38b1, 38b2, 22, 44c with reasons.
- M5: activation through 22's `tools/f16_activation_check.sh` on the new `decal-toggle` rig with exact arguments, no `--pipeline-sync`,
  `--pipeline-sync` run as negative control; placeholder removed.
- DEC-6: copied verbatim (constant form; ROI declared; `no-overflow` control); old "proposed addition" on max vs mean dropped (decision
  12 now defines the forms).
- m11: the per-triangle plane-normal derivative recorded as a deviation (03 support id `overflow_fragments_plane_from_triangle_derivatives`, handoff).
- N2: forced Apple9 compares guides (preset-free) and the verdict, not the preset-dependent HDR.
- A11 forced overflow, N10 MetalFX temporal on the unlit path, 02's `SurfaceInput` member names (review m18: members are 02's, 38c only
  sets them).
