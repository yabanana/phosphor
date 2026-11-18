# 38c: Decal application in the indexed overflow fallback and the DI receivers (DEC-6), runtime activation
Roadmap: F16.4   Split from index ticket 38 (38a capture seam, 38b compute sites, 38c indexed-overflow sites).
Blocked by: 38b — the hook, `DECALS`, the readiness rule and the rigs exist there   Blocks: the indexed-overflow column of 39, 40, 41
Status: ready once 38b lands

Objective: a frame drawn through the indexed overflow fallback applies the same decals as the meshlet path: `applyDecals` runs in
the overflow colour fragments and in the DI receiver fragments (and their `_vc` twins), the forced-overflow guides match the meshlet
guides (DEC-6), and a decal that appears at runtime causes no hitch.

## Contracts touched
- `shaders/forward_surface.inc`: after each `SurfaceInput` construction — `forward_surface_fs` (`:134-143`), `forward_surface_lit_fs`
  (`:173-182`), `diReceiverResolve` (`:212-213`, the body of `forward_di_receiver_fs` `:226`, `forward_di_receiver_guide_fs` `:257`
  and the `--debug-lobe-guide-no-rog` twin `:269`) — set `surface.decalSite = true; surface.decalPixel = uint2(in.position.xy)`
  (render pixels, the indexing these fragments already use for the lighting textures, `:187-190`), `surface.decalSlot =
  in.instanceSlot` (flat interpolant, `:16`, `:53`), `surface.decalNg = cross(dfdx(in.worldPos), dfdy(in.worldPos))` (the construction
  of the receiver prepass, `:89`: both differences lie in the triangle's plane, so the direction is the triangle normal; the hook
  orients it to the eye as `:92` does). The file is instantiated twice by `forward.metal` (`:1-3`): the `_vc` entry points get the
  same text. `forward_shadow_receiver_fs` / `_tt_fs` (`:70-124`) do not call `shadeSurface`: unchanged (decals never change coverage).
- `src/platform/metal/visibility_renderer.cpp`: the fallback handle (`fallbackDesc` `:124-136`, served at `:254`, slot 112) takes the
  `FEATURE_UNION_DECALS` marker of 38b. `src/platform/metal/direct_lighting_passes.cpp`: the receiver handle (`receiverDesc` `:67-70`,
  served at `:129`, slot 201). Trap: the lambda at `:129` always builds the lobe-guide fragment, which declares the
  raster-order-group buffer 11 (`forward_surface.inc:261`); a featureless decal scene must get `forward_di_receiver_fs` + `DECALS`,
  so the fragment name is chosen by `featureUnion != 0`.
- Readiness (38b's all-or-nothing rule) now includes the two render pipelines and requires `isFinal`: a flexible fallback object of a
  render pipeline is unspecialised, i.e. has no `DECALS` (`direct_lighting_passes.cpp:122-124`).
- Graph: "Visibility overflow fallback" (`visibility_renderer.cpp:616-624`) and "Indexed overflow material receivers"
  (`direct_lighting_passes.cpp:258`) add `b.read(decals.masksRef(), Usage::ShaderRead, StageFragment)` while decals are active: a
  Fragment consumer of a queue barrier is legal; nothing in the encoder produces the mask. No new pass; graph key unchanged (38b's).
- Function constant: `DECALS` (29) on four more descriptors; with 02's limit of 12 the overflow fragment carries at most 3 axes +
  salt + 22, 23, 25, 26, 27, 29.
- Pipeline descriptors added (existing descriptor + constant 29 = 1): "Visibility indexed overflow fallback" with
  `forward_surface_lit_fs` and with `forward_surface_fs`; "Indexed overflow DI guides" with `forward_di_receiver_fs` and (feature rig)
  `forward_di_receiver_guide_fs`. `_vc` twins only for a scene with COLOR_0 (one acceptance rig, compiled on demand). Targeted archive
  update as in 38b (`--constant 29 --skip-present`); expected <= 6 descriptors.
- Consumers: the overflow colour fragments write the six resolve outputs as attachments (`shaders/forward_surface.inc:150-162,
  193-205`); the receivers write the MRTs that `di_receiver_pack` turns into `GPUDISurface` (`shaders/lighting_guides.metal:82-96`):
  normal + roughness (RGBA16F), albedo + metallic (RGBA16F), motion, occlusion (R16F), packed emission. Every reader listed in 38b
  then sees the decal; proof = DEC-6 on the `guide-*` captures (taken after the pack, 38a) and on the HDR.
- Runner key `dec-overflow` (reserved by 04, pending until 38) = the verdict of the script below on `decal-footprint`.
- New `tools/f16_decal_overflow_check.sh BINARY OUTDIR [RIG]` (pattern `tools/f15_lobe_guide_overflow_check.sh:13-21`: a normal run and
  a run with `--debug-meshlets 1 --debug-meshlets-corrupt count`, whose exit code 1 is by design), six captures per run.
- Negative-control switch `--debug-decals-corrupt no-overflow` (host side: the two raster handles are served without `DECALS`).

## F16 path matrix
- meshlet: 38b. indexed overflow: this ticket (DEC-6 on `decal-footprint`, `decal-footprint-half`, `decal-equals-material-restir`).
- forced Apple9: the overflow check with `--force-family apple9 --pipeline-sync`: same verdict, `fallbackDraws == 0`.
- `--rt on/off`: `decal-footprint` runs legacy (`--rt off`); `decal-equals-material-restir` runs `--rt on` (receivers feed ReSTIR).
- reconstruction: native. MetalFX temporal (unlit path): forced-overflow `decal-equals-material-unlit` pair, 0 px between A and B
  (same argument as DEC-1: identical pipelines and inputs); reactive capture equal with and without the decal. MetalFX denoised:
  N/A here — its guides are the resolve outputs written by the same fragments (covered by the HDR / `resolve-normal` comparison).
- fog / atmosphere / clouds: overflow check on the ReSTIR rig with `--atmosphere on --fog on --clouds on`: HDR bound below.
- mirrored instances: `decal-footprint-mirrored` under forced overflow: DEC-6 (the mirrored cull class draws through its own ICB range).
- runtime activation: `decal-appear` through `tools/hitch_check.sh` (archive on, no `--pipeline-sync`): "hitches 0"; report
  `archiveMisses == 0`; `decals.deferred_frames_total` reported; one graph compile.
- partial render: N/A — the overflow passes draw the same triangles as before; decals add no geometry.
- async-compute and graph-transients: forced-overflow `decal-footprint` with each flag: self-checks green, same verdict.
- scenes without the feature: fallback and receiver descriptors byte-identical; `visual_check` 0 px; the three F15 overflow scripts pass.

## Fixture
The rigs of 38b at 1280x720, 128 frames, seed 1, `--pipeline-sync`: `decal-footprint`, `-half`, `-mirrored`, `-away`,
`decal-equals-material-restir` (A and B), `decal-equals-material-unlit`, `decal-features-restir` (lobe-guide receiver),
`decal-appear`; plus `decal-footprint-vc`: the floor mesh with COLOR_0 = (1, 1, 1, 1) on every vertex (selects the `_vc` entry points
without changing a value). Forced overflow: `--debug-meshlets 1 --debug-meshlets-corrupt count`. 3 decals (1 in the DEC-1 rigs).

## Reference
The meshlet capture of the same rig and frame (38b, itself gated by DEC-1..3). Deterministic, no noise. Modelled approximations: the
overflow receivers store normal, albedo, roughness and metallic in half floats and occlusion in R16F; the pack converts them. Independent
validation: the `-away` twin under forced overflow must match its meshlet capture within the same bounds (the comparison is able
to pass without decals), and the existing `tools/f15_lobe_guide_overflow_check.sh` still passes.

## Gates (frozen before measurement; verbatim from decisions/12)
- [ ] DEC-6 overflow | meshlet capture vs forced indexed overflow capture | max abs on the guides | <= 2e-3 (the F15 overflow
      check bound) — negative control: decal hook removed from the overflow fragment (`--debug-decals-corrupt no-overflow`); expected:
      max abs on `guide-albedo` >= 0.3 inside the footprints (decal colour against grey 0.5).
      ROI: valid pixels minus a 1-pixel band at footprint boundaries and geometry silhouettes (the band mask of the DEC-2 reference);
      the excluded fraction is reported and must stay below 10 %.
Ticket acceptance:
- [ ] HDR: mean |overflow - meshlet| <= 2e-3 over the frame and inside each footprint (the form the F15 scripts use,
      `tools/f15_transport_overflow_check.sh:7`).
- [ ] `decal-features-restir`: `--debug-lobe-guide 1` PASS in both runs (the guide receiver with `DECALS`).
- [ ] `decal-footprint-vc`: same verdict as `decal-footprint` (the `_vc` twins carry the hook).
- [ ] DEC-1 pair A/B under forced overflow, `-unlit` and `-restir`: 0 px between A and B.
- [ ] `tools/hitch_check.sh` on `decal-appear`: 0 hitches; API + shader validation clean in both runs of `decal-footprint`;
      `GPU allocations` 0 in measured frames; the overflow run reports `overflow frames == frames`.

## Feasibility
Inside a footprint both paths compute the decal value from the same row: `guide-albedo` differs only by the half-float storage of the
receiver MRT (relative 2^-11: <= 2.4e-4 for values below 1), normals by <= 4.9e-4 per component, roughness and metallic alike,
occlusion by R16F: all below 2e-3. What could break a max-abs bound is a pixel whose inside test flips: the resolve reconstructs the
world position from barycentrics (`shaders/visibility_resolve.metal:159`), the fragment gets the rasteriser's interpolation, and
they differ in the last bits; such a pixel lies within float error of the box boundary, i.e. inside the 1-pixel band. The control
changes whole footprints by 0.3.

## Identity
Declared bound (2e-3), not an identity, between the two geometry paths; 0 px between rigs A and B inside the overflow path.
Resolve module: the overflow fragments are base-module (fast maths) code in every scene; the meshlet side of `decal-features` runs
the exact module — the bound, not bit equality, is what F15 established for that pair.

## Determinism
Bit-reproducible per path (same seed, same order); between paths the declared bound.

## Cost
Overflow frames are an exception path: no budget of decision 13 names them. Estimate: the fragment cost of the hook equals the
resolve's per shaded fragment (overdraw applies: the fallback shades every rasterised fragment that passes the depth test).
D2 band: N/A by construction for Sponza (its fallback and receiver descriptors are unchanged and its ICB is empty); the band of 38b
covers the shared source. Struct growth: none beyond 38b.

## Commands (one GPU process under the shared lock; every capture uses `--pipeline-sync`)
```
python3 tools/gpu_lock.py zsh tools/f16_decal_overflow_check.sh build/release/phosphor build/f16-decal-overflow decal-footprint   # 12 captures, ~2 min
for R in decal-footprint-half decal-footprint-mirrored decal-footprint-away decal-footprint-vc decal-equals-material-restir decal-features-restir; do
  python3 tools/gpu_lock.py zsh tools/f16_decal_overflow_check.sh build/release/phosphor build/f16-decal-overflow/$R $R; done   # ~12 min
python3 tools/gpu_lock.py zsh tools/f16_decal_overflow_check.sh build/release/phosphor build/f16-decal-overflow/control decal-footprint --control no-overflow  # must FAIL
python3 tools/gpu_lock.py tools/hitch_check.sh build/release 300 <decal-appear arguments of the runner plan>      # ~1 min
python3 tools/gpu_lock.py tools/archive_check.sh build/release build/reference-f16-base
for S in f13_overflow_emission_check f15_lobe_guide_overflow_check f15_subsurface_overflow_check f15_transport_overflow_check; do
  python3 tools/gpu_lock.py zsh tools/$S.sh build/release/phosphor build/f16-regress/$S; done      # existing overflow scripts, ~4 min
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
```

## Timebox and fallback
One day. If DEC-6 fails on pixels outside the declared band, the cause is found (expected candidates: the orientation of `decalNg`,
the pixel-to-tile mapping under a viewport offset) and fixed; the bound is not widened. If a receiver format (half float) alone
exceeds 2e-3 for a decal value above 4 (HDR-range albedo is not expected), the fixture keeps values in [0, 1].

## Effect on existing checks
`visual_check`, the F13/F14 corpus, `f15_check`, the four existing overflow scripts, Sponza D2: descriptors without constant 29 are
unchanged; the fragments' new statements are behind `kDecals`; 0 px. Proof: the commands above and the archive diff (additions only).

## Out of this ticket
Textured decals under overflow (the position-gradient inputs differ: 39). Normals and emission: 40. Attachment: 41.

## Proposed additions (for the planner)
- DEC-6 says "max abs ... <= 2e-3 (the F15 overflow check bound)", but the F15 scripts bound the MEAN absolute difference
  (`tools/f15_transport_overflow_check.sh:7`) and compare direction words by angle (`tools/f15_lobe_guide_overflow_check.sh:34-36`).
  This ticket keeps max abs with a declared 1-pixel band; the planner should confirm the band or restate the metric.
- A hitch bound for the first decal of a scene is implied by user story 25 but has no gate id.
