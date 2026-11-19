# 40: Decal normals by surface gradients, and emission (DEC-4, DEC-6 normals)
Roadmap: F16.4   Blocked by: 01a — GPU lock, `tools/f16_exact.sh`, `tools/f16_band.py` (D2 band and the budget rotation); 01b — base
references `build/reference-f16-base`, `build/f16-baseline/exact`; 03 — `--debug-decals-corrupt normal-lerp |
emission-guide` and the `decals` support ids cited below; 04 — bench class (rigs below) and the runner key `dec-normal`; 38b1 — hook, decal stage, guide-capture rigs, decal
reference; 38c — overflow statements and `tools/f16_decal_overflow_check.sh` (DEC-6 normals, E4); 39 — the normal texture is sampled
with its gradients and `kDecalSampler`
Blocks: 45, 46
Status: ready (round 2 corrected)

Objective: a decal's tangent-space normal bends the shading normal of its receiver as an accumulated volume gradient projected once on
the surface and added to the receiver's own relief (correct on tilted and curved receivers: DEC-4; the forced-overflow guide normal
matches the meshlet one: DEC-6 normals), and a decal's emission is added to the colour of the pixel at every colour-writing site
without becoming a light or a DI-emission guide value. One agent-day: the two channels share one edit of `shadeSurface` and one rig family.

## Contracts touched
- `src/renderer/decal_math.h`: `decalNormalGradient(tn, normalScale, row0, row1)`: g = (tn.x, tn.y) / max(tn.z, 1e-3) x normalScale (the
  bounded-gradient rule of `src/renderer/layer_blend.h:149`), volume gradient `G = g.x X − g.y Y` with X, Y = normalize(row0.xyz),
  normalize(row1.xyz) of `GPUDecal::worldToDecal`. Signs: uv = decal.xy + 0.5 (02), so +u runs along X and the engine's bitangent
  ("towards decreasing V") along −Y; the engine's convention is n ~ N + g.x T + g.y B (`layer_blend.h:29-34`).
  `decalProjectGradient(G, N0)` = G − N0 (N0 . G) (Mikkelsen 2020, Listing 8). Doctests: flat texel -> exactly 0; a decal whose axes
  equal the receiver's T, −B reproduces `normalize(T tn.x + B tn.y + N tn.z)` within 1e-6.
- `shaders/decal_apply.h`: the loop of 38b1 also accumulates `Gsum += w G` for rows with `DECAL_CHANNEL_NORMAL` (normal texel sampled with
  `kDecalSampler` and the gradients of 39; `~0u` texture = (0.5, 0.5, 1), i.e. no bend) and `emissionSum += w x emissive x texel.rgb`
  for rows with `DECAL_CHANNEL_EMISSION`; both in table order. `applyDecals` returns them to `shadeSurface` (shader-local values; no
  struct of 02 changes).
- `shaders/material_shading.h`, normal: the receiver's normal is built at `:938-993` (facing flip `:938-939`, `N0` `:940`, tangent block
  `if (dot(T, T) > 1e-8)` `:947`, base normal map `:968-976` with the KHR_texture_transform frame of the normal slot at `:971-974`, the
  layer normal `layerTn` at `:970`, coat normal `:978-993`). The decal step is ONE guarded statement after `:993` and before `camPos`
  (`:995`), so receivers without tangents get it too, and none of the statements `:938-993` changes (review m8):
  `if (kDecals != 0u && any(Gsum != 0.0f)) N = normalize(N / max(dot(N, N0), 1e-3f) + decalProjectGradient(Gsum, N0));`.
  `N / dot(N, N0)` is the receiver's own surface-gradient form `N0 + g_material` whatever frame produced N: `:971-976` build N =
  normalize(T' tn.x + B' tn.y + N0 tn.z) where (T', B') are `Tn`, `B` or the texture-transformed frame of `texXfFrame`
  (`shaders/texture_transform.h:36-50`: linear combinations of `Tn` and `B`, both orthogonal to N0 by construction at `:941` (T) and `:948-949` (Tn, B)),
  so dot(N, N0) = tn.z / |v| and N / dot(N, N0) = N0 + (T' tn.x + B' tn.y) / tn.z; without tangents N = N0 and the form is N0. The
  clamp 1e-3 is the bounded-gradient rule above. Additive rule (decision 09): the decal adds to the receiver's relief. Not modified: the
  clearcoat normal and the anisotropy frame computed before the step (declared); the anisotropy frame of the BSDF (`bsdfAnisoFrame(N, …)`,
  `:1000`) re-orthogonalises against the new N.
- `shaders/material_shading.h`, emission: after `color += emission` (`:1299`) and the unlit vertex-colour line, before `out.color = color`:
  `if (kDecals != 0u) color += emissionSum;`. It is NOT added to `emission` / `out.emission` (`:1297`, `:1305`): that value is "the
  emission DI integrates", packed into `GPUDISurface::pad[1]` (`shaders/visibility_resolve.metal:516`, receivers
  `shaders/forward_surface.inc:224`); the reflection pre-compose subtracts it from the SSR source when DI is composed
  (`shaders/reflection_composite.metal:112`, flag set at `src/platform/metal/reflection_passes.cpp:263, 368`) and the SSR hit adds back
  only the fallback share (`shaders/reflection_common.h:291-294`, flag at `reflection_passes.cpp:234`). A decal is not in the light list
  (decision 10), so its emission in `pad[1]` would be removed from reflections and never returned. Sites (spec, decision 09): every
  colour-writing site gets it through `ShadingResult::color` — resolve kernels (`visibility_resolve.metal:186`) and the overflow colour
  fragments (`forward_surface.inc:152, 195`); the guides kernel and the DI receivers do not read `color`. No coat attenuation (declared).
- Debug variant for the DEC-4 control: `DECALS` bit 8 (`DECALS_DEBUG_NORMAL_LERP`, `--debug-decals-corrupt normal-lerp`): `N =
  normalize(mix(N, R_decal^T tn, w))`, the "blend with the projector direction" practice; compiled only for the control (never archived).
- Emission control: `--debug-decals-corrupt emission-guide` adds `emissionSum` to `out.emission` as well (debug bit 10,
  `DECALS_DEBUG_EMISSION_GUIDE`, compiled only for the control).
- Pipeline descriptors: none new in product runs; archive unchanged (metallib rebuilt). Graph, barriers, graph key: unchanged.
- Consumers of the changed normal: resolve output 1 "Signed normal + roughness" (MetalFX denoised guide, adaptive history) and
  `GPUDISurface::shadingNormal` — `restir_common.h:158, 177, 279`, `reflections.metal:102, 324, 364`, `reflection_composite.metal:105-131`,
  `ao.metal`, `denoise.metal:126` (history normal test), `light_cluster.metal`. Proof: DEC-4 on `guide-normal` and on `resolve-normal`,
  their mutual agreement (<= 2^-10), DEC-6 normals. Not a consumer: DDGI irradiance is looked up at the geometric normal
  (`shaders/ddgi.metal:156`), for decals as for normal maps (declared, spec approximation 11).
- Consumers of the emission: the HDR chain only (and the SSR source, which sees it as ordinary radiance: E3).

## F16 path matrix
- meshlet: DEC-4 and the emission items. indexed overflow: DEC-6 normal form on `decal-normal-plane` and `decal-normal-sphere` (mode R:
  the overflow tool plans the six lit signals), E4 on `decal-emission-unlit` through `tools/f16_decal_overflow_check.sh` (mode U: the
  tool plans no guide signal, directive R22; E4 reads the HDR pair only).
- forced Apple9 (N2): `decal-normal-sphere` with `--force-family apple9 --pipeline-sync`: DEC-4 verdict re-evaluated; `guide-normal`
  0 ULP against native (guides read no preset); `fallbackDraws == 0`.
- `--rt on/off`: DEC-4 runs the R mode (`--rt on`, guide captures); `decal-normal-plane-rtrefl` (X mode: `--reflections rt --ao rtao
  --lighting-denoise custom`): `guide-normal` 0 ULP against the R run (the hook does not depend on lighting), validation clean. E1 runs
  the U mode (`--rt off`) and the R mode.
- reconstruction: native. MetalFX temporal: N/A (a static decal has no temporal behaviour; moving decals: 42). MetalFX denoised: excluded
  (owner B3).
- fog / atmosphere / clouds: E1 repeated in R with `--atmosphere on --fog on --clouds on`: the difference image inside the footprint
  equals emission x the fog transmittance of the opaque pixel (reported; no gate id).
- mirrored instances: `decal-normal-plane-mirrored` (floor instance scaled (−1, 1, 1)): DEC-4 with the same reference (the decal's axes
  are world space; the receiver's handedness only affects the material's own gradient, tested on the normal-mapped patches).
- runtime activation / partial render: N/A — no new pass, pipeline or geometry.
- async-compute and graph-transients: `decal-normal-plane` with each flag: `guide-normal` 0 ULP against the plain run. Split encoding: N/A.
- scenes without the feature: unchanged (0 px), as in 38b1.

## Fixture (decal stage of 38b1: floor, wall, sun, no local light, environment 0; 1280x720, 128 frames, capture of frame 127, seed 1, `--pipeline-sync`; R mode unless a suffix says otherwise)
Normal texture TN: 4 x 4, linear, every texel (164, 151, 247): decoded tn = (0.28627, 0.18431, 0.93725) (the reference uses the decoded
bytes). Emissive texture: none (factor only).
- `decal-normal-plane`: floor split in three patches: x < −1.3 plain; −1.3 <= x < 1.3 with a constant material normal map (140, 128, 250)
  and tangents; x >= 1.3 the same normal map with a per-slot KHR_texture_transform on the normal slot only (rotation 90 deg,
  `MaterialTextureRef::transform`, `src/renderer/material_description.h:55-61`; a plain 4 x 4 white base-colour texture makes the material
  "PerSlot", `:322-326`, so the GPU path `material_shading.h:971-974` runs). One decal, centre (0, 0, 0.5), size (4.0, 2.0, 0.6),
  R_y(30 deg) R_x(−90 deg), channels normal only, TN, normalScale 1, opacity 1 (its footprint covers the three patches); variants
  `-half` (opacity 0.5), `-mirrored`, `-away`, `-rtrefl`.
- `decal-normal-sphere`: sphere radius 1 at (0, 1.2, 0), 256 x 128 segments, no normal map; decal centre (0, 1.2, 0), size (2.2, 2.2, 2.2),
  identity rotation (projects along world Z), same TN; `-away`.
- `decal-emission-<mode>`: `decal-footprint` of 38b1 with D1 given channels emission only, emissive (2.0, 1.0, 0.5), opacity 1; `-away`
  twin per mode. Modes: `-unlit` (U), `-restir` (R), `-restir-ssr` (R + `--reflections ssr --lighting-denoise custom`, where the wall
  shows D1's reflection).
1 decal per normal rig, 3 in `decal-emission`.

## Reference
DEC-4: `tools/f16_reference.py decal --normal`: per pixel, in double precision, `N' = normalize(Nu + (G − N0 (N0 . G)))` with G from the
rig constants and the decoded texel, and `Nu = N_away / (N_away . N0)` where `N_away` is the engine's `guide-normal` capture of the
`-away` twin (a declared input: the receiver's own relief, including the texture-transformed patch). N0: the floor's vertex normal
(0, 1, 0) in closed form; on the sphere N0 = `N_away` (no normal map). No noise. Independent validation: on the plain floor patch
N0 = Nu = (0, 1, 0) and the reference is evaluated without any engine input; on the two normal-mapped patches `N_away` is compared with
the closed-form normal of the material map (rotated by 90 deg on the third patch) within 0.05 deg (reported); the sphere's `-away`
normal is compared with the analytic radial direction (expected <= 0.15 deg for N.V >= 0.3 at this tessellation, reported).
Emission: the `-away` capture plus the constant, in float.

## Gates (frozen before measurement; verbatim from decisions/12)
- [ ] DEC-4 normal | analytic normal of a constant tilted decal normal on a plane and on a sphere | angle between guide normal and
      reference | <= 0.2 degrees — negative control: blend with the projector direction instead of surface gradients (sphere must
      exceed) (`--debug-decals-corrupt normal-lerp`). Expected: on the sphere, 30 deg off the projector axis, the control returns the
      decal's world normal whatever N0 is: an error of order 30 deg; on the aligned plane the control may agree (which is why the sphere
      decides). ROI: footprint minus a 1-pixel band; on the sphere additionally N0 . V >= 0.3 (silhouette band declared, fraction
      reported; void below 90 % of the footprint's pixels). Signal `guide-normal`; rigs `decal-normal-plane` (three patches), `-half`,
      `-mirrored`, `decal-normal-sphere`.
- [ ] DEC-6 overflow (normal form) | meshlet capture vs forced indexed overflow capture | normals by angle | <= 0.2 degrees — negative
      control: decal hook removed from the overflow fragment (`--debug-decals-corrupt no-overflow`); expected angle >= 10 deg inside the
      sphere footprint. Signal `guide-normal`, valid pixels of both captures inside the footprints minus a 1-pixel band; rigs
      `decal-normal-plane`, `decal-normal-sphere`.
Ticket acceptance (no decision-12 id exists for emission: proposed addition):
- [ ] DEC-4's metric on `resolve-normal` (half float) and `guide-normal` vs `resolve-normal` max abs <= 2^-10.
- [ ] DEC-3 re-run on the three rigs: outside the footprints `guide-normal`, `resolve-normal` 0 ULP against `-away`; inside a footprint of
      a decal WITHOUT the normal channel (`decal-footprint` of 38b1) `guide-normal` 0 ULP against `-away`.
- [ ] E1 `decal-emission-unlit` and `-restir`: HDR − HDR(`-away`) inside D1's footprint minus a 1-pixel band = (2.0, 1.0, 0.5), max abs
      <= 1e-5; 0 ULP outside every footprint. In both modes the decal changes no guide and no lighting input (emission channel only:
      albedo, normal, roughness untouched; E2), so the lighting terms are bit-identical and only the added term differs.
- [ ] E2 `guide-emission` 0 ULP against `-away` in `-restir` and `-restir-ssr` (the decal's emission is not a DI-emission guide value) —
      negative control: `--debug-decals-corrupt emission-guide` must fail E2.
- [ ] E3 `-restir-ssr`: inside the footprint the same difference, max abs <= 1e-4; the reflected footprint on the wall is brighter than
      `-away` (mean difference > 0.05, reported with the control's value, where it must be lower: the composite then subtracts it).
- [ ] E4 forced overflow: E1 holds on the overflow HDR capture of `decal-emission-unlit` against the overflow HDR capture of
      `decal-emission-unlit-away` (`forward_surface_fs` path; HDR only, R22: the unlit mode has no guides).
- [ ] Doctests of `decal_math.h`; `tools/f16_exact.sh` 5 PFM byte-identical; API + shader validation clean; `GPU allocations` 0; DEC-1/2/3
      of 38b1 and DEC-5 of 39 still hold.
- [ ] Budget (decision 13, verbatim): "resolve + guides delta <= 0.6 ms" on `cost-decals` re-measured with the band tool's rotation
      (directive R24; A `cost-decals/bg=1`); `cost-decals/tex=1` with TN bound as well (39's variant) reported next to it.
- [ ] D2 band (review round 2 m9): `tools/f16_band.py` defaults (5 replicas, median of the per-replica GPU p95 deltas <= 0.10 ms against
      main 06750122, absolute <= 16.67 ms, 0 allocations, quiet gate): two guarded statements are added inside `shadeSurface`.

## Feasibility
DEC-4: `guide-normal` is float32 (error about 1e-5 deg); the half-float resolve target rounds a unit vector by <= 2^-11 relative
(0.03 deg); TN is constant, so filtering and mips return the texel exactly; the reference uses the decoded bytes and the engine's own
`N_away`, so tessellation, normal-map quantisation and the texture-transform frame cancel. `N / dot(N, N0)` reproduces the engine's
material gradient to float rounding because (T', B') are orthogonal to N0 to rounding (`material_shading.h:941`, `:948-949`,
`texture_transform.h:44-50`). The remaining difference is float32 against double in one normalize: far below 0.2 deg. The identity cases
are exact by construction: `Gsum == 0` skips the statement. DEC-6 normals: half-float receiver normal (<= 0.03 deg) plus the plane-normal
and world-position differences of the two paths, which change no texel of a constant TN. E1: one float32 addition per channel (rounding
<= 2.4e-7 at these magnitudes). E2 / E3 follow from the F13.1 single-count contract cited above.
What is NOT claimed: "decal emission = emissive material". An emissive material becomes DI lights (`src/renderer/local_light_scene.cpp:13-35`),
a decal does not: no DEC-1 analogue exists for emission (declared, decision 10).

## Identity
DEC-4 / DEC-6: declared bounds (0.2 deg). Identity items: 0 ULP outside footprints and for decals without the channel. Module: fast
(featureless rigs).

## Determinism
Bit-reproducible: table order fixes the summation order of `Gsum` and `emissionSum`.

## Cost
Estimate: one more texture sample and about 30 flops per covering decal with the normal channel; within "resolve + guides delta <= 0.6 ms"
on `cost-decals`. D2 band: run (review round 2 m9; both new statements are behind `kDecals`, but inside `shadeSurface`, the codegen
precedent `material_shading.h:104-105`); evidence = `tools/f16_exact.sh` 5 PFM byte-identical AND the band. `f15_check` and the
F13/F14 corpus: evidence of record in 46 rows 8-9 (not re-run here). Struct growth: none (`ShadingResult` unchanged: the emission is
folded into `color`).

## Commands (one GPU process under the shared lock; every capture uses `--pipeline-sync`)
Runner key `dec-normal` (reserved by 04) is bound to `decal-normal-plane` + `decal-normal-sphere`; the other keys are registered here.
```
F16="uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --out build/f16-check"
ctest --test-dir build/release -R "decal" --output-on-failure
$F16 --run --expect green --only decal-normal-plane --only decal-normal-plane-half --only decal-normal-plane-mirrored \
     --only decal-normal-plane-rtrefl --only decal-normal-sphere --only decal-normal-sphere-apple9                # ~5 min
$F16 --run --expect red   --only decal-normal-sphere-lerp --only decal-emission-guide-control       # controls: must FAIL
$F16 --run --expect green --only decal-emission-unlit --only decal-emission-restir --only decal-emission-restir-ssr   # ~3 min
$F16 --run --expect green --only decal-normal-plane-async --only decal-normal-plane-transients
G="python3 tools/gpu_lock.py"; B=build/release/phosphor
$G zsh tools/f16_decal_overflow_check.sh $B build/f16-decal-overflow/normal-plane decal-normal-plane
$G zsh tools/f16_decal_overflow_check.sh $B build/f16-decal-overflow/normal-sphere decal-normal-sphere
$G zsh tools/f16_decal_overflow_check.sh $B build/f16-decal-overflow/normal-control decal-normal-sphere --control no-overflow   # must FAIL
$G zsh tools/f16_decal_overflow_check.sh $B build/f16-decal-overflow/emission decal-emission-unlit
$G zsh tools/f13_overflow_emission_check.sh $B build/f16-regress/f13-emission       # F13.1 single-count contract still holds
$G zsh tools/f16_exact.sh build/release build/f16-exact-40                          # cmp against build/f16-baseline/exact
$G tools/visual_check.sh build/release build/reference-f16-base
```
About 25 min of GPU, plus the budget rotation and the D2 band (about 35 min, quiet window), exactly as 39's commands (`tools/f16_band.py
run --scene-args build/f16-args/cost-decals.args --statistic p50 --pass "Material resolve" --pass "Pre-resolve material lighting guides"` with the arms
`cost-decals/bg=1`, `cost-decals`, `cost-decals/tex=1`, then the D2 band `--arm base=build/f16-base/phosphor --arm
new=build/release/phosphor`). Launcher check (R19): R and X carry `--rt on` (`src/core/launch_options.cpp:1364,1371-1372`), the SSR arm
needs no RT, U has no lighting flag; environment 0 everywhere (`:1391`). Battery: `python3 tools/battery_pause.py --rest 120 --low 40
--high 60` between blocks.

## Timebox and fallback
One day. If the additive rule proves wrong for content (a stain that should flatten the receiver's relief), nothing is changed here: the
"replace" rule is an open question for the owner. If `N / dot(N, N0)` disagrees with the reference beyond the gate on a normal-mapped
patch (it would mean (T', B') are not orthogonal to N0 at some site), the decal step recomputes the material gradient from `tn` and the
frame inside the tangent block instead (statements added under `kDecals`, `:968-976` unchanged); the threshold stays.

## Effect on existing checks
Scenes without decals: pipelines without constant 29 unchanged, 0 px on `visual_check`, the F13/F14 corpus, `f15_check`; proof as in
38b1. The F13.1 check `tools/f13_overflow_emission_check.sh` must still pass (the emission guide path is untouched).

## Ordering with the temporal probe (review m17)
40 does not depend on the outcome of 42: a normal change is already a history key of the denoiser (`shaders/denoise.metal:126`), and
outcome B (a hash of the applied rows folded into `materialRevision`) neither reads nor changes `Gsum` or `emissionSum`; both edits of
`decal_apply.h` are additive and rebase on each other without changing a gate.

## Out of this ticket
Decal normals on the clearcoat layer; emissive decals as light sources; decals at secondary hits (decision 10: excluded).

## Names cited from 03 (directive R1; review round 2 m5)
- Support ids `decal_emission_not_attenuated_by_coat` and `decal_normal_not_applied_to_clearcoat_or_anisotropy_direction` (03's
  `decals` entry), next to `emissive_decal_not_a_light` and `ddgi_irradiance_ignores_decal_normal`.

## Proposed additions (for the planner)
- An emission gate id in decision 12 for E1-E4 (today ticket acceptance with bounds argued here).
- Additive versus replacing normal blend at opacity 1 (research note F.2 calls the replace rule unverified): owner question, unchanged.

## Round 1 changes
- B1: DEC-4, DEC-6 normals, E2, E3 on guides in the R mode; E1 in U and R (argued exact in both); no legacy mode.
- m8: the decal step derives the receiver's gradient from its final normal (`N / dot(N, N0)`), valid for the texture-transformed frame
  (`material_shading.h:971-974`) and layer normals; a third floor patch with a per-slot transformed normal map tests it.
- M14: DEC-6 normal-form gate box (<= 0.2 deg on `guide-normal`, `no-overflow` control); blocked by 38c.
- M3: `normal-lerp`, `emission-guide` from 03's table. N2: forced Apple9 by verdict + preset-free guides.
- N17: blockers 01, 03, 04, 38b1, 38c, 39 with reasons. Emission rule as corrected in spec / decision 09 (colour at resolve and overflow
  colour fragments, never the DI emission guide); the old "proposed addition" on the spec wording is dropped (applied).
- m5: budget on the single rig `cost-decals`. m17: answered (no dependency on 42's outcome).

## Round 2 changes
- Review round 2 M3 / directive R22: E4 runs the overflow tool in mode U, which plans no guide signal; E4 compares the overflow HDR
  pair only; DEC-6 normals run in mode R with the guide signals.
- Review round 2 m5: the two support ids are 03's (`decal_emission_not_attenuated_by_coat`,
  `decal_normal_not_applied_to_clearcoat_or_anisotropy_direction`); proposal removed.
- Review round 2 m4 / directive R24, m9: budget re-measured with the band tool's rotation; the D2 band is run by this ticket;
  `f15_check` / F13-F14 corpus evidence stated as 46 rows 8-9.
- Directive R4 / R6: Blocked by 01a / 01b. R19: commands checked against `src/core/launch_options.cpp` (`:1364`, `:1371-1372`, `:1391`).
