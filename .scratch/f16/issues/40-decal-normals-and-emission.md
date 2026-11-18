# 40: Decal normals by surface gradients, and emission (DEC-4)
Roadmap: F16.4   Blocked by: 38b — hook and guide captures; 39 — the normal and emissive textures use its gradients and sampler;
38c — only for the indexed-overflow column   Blocks: 45, 46
Status: ready once 39 lands — the emission rule of the spec needs a correction (finding F6)

Objective: a decal's tangent-space normal bends the shading normal of its receiver as an accumulated volume gradient projected once
on the surface (correct on tilted and curved receivers: DEC-4), and a decal's emission is added to the colour of the pixel without
becoming a light or a DI-emission guide value. One day: the two channels share one edit of `shadeSurface` and one rig family.

## Contracts touched
- `src/renderer/decal_math.h`: `decalNormalGradient(tn, normalScale, row0, row1)`: g = (tn.x, tn.y) / max(tn.z, 1e-3) x normalScale
  (the bounded-gradient rule of `src/renderer/layer_blend.h:149`), volume gradient `G = g.x X - g.y Y` with X, Y = normalize(row0.xyz),
  normalize(row1.xyz) of `GPUDecal::worldToDecal`. Signs: uv = decal.xy + 0.5 (02), so +u runs along X and the engine's bitangent
  ("towards decreasing V") along -Y; the engine's convention is n ~ N + g.x T + g.y B (`layer_blend.h:29-34`).
  `decalProjectGradient(G, N0)` = G - N0 (N0 . G) (Mikkelsen 2020, Listing 8). Doctests: flat texel -> exactly 0; a decal whose axes
  equal the receiver's T, -B reproduces `normalize(T tn.x + B tn.y + N tn.z)` within 1e-6.
- `shaders/decal_apply.h`: the loop of 38b also accumulates `Gsum += w G` for rows with `DECAL_CHANNEL_NORMAL` (normal texel sampled
  with `kDecalSampler` and the gradients of 39, default (0.5, 0.5, 1)) and `emissionSum += w x emissive x texel.rgb` for rows with
  `DECAL_CHANNEL_EMISSION`; both in table order.
- `shaders/material_shading.h`, normal: the material normal is built inside `if (dot(T, T) > 1e-8)` (`:947-977`) and falls back to
  N0 without tangents (`:993`). The decal step goes AFTER that block and before `camPos` (`:995`), so receivers without tangents get
  it too: `if (any(Gsum != 0)) N = normalize(Nu + decalProjectGradient(Gsum, N0))`, with `Nu = N0 + (Tn tn.x + B tn.y) / max(tn.z,
  1e-3)` when the tangent frame exists (the material's own surface gradient, kept), else `Nu = N0`. The existing statements
  `:974-976` are not touched (a pixel without a decal normal executes exactly today's code). Additive rule (decision 09): the decal
  adds to the receiver's relief, it does not replace it. Not modified: the clearcoat normal (`:978-992`) and the anisotropy
  direction (`:945-967`), declared. `N0` is the interpolated vertex normal after the facing flip (`:938-940`).
- `shaders/material_shading.h`, emission: after `color += emission` (`:1299`): `color += emissionSum`. It is NOT added to `emission` /
  `out.emission` (`:1297`, `:1305`): that value is "the emission DI integrates". It is packed into `GPUDISurface::pad[1]`
  (`shaders/visibility_resolve.metal:516`, `shaders/forward_surface.inc:224`); the SSR source subtracts it when DI is composed
  (`shaders/reflection_composite.metal:112`, flag set at `src/platform/metal/reflection_passes.cpp:263, 368`) and the SSR hit adds
  back only the fallback share (`shaders/reflection_common.h:291-294`, flag at `reflection_passes.cpp:234`). A decal is not in the
  light list (decision 10), so its emission in `pad[1]` would be removed from reflections and never returned.
  Sites: every colour-writing site gets it through `ShadingResult::color` — resolve kernels (`visibility_resolve.metal:186`) and the
  overflow colour fragments (`forward_surface.inc:152, 195`); guides and DI receivers do not read `color`. No coat attenuation.
- Debug variant for the control: `DECALS` bit 8 (`DECALS_DEBUG_NORMAL_LERP`, `--debug-decals-corrupt normal-lerp`): `N =
  normalize(mix(N, R_decal^T tn, w))`, the "blend with the projector direction" practice; compiled only for the control.
- Pipeline descriptors: none new in product runs; archive unchanged (metallib rebuilt). Graph, barriers, graph key: unchanged.
- Consumers of the changed normal: resolve output 1 "Signed normal + roughness" (MetalFX denoised guide, adaptive history) and
  `GPUDISurface::shadingNormal` — `restir_common.h:158, 177, 279`, `reflections.metal:102, 324, 364`, `reflection_composite.metal:105-131`,
  `ao.metal`, `denoise.metal:126` (history normal test), `light_cluster.metal`. Proof: DEC-4 on `guide-normal` and on
  `resolve-normal`, their mutual agreement (<= 2^-10), and the lit pairs below. Not a consumer: DDGI irradiance is looked up at the
  geometric normal (`shaders/ddgi.metal:156`), for decals as for normal maps (declared).
- Consumers of the emission: the HDR chain only.

## F16 path matrix
- meshlet: DEC-4 and the emission items. indexed overflow: `tools/f16_decal_overflow_check.sh` on `decal-normal-plane` and
  `decal-emission`: DEC-6's metric on `guide-normal` (half-float MRT) and the emission item E4.
- forced Apple9: `decal-normal-sphere` with `--force-family apple9`: same verdict, `fallbackDraws == 0`.
- `--rt on/off`: DEC-4 on guides with `--rt off`; `decal-normal-plane` with `--rt on --lighting restir --reflections rt --ao rtao`:
  `guide-normal` 0 ULP against the `--rt off` run (the hook does not depend on lighting), validation clean.
- reconstruction: native. MetalFX temporal: N/A (no temporal behaviour of a static decal; 42). MetalFX denoised: its normal guide
  is the resolve output checked by `resolve-normal`.
- fog / atmosphere / clouds: emission item E1 repeated with `--atmosphere on --fog on --clouds on`: the difference image inside the
  footprint equals emission x the fog transmittance of the opaque pixel (reported; no gate id).
- mirrored instances: `decal-normal-plane-mirrored` (floor instance scaled (-1, 1, 1)): DEC-4 with the same reference (the decal's
  axes are world space; the receiver's handedness flip only affects the material's own gradient, tested on the normal-mapped patch).
- runtime activation / partial render: N/A — no new pass, pipeline or geometry.
- async-compute and graph-transients: `decal-normal-plane` with each flag: `guide-normal` 0 ULP against the plain run.
- scenes without the feature: unchanged (0 px), as in 38b.

## Fixture (stage, camera, lights of 38b; 1280x720, 128 frames, seed 1, `--pipeline-sync`)
Normal texture TN: 4 x 4, linear, every texel (164, 151, 247): decoded tn = (0.28627, 0.18431, 0.93725) (the reference uses the
decoded bytes). Emissive texture: none (factor only).
- `decal-normal-plane`: floor split in two patches: x < 0 plain, x > 0 with a constant material normal map (140, 128, 250) and
  tangents. One decal, centre (0, 0, 0.5), size (2.4, 2.0, 0.6), R_y(30 deg) R_x(-90 deg), channels normal only, TN, normalScale 1,
  opacity 1; variant `-half` (opacity 0.5); `-mirrored`; `-away`.
- `decal-normal-sphere`: sphere radius 1 at (0, 1.2, 0), 256 x 128 segments, no normal map; decal centre (0, 1.2, 0), size (2.2,
  2.2, 2.2), identity rotation (projects along world Z), same TN; `-away`.
- `decal-emission`: `decal-footprint` of 38b with D1 given channels emission only, emissive (2.0, 1.0, 0.5), opacity 1; `-away`.
  Modes: `-legacy`; `-restir-ssr` (`--rt on --shadows rt --lighting restir --reflections ssr --lighting-denoise custom`), where the
  wall shows D1's reflection.
1 decal per rig (3 in `decal-emission`).

## Reference
DEC-4: `tools/f16_reference.py decal --normal`: per pixel, in double precision, `N' = normalize(Nu + (G - N0 (N0 . G)))` with G
from the rig constants and the decoded texel. `N0` (and `Nu` on the normal-mapped patch) come from the engine's `guide-normal`
capture of the `-away` twin: a declared input (the tessellated sphere's interpolated normal is not the analytic sphere normal; the
gate tests the decal blend, not the tessellation). No noise. Independent validation: on the plain floor patch N0 = (0, 1, 0) is
known in closed form and the reference is evaluated without any engine input; the sphere's `-away` normal is compared with the
analytic radial direction (expected <= 0.15 deg for N.V >= 0.3 at this tessellation, reported).
Emission: the `-away` capture plus the constant, in float.

## Gates (frozen before measurement; verbatim from decisions/12)
- [ ] DEC-4 normal | analytic normal of a constant tilted decal normal on a plane and on a sphere | angle between guide normal
      and reference | <= 0.2 degrees — negative control: blend with the projector direction instead of surface gradients (sphere
      must exceed). Expected: on the sphere, 30 degrees off the projector axis, the control returns the decal's world normal
      whatever N0 is: an error of the order of 30 degrees; on the aligned plane the control agrees (which is why the sphere decides).
      ROI: footprint minus a 1-pixel band; on the sphere additionally N0 . V >= 0.3 (silhouette band declared, fraction reported).
Ticket acceptance (no decision-12 id exists for emission: proposed addition):
- [ ] DEC-4's metric on `resolve-normal` (half float) and `guide-normal` vs `resolve-normal` max abs <= 2^-10.
- [ ] DEC-3 re-run on the three rigs: outside the footprints `guide-normal`, `resolve-normal` are 0 ULP against `-away`; and inside
      a footprint of a decal WITHOUT the normal channel (`decal-footprint`) `guide-normal` is 0 ULP against `-away`.
- [ ] E1 `decal-emission-legacy`: HDR - HDR(`-away`) inside D1's footprint minus a 1-pixel band = (2.0, 1.0, 0.5), max abs <= 1e-5;
      0 ULP outside every footprint. Control: emission added to `out.emission` as well (`--debug-decals-corrupt emission-guide`):
      E2 must fail.
- [ ] E2 `guide-emission` capture 0 ULP against `-away` in both modes (the decal's emission is not a DI-emission guide value).
- [ ] E3 `-restir-ssr`: inside the footprint the same difference, max abs <= 1e-4; the reflected footprint on the wall is brighter
      than `-away` (mean difference > 0.05, reported with the control's value, where it must be lower).
- [ ] E4 forced overflow: E1 holds on the overflow capture.
- [ ] Doctests of `decal_math.h`; API + shader validation clean; `GPU allocations` 0; DEC-1/2/3 of 38b and DEC-5 of 39 still hold.

## Feasibility
DEC-4: `guide-normal` is float32 (error about 1e-5 deg); the half-float resolve target rounds a unit vector by <= 2^-11 relative
(0.03 deg); TN is constant, so filtering and mips return the texel exactly; the reference uses the decoded bytes and the engine's
own N0, so tessellation and quantisation cancel. The remaining difference is float32 against double in one normalize: far below
0.2 deg. The identity cases are exact by construction: `Gsum == 0` skips the statement. E1: one float32 addition per channel
(rounding <= 2.4e-7 at these magnitudes). E2/E3 follow from the F13.1 single-count contract cited above.
What is NOT claimed: "decal emission = emissive material". An emissive material becomes DI lights
(`src/renderer/local_light_scene.cpp:13-35`), a decal does not: no DEC-1 analogue exists for emission (declared, decision 10).

## Identity
DEC-4: declared bound (0.2 deg). Identity items: 0 ULP outside footprints and for decals without the channel. Module: fast
(featureless rigs).

## Determinism
Bit-reproducible: table order fixes the summation order of `Gsum` and `emissionSum`.

## Cost
Estimate: one more texture sample and about 30 flops per covering decal with the normal channel; within "resolve + guides delta
<= 0.6 ms" on `decal-cost-64` with the three textures bound (re-measured here). D2 band: N/A beyond 38b (code behind `kDecals`).
Struct growth: none (`ShadingResult` unchanged: the emission is folded into `color`).

## Commands (one GPU process under the shared lock; every capture uses `--pipeline-sync`)
Runner key `dec-normal` (reserved by 04, pending until 40) is bound to `decal-normal-plane` + `decal-normal-sphere`.
```
F16="uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --out build/f16-check"
ctest --test-dir build/release -R "decal" --output-on-failure
$F16 --run --expect green --only decal-normal-plane --only decal-normal-plane-half --only decal-normal-plane-mirrored --only decal-normal-sphere   # ~4 min
$F16 --run --expect red   --only decal-normal-sphere-lerp --only decal-emission-guide-control          # controls: must FAIL
$F16 --run --expect green --only decal-emission-legacy --only decal-emission-restir-ssr                # ~2 min
python3 tools/gpu_lock.py zsh tools/f16_decal_overflow_check.sh build/release/phosphor build/f16-decal-overflow/normal decal-normal-plane
python3 tools/gpu_lock.py zsh tools/f16_decal_overflow_check.sh build/release/phosphor build/f16-decal-overflow/emission decal-emission
$F16 --run --expect green --only decal-cost-64-textured        # quiet machine
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base
```

## Timebox and fallback
One day. If the additive rule proves wrong for content (a stain that should flatten the receiver's relief), nothing is changed here:
the "replace" rule is an open question for the owner. If keeping `:974-976` untouched makes the decal path disagree with the
material path by rounding on the normal-mapped patch beyond the gate, the reference is right and the code is fixed.

## Effect on existing checks
Scenes without decals: pipelines without constant 29 unchanged, 0 px on `visual_check`, the F13/F14 corpus, `f15_check`; proof as
in 38b. The F13.1 check `tools/f13_overflow_emission_check.sh` must still pass (the emission guide path is untouched).

## Out of this ticket
Decal normals on the clearcoat layer; emissive decals as light sources; decals at secondary hits (decision 10: excluded).

## Proposed additions (for the planner)
- An emission gate (E1-E4 above) with an id in decision 12.
- The spec says decals add "emission in the resolve" (`spec.md:310`, decision 09): the rule must read "to the colour at every
  colour-writing site, never to the emission guide".
- Additive versus replacing normal blend at opacity 1 (research note F.2 calls the replace rule unverified).
