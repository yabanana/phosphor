# 10: Blended surfaces, particles and decals in ray tracing, shadows and GI

Type: research
Status: resolved (owner 2026-11-19: D1–D4 as recommended)
Blocked by: none

## Question

Today a BLEND surface is an opaque instance for every system. After F16, for
each system (RT sun shadows, DI visibility, GI, RT reflections, AO, froxel fog,
CSM, emissive light list): is a blended surface, a particle, a decal inside, or
a declared exclusion?

## Facts

- One TLAS descriptor per scene-store slot, no material filter; opacity is
  decided per instance on the GPU every frame: `d.options |=
  (material.alphaCutoff <= 0.0f && !transmissive) ? 4u : 8u;`
  (`shaders/rt_scene.metal:69-76`).
- One intersection function slot; only `RT_PROBE_SHADOW_TRANSMITTED` rays
  accumulate transmittance and continue; every other ray type accepts a
  transmissive hit as opaque; the lite entry (`rt_alpha_lite`) always accepts
  (`shaders/rt_intersections.metal:130-163,167-191`).
- `RtPayload` is pinned at 128 bytes, `RtPayloadLite` is 16 bytes; 132 and 136
  bytes crash the compiler (`shaders/rt_common.h:41-47,54-59`).
- CSM: one caster pipeline with a run-time alpha test; transmissive casters
  leave the depth maps only while the transmittance map is active
  (`shaders/shadows.metal:149-153,202-212`, `src/renderer/shadow_math.h:77-80`).
- Emissive geometry becomes one sampled light per triangle on the CPU every
  frame (`src/renderer/local_light_scene.cpp:13-35`).
- BLASes exist only for meshes of the loaded scene; nothing adds a mesh at
  runtime (`src/platform/metal/acceleration_structures.cpp:271-318`).

## Answer (recommendation; every row is an owner item)

| system | blended surface | particle | decal |
|---|---|---|---|
| RT sun shadows, DI visibility, GI shadow rays, secondary-hit lighting (transmitted shadow rays) | attenuates by coverage: `ln(1 − alpha)` accumulated like glass, reuse of the F15 path; no payload change | excluded (not in the TLAS) | n/a |
| RT reflections, GI hits, probe capture (hit shading) | invisible: the hit is rejected (not an opaque base-reduction hit) | excluded | excluded: secondary hits read `materials[]` without decals |
| AO, froxel fog visibility, ReSTIR reconnection, sky rays (lite payload) | invisible: rejected, unlike glass (which exclusion (a) keeps opaque) | excluded | n/a |
| CSM depth maps | excluded from the depth maps | excluded | n/a |
| CSM transmittance map | attenuates by coverage while the map is active; no shadow otherwise | excluded | n/a |
| Emissive light list | excluded (a blended emissive mesh stops being a DI light) | excluded | emissive decals add emission in the resolve only |
| DI / GI guides, denoiser, lobe guide | not a guide surface (the opaque surface behind is) | n/a | inside: decals modify albedo, normal, roughness, metallic before the guides are written (decision 09) |

Rationale: a 10 % coverage label that occluded AO, fog or reflections as an
opaque wall would be worse than its absence, and the transmitted shadow path
already exists and is validated (F15 ticket 14). The rule is one branch in the
single intersection function, keyed by the new blend flag; no mask bit, no
payload growth, no new BLAS.

Serving consequence: the sun kernel is `shadow_sun_rt_lite` unless the feature
union has transmission (`src/platform/metal/shadow_passes.cpp:123,437`); with
blended casters present the full-payload kernel is served so the transmitted
ray can accumulate coverage. A blended AND transmissive material casts
coverage only. Glass drawn by the raster transport keeps the F15 exclusion
(a): an opaque hit for AO, GI, fog and reflection rays (owner D4).
`shadow_transmit_fragment` reads the extension record unconditionally
(`shaders/shadows.metal:355`): the blended branch comes first (a plain BLEND
material has no extension group). Gates SHD-1..3 (decision 12).

## Comments

- D01 of the audit (RT and CSM disagree on a transmissive + alpha-masked
  caster) is adjacent: if the owner puts it inside F16, the CSM caster test
  changes in the same ticket as the blended-caster rule.
- A blended instance that casts no shadow at all remains expressible with the
  existing "casts shadows" instance flag (`src/renderer/gpu_types.h:46-47`).
