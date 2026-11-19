# 07: Raster glass and liquids, and the boundary with the F15 transport

Type: research
Status: resolved (owner 2026-11-19: C1–C4 and D4 as recommended)
Blocked by: none

## Question

F15 renders specular transmission for surfaces of the visibility buffer with a
ray-traced transport (ADR-0004). F16.2 must render "glass and liquids with
approximated refraction and absorption" on the raster side without a second
glass model. Which path serves which material and mode, what exactly is the
raster model, how do the F15 carries (rough-glass history, virtual-image
reprojection, dispersion, shallow water) enter?

## Answer

**One description, one BSDF, two transports.** The material is the F15
description (`TransmissionBlock`, `VolumeBlock`, ior in `SpecularBlock`:
`src/renderer/material_description.h:101-107,147-159`). The reflective lobes,
the Fresnel split, the tint rule and Beer–Lambert come from the shared module
(`src/renderer/transmission_math.h:54,87`). The two transports differ only in
the source of the transmitted radiance:

| material | mode | transport | where it is drawn |
|---|---|---|---|
| transmission, alphaMode OPAQUE or MASK | `--rt on`, `--transmission rt` (default) | F15: refracted rays in the specular transport | visibility buffer (unchanged) |
| transmission, OPAQUE or MASK | `--rt off`, `--transmission probes` (default without RT) | F15 declared model: probes or environment (`shaders/reflection_common.h:225-242`) | visibility buffer (unchanged) |
| transmission, OPAQUE or MASK | `--transmission raster` (any RT mode) | F16: opaque colour pyramid | Transparency pass |
| transmission + alphaMode BLEND | any | F16 raster, alpha as coverage | Transparency pass |
| liquid (volume thickness from the scene depth) | any | F16 raster with scene-depth thickness | Transparency pass |

glTF defines `alphaMode` as coverage even with transmission ("alpha-as-coverage
can still be used along with transmission", research note
`research/refraction-temporal-particles-decals.md` A.1), so a BLEND material
with transmission is a partly absent refractive surface: it always takes the
raster transport, because it is not in the visibility buffer.

**GPU carrier.** `--transmission raster` reaches the candidate kernels and the
overflow vertex stage as bit 2 of the reserved constant `TRANSPARENCY`
(`TRANSPARENCY_ROUTE_TRANSMISSIVE`); `shadeSurface` hands the transmitted
weight back in `ShadingResult::transmittedWeight` and omits its own
environment-along-refraction term behind the same constant
(`shaders/material_shading.h:1187-1193,1279`). `--transmission probes` with
`--rt on` is refused (the RT lobe kernel always traces the refraction,
`shaders/reflections.metal:456-463`).

**The raster model (declared approximation, modelled by the reference).**
1. The surface is forward shaded by `shadeSurface` (decision 06): reflective
   lobes from the analytic lights and the ambient specular.
2. Transmitted radiance = one sample of the opaque colour pyramid at the
   projection of the exit point `P + refract(-V, N, 1/ior) · thickness · scale`
   (thin-walled: thickness 0, no offset), at a level of detail
   `log2(width) · r' · clamp(2·ior − 2, 0, 1)` with `r' = (roughness − 0.04) /
   0.96` (the engine clamps roughness to 0.04, `shaders/material_shading.h:757`),
   on a pyramid built by the separable {1, 3, 3, 1}/8 filter; one refraction at
   entry, none at exit; the instance scale reaches the fragment through a twin
   mesh stage (the meshlet `VertexOut` has no volume scale,
   `shaders/meshlet.metal:451-459`).
3. Absorption `c^(x/d)` over the thickness hint; tint by the base colour with
   the F15 tint rule (once on entering a solid, at every thin-walled surface).
4. Foreground test: when the opaque depth copy at the sampled texel is nearer
   to the camera than the refracting fragment by more than 1e-3 in view
   depth, the unrefracted sample is used.
5. Off-screen or behind-camera exit points use the F15 declared environment
   along the refracted direction, blended in over an edge band of 0.05 of the
   screen dimension.
5b. Thin-walled closed meshes refract on both faces; back faces of volume
   boundaries are discarded; the composite clamps the result at 0 (two tinted
   rows on one pixel can make the signed term negative).
6. Other transparent layers are not visible in the refraction (the pyramid
   holds the opaque image after fog): each refractive layer refracts the
   opaque background; layers still occlude each other through the OIT.
Items 2–3 are the Khronos sample renderer's model (research note A.2); items 4–5
follow the engines surveyed in C.4. The specification's minimum expectation is
"render only opaque objects" through a transmissive material (A.1).

**Composition inside the OIT.** A refractive fragment contributes a layer with
transmittance `t` = luminance of `(1 − F) · tint · absorption · factor` and a
premultiplied colour that holds the reflection plus the signed refraction term
`T_rgb · bg(uv_refracted, lod) − t · bg(uv)`. With nothing transparent behind,
the resolve gives exactly `reflection + T_rgb · bg_refracted`; transparents
behind are filtered by the scalar `t` and are not refracted (declared). The
layer colour format therefore must be signed (half float).

**Liquids.** A liquid is a transmission + volume material whose thickness is
taken from the scene: the distance between the fragment and the opaque depth
copy at the refracted texel (one lookup, declared; path bounded by a cosine
floor of 0.1 and 1e4 m). With this source the volume feature is active even
when the thickness hint is 0 (today `featureActive(Volume)` requires
thickness > 0, `src/renderer/material_description.cpp:44`). It is a field of the Phosphor
description (`VolumeBlock` thickness source: hint | scene depth), absent from
glTF; owner item. Fixture: the shallow-water case left out of F15
(`.scratch/f15/review-2026-11-13.md:9`), with an analytic flat-bed reference.

**Dispersion.** `KHR_materials_dispersion` is ratified; the raster method is
three pyramid taps with per-channel ior (research note A.1, A.2). It is not
parsed today (`src/scene/gltf_material_extensions.cpp:32-35`) and tests assert
the refusal (`tests/test_gltf_loader.cpp:534-546`). Owner item; recommendation:
in, on the raster transport only, declared "ignored" on the RT transport.

**F15 carries.** The rough-glass history (roughness <= 0.3 out of the F13.6
gate) and the virtual-image reprojection belong to the stochastic RT transport
and its denoiser (`docs/F15_HANDOFF.md:34,233`). The raster transport has no
stochastic sample and does not need them. Owner item; recommendation: out of
F16, kept as an EDGE candidate.

**References.**
- Implementation gate: an independent Python implementation of the declared
  model applied to the engine's linear capture of the same scene without the
  transparent surface (tight threshold, decision 12).
- Physical gate where the model is exact: thin-walled smooth glass in front of
  a directly lit backdrop, against the F15 RT transport and Mitsuba 3.9.1 (the
  F15 transmission bound, mean 5 % / p95 15 %).
- Thick curved glass against ground truth: measured and reported, not gated
  (the model's error is the declared approximation; a gate would fail by
  construction, lesson 3).

## Comments

- The opaque colour pyramid exists only while a raster-transmissive material is
  in the scene (decision 11). Estimated memory at 1080p RGBA16F: 15.8 MiB for
  level 0 plus one third for the chain; cost to be measured by its ticket.
- A second refraction at the exit interface (sphere model of HDRP, research
  note C.2) is a candidate, not part of the baseline.
