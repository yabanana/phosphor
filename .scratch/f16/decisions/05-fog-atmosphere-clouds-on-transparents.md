# 05: Fog, atmosphere and clouds on transparent fragments

Type: research + prototype (F16-S5, part c)
Status: resolved (numbers of F16-S5 recorded below when measured)
Blocked by: none

## Question

How do the froxel fog, the aerial perspective and the clouds apply to
transparent layers without counting the fog of the opaque background twice?

## Facts

- Composition today: reflection composite → `atmosphere_apply` (sky where depth
  is 0, aerial perspective elsewhere) → `clouds_apply` → `fog_apply`, each a
  compute pass at the opaque depth (`src/platform/metal/atmosphere_passes.cpp:374,403,424`).
- The fog integral is two device buffers, 64 × 36 × 32 froxels, 0.1–500 m,
  logarithmic slices (`src/renderer/fog_settings.h:7-8`,
  `src/renderer/gpu_types.h:1385-1392`); `fogPrefix(column, viewDepth, …)`
  returns in-scattered radiance and transmittance from the camera to a view
  depth and is file-static (`shaders/fog.metal:139-149`); `fog_apply` blends
  four columns (`:150-165`).

## Answer

- The opaque image is fogged exactly as today. Each transparent fragment at
  view depth `d_t` with opacity `a` and shaded radiance `C` contributes the
  premultiplied colour `a · (C · T(0, d_t) + I(0, d_t))` and the transmittance
  `1 − a`, where `(I, T)` is the same four-column prefix lookup at `d_t`.
  Derivation: the exact result for one layer is
  `(1 − a) · (bg · T(0, d_o) + I(d_t, d_o) · T(0, d_t)) + I(0, d_t) + a · C · T(0, d_t)`,
  and `bg_fogged = bg · T(0, d_o) + I(0, d_t) + T(0, d_t) · I(d_t, d_o)`, hence
  `(1 − a) · bg_fogged + a · (C · T(0, d_t) + I(0, d_t))`. By induction it
  holds for any number of sorted layers. No term is counted twice.
- An additive fragment (transmittance 1, e.g. an additive particle) contributes
  `a · C · T(0, d_t)` without the in-scatter term: the in-scattered light of
  the segment is already in the background it does not occlude.
- The lookup moves to a shared header (the fog kernels keep using it, images
  unchanged at 0 px) and the two buffers are bound to the fragment stage of the
  Transparency pass; particles evaluate it once per particle in the mesh stage.
- Raster refraction samples the already fogged opaque pyramid; the refractive
  fragment adds only its own `I(0, d_t)` weighted by its opacity: declared,
  exact when the refraction offset is zero.
- Aerial perspective is not applied to transparent fragments (declared);
  fixture: a blended pane at 400 m in a foggy and a clear atmosphere, the bound
  of the omitted term reported. Clouds: a transparent in front of the cloud
  layer is exact; a camera inside or above the cloud layer looking at
  transparents is excluded (declared).
- Gate: a single blended pane of opacity 0.5 in homogeneous fog against the
  closed form above evaluated by the reference from the engine's own fog
  buffers export (tight) and against the analytic homogeneous-medium solution
  (looser, the froxel discretisation bound). Negative control: fog applied to
  the composite at the opaque depth (the wrong order) must exceed the bound.

## Measured (F16-S5, part c)

(filled from `docs/opt-log.md`, "F16 — Spike")
