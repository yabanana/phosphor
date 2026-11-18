# 12: References, metrics and thresholds

Type: grilling (self-answered) + prototype numbers for feasibility
Status: resolved; thresholds FROZEN on 2026-11-18, before any engine
measurement of F16 code. They can only tighten (owner rule).
Blocked by: 01, 05, 07, 08, 09

## Question

For each F16 subsystem: which independent reference, which metric, which region
of interest, which numeric threshold with an absolute floor, which negative
control, and why the gate is reachable.

## Common rules (inherited from F15 decision 11 and the F13 closure)

- Captures: linear PFM (`--capture-linear`), `--pipeline-sync`, fixed timestep,
  fixed seed, 1280×720 unless a ticket says otherwise; the report must show
  `fallbackDraws == 0`.
- Relative error with an absolute floor: `e = |a − b| / max(b, 0.05 ·
  mean_ROI(b))` on linear luminance; a gate names mean, p95, p99 or max of `e`
  over its ROI.
- Every ROI excludes a declared band (silhouette pixels, shadow terminator,
  depth ties); the excluded fraction is reported and a gate is void when the
  ROI keeps less than 90 % of the fixture's pixels.
- Identity has two forms and each ticket names one: **0 px** = `image_diff`
  finds no differing pixel in the 8-bit capture; **0 ULP** = the linear PFM
  captures are byte-identical. Identity is always stated within one resolve
  module (exact or fast), F15 rule.
- Reference noise: deterministic references have none. A stochastic reference
  (Mitsuba, converged engine accumulation) is rendered twice with different
  seeds first; its own `e` between the two must be below one third of the gate
  or the sample count is raised before any comparison.
- Discrimination: every gated fixture has a named negative control that must
  exceed the bound; a fixture whose control passes is redesigned, never the
  threshold.
- A threshold changes only by an owner decision and only downwards.

## Blending array (F16.1)

Reference: `tools/f16_reference.py`, written from this specification, not from
the MSL. It takes the exported camera and the analytic description of the
fixture's unlit blended primitives (planes and screen-aligned quads with
constant colour and alpha), evaluates coverage and depth at pixel centres in
double precision, sorts back to front and composites over the engine's opaque
capture. Independent validation of the reference: with every alpha set to 1
its image must equal the engine's opaque render of the same primitives.

| gate | metric and ROI | threshold | negative control |
|---|---|---|---|
| OIT-1 rows not exceeded | `e` over pixels with 1..K fragments, depth-tie band excluded (two reference depths closer than 1e-5 relative) | p99 <= 0.3 %, max <= 0.5 % | reference composited in submission order (must exceed max) |
| OIT-2 order independence | captures of 7 submission orders (forward, reversed, 5 seeded shuffles), rows not exceeded | 0 ULP between any two | one fragment drawn twice in one of the orders (must differ) |
| OIT-3 overflow counted | number of pixels with more than K fragments, tie band excluded | engine count == reference count (exact) | K lowered by one in the reference (count must differ) |
| OIT-4 background weight | fixture of pure absorbers (zero colour), any fragment count and order | max <= 0.5 % | one absorber skipped in the reference |
| OIT-5 overflow error | `e` over overflow pixels, coherent submission (sorted) | p99 <= 0.5 % (a sorted stream is exact with one row) | unsorted submission of the same fixture reported next to it (declared, not gated) |

Feasibility: a row stores colour and transmittance in half floats (relative
rounding 2^-11 = 0.049 %); four rows accumulate at most 0.2 % on the
background weight and on the colour sum; depths are float32 and the tie band
removes ordering ambiguity between the float rasteriser depth and the
reference. Spike F16-S2 numbers are appended below.

## Lighting of blended surfaces

Reference: the engine's own opaque path. A blended surface with alpha 1 must
equal the same surface with alphaMode OPAQUE under the declared light set (sun,
analytic lights, DDGI or declared environment, ambient specular), in the
lighting configuration where the opaque path uses the same terms
(`--lighting legacy`, reflections off, GI off or DDGI unfiltered).

| gate | metric and ROI | threshold | negative control |
|---|---|---|---|
| LIT-1 alpha 1 = opaque, shadows off | `e` over the surface mask minus a 1-pixel silhouette band | p99 <= 1 %, max <= 3 % | sun term dropped from the blended path |
| LIT-2 alpha 1 = opaque, sun shadows on | as LIT-1, additionally minus a 2-pixel shadow-boundary band | p99 <= 1 %, max <= 3 % | visibility term forced to 1 |
| LIT-3 DDGI term | mean of `e` per receiver patch | <= 5 % | irradiance lookup at −N |

## Fog on transparents

| gate | metric and ROI | threshold | negative control |
|---|---|---|---|
| FOG-1 closed form from the engine's fog buffers | `e` over a pane of opacity 0.5 in homogeneous fog | p99 <= 1 % | fog applied to the composite at the opaque depth |
| FOG-2 analytic homogeneous medium | mean of `e` over the pane | <= 5 % (froxel discretisation) | extinction doubled in the reference |

## Raster transport (F16.2)

| gate | reference | metric and ROI | threshold | negative control |
|---|---|---|---|---|
| RAS-1 model | independent Python implementation of the declared model applied to the engine's opaque capture and its own pyramid | `e` over the glass mask minus a 2-pixel band | mean <= 0.5 %, p99 <= 2 % | level of detail forced to 0 on a rough fixture |
| RAS-2 physics, thin-walled smooth glass | F15 RT transport (converged) and Mitsuba 3.9.1 on the exported snapshot | `e` over the glass mask | mean <= 5 %, p95 <= 15 % (the F15 transmission bound) | tint removed |
| RAS-3 absorption | closed form `c^(x/d)` over the declared path | per-pane mean | <= 1 % | attenuation distance doubled |
| RAS-4 liquid, flat bed | exact refraction and path length of a plane-parallel layer over a procedurally textured bed | `e` over the water mask minus a 2-pixel band | mean <= 2 %, p95 <= 5 % | thickness taken from the hint instead of the scene |
| RAS-5 missing background | the declared fallback (environment along the refracted direction, edge fade) | `e` over pixels whose exit point is off screen | p99 <= 2 % | fallback replaced by edge clamping |

Thick curved glass against ground truth is measured and published, not gated:
the difference is the declared approximation.

## Particles (F16.3)

| gate | reference | metric | threshold | negative control |
|---|---|---|---|---|
| PAR-1 pool state | CPU re-simulation sharing the integrator header (contraction off), no collision | alive count, order, dropped count, positions and velocities after 600 steps | exact (0 ULP on the read-back pool) | seed + 1; unstable compaction switch; drop switch |
| PAR-2 reference validity | closed-form ballistic trajectory with drag-free gravity | position of the CPU re-simulation | within the analytic O(dt) bound stated in the ticket | gravity sign flipped |
| PAR-3 collision | analytic bounce on a plane (position at fixed step counts) | max position error | <= 1 % of the fall height | restitution set to 1 |
| PAR-4 image | CPU raster of the read-back pool (analytic disc alpha at pixel centres) composited in sorted order | `e` over covered pixels minus a 1-pixel band | p99 <= 1 % | particles composited in pool order when depth ordering is on |
| PAR-5 lighting | a particle sheet on a receiver of known irradiance | mean of `e` | <= 5 % | lit record forced to the unlit colour |

## Decals (F16.4)

| gate | reference | metric | threshold | negative control |
|---|---|---|---|---|
| DEC-1 decal = material | the same object with the decal's parameters as its material | image, every lighting mode, same seed | 0 px | decal applied after the guides |
| DEC-2 footprint | analytic projection of the box on planes, constant decal | albedo guide inside the footprint minus a 1-pixel band | max abs <= 2^-10 | box scaled by 1.05 in the reference |
| DEC-3 outside | capture without the decal | pixels outside the footprint plus a 1-pixel band | 0 ULP | none (identity) |
| DEC-4 normal | analytic normal of a constant tilted decal normal on a plane and on a sphere | angle between guide normal and reference | <= 0.2 degrees | blend with the projector direction instead of surface gradients (sphere must exceed) |
| DEC-5 texture | procedural textured decal, reference with the same trilinear rule | `e` inside the footprint | p99 <= 2 % | raster derivatives instead of analytic ones at a depth discontinuity (2×2 blocks must appear) |
| DEC-6 overflow | meshlet capture vs forced indexed overflow capture | max abs on the guides | <= 2e-3 (the F15 overflow check bound) | decal hook removed from the overflow fragment |

## Temporal

F13.6 thresholds unchanged (`tools/f13_f14_check.py:28-29`): linear RMSE p95
<= 0.06, max <= 0.15, residual flicker mean <= 0.02, ghost fraction <= 0.25,
recovery <= 4 frames. Clips and controls: decision 04.

## Regression

Sponza D2, `tools/visual_check.sh` (8 benches, with each graph debug flag), the
F13/F14 corpus and `tools/f15_check.py` stay at 0 px and at their recorded
states; the only images allowed to change are the two corpus models with
blended materials, as new baselines decided by the owner.

## Measured for feasibility (spikes, not gates)

(appended from `docs/opt-log.md`, "F16 — Spike")
