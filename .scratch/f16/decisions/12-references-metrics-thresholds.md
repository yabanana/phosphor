# 12: References, metrics and thresholds

Type: grilling (self-answered) + prototype numbers for feasibility
Status: resolved; thresholds FROZEN on 2026-11-18, before any engine
measurement of F16 code. They can only tighten (owner rule). Clarifications
of 2026-11-19 (writers' findings, `reviews/writer-findings.md`) fix wording,
configurations and ROIs that made a gate unevaluable or impossible by
construction; no numeric threshold was raised, and none was measured yet.
Gates added before any measurement (rounds 1–2): SHD-1..3, OVF-1, PAR-4b,
PAR-6, PAR-7, RAS-6, PYR-1, PR-1, DEC-7..9, each with a threshold equal to an existing one.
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

OIT-2 orders: the rig's planes share one bounding-sphere centre so the
engine's back-to-front instance sort leaves them tied; `--debug-oit-order
forward|reversed|shuffle:N` permutes tied instances.

Reference: `tools/f16_reference.py`, written from this specification, not from
the MSL. It takes the exported camera and the analytic description of the
fixture's unlit blended primitives (planes and screen-aligned quads with
constant colour and alpha), evaluates coverage and depth at pixel centres in
double precision, sorts back to front and composites over the engine's opaque
capture. Independent validation of the reference: with every alpha set to 1
its image must equal the engine's opaque render of the same primitives: 0 ULP
outside the depth-tie band, ROI rule as above.

| gate | metric and ROI | threshold | negative control |
|---|---|---|---|
| OIT-1 rows not exceeded | `e` over pixels with 1..K fragments, depth-tie band excluded (two reference depths closer than 1e-5 relative) | p99 <= 0.3 %, max <= 0.5 % | reference composited in submission order (must exceed max) |
| OIT-2 order independence | captures of 7 submission orders (forward, reversed, 5 seeded shuffles), rows not exceeded | 0 ULP between any two | one fragment drawn twice in one of the orders (must differ) |
| OIT-3 overflow counted | number of pixels with more than K fragments, tie band excluded, on the quad rig (screen-space quads whose overlap counts vary across the image) | engine count == reference count (exact) | K lowered by one in the reference (count must differ) |
| OIT-4 background weight | fixture of pure absorbers (zero colour), 1..8 fragments per pixel, any order (the half-float bound n·2^-11 exceeds 0.5 % beyond about 10 fragments) | max <= 0.5 % | one absorber skipped in the reference |
| OIT-5 overflow error | `e` over overflow pixels, coherent submission (sorted) | p99 <= 0.5 % (a sorted stream is exact with one row) | unsorted submission of the same fixture reported next to it (declared, not gated) |

Feasibility: a row stores colour and transmittance in half floats (relative
rounding 2^-11 = 0.049 %); four rows accumulate at most 0.2 % on the
background weight and on the colour sum; depths are float32 and the tie band
removes ordering ambiguity between the float rasteriser depth and the
reference. Spike F16-S2 numbers are appended below.

## Indexed overflow of transparent surfaces

| gate | metric and ROI | threshold | negative control |
|---|---|---|---|
| OVF-1 forced overflow = meshlet | capture with `--debug-meshlets 1 --debug-meshlets-corrupt count` forcing the indexed path vs the meshlet capture, same rig (blended alpha 0.5 so the control can fail) | unlit blended rigs: 0 ULP (same fragment function, same rows, same order for tied sort keys); lit rigs: mean abs <= 2e-3 (the F15 overflow rule) | blended instances left in the opaque overflow passes (must differ) |

Clarifications (round 2): the OIT-1 negative control (submission-order
composite) is evaluated only on rigs with at least two fragments per pixel
(with one fragment both composites are equal). Partial render (decision 03):

| gate | metric and ROI | threshold | negative control |
|---|---|---|---|
| PR-1 at the cap | the Transparency pass at the 4 M-triangle cap (16-varying burst between two planes) vs the CPU result of the two planes | 0 ULP | the store draw skipped (every pixel must differ) |

## Lighting of blended surfaces

Reference: the engine's own opaque path. A blended surface with alpha 1 must
equal the same surface with alphaMode OPAQUE under the declared light set (sun,
analytic lights, DDGI or declared environment, ambient specular), in the
lighting configuration where the opaque path uses the same terms:
`--reflections off --ao off --lighting-denoise off` (any of them creates the
reflection passes and moves the ambient terms to the composite), featureless
untextured materials (both sides run the fast module and analytic vs raster
derivatives do not matter), `--lighting legacy` for LIT-1/LIT-2 and
`--lighting clustered` with no local lights and no emitters for LIT-3 (the
launcher refuses GI with legacy lighting). Textured blended surfaces are
measured and reported, not gated (raster vs analytic derivatives).

| gate | metric and ROI | threshold | negative control |
|---|---|---|---|
| LIT-1 alpha 1 = opaque, shadows off | `e` over the surface mask minus a 1-pixel silhouette band | p99 <= 1 %, max <= 3 % | sun term dropped from the blended path |
| LIT-2 alpha 1 = opaque, sun shadows on | as LIT-1, additionally minus a 2-pixel shadow-boundary band | p99 <= 1 %, max <= 3 % | visibility term forced to 1 |
| LIT-3 DDGI term | mean of `e` per receiver patch (lookup at the geometric normal, current atlas, as the opaque path) | <= 5 % | irradiance lookup at −N |

## Coverage shadows of blended surfaces (decision 10)

Reference: the F15 transmissive-shadow reference applied to a blended caster
whose transmittance is `1 − alpha` per crossing (straight-line shadow ray),
and the analytic product for planar panes.

| gate | metric and ROI | threshold | negative control |
|---|---|---|---|
| SHD-1 RT coverage shadow | per caster region, received light ratio vs reference | mean error <= 5 %, p95 <= 15 % (the F15 transmissive-shadow bounds) | blended caster treated as opaque |
| SHD-2 CSM coverage shadow (transmittance map active) | as SHD-1 | as SHD-1 | blended caster left in the depth maps |
| SHD-3 ghost | a blended surface with alpha 0 | 0 ULP against the scene without it, in every RT mode | blended instance kept opaque in the TLAS |

## Fog on transparents

| gate | metric and ROI | threshold | negative control |
|---|---|---|---|
| FOG-1 closed form from the engine's fog buffers (exported with `--export-fog DIR`: the integrated buffer and the filtered injection that `fog_apply` reads) | `e` over a pane of opacity 0.5 in homogeneous fog | p99 <= 1 % | fog applied to the composite at the opaque depth |
| FOG-2 analytic homogeneous medium | mean of `e` over the pane | <= 5 % (froxel discretisation) | extinction doubled in the reference |

## Raster transport (F16.2)

| gate | reference | metric and ROI | threshold | negative control |
|---|---|---|---|---|
| RAS-1 model | independent Python implementation of the declared model applied to the engine's opaque capture and its own pyramid | `e` over the glass mask minus a 2-pixel band | mean <= 0.5 %, p99 <= 2 % | level of detail forced to 0 on a rough fixture |
| RAS-2 physics, thin-walled smooth glass | F15 RT transport (converged) and Mitsuba 3.9.1 on the exported snapshot | `e` over the glass mask | mean <= 5 %, p95 <= 15 % (the F15 transmission bound) | tint removed |
| RAS-3 absorption | closed form `c^(x/d)` over the declared path | per-pane mean | <= 1 % | attenuation distance doubled |
| RAS-4 liquid, flat bed | exact refraction and path length of a plane-parallel layer over a procedurally textured bed | `e` over the water mask minus a 2-pixel band | mean <= 2 %, p95 <= 5 % | thickness taken from the hint instead of the scene |
| RAS-5 missing background | the declared fallback (environment along the refracted direction, edge fade) | `e` over pixels whose exit point is off screen | p99 <= 2 % | fallback replaced by edge clamping |

| RAS-6 dispersion | ticket 25's tool with per-channel ior | RAS-1 error per colour channel (maximum over RGB) over the glass mask minus a 2-pixel band | mean <= 0.5 %, p99 <= 2 % (RAS-1's) | `single-ior` (the three taps collapse to the green one) |
| PYR-1 pyramid | an independent twin of the {1,3,3,1}/8 filter applied to the engine's own previous level | level 0 vs the clamped source rounded to half; level l >= 1 vs the twin | level 0: 0 ULP; levels >= 1: relative <= 2^-10 with absolute floor 2^-14 | 2×2 box reduce (`--debug-opaque-pyramid-corrupt box`) |

RAS-1 also carries feature-specific controls where the level-of-detail control
does not exercise the feature: `no-offset` (volume slab), `no-foreground-test`
(foreground rig), `edge-clamp` (off-screen rig), `coverage-ignored` (blended pane:
alpha ignored as coverage).

Thick curved glass against ground truth is measured and published, not gated:
the difference is the declared approximation.

## Particles (F16.3)

| gate | reference | metric | threshold | negative control |
|---|---|---|---|---|
| PAR-1 pool state | CPU re-simulation sharing the integrator header (contraction off), no collision | alive count, order, dropped count, positions and velocities after 600 steps | exact (0 ULP on the read-back pool) | seed + 1; unstable compaction switch; drop switch |
| PAR-2 reference validity | closed-form ballistic trajectory with drag-free gravity | position of the CPU re-simulation | within the analytic O(dt) bound stated in the ticket | gravity sign flipped |
| PAR-3 collision | the declared integration scheme (semi-implicit Euler at the fixed step, the declared response) run against the analytic plane (discrete reference; the difference to the continuous-time solution is published, not gated) | max position error over the run | <= 1 % of the fall height | restitution set to 1 |
| PAR-4 image | CPU raster of the read-back pool (`--debug-particles-dump`, analytic disc alpha at pixel centres) composited in the engine's draw order | `e` over covered pixels minus a 1-pixel band and a depth-tie band (two particles of one depth slice), on fixtures with particle radii >= 32 px | p99 <= 1 % | particles composited in pool order when depth ordering is on |
| PAR-4b small particles | drawn-particle count of the budget fixture (radii of a few pixels have no ROI) | equal to the alive count after culling (exact) | one particle group skipped |
| PAR-6 fog on particles | the closed form from the exported fog buffers at the particle centres (FOG-1's method) | `e` over covered pixels minus a 1-pixel band and the depth-tie band | p99 <= 1 % (FOG-1's) | fog applied at the opaque depth instead of the particle's |
| PAR-7 soft fade | the analytic scene depth of the fixture's planes | PAR-4's metric | p99 <= 1 % (PAR-4's) | soft fade off |
| PAR-5 lighting | a particle sheet under a known sun and an open DDGI furnace (declared environment as escape radiance, walls of albedo 1 without emission, emitter inside the probe grid), against the declared isotropic model (sun irradiance × visibility / 4π + mean of six axis irradiances / π) | mean of `e` | <= 5 % | lit record forced to the unlit colour |

## Decals (F16.4)

| gate | reference | metric | threshold | negative control |
|---|---|---|---|---|
| DEC-1 decal = material | the same object with the decal's parameters as its material; both sides carry a decal (the reference side's decal is parked out of view) so both run `DECALS` pipelines; occlusion 1 | HDR in unlit (no lighting module), clustered DI and ReSTIR DI modes (each with GI, reflections, AO and denoise off, no local lights); guides and the `direct` signal in DDGI and RT-reflection modes (secondary hits do not see decals: declared, the HDR difference is published) | 0 px | decal applied after the guides |
| DEC-2 footprint | analytic projection of the box on planes, constant decal | albedo guide (`--capture-linear-signal guide-albedo`) inside the footprint minus a 1-pixel band | max abs <= 2^-10 | box scaled by 1.05 in the reference |
| DEC-3 outside | capture with the decal parked out of view | guides outside the footprint plus a 1-pixel band, every mode; HDR only in legacy mode (spatial reuse, denoisers and SSR legitimately change it elsewhere) | 0 ULP | none (identity) |
| DEC-4 normal | analytic normal of a constant tilted decal normal on a plane and on a sphere | angle between guide normal and reference | <= 0.2 degrees | blend with the projector direction instead of surface gradients (sphere must exceed) |
| DEC-5 texture | procedural textured decal, reference with the same trilinear rule and the per-pixel surface from the position capture | `e` inside the footprint, including ROI_edge (pixels within 2 px of a depth discontinuity) | p99 <= 2 % | emulated quad differences (`--debug-decals-corrupt quad-derivatives`) at the discontinuity (ROI_edge error must exceed the bound) |
| DEC-6 overflow | meshlet capture vs forced indexed overflow capture | constant decals: max abs on the albedo / roughness guides minus a 1-pixel footprint band; textured decals: mean abs (the F15 overflow rule); normals by angle | <= 2e-3; normals <= 0.2 degrees | decal hook removed from the overflow fragment |

Guide-reading decal gates (DEC-2..DEC-6 and the guide part of DEC-1) run in a
mode that creates the lighting producer (`--lighting clustered` or
`--lighting restir`); unlit and legacy modes have no guide surface.

## Forced Apple9

Forced-Apple9 evidence compares against a forced-Apple9 baseline captured on
main 06750122 with `--pipeline-sync` (ticket 01b), not against the native run,
wherever Apple9 changes presets (denoiser, ReSTIR, DDGI grid, fog).

Decal gates added in round 2 (before any measurement):

| gate | reference | metric | threshold | negative control |
|---|---|---|---|---|
| DEC-7 emission | the decal's emission colour over the parked-decal twin | HDR − HDR(twin) inside the footprint minus a 1-pixel band in the float32-HDR modes only (ReSTIR mode R, and the forced-overflow HDR pair in mode R; the unlit mode's RGBA16F target rounds at about 1e-3); `guide-emission` vs twin; with SSR the same difference | max abs <= 1e-5 (mode R, overflow in mode R), <= 1e-4 (with SSR); 0 ULP outside every footprint; `guide-emission` 0 ULP | `--debug-decals-corrupt emission-guide` (E2 must fail) |
| DEC-8 attachment slot | the parked-decal twin | `guide-albedo` on pixels of a foreign instance slot inside an attached decal's box | 0 ULP | `--debug-decals-corrupt attach` (about 870 pixels must change) |
| DEC-9 creation-order independence | captures of the same decals created in 7 orders | `guide-albedo` between any two | 0 ULP | `--debug-decals-corrupt order` (reversed tie order must differ in the overlap) |

## Temporal

F13.6 thresholds unchanged (`tools/f13_f14_check.py:28-29`): linear RMSE p95
<= 0.06, max <= 0.15, residual flicker mean <= 0.02, ghost fraction <= 0.25,
recovery <= 4 frames. Clips and controls: decision 04.

## Regression

Sponza D2, `tools/visual_check.sh` (8 benches, with each graph debug flag), the
F13/F14 corpus and `tools/f15_check.py` stay at 0 px and at their recorded
states; the only images allowed to change are the four corpus models with
blended materials (ClearCoatTest, DiffuseTransmissionTest,
IridescenceDielectricSpheres, IridescenceMetallicSpheres), as new baselines
decided by the owner (G1, 2026-11-19), and the images changed by the
inherited-defect fixes accepted under J2 (44a TransmissionTest RT-off CSM
shadow, 44c lit indexed-overflow captures with an environment).

## Measured for feasibility (spikes, not gates)

(appended from `docs/opt-log.md`, "F16 — Spike")
