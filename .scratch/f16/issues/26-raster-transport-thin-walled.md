# 26: Raster transport, thin-walled (RAS-1, RAS-2)
Roadmap: F16.2   Blocked by: 14 — `transparency_lit_fs` and `transparencyShade` call `shadeSurface` in the
fragment stage; 24 — routed transmissive instances are drawn by the Transparency pass and the pyramid is
requested; 25 / 25b — the reference, the rigs and the red keys   Blocks: 27, 43, 45
Status: ready — written 2026-11-18, nothing built or run

Objective: a thin-walled transmissive surface on the raster transport shows `reflection + T_rgb * background`
where the background is one sample of the opaque colour pyramid at its own pixel with the roughness level of
detail; RAS-1 holds on the thin rigs and RAS-2 holds against both physical references on `ras-thin-smooth`.

Contracts touched:
- `shaders/material_shading.h:1279` (the declared environment term `environment * transWeight` that
  `shadeSurface` adds when it owns the ambient specular): skipped when the pipeline's
  `(kTransparency & TRANSPARENCY_RASTER_TRANSPORT) != 0u`; `ShadingResult` (`:53-72`) gains
  `float3 transmittedWeight`, written from `transWeight` (`:1187-1191`, `bsdfTransmissionEnvWeight`,
  `shaders/materials/bsdf.h:616-618`: `t (1 - metallic)(1 - max E) tint absorption`). Constant 28 is undefined
  on every other pipeline, so the existing callers (`shaders/visibility_resolve.metal:183,507`,
  `shaders/forward_surface.inc:147,186,217`, `shaders/forward_plain.inc:68`) keep their code: proved by the
  identity below. Everything else in `shadeSurface` stays: diffuse base scaled by `1 - t` (`:854`), reflective
  lobes, the thin BTDF of analytic lights behind the surface (`:1074-1080`).
- NEW `src/renderer/raster_transport_math.h` (portable, shared C++/MSL): `rasterTransportLod(roughness, ior,
  width0, levels)` = step 3 of ticket 25, `rasterTransportLuminance(rgb)` (weights of
  `shaders/reflection_common.h:211`); doctests NEW `tests/test_raster_transport.cpp` (the S2 table of ticket 25).
- NEW `shaders/raster_transport.h`: `rasterTransportThin(pyramid, pixel, lod, levels)`: `lod == 0` -> exact
  `read(pixel, 0)`; else one trilinear `sample` at the pixel centre (`constexpr sampler` linear / linear mip /
  clamp to edge). `bg0 = read(pixel, 0)` is always read.
- `shaders/transparency_shading.h` `transparencyShade` (ticket 14), for a fragment whose
  `value.lobes.features` has the transmission bit and `transmittedWeight != 0`: `t_l =
  rasterTransportLuminance(transmittedWeight)`; row colour `a * (value.color + transmittedWeight * bgR - t_l *
  bg0)`, row transmittance `1 - a * (1 - t_l)` (signed half-float colour, decision 07). With nothing
  transparent behind, the composite gives `(1 - a) * hdr + a * (value.color + transmittedWeight * bgR)` up to the
  half rounding of `bg0`. `volumeThickness == 0` (`LobeParams`, `src/renderer/lobe_guide_pack.h:75-76`) is the
  thin-walled case of this ticket; a volume fragment keeps `bgR = bg0` until ticket 27.
- Fragments `transparency_lit_fs` / `_vc` (`shaders/transparency.metal`, ticket 14) and the indexed entry of
  ticket 13: texture argument "Opaque colour pyramid"; level count and width from
  `GPUTransparencyParams::pyramidLevels` / `regionWidth` (ticket 02, offsets 112 / 72).
- Graph: the Transparency pass adds `read(pyramid, ShaderRead, StageFragment)` while the pyramid exists (a
  compute producer read at Fragment on the consumer side of a queue barrier: legal, F2.3 rule in
  `src/rendergraph/barrier_plan.h:9-85`). No new pass; graph key unchanged (presence is ticket 24's).
- Pipelines: the Transparency descriptors of ticket 14 with constant 28 = 2, 3, 6 or 7 (and their `_vc` and
  exact-module forms): expected <= 8 new descriptors; targeted archive update `--constant 28`.
  `src/platform/metal/pipeline_cache.cpp:422-425` already lists the fragment (ticket 14).
- Fog (once ticket 17 is resolved): for a raster-transport fragment the row colour is
  `a * (R * T_f(0,d) + (1 - transmittedWeight) * I(0,d) + transmittedWeight * bgR - t_l * bg0)`, the exact
  single-layer result when the refraction offset is zero (derivation of decision 05 with `T_rgb` in place of
  `1 - a`); this ticket supplies `transmittedWeight` to ticket 17's function.
- Report / support table: none new (ticket 24 attached `rasterTransport`).
- Consumers of the changed data: the Transparency composite (ticket 09: row transmittance), the reactive
  rule of ticket 20 (`1 - prod T`), tickets 27, 27b, 28, 29 (extend `bgR`).

Fixture: `ras-thin-smooth`, `ras-thin-rough` (ticket 25b, every number there: four 1.0 m panes at z = 0,
emissive 2.0 / 1.0 checker at z = -3, environment 0.5, no light, camera (0, 1, 4) -> (0, 1, 0), fov_y 60
degrees, 1280x720, 8 frames, seed 1) and `ras-budget-pane` / `@empty` (1920x1080).

F16 path matrix:
- meshlet: RAS-1 on `ras-thin-rough@model`, RAS-2 on `ras-thin-smooth@physics-*`.
- indexed overflow: `ras-thin-rough@overflow` (`--debug-meshlets 1 --debug-meshlets-corrupt count`): RAS-1
  against the reference fed with that run's own `opaque` capture; the same thresholds must hold.
- forced Apple9: `ras-thin-rough@apple9` (`--force-family apple9 --pipeline-sync`): 0 ULP against the native
  capture (no Apple10 feature in the path), `fallbackDraws == 0`.
- --rt on/off: gates at `--rt off`; `ras-thin-smooth@rt` (`--rt on --shadows rt --lighting restir --reflections
  rt --transmission raster`): RAS-1 thresholds against the reference fed with that run's `opaque` capture
  (the opaque image is then stochastic; the transparent term must stay a deterministic function of it).
- reconstruction: native = gates. MetalFX temporal (unlit path): `ras-thin-rough` with `--upscaler temporal`:
  RAS-1 thresholds on the pre-upscale capture; reactive mask per ticket 20 (`min(1 - t_l, 0.9)` on glass
  pixels, read from `--capture-linear-signal reactive`). MetalFX denoised: N/A + reason: ticket 21.
- fog/atmosphere/clouds: `ras-thin-smooth@fog` (`--fog on`, homogeneous): the fog formula above against
  ticket 17's reference with `transmittedWeight`; runs when 17 is resolved (not a blocker of the objective).
  Atmosphere and clouds: the pyramid holds them (ticket 23); no aerial perspective on the fragment (declared).
- mirrored instances: `ras-thin-smooth@mirrored` (pane P1 with scale (-1, 1, 1)): 0 px against the rig.
- runtime activation: hitch test of ticket 22 switching to `ras-thin-smooth`: deferred draws counted, no
  frame shows glass shaded by a fallback pipeline, `hitches 0`.
- partial render: N/A — no change to the imageblock or to the geometry volume (ticket 12).
- async-compute and graph-transients: `ras-thin-rough` with each flag: 0 ULP against the plain capture.
- scenes without the feature: identity block below; `pyramid_bytes == 0`.

Reference: RAS-1: `tools/f16_raster_reference.py render` (ticket 25), deterministic, fed with the `opaque`
capture of the same frame; models steps 1-3, 6, 8-10. RAS-2: Mitsuba 3.9.1 through
`tools/f15_transmission_reference.py render` (1024 spp, pixel-centre rays, `gltf_thin`) and the F15 RT
transport of the same rig (`--transmission rt --rt on --reflections rt --lighting-denoise off
--reflection-samples 8 --capture-linear-accumulate 112 --frames 128`); noise by the two-seed rule of 25b
(below one third of the gate). Independent validation: ticket 25's self-tests; the two physical references
agree with each other within the F15 gate before they judge (25b).

Gates (decision 12, verbatim; frozen):
- [ ] RAS-1 model — independent Python implementation of the declared model applied to the engine's opaque
      capture and its own pyramid; `e` over the glass mask minus a 2-pixel band; mean <= 0.5 %, p99 <= 2 % —
      negative control: level of detail forced to 0 on a rough fixture (`lod-zero` on `ras-thin-rough`;
      expected mean above 5 %: pane P1 at lod 4.95 averages cells of 2.0 and 1.0).
- [ ] RAS-2 physics, thin-walled smooth glass — F15 RT transport (converged) and Mitsuba 3.9.1 on the
      exported snapshot; `e` over the glass mask; mean <= 5 %, p95 <= 15 % (the F15 transmission bound) —
      negative control: tint removed (`transmission-not-tinted`; expected about 40 % on P1 and P3, whose tint
      has luminance 0.60 against 1 in the untinted reference).
Ticket-specific acceptance:
- [ ] `ras-thin-smooth@model` reported (mean, p99, max) next to the gated keys.
- [ ] doctest of `raster_transport_math.h` equals the S2 table of ticket 25.
- [ ] the budget of decision 13 "Raster glass fixture (one pane, 50 % of the screen, with pyramid) <= 1.6 ms":
      GPU p50 of `ras-budget-pane` minus `@empty` at 1920x1080, measured here with legacy lighting and
      re-measured by ticket 45 in the full lighting configuration.
- [ ] published, not gated (the declared approximation): the F15 keys `transmission-thin-volume`,
      `transmission-thin-rough`, `transmission-roughness-ior`, `transmission-glass-behind-glass` run with
      `--transmission raster --rt off` against their Mitsuba references: per-object mean and p95 in the handoff.

Feasibility:
- RAS-1: the engine and the reference evaluate the same closed form on the same half-float pyramid; expected
  differences: float32 against double (1e-6), the sampler's fixed-point trilinear weights (bounded by 1/256
  of the local contrast between two taps: 0.4 % of a 2.0 / 1.0 edge, on edge pixels only), the half rounding of
  `bg0` (0.05 %). The reflection term is the F15 declared model, which the F15 key `transmission-rtoff` already
  holds at mean 0.5 % / p99 1 % (`tools/f15_check.py:225-226`).
- RAS-2 is exact by construction only under these conditions, all met by `ras-thin-smooth`: thickness 0 (no
  bend: the sample is the fragment's own pixel); roughness at the floor (level of detail 0 through the remap);
  one flat double-sided surface per pixel (one crossing); an emissive backdrop that covers every ray through
  the glass (nothing behind the glass is lit through it, no background pixel is seen through it); the pane's
  mirror directions see only the constant environment; no analytic light, no fog, AO off. Residual model
  difference: `1 - max E` at roughness 0.04 against the Schlick `1 - F(N.V)` of both references (below 1 % for
  incidence under 25 degrees, printed by the runner) and the backdrop bias of 25b (1-2 %).
- RAS-2 would fail by construction, and is therefore not asked, for: curved or closed thin-walled meshes
  (a single-sided thin sphere draws one of its two surfaces: one tint and one Fresnel pass instead of two);
  any thickness (one refraction instead of two, no lens inversion); tinted glass behind tinted glass (each
  row refracts the opaque image only; the signed term leaves `(T_f - t_f)(1 - T_b) * bg` of error, negative
  for saturated tints); a backdrop lit through the glass (the path-traced reference has no light sampling
  through a dielectric and the engine's ambient reaching the backdrop is not attenuated by the pane); rough
  thin glass (a pyramid blur is not the GGX lobe); an analytic light behind the pane (ticket 15: the lite
  shadow ray meets the pane itself, `shaders/rt_intersections.metal:184-188`).

Identity: 0 px (8 bit) on `tools/visual_check.sh`, the F13/F14 corpus and every `tools/f15_check.py` state;
0 ULP on the five captures of `tools/f16_exact.sh` (ticket 01) and on the three F15 transmission captures of
ticket 24 — the proof that the edit of `shadeSurface` is absent from pipelines without constant 28. Resolve
module: exact for the rigs (material features), both modules for the identity runs.
Determinism: bit-reproducible with `--rt off`; with RT on, a deterministic function of the stochastic opaque
image (same seed, same image).
Cost: estimate per full-screen-equivalent of thin glass at 1080p: lit layer of ticket 14 (0.15-0.55 ms) + one
trilinear tap + one read (about 0.05 ms) + pyramid 0.15-0.30 ms; budget <= 1.6 ms on `ras-budget-pane`
(decision 13). D2 band A/B/A required (`shadeSurface` is Sponza's shading code): median of three GPU p95
deltas <= 0.10 ms. No GPU struct or payload growth; `ShadingResult` (shader-internal) gains 12 bytes.

Commands (GPU lock `/tmp/phosphor-gpu-verification.lock`; every capture `--pipeline-sync`, report
`fallbackDraws == 0`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (CPU, 5 min);
  `cmake --build build/linux --target metal_syntax_check`.
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py --run
  --expect green --only ras-thin-rough@model --only ras-thin-smooth@model --only ras-thin-smooth@physics-rt
  --only ras-thin-smooth@physics-mitsuba --out build/f16-check` (4 raster captures and 2 RT accumulations:
  about 3 min GPU; Mitsuba cached from 25b), then the variants `@overflow @apple9 @rt @mirrored`.
- `uv run ... python -I tools/f15_check.py --run --expect green --only transmission-rtoff --only
  transmission-factor-tint --only transmission-glass-behind-glass --out build/f15-material-f16-26` and `cmp`
  with the baseline captures; the whole transmission group once before closing (about 40 min).
- `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t26` (2 min);
  `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (plain, async-compute,
  graph-transients); `tools/archive_check.sh`, `tools/hitch_check.sh`, `tools/variant_check.sh build/release`.
- `python3 -I tools/f16_band.py run --out build/f16-band/t26 --arm base=build/f16-base/phosphor --arm
  new=build/release/phosphor` (12 min, quiet window, AC power, display on).

Timebox and fallback: 1 day. If the edit of `shadeSurface` cannot be made invisible to the other pipelines
(any of the 0 ULP proofs fails), fallback fixed now: `shadeSurface` is left untouched, the fragment calls it
with the environment zeroed for the transmitted term only by recomputing `transWeight` in
`transparency_shading.h` from the same helpers (`bsdfSpecEnvIrid`, `bsdfTransmissionEnvWeight`) and subtracting
`environment * transWeight`; a doctest pins both evaluations. If the sampler's level-of-detail precision
breaks RAS-1, fallback: two bilinear taps (floor and ceil level) mixed in the shader.

Out of this ticket: exit point, absorption and volume materials (27); foreground test and off-screen fallback
(27b); liquids (28); dispersion (29); sun visibility, DDGI and fog on the fragment (15, 16, 17); drawing both
faces of thin-walled closed meshes and cull classes (19); reactive mask and clips (20); MetalFX denoised (21);
corpus transport matrix (43); final budgets (45).

Effect on existing checks: the only shared code changed is `shadeSurface`, behind constant 28. Scenes of
`tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py` (default `--transmission auto`) and Sponza D2
never define it: descriptors byte-identical (`archive_check` "full" without a miss), 0 px, pyramid and
Transparency pass absent (report), D2 inside the band.

## Proposed additions (for the planner)
- A declared rule (or a measurement gate) for closed thin-walled meshes on the raster transport: draw both
  faces (two rows, exact for untinted glass) or the visible face only; neither is in decision 07.
- Non-negativity of the composite: with two tinted raster-transport rows on one pixel the signed term can
  drive a channel below zero; proposed `max(result, 0)` in the Transparency composite (ticket 09) and one
  acceptance item on a two-pane tinted rig ("no negative pixel; error published").
