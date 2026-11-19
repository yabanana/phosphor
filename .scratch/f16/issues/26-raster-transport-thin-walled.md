# 26: Raster transport, thin-walled (RAS-1, RAS-2)
Roadmap: F16.2   Blocked by: 01 — GPU lock, baselines, band tool; 04 — runner; 14 — `transparency_lit_fs` and `transparencyShade` call
`shadeSurface` in the fragment stage, with `TRANSPARENCY_FRAGMENT` (bit 3) set by 09b on Transparency pipelines; 24 — routed
transmissive instances are drawn by the Transparency pass, the pyramid is requested, and the rig `route-mixed` exists; 25 / 25b — the
reference, the rigs, the red keys and the measured residual of the declared terms   Blocks: 27, 43, 45
Status: ready (round 1 corrected)

Objective: a thin-walled transmissive surface on the raster transport shows `reflection + T_rgb * background` where the background is
one sample of the opaque colour pyramid at its own pixel with the roughness level of detail; RAS-1 holds on the thin rigs, RAS-2 holds
against both physical references on `ras-thin-smooth`, and the `shadeSurface` edit is provably absent from every pipeline without
`TRANSPARENCY_FRAGMENT`, the opaque overflow pipelines included.

Contracts touched:
- `shaders/material_shading.h:1279` (the declared environment term `(physicalGI ? environment : hemisphere(transDirection)) *
  transWeight` that `shadeSurface` adds when it owns the ambient specular): skipped when the pipeline's `(kTransparency &
  TRANSPARENCY_FRAGMENT) != 0u` (bit 3, directive N6; set only on Transparency-pass pipelines by ticket 09b; the opaque overflow
  pipelines carry bits 0–2 only). `ShadingResult` (`:53-72`) gains `float3 transmittedWeight`, written from `transWeight`
  (`:1187-1194`, `bsdfTransmissionEnvWeight`, `shaders/materials/bsdf.h:616-618`: `t (1 - metallic) diffuseWeight tint absorption`, where
  `diffuseWeight` already carries the multiple-scattering complement of `:1179-1181` with `--specular-ms on`). For a blended
  non-transmissive material `transWeight` is 0 and the edit changes nothing; every transmissive fragment of the Transparency pass is a
  raster-transport fragment (decision 07 routing), so bit 3 alone is the right key. Constant 28 is undefined on every pipeline of the
  existing scenes and carries bits 0–2 on the opaque overflow pipelines of scenes with blended or routed instances (tickets 13 / 24); in
  both cases the existing callers (`shaders/visibility_resolve.metal:183,507`, `shaders/forward_surface.inc:147,186,217`,
  `shaders/forward_plain.inc:68`) keep their code: proved by the identity and the forced-overflow check below. Everything else in
  `shadeSurface` stays: diffuse base scaled by `1 - t` (`:854`), reflective lobes, the thin BTDF of analytic lights behind the surface
  (`:1074-1080`), `msEnvironment` (`:1277`).
- NEW `src/renderer/raster_transport_math.h` (portable, shared C++/MSL): `rasterTransportLod(roughness, ior, width0, levels)` = step 3 of
  ticket 25, `rasterTransportLuminance(rgb)` (weights of `shaders/reflection_common.h:211`); doctests NEW `tests/test_raster_transport.cpp`
  (the S2 table of ticket 25).
- NEW `shaders/raster_transport.h`: `rasterTransportThin(pyramid, pixel, lod, levels)`: `lod == 0` → exact `read(pixel, 0)`; else one
  trilinear `sample` at the pixel centre (`constexpr sampler` linear / linear mip / clamp to edge). `bg0 = read(pixel, 0)` is always read.
- `shaders/transparency_shading.h` `transparencyShade` (ticket 14), for a fragment whose `value.lobes.features` has the transmission bit
  and `transmittedWeight != 0`: `t_l = rasterTransportLuminance(transmittedWeight)`; row colour `a * (value.color + transmittedWeight *
  bgR - t_l * bg0)`, row transmittance `1 - a * (1 - t_l)` (signed half-float colour, decision 07). With nothing transparent behind, the
  composite gives `(1 - a) * hdr + a * (value.color + transmittedWeight * bgR)` up to the half rounding of `bg0`; the composite clamps at 0
  (spec "Transparency composite", decision 07 item 5b; ticket 09a). `volumeThickness == 0` (`LobeParams`,
  `src/renderer/lobe_guide_pack.h:75-76`) is the thin-walled case of this ticket; a volume fragment keeps `bgR = bg0` until ticket 27.
  Thin-walled closed meshes refract on both faces (decision 07 item 5b): both faces are drawn (culling off, A2; ticket 19), each a row.
- Fragment `transparency_lit_fs` / `_vc` (`shaders/transparency.metal`, ticket 14), the one fragment of both the mesh stage
  `transparency_mesh` and the indexed vertex stage `transparency_vs` of ticket 09b (N7: one input layout): texture argument "Opaque colour
  pyramid"; level count and width from `GPUTransparencyParams::pyramidLevels` / `regionWidth` (ticket 02, offsets 112 / 72).
- Graph: the Transparency pass adds `read(pyramid, ShaderRead, StageFragment)` while the pyramid exists (a compute producer read at
  Fragment on the consumer side of a queue barrier: legal, `src/rendergraph/barrier_plan.cpp:65-75`). No new pass; graph key unchanged
  (presence is ticket 24's).
- Pipelines: the Transparency descriptors of ticket 14 with constant 28 = 10, 11, 14 or 15 (and their `_vc` forms): expected <= 8 new
  descriptors; targeted archive update `--constant 28`. `src/platform/metal/pipeline_cache.cpp:422-425` already lists the fragment
  (ticket 14).
- Fog (once ticket 17 is resolved): for a raster-transport fragment the row colour is `a * (R * T_f(0,d) + (1 - transmittedWeight) *
  I(0,d) + transmittedWeight * bgR - t_l * bg0)`, the exact single-layer result when the refraction offset is zero (derivation of decision
  05 with `T_rgb` in place of `1 - a`); this ticket supplies `transmittedWeight` to ticket 17's function.
- Report / support table: none new (ticket 24 attached `rasterTransport`).
- Consumers of the changed data: the Transparency composite (ticket 09a: row transmittance), the reactive rule of ticket 20 (`1 - prod T`;
  not exercised for raster glass, N10), tickets 27, 27b, 28, 29 (extend `bgR`).

Fixture: `ras-thin-smooth`, `ras-thin-rough` (ticket 25b, every number there: four 1.0 m panes at z = 0, emissive 2.0 / 1.0 checker at
z = -3, environment 0.5, no light, camera (0, 1, 4) → (0, 1, 0), fov_y 60 degrees, 1280×720, 8 frames, capture frame 7, seed 1, engine
arguments of 25b), `ras-budget-pane` / `@empty` (1920×1080), `route-mixed` (ticket 24) and `ras-thin-overlap` (added here: `ras-thin-smooth`
plus a copy of P1 at (-0.45, 1.45, -0.3), overlapping P1 and P0 on screen: two tinted rows on about 6 000 pixels).

F16 path matrix:
- meshlet: RAS-1 on `ras-thin-rough@model`, RAS-2 on `ras-thin-smooth@physics-*`.
- indexed overflow: `ras-thin-rough@overflow` (`--debug-meshlets 1 --debug-meshlets-corrupt count`): RAS-1 against the reference fed
  with that run's own `opaque` capture; the same thresholds must hold. M1 check (forced overflow, opaque side): `route-mixed --transmission
  auto` + the forcing, compared with `route-glass --transmission auto` + the forcing on the ROI of the three opaque-alpha F15 glass
  objects not covered by the blended pane: 0 ULP expected (their fragment code is identical: bit 3 is 0 and the edit is dead code); if
  the A/A pair of the two specialisations is not 0 ULP, the OVF-1 lit rule (mean abs <= 2e-3) decides and the difference is reported.
  Negative control `edit-on-bit1` (local patch, recorded, not committed): the edit keyed on `TRANSPARENCY_RASTER_TRANSPORT` instead —
  the F15 glass loses its transmitted environment term (about `0.5 · 0.9 · tint` of radiance) and the comparison must fail.
- forced Apple9: `ras-thin-rough@apple9` (`--force-family apple9 --pipeline-sync`): 0 ULP against the native capture (no
  preset-dependent pass on this rig, N2; no Apple10 feature in the path), `fallbackDraws == 0`.
- `--rt on/off`: gates at `--rt off`; `ras-thin-smooth@rt` (`--rt on --shadows rt --lighting restir --reflections rt --transmission
  raster`): RAS-1 thresholds against the reference fed with that run's `opaque` capture (the opaque image is then stochastic; the
  transparent term must stay a deterministic function of it).
- reconstruction: native = gates. MetalFX temporal: N/A — raster glass is not tested under MetalFX temporal (directive N10; declared).
  MetalFX denoised: N/A — `--transmission raster` refused there (A6).
- fog/atmosphere/clouds: `ras-thin-smooth@fog` (`--fog on`, homogeneous, ticket 17's FOG-1 arguments): the fog formula above against
  ticket 17's reference with `transmittedWeight`; runs when 17 is resolved (not a blocker of the objective). Atmosphere and clouds: the
  pyramid holds them (ticket 23); no aerial perspective on the fragment (declared, G4).
- mirrored instances: `ras-thin-smooth@mirrored` (pane P1 with scale (-1, 1, 1)): 0 px against the rig.
- runtime activation: ticket 24's `route-toggle` through ticket 22's script, re-run with this ticket's binary: deferred draws counted, no
  frame shows glass shaded by a fallback pipeline, `hitches 0`.
- partial render: N/A — no change to the imageblock or to the geometry volume (ticket 12's cap counts routed triangles).
- async-compute and graph-transients: `ras-thin-rough@async`, `@transients`: 0 ULP against the plain capture.
- scenes without the feature: identity block below; `pyramid_bytes == 0`.

Reference: RAS-1: `tools/f16_raster_reference.py render` (ticket 25), deterministic, fed with the `opaque` capture of the same frame;
models steps 1-3, 6, 8-10 with `--specular-ms on`. RAS-2: Mitsuba 3.9.1 through `tools/f15_transmission_reference.py render` (1024 spp,
pixel-centre rays, `gltf_thin`) and the F15 RT transport of the same rig (`--transmission rt --rt on --reflections rt --lighting-denoise
off --reflection-samples 8 --capture-linear-accumulate 112 --frames 128`); noise by the two-seed rule of 25b (below one third of the gate).
Independent validation: ticket 25's self-tests (S9: the tool's declared terms equal `declared_pixel`); the two physical references agree
with each other within the F15 gate before they judge (25b).

Gates (decision 12, verbatim; frozen):
- [ ] RAS-1 model — reference: independent Python implementation of the declared model applied to the engine's opaque capture and its
      own pyramid; metric: `e` over the glass mask minus a 2-pixel band; threshold: mean <= 0.5 %, p99 <= 2 % — negative control: level
      of detail forced to 0 on a rough fixture (`lod-zero` on `ras-thin-rough`; expected mean above 5 %: pane P1 at lod 4.95 averages
      cells of 2.0 and 1.0).
- [ ] RAS-2 physics, thin-walled smooth glass — reference: F15 RT transport (converged) and Mitsuba 3.9.1 on the exported snapshot;
      metric: `e` over the glass mask; threshold: mean <= 5 %, p95 <= 15 % (the F15 transmission bound) — negative control: tint removed
      (`transmission-not-tinted`; expected about 40 % on P1 and P3, whose tint has luminance 0.60 against 1 in the untinted reference).
Ticket-specific acceptance:
- [ ] `ras-thin-smooth@model` reported (mean, p99, max) next to the gated keys.
- [ ] doctest of `raster_transport_math.h` equals the S2 table of ticket 25.
- [ ] `ras-thin-overlap`: no negative pixel in the HDR capture (the composite clamp), the RAS-1 metric on the overlap pixels published
      (declared: the second row refracts only the opaque image, decision 07 item 6).
- [ ] the budget of decision 13 "Raster glass fixture (one pane, 50 % of the screen, with pyramid) <= 1.6 ms": GPU p50 of
      `ras-budget-pane` minus `@empty` at 1920×1080 in the rotation of `tools/f16_band.py` (arm extra arguments), measured here with legacy
      lighting and re-measured by ticket 45 in the full lighting configuration.
- [ ] published, not gated (the declared approximation): the F15 keys `transmission-thin-volume`, `transmission-thin-rough`,
      `transmission-roughness-ior`, `transmission-glass-behind-glass` run with `--transmission raster --rt off` against their Mitsuba
      references: per-object mean and p95 in the handoff.

Feasibility:
- RAS-1: the engine and the reference evaluate the same closed form on the same half-float pyramid. The reflection and weight terms are
  bounded ONLY by the residual 25b measures (`ras-thin-*@declared-residual`, directive N8; nothing else is cited, in particular not the
  thresholds of the F15 key `transmission-rtoff`); 25b's acceptance stops this ticket if that residual alone reaches the RAS-1 bounds.
  Added on top, each bounded here: float32 against double (1e-6); the sampler's fixed-point trilinear weights (at most 1/256 of the
  local contrast between two taps: 0.4 % of a 2.0 / 1.0 edge, on edge pixels only, a few per cent of the mask: inside p99, below 0.05 % on
  the mean); the half rounding of `bg0` (0.05 %); the fast module of the fragment against the exact module of the residual capture
  (reported by 25b's residual next to an exact-vs-fast A/B of the same capture, `--debug-material-module fast`).
- RAS-2 is exact by construction only under these conditions, all met by `ras-thin-smooth`: thickness 0 (no bend: the sample is the
  fragment's own pixel); roughness at the floor (level of detail 0 through the remap); one flat double-sided surface per pixel (one
  crossing); an emissive backdrop that covers every ray through the glass; the pane's mirror directions see only the constant
  environment; no analytic light, no fog, AO off. Residual model difference: `max(1 - E - C_ms, 0)` at roughness 0.04 against the Schlick
  `1 - F(N.V)` of both references (below 1 % for incidence under 25 degrees, printed by the runner) and the backdrop bias of 25b (1–2 %).
- RAS-2 would fail by construction, and is therefore not asked, for: curved or closed thin-walled meshes beyond one crossing; any
  thickness (one refraction instead of two); tinted glass behind tinted glass (the signed term leaves `(T_f - t_f)(1 - T_b) * bg` of
  error); a backdrop lit through the glass; rough thin glass (a pyramid blur is not the GGX lobe); an analytic light behind the pane
  (ticket 15: the lite shadow ray meets the pane itself, `shaders/rt_intersections.metal:184-188`).

Identity: 0 px (8 bit) on `tools/visual_check.sh`, the F13/F14 corpus and every `tools/f15_check.py` state; 0 ULP on the five captures of
`tools/f16_exact.sh` (ticket 01) and on the three F15 transmission captures of ticket 24 — the proof that the edit of `shadeSurface` is
absent from pipelines without constant 28; the M1 forced-overflow check above for pipelines with bits 0–2. Resolve module: exact for the
opaque side of the rigs (material features), both modules for the identity runs; the transparent fragments run the fast module.
Determinism: bit-reproducible with `--rt off`; with RT on, a deterministic function of the stochastic opaque image (same seed, same image).
Cost: estimate per full-screen-equivalent of thin glass at 1080p: lit layer of ticket 14 (0.15–0.55 ms) + one trilinear tap + one read
(about 0.05 ms) + pyramid 0.15–0.30 ms; budget <= 1.6 ms on `ras-budget-pane` (decision 13). D2 band required (`shadeSurface` is
Sponza's shading code): `tools/f16_band.py` at its default (owner H1: 5-replica paired rotation, median of the per-replica GPU p95 deltas
<= 0.10 ms against main 06750122, absolute <= 16.67 ms, quiet gate). No GPU struct or payload growth; `ShadingResult` (shader-internal)
gains 12 bytes.

Commands (GPU lock `python3 tools/gpu_lock.py`; every capture `--pipeline-sync`, report `fallbackDraws == 0`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (CPU, 5 min);
  `cmake --build build/linux --target metal_syntax_check`.
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py --run --expect green
  --only ras-thin-rough@model --only ras-thin-smooth@model --only ras-thin-smooth@physics-rt --only ras-thin-smooth@physics-mitsuba --out
  build/f16-check` (4 raster captures and 2 RT accumulations: about 3 min GPU; Mitsuba cached from 25b), then the variants `@overflow
  @apple9 @rt @mirrored @async @transients` and `ras-thin-overlap`.
- M1: `uv run ... python -I tools/f16_check.py --run --only route-mixed@overflow --only route-glass@overflow --out build/f16/t26` and
  the ROI comparison (`--evaluate`); the control patch once, recorded.
- `uv run ... python -I tools/f15_check.py --run --expect green --only transmission-rtoff --only transmission-factor-tint --only
  transmission-glass-behind-glass --out build/f15-material-f16-26` and `cmp` with the baseline captures; the whole transmission group once
  before closing (about 40 min).
- `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t26` (2 min); `python3 tools/gpu_lock.py
  tools/visual_check.sh build/release build/reference-f16-base` (plain, async-compute, graph-transients); `tools/archive_check.sh`,
  `tools/hitch_check.sh`, `tools/variant_check.sh build/release`.
- `python3 -I tools/f16_band.py run --out build/f16-band/t26 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor` (quiet
  window, AC power, display on). Battery pacing `tools/battery_pause.py --rest 120 --low 40 --high 60`.

Timebox and fallback: 1 day. If the edit of `shadeSurface` cannot be made invisible to the other pipelines (any 0 ULP proof fails),
fallback fixed now: `shadeSurface` is left untouched, the fragment calls it and subtracts `environment * transWeight` after recomputing
`transWeight` in `transparency_shading.h` from the same helpers (`bsdfSpecEnvIrid`, `bsdfTransmissionEnvWeight`, the ms complement); a
doctest pins both evaluations. If the sampler's level-of-detail precision breaks RAS-1, fallback: two bilinear taps (floor and ceil level)
mixed in the shader.

Out of this ticket: exit point, absorption and volume materials (27); foreground test and off-screen fallback (27b); liquids (28);
dispersion (29); sun visibility, DDGI and fog on the fragment (15, 16, 17); drawing both faces and cull rules (19); reactive mask and clips
(20); corpus transport matrix (43); final budgets (45).

Effect on existing checks: the only shared code changed is `shadeSurface`, behind bit 3 of constant 28. Scenes of `tools/visual_check.sh`,
the F13/F14 corpus, `tools/f15_check.py` (default `--transmission auto`) and Sponza D2 never define the constant: descriptors
byte-identical (`archive_check` "full" without a miss), 0 px, pyramid and Transparency pass absent (report), D2 inside the band.

## Round 1 changes
M1 / N6 (edit keyed on `TRANSPARENCY_FRAGMENT`, bit 3; forced-overflow check of the F15 glass of `route-mixed` with the `edit-on-bit1`
control), M2 / N10 (no MetalFX-temporal test of raster glass), M4 / N8 (feasibility cites only 25b's measured residual; the reference
models the ms complement), M10 / A1 (band at the tool's default, H1 wording), N7 (one fragment for `transparency_mesh` and
`transparency_vs`), N17 (01, 04 added); the two former proposals (closed thin-walled meshes, composite clamp) are now in decision 07
item 5b and the spec: applied, with the `ras-thin-overlap` acceptance item.
