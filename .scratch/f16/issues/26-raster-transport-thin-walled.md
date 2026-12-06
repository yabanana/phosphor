# 26: Raster transport, thin-walled, and blended glass coverage (RAS-1, RAS-2)
Roadmap: F16.2   Blocked by: 01a — GPU lock, band tool, `tools/f16_exact.sh`; 01b — baselines (`build/reference-f16-base`, `build/f16-base/phosphor`); 02 — `GPUTransparencyParams::pyramidLevels` (offset 112) and `regionWidth` (72) this ticket writes / reads, the slot `TF_TEX_PYRAMID` (texture 7) it binds and the bits `TRANSPARENCY_RASTER_TRANSPORT` / `TRANSPARENCY_FRAGMENT` its edit keys on (review m7); 03 — the `rasterTransport` support ids this ticket first verifies and the report field `transparency.deferred_draws` it fills for pyramid deferrals (review m7); 04 — runner and `tools/f16_activation_check.sh`; 14a — `transparency_lit_fs` and the row helper
`transparencyRow` of `shaders/transparency_shading.h` call `shadeSurface` in the fragment stage with `TRANSPARENCY_FRAGMENT` (bit 3,
set by 09b on Transparency pipelines) and the frozen signature `TRANSPARENCY_FRAGMENT_ARGS` (which declares `TF_TEX_PYRAMID`); 23 —
`OpaquePyramid::levels()` / `present()` (this ticket copies the level count into `GPUTransparencyParams::pyramidLevels`); 24 — routed
transmissive instances are drawn by the Transparency pass, the pyramid is requested, the rigs `route-glass` / `route-mixed` exist;
25 / 25b — the reference (coverage term included), the thin rigs, the BLEND rig, the red keys and the measured residual of the declared
terms   Blocks: 26b, 27, 43, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device before the final battery (merges: 53531b4d, 26a1 877bc580, 26c 3373bc19; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): RAS-1 8/8 keys (10/10 controls fail), RAS-2 2/2 (2/2), 26/26 keys; 18.26.b1-b3 / i1, 18.26a1.26A1-RAS-GREEN / 26A1-OVERFLOW-M1, 22.26a1.c2 (+ .api), 22.26c.c5 PASS and row 17 17.26c.c1-c3 PASS (attempt 5, carried); 18.26.i2 (pre-26 marker memory comparison) FAIL (pre-F3 marker class), manual 17.26c.c4 NOT MET (26c.c1 covers 21 285 px, the pre-26c control covers 0 px: void), patch-control items 26.26.d2 / 26.26a1.d not run; PARTIAL: 17.26c.c4 control void, 18.26.i2 identity not demonstrated. Planning status before writing: ready (round 3 corrected). Split (directive S14, review m12): this ticket keeps the `shadeSurface` edit, the math and shader headers,
the serving rule, the RAS-1 / RAS-2 gates with their matrix variants, the identity proofs (incl. M1) and the D2 band — about one agent-day
(one shared-code edit behind bit 3, two small headers, keys that 25b already wrote red); 26b takes the raster-glass orbit clip (directive
S11), the `@fog` measurement (directive S12), the decision-13 budget run and the published F15 raster runs.

Objective: a thin-walled transmissive surface on the raster transport shows `reflection + T_rgb * background` where the background is
one sample of the opaque colour pyramid at its own pixel with the roughness level of detail, and a BLEND transmissive surface shows that
term with its alpha as coverage (`(1 − a)·opaque + a·(R + T_rgb·bg)`, directive R16); RAS-1 holds on the thin rigs and on the blended
glass rig, RAS-2 holds against both physical references on `ras-thin-smooth`, and the `shadeSurface` edit is provably absent from every
pipeline without `TRANSPARENCY_FRAGMENT`, the opaque overflow pipelines included.

Contracts touched:
- `shaders/material_shading.h:1279` (the declared environment term `(physicalGI ? environment : hemisphere(transDirection)) *
  transWeight` that `shadeSurface` adds when it owns the ambient specular): skipped when the pipeline's `(kTransparency &
  TRANSPARENCY_FRAGMENT) != 0u` (bit 3, directive N6; set only on Transparency-pass pipelines by ticket 09b; the opaque overflow
  pipelines carry bits 0–2 only). `ShadingResult` (`:53-72`) gains `float3 transmittedWeight`, written from `transWeight`
  (`:1187-1194`, `bsdfTransmissionEnvWeight`, `shaders/materials/bsdf.h:616-618`: `t (1 - metallic) diffuseWeight tint absorption`, where
  `diffuseWeight` already carries the multiple-scattering complement of `:1179-1181` with `--specular-ms on`). For a blended
  non-transmissive material `transWeight` is 0 and the edit changes nothing; every transmissive fragment of the Transparency pass is a
  raster-transport fragment (decision 07 routing), so bit 3 alone is the right key. Constant 28 is undefined on every pipeline of the
  existing scenes and carries bits 0–2 on the opaque overflow pipelines of scenes with blended or routed instances (tickets 13a / 24); in
  both cases the existing callers (`shaders/visibility_resolve.metal:183,507`, `shaders/forward_surface.inc:147,186,217`,
  `shaders/forward_plain.inc:68`) keep their code: proved by the identity and the forced-overflow check below. Everything else in
  `shadeSurface` stays: diffuse base scaled by `1 - t` (`:854`), reflective lobes, the thin BTDF of analytic lights behind the surface
  (`:1074-1080`), `msEnvironment` (`:1277`).
- NEW `src/renderer/raster_transport_math.h` (portable, shared C++/MSL): `rasterTransportLod(roughness, ior, width0, levels)` = step 3 of
  ticket 25, `rasterTransportLuminance(rgb)` (weights of `shaders/reflection_common.h:211`), `rasterTransportRow(color, transmittedWeight,
  bgR, bg0, a)` → (premultiplied colour, transmittance) below; doctests NEW `tests/test_raster_transport.cpp` (the S2 table of ticket 25,
  and the coverage row against ticket 25's S11 closed form for a = 1, 0.5, 0).
- NEW `shaders/raster_transport.h`: `rasterTransportThin(pyramid, pixel, lod, levels)`: `lod == 0` → exact `read(pixel, 0)`; else one
  trilinear `sample` at the pixel centre (`constexpr sampler` linear / linear mip / clamp to edge). `bg0 = read(pixel, 0)` is always read.
- `shaders/transparency_shading.h` (14a's header), the raster branch of `transparencyRow` for a fragment whose `value.lobes.features` has
  the transmission bit and `transmittedWeight != 0`: `t_l = rasterTransportLuminance(transmittedWeight)`; `a = saturate(value.alpha)`
  (14a: base alpha × texture alpha × COLOR_0 alpha; 1 for alphaMode OPAQUE / MASK materials routed by `--transmission raster`, alpha as
  coverage for BLEND, decision 07 / R16); row colour `a * (value.color + transmittedWeight * bgR - t_l * bg0)`, row transmittance `1 - a *
  (1 - t_l)` (signed half-float colour, decision 07). With nothing transparent behind, the composite gives `(1 - a) * hdr + a *
  (value.color + transmittedWeight * bgR)` up to the half rounding of `bg0`; the composite clamps at 0 (spec "Transparency composite",
  decision 07 item 5b; ticket 09a). A fragment without the volume feature (`!lobeHas(value.lobes.features, MATERIAL_FEATURE_VOLUME)`,
  `src/renderer/lobe_guide_pack.h:169`, `src/renderer/gpu_types.h:90`) is the thin-walled case of this ticket; a volume fragment keeps
  `bgR = bg0` until ticket 27. Thin-walled closed meshes refract on both faces (decision 07 item 5b): both faces are drawn (culling off,
  A2; ticket 19), each a row.
- Fragment `transparency_lit_fs` (`shaders/transparency.metal`, ticket 14a; its `_vc` form comes with 14b when a scene has COLOR_0 — no
  rig of this ticket has COLOR_0, so 14b is not a dependency), the one fragment of both the mesh stage `transparency_mesh` and the indexed
  vertex stage `transparency_vs` of ticket 09b (N7: one input layout): texture `TF_TEX_PYRAMID` (texture 7 of ticket 02's tables); level
  count and width from `GPUTransparencyParams::pyramidLevels` / `regionWidth` (ticket 02, offsets 112 / 72).
- `TransparencyPasses` parameter upload (09a's module): `pyramidLevels = opaquePyramid.present() ? opaquePyramid.levels() : 0` (glass
  review m4: the fill moves here from 23).
- Serving rule with the pyramid (directive R20): a draw whose pipeline needs the pyramid (constant 28 with bit 1) is encoded only while
  the pyramid pass is present (23: both pipelines final); otherwise it is skipped and counted in `transparency.deferred_draws` (03), like
  a non-final pipeline (22's rule), so no frame samples a missing pyramid. Blended non-transmissive draws are not affected.
- Graph: the Transparency pass adds `read(pyramid, ShaderRead, StageFragment)` while the pyramid is present (a compute producer read at
  Fragment on the consumer side of a queue barrier: legal, `src/rendergraph/barrier_plan.cpp:65-75`). No new pass; graph key unchanged
  (presence is 23's and 24's).
- Pipelines: the Transparency descriptors of ticket 14a with constant 28 = 10, 11, 14 or 15: expected <= 8 new descriptors; targeted
  archive update `--constant 28`. `src/platform/metal/pipeline_cache.cpp:422-425` already lists the fragment (ticket 14a).
- Fog: ticket 17's `transparencyFog(half3 C, float a, float transmittedWeight, float4 fog)` (17: returns `a · (C · T + (1 −
  transmittedWeight) · I)`, glass review m6) is called by the raster branch with `C = value.color` and the SCALAR `t_l` as
  `transmittedWeight`, and the refraction terms are added outside it: row colour `transparencyFog(value.color, a, t_l, fog) + a *
  (transmittedWeight * bgR - t_l * bg0)`. Derivation (decision 05 with the per-channel transmittance `T_rgb` in place of `1 − a`): the
  exact single-layer result at zero refraction offset is `T_rgb · bg_fogged + R · T + (1 − T_rgb) · I`; the scalar `(1 − t_l) · I` replaces
  `(1 − T_rgb) · I` (exact for neutral tint; declared within support id
  `refraction_samples_fogged_opaque_image_layer_adds_own_in_scatter`). The fog row code needs 17's bindings; it is written by whichever of
  17 and 26 lands second (directive R5: no edge). Directive S12: raster glass under fog is measured and reported, NOT gated (no reference
  models a raster row with fog: a `--fog on` run creates the atmosphere module, `src/app/engine.cpp:370-371`, which inserts the physical
  sun, `:1516-1520`, and owns the declared environment, `:96`, while ticket 25's tool refuses fog and analytic lights); the report-only key
  `ras-thin-smooth@fog` is ticket 26b's.
- Report: none new. Support table: ids of 03's `rasterTransport` entry verified by this ticket: `one_pyramid_sample_roughness_lod`,
  `no_transparents_in_the_refraction`, `scalar_transmittance_for_what_is_behind`,
  `refraction_samples_fogged_opaque_image_layer_adds_own_in_scatter`, `thin_walled_closed_meshes_refract_on_both_faces`,
  `composite_clamped_at_zero`, `blend_alpha_is_coverage_on_raster_transport` (R16); the per-material attachment is 24's.
- Consumers of the changed data: the Transparency composite (ticket 09a: row transmittance), the reactive rule of ticket 20a (`1 - prod
  T`; not exercised for raster glass, N10), tickets 27, 27b, 28, 29 (extend `bgR`).

Fixture: `ras-thin-smooth`, `ras-thin-rough`, `ras-blended-pane` (ticket 25b, every number there: 1.0 m panes at z = 0, emissive
2.0 / 1.0 checker at z = -3, environment 0.5, no light, camera (0, 1, 4) → (0, 1, 0), fov_y 60 degrees, 1280×720, 8 frames, capture frame
7, seed 1, 25b's common engine arguments: `--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise
custom --specular-ms on --post --upscaler native --transmission raster --pipeline-sync`, `--transmission auto` for the BLEND rig),
`ras-budget-pane` / `ras-budget-pane/bg=1` (1920×1080), `route-glass` / `route-mixed` (ticket 24) and `ras-thin-overlap` (added here:
`ras-thin-smooth` plus a copy of P1 at (-0.45, 1.45, -0.3), overlapping P1 and P0 on screen: two tinted rows on about 6 000 pixels).

F16 path matrix:
- meshlet: RAS-1 on `ras-thin-rough@model` and `ras-blended-pane@model`, RAS-2 on `ras-thin-smooth@physics-*`.
- indexed overflow: `ras-thin-rough@overflow` and `ras-blended-pane@overflow` (04's `--variant overflow` switch = `--debug-meshlets 1
  --debug-meshlets-corrupt count`; directive S5: the switch itself waits for nothing): RAS-1 against the reference fed with that run's own
  `opaque` capture; these keys need 13b's indexed TRANSPARENT draw (without it the routed glass is not drawn in an overflow frame) and are
  run by whichever of 13b and 26 lands second (R5; `pending: "13b"` until then). M1 check (forced overflow, opaque side; needs 13a only, which
  24 already requires): `route-mixed --transmission auto` + the forcing, compared with `route-glass --transmission auto` + the forcing on
  the ROI of the three opaque-alpha F15 glass objects not covered by the blended pane: 0 ULP expected (their fragment code is identical:
  bit 3 is 0 and the edit is dead code); if the A/A pair of the two specialisations is not 0 ULP, the OVF-1 lit rule (mean abs <= 2e-3)
  decides and the difference is reported. Negative control `edit-on-bit1` (local patch, recorded, not committed): the edit keyed on
  `TRANSPARENCY_RASTER_TRANSPORT` instead — the F15 glass loses its transmitted environment term (about `0.5 · 0.9 · tint` of radiance)
  and the comparison must fail.
- forced Apple9: `ras-thin-rough@apple9` (`--force-family apple9 --pipeline-sync`): RAS-1 against the reference fed with the Apple9 run's
  own `opaque` capture (N2: the custom denoiser of the common arguments has an Apple9 preset, so no native-vs-Apple9 identity is
  asserted), `fallbackDraws == 0`, `hardware.effective_capabilities` reported; no Apple10 feature in the path.
- `--rt on/off`: gates at `--rt off`; `ras-thin-smooth@rt` (`--rt on --shadows rt --lighting restir --reflections rt --transmission
  raster`; accepted: `--lighting restir`, `--shadows rt`, `--reflections rt` need `--rt on`, `launch_options.cpp:1364,1371-1373`): RAS-1
  thresholds against the reference fed with that run's `opaque` capture (the opaque image is then stochastic; the transparent term must stay
  a deterministic function of it); `ras-blended-pane@rt` (25b): the panes stay routed with `--transmission auto` under RT, RAS-1 on that
  run's capture.
- reconstruction: native = gates; the temporal gate of the raster glass (decision 04's orbit clip, directive S11) is ticket 26b's
  `clip-glass-orbit`. MetalFX temporal: N/A — raster glass is not tested under MetalFX temporal (directive N10; declared,
  support id `not_validated_under_metalfx_temporal`). MetalFX denoised: N/A — `--transmission raster` refused there (A6); a BLEND
  transmissive material composites with reactive 1 (20a).
- fog/atmosphere/clouds: measured and reported, not gated (directive S12): `ras-thin-smooth@fog` (25b's `@fog` suffix on 25b's R11
  arguments, report-only key `"gated": False`) is run by ticket 26b; the round-2 command with ticket 17's FOG-1 arguments is withdrawn (its
  `--lighting-denoise off` with the rig's environment 0.5 is refused by `src/core/launch_options.cpp:1391`, review M3). Atmosphere and
  clouds: the pyramid holds them (ticket 23); no aerial perspective on the fragment (declared, G4).
- mirrored instances: `ras-thin-smooth@mirrored` (`/mirror=1`: pane P0 with scale (-1, 1, 1)): 0 px against the rig.
- runtime activation: 24's `route-toggle` through 04's `tools/f16_activation_check.sh` (R26), re-run with this ticket's binary: deferred draws counted (including the frames whose pyramid was not yet final), no frame shows glass shaded by a fallback
  pipeline or sampling a missing pyramid, `hitches 0`.
- partial render: N/A — no change to the imageblock or to the geometry volume (ticket 12's cap counts routed triangles).
- async-compute and graph-transients: `ras-thin-rough@async`, `@transients`: 0 ULP against the plain capture.
- scenes without the feature (directive S9, on the visibility path): the Sponza D2 command (decision 13, `--render-path visibility`),
  `tools/f15_check.py --run --expect green --only transmission-rtoff --only transmission-factor-tint --only transmission-glass-behind-glass`
  (F15 material scenarios, default `--transmission auto`) and `tools/f13_f14_check.py --run --only fog-slicing --only
  fog-homogeneous-oracle`: no Transparency or pyramid pass in `--dump-graph` / report `passes`, `pyramid_bytes == 0`, 0 px (0 ULP for the
  three F15 captures, identity block below).

Reference: RAS-1: `tools/f16_raster_reference.py render` (ticket 25), deterministic, fed with the `opaque` capture of the same frame;
models steps 1-3, 6, 8-11 with `--specular-ms on` (step 10 coverage for `ras-blended-pane`). RAS-2: Mitsuba 3.9.1 through
`tools/f15_transmission_reference.py render` (1024 spp, pixel-centre rays, `gltf_thin`) and the F15 RT transport of the same rig
(`--transmission rt --rt on --reflections rt --lighting-denoise off --reflection-samples 8 --capture-linear-accumulate 112 --frames 128`);
noise by the two-seed rule of 25b (below one third of the gate). Independent validation: ticket 25's self-tests (S9: the tool's declared
terms equal `declared_pixel`; S11: the coverage closed form); the two physical references agree with each other within the F15 gate
before they judge (25b).

Gates (decision 12, verbatim; frozen):
- [ ] RAS-1 model — reference: independent Python implementation of the declared model applied to the engine's opaque capture and its
      own pyramid; metric: `e` over the glass mask minus a 2-pixel band; threshold: mean <= 0.5 %, p99 <= 2 % — negative control: level
      of detail forced to 0 on a rough fixture (`lod-zero` on `ras-thin-rough`; expected mean above 5 %: pane P1 at lod 4.95 averages
      cells of 2.0 and 1.0). Keys `ras-thin-rough@model`, `ras-thin-rough@overflow` (pending 13b, R5).
- [ ] RAS-1 model on blended glass (directive R16) — same reference with the coverage term (25 step 10), same metric and threshold — negative
      controls: `lod-zero` (B1 at lod 4.95: expected mean above 5 %) and `coverage-ignored` (alpha forced to 1 in the reference: expected
      mean about 20 % on B1, 25b). Keys `ras-blended-pane@model`, `ras-blended-pane@overflow` (pending 13b, R5), `ras-blended-pane@rt`.
- [ ] RAS-2 physics, thin-walled smooth glass — reference: F15 RT transport (converged) and Mitsuba 3.9.1 on the exported snapshot;
      metric: `e` over the glass mask; threshold: mean <= 5 %, p95 <= 15 % (the F15 transmission bound) — negative control: tint removed
      (`transmission-not-tinted`; expected about 40 % on P1 and P3, whose tint has luminance 0.60 against 1 in the untinted reference).
      Keys `ras-thin-smooth@physics-rt`, `ras-thin-smooth@physics-mitsuba`.
Ticket-specific acceptance:
- [ ] `ras-thin-smooth@model` reported (mean, p99, max) next to the gated keys.
- [ ] doctests of `raster_transport_math.h` equal the S2 table and the S11 coverage values of ticket 25.
- [ ] `ras-thin-overlap`: no negative pixel in the HDR capture (the composite clamp), the RAS-1 metric on the overlap pixels published
      (declared: the second row refracts only the opaque image, decision 07 item 6).
- [ ] the routed rigs of 24 change as expected: `route-glass --transmission raster` no longer equals `route-twin-blend` (shaded glass vs
      unlit twin); the keys `route-glass` / `route-twin-blend` identity pair of 24 is retired from `--expect green` in this commit and
      replaced by `route-glass@model` (RAS-1 on 24's rig, reported).
(The decision-13 budget run on `ras-budget-pane` and the published F15 raster runs moved to ticket 26b, split S14.)

Feasibility:
- RAS-1: the engine and the reference evaluate the same closed form on the same half-float pyramid. The reflection and weight terms are
  bounded ONLY by the residual 25b measures (`ras-thin-*@declared-residual`, directive N8; nothing else is cited, in particular not the
  thresholds of the F15 key `transmission-rtoff`); 25b's acceptance stops this ticket if that residual alone reaches the RAS-1 bounds.
  Added on top, each bounded here: float32 against double (1e-6); the sampler's fixed-point trilinear weights (at most 1/256 of the
  local contrast between two taps: 0.4 % of a 2.0 / 1.0 edge, on edge pixels only, a few per cent of the mask: inside p99, below 0.05 % on
  the mean); the half rounding of `bg0` (0.05 %); the fast module of the fragment against the exact module of the residual capture
  (reported by 25b's residual next to an exact-vs-fast A/B of the same capture, `--debug-material-module fast`). The coverage term adds
  one multiply by an exact alpha (0.5) on both sides: nothing to the budget. Risk (25b): the residual capture's diffuse ambient comes from
  the reflection module (`RESOLVE_EXTERNAL_DIFFUSE`), the fragment's from `shadeSurface` with `externalDiffuse = false`; on P2 (t 0.5) a
  difference would show in `ras-thin-smooth@model` first.
- RAS-2 is exact by construction only under these conditions, all met by `ras-thin-smooth`: thickness 0 (no bend: the sample is the
  fragment's own pixel); roughness at the floor (level of detail 0 through the remap); one flat double-sided surface per pixel (one
  crossing); an emissive backdrop that covers every ray through the glass; the pane's mirror directions see only the constant
  environment; no analytic light, no fog, AO off. Residual model difference: `max(1 - E - C_ms, 0)` at roughness 0.04 against the Schlick
  `1 - F(N.V)` of both references (below 1 % for incidence under 25 degrees, printed by the runner) and the backdrop bias of 25b (1–2 %).
- RAS-2 would fail by construction, and is therefore not asked, for: curved or closed thin-walled meshes beyond one crossing; any
  thickness (one refraction instead of two); tinted glass behind tinted glass (the signed term leaves `(T_f - t_f)(1 - T_b) * bg` of
  error); a backdrop lit through the glass; rough thin glass (a pyramid blur is not the GGX lobe); an analytic light behind the pane
  (ticket 15a: the lite shadow ray meets the pane itself, `shaders/rt_intersections.metal:184-188`).

Identity: 0 px (8 bit) on `tools/visual_check.sh`, the F13/F14 corpus and every `tools/f15_check.py` state; 0 ULP on the five captures of
`tools/f16_exact.sh` (ticket 01a) and on the three F15 transmission captures of ticket 24 — the proof that the edit of `shadeSurface` is
absent from pipelines without constant 28; the M1 forced-overflow check above for pipelines with bits 0–2. Resolve module: exact for the
opaque side of the rigs (material features), both modules for the identity runs; the transparent fragments run the fast module.
Determinism: bit-reproducible with `--rt off`; with RT on, a deterministic function of the stochastic opaque image (same seed, same image).
Cost: estimate per full-screen-equivalent of thin glass at 1080p: lit layer of ticket 14a (0.15–0.55 ms) + one trilinear tap + one read
(about 0.05 ms) + pyramid 0.15–0.30 ms; budget <= 1.6 ms on `ras-budget-pane` (decision 13; the provisional run is ticket 26b's, the row
45's). D2 band required (`shadeSurface` is
Sponza's shading code): `tools/f16_band.py` at its default (owner H1: 5-replica paired rotation, median of the per-replica GPU p95 deltas
<= 0.10 ms against main 06750122, absolute <= 16.67 ms, quiet gate). No GPU struct or payload growth; `ShadingResult` (shader-internal)
gains 12 bytes.

Commands (every capture `--pipeline-sync`, report `fallbackDraws == 0`; the runners take the GPU lock themselves, every other GPU run under
`python3 tools/gpu_lock.py`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (CPU, 5 min);
  `cmake --build build/linux --target metal_syntax_check`.
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py --run --expect green
  --only ras-thin-rough@model --only ras-blended-pane@model --only ras-thin-smooth@model --only ras-thin-smooth@physics-rt --only
  ras-thin-smooth@physics-mitsuba --out build/f16-check/t26` (5 raster captures and 2 RT accumulations: about 3 min GPU; Mitsuba cached from
  25b), then the variants `ras-thin-rough@apple9 @mirrored @async @transients`, `ras-thin-smooth@rt`, `ras-blended-pane@rt`,
  `ras-thin-overlap`, `route-glass@model` (and `@overflow` when 13b is merged).
- M1: `uv run ... python -I tools/f16_check.py --run --only route-mixed@overflow --only route-glass@overflow --out build/f16-check/t26`
  and the ROI comparison (`--evaluate`); the control patch once, recorded.
- `uv run ... python -I tools/f15_check.py --run --expect green --only transmission-rtoff --only transmission-factor-tint --only
  transmission-glass-behind-glass --out build/f15-material-f16-26` and `cmp` with the baseline captures (about 5 min GPU); the absence set
  of directive S9 above (Sponza D2 command with `--dump-graph`, `tools/f13_f14_check.py --run --only fog-slicing --only
  fog-homogeneous-oracle --out build/f13f14-t26`, about 5 min).
- `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t26` (2 min); `python3 tools/gpu_lock.py
  tools/visual_check.sh build/release build/reference-f16-base` (plain, async-compute, graph-transients); `tools/archive_check.sh`,
  `tools/hitch_check.sh`, `tools/variant_check.sh build/release`.
- `python3 tools/gpu_lock.py tools/f16_activation_check.sh build/release 600 --scene procedural --bench 2 --material-scenario route-toggle
  --material-toggle-every 20 --render-path visibility --geometry-path mesh --resolution 1280x720 --rt off --shadows off --lighting legacy
  --gi off --reflections off --ao off --lighting-denoise custom --post --upscaler native --transmission auto` (1 min).
- D2 band: `python3 -I tools/f16_band.py run --out build/f16-band/t26 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor`
  (quiet window, AC power, display on). Battery pacing `tools/battery_pause.py --rest 120 --low 40 --high 60`.

Timebox and fallback: 1 day. If the edit of `shadeSurface` cannot be made invisible to the other pipelines (any 0 ULP proof fails),
fallback fixed now: `shadeSurface` is left untouched, the fragment calls it and subtracts `environment * transWeight` after recomputing
`transWeight` in `transparency_shading.h` from the same helpers (`bsdfSpecEnvIrid`, `bsdfTransmissionEnvWeight`, the ms complement); a
doctest pins both evaluations. If the sampler's level-of-detail precision breaks RAS-1, fallback: two bilinear taps (floor and ceil level)
mixed in the shader.

Out of this ticket: exit point, absorption and volume materials (27); foreground test and off-screen fallback (27b); liquids (28);
dispersion (29); sun visibility, DDGI and fog bindings on the fragment (15a, 15b, 16, 17); drawing both faces and cull rules (19); reactive
mask (20a); the blended-pane clip (20b); the raster-glass orbit clip, the `@fog` measurement, the provisional budget run and the published
F15 raster runs (26b); corpus transport matrix (43); final budgets (45).

Effect on existing checks: the only shared code changed is `shadeSurface`, behind bit 3 of constant 28. Scenes of `tools/visual_check.sh`,
the F13/F14 corpus, `tools/f15_check.py` (default `--transmission auto`) and Sponza D2 never define the constant: descriptors
byte-identical (`archive_check` "full" without a miss), 0 px, pyramid and Transparency pass absent (report), D2 inside the band.

## Round 1 changes
M1 / N6 (edit keyed on `TRANSPARENCY_FRAGMENT`, bit 3; forced-overflow check of the F15 glass of `route-mixed` with the `edit-on-bit1`
control), M2 / N10 (no MetalFX-temporal test of raster glass), M4 / N8 (feasibility cites only 25b's measured residual; the reference
models the ms complement), M10 / A1 (band at the tool's default, H1 wording), N7 (one fragment for `transparency_mesh` and
`transparency_vs`), N17 (01, 04 added); the two former proposals (closed thin-walled meshes, composite clamp) are now in decision 07
item 5b and the spec: applied, with the `ras-thin-overlap` acceptance item.

## Round 2 changes
- Glass review M8 / directive R16: the coverage formula is gated: key `ras-blended-pane@model` (and `@overflow`, `@rt`) under RAS-1 with
  the coverage term and the controls `lod-zero` and `coverage-ignored`; `a` defined per alphaMode; support id
  `blend_alpha_is_coverage_on_raster_transport` verified here.
- Glass review B1 / directive R11: the rigs run with 25b's common arguments (`--reflections off --lighting-denoise custom`); the forced
  Apple9 column no longer asserts native identity (the custom denoiser is preset-dependent, N2) and gates on the Apple9 run's own capture.
- Glass review M6 / directive R14: the published F15 keys use 24's `--engine-arg`; `--rt off` is dropped (refused with `--reflections rt`,
  `launch_options.cpp:1364`).
- Glass review m6: the fog row uses 17's `transparencyFog(…, float transmittedWeight, …)` with the scalar `t_l` plus the refraction terms
  (derivation and declared scalar approximation stated); the fog column runs in whichever of 17 / 26 lands second (R5).
- Glass review m4: this ticket fills `GPUTransparencyParams::pyramidLevels` (moved from 23).
- Glass review m5 / decals review M7 and gate-only edges: header cites 14a (`transparency_lit_fs`, `transparencyRow`) instead of "14";
  14b is not a dependency (no COLOR_0 in the rigs); 23 added (pyramid levels and presence); the `@overflow` keys need 13b and run in
  whichever of 13b / 26 lands second (R5, `pending` in the runner).
- Directive R20: draws that need the pyramid are encoded only while the pyramid pass is present; otherwise deferred and counted.
- Directive R24 / R26: the budget A arm is `ras-budget-pane/bg=1`; the activation re-run uses 04's script with the fixed signature.
- 24's identity pair `route-glass` / `route-twin-blend` stops holding once glass is shaded: retired in this commit and replaced by
  `route-glass@model` (reported).
- R19: every command checked against `src/core/launch_options.cpp`.
- Ticket 01 is split (directive R6): "01" in "Blocked by" is now 01a (lock, band tool, `tools/f16_exact.sh`) and / or 01b (baselines).

## Round 3 changes
- Review m12 / directive S14: split into 26 (this file: shading edit, headers, serving rule, RAS-1 / RAS-2, identity, D2 band) and 26b
  (orbit clip, `@fog` report, budget run, published F15 raster runs); Status argues the size; Blocks gains 26b.
- Review M1 / directive S11: the raster-glass half of decision 04's orbit clip is owned by 26b (`clip-glass-orbit`); the reconstruction
  column and "Out of this ticket" point there.
- Review M3 / directive S12: the fog column is measured and reported, not gated, by 26b on 25b's `@fog` suffix (R11 arguments plus fog);
  the refused FOG-1 command (`launch_options.cpp:1391`) is withdrawn; the fog row code stays here (written by whichever of 17 / 26 lands
  second).
- Review m7: 02 (pyramid word, `TF_TEX_PYRAMID`, bits) and 03 (support ids, `deferred_draws`) added to "Blocked by" with reasons.
- Directive S5: the `@overflow` keys use 04's switch; their `pending: "13b"` is for 13b's indexed transparent draw, not for the switch.
- Directive S9: absence checked on the visibility path (Sponza D2, F15 transmission captures, F13/F14 fog cases).

