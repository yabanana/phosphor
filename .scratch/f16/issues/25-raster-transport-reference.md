# 25: Raster-transport reference (pyramid twin and declared model)
Roadmap: F16.2   Blocked by: 04 — the runner `tools/f16_check.py` and its snapshot/capture conventions;
23 — the pyramid kernels and the `opaque` / `opaque-pyramid` capture signals the twin is validated against
Blocks: 25b, 26, 27, 27b, 28, 29
Status: ready — written 2026-11-18, nothing built or run. SPLIT: the rigs and the red runner keys are ticket
25b (`25b-raster-transport-rigs-and-keys.md`); this ticket is the CPU tool only.

Objective: `tools/f16_raster_reference.py`, written from this text and never from the MSL, evaluates the
declared raster model of decision 07 for every pixel of a transmissive surface from an exported snapshot and
the engine's opaque capture; its self-tests (analytic plane-parallel slab, filter properties) pass and its
pyramid twin equals the engine's pyramid of ticket 23.

Contracts touched (new files only; no engine code):
- NEW `tools/f16_raster_reference.py` (numpy; Mitsuba 3.9.1 only to cast pixel-centre rays, the rule of
  `tools/f15_reference.py:1-40`), subcommands `pyramid`, `render`, `selftest`; NEW
  `tools/test_f16_raster_reference.py` (script-style tests like `tools/test_f15_transmission_reference.py:1-10`).
- Reads: the snapshot of `--export-reference` (camera position, front, up, `fov_y`: `src/app/engine.cpp:1856`;
  material extension records with the word offsets of `tools/f15_transmission_reference.py:11-13`: record 0 ior,
  record 1 word 9 transmissionFactor, 11 thicknessFactor, 13-15 attenuationColor, 16 attenuationDistance;
  textures refused), `opaque.pfm` (signal 13 of ticket 23), `depth.pfm` (opaque view depth, ticket 27b; optional cross-check),
  the DFG table through the loader of `tools/f15_reference.py`.
- Consumers: `tools/f16_check.py` keys of 25b; tickets 26, 27, 27b, 28, 29 (gates RAS-1, RAS-3, RAS-4, RAS-5).

The declared model, as the tool implements it (D = double precision unless stated):
1. Primary surface. Pixel-centre rays `(x + 0.5, y + 0.5)` from the snapshot camera; the nearest hit on a
   raster-transport instance gives `P`, the interpolated normal `N` (flipped to face the viewer), `V`, the view
   depth `z_f`; the pixel is in the mask when that hit is nearer than the nearest opaque hit and no second
   transparent surface lies on the ray (such pixels are counted and left out). ROI = mask eroded by 2 pixels
   (`EROSION`, `tools/f15_transmission_reference.py:106`).
2. Pyramid twin (float32 arithmetic, float16 storage, the kernels of ticket 23): level 0 =
   `float16(min(max(opaque, 0), 65504))`, non-finite -> 0; `levels = floor(log2(max(W0, H0))) + 1`; size of level
   l = `max(size0 >> l, 1)`; texel `(x, y)` of level l = `sum_{r,c=-1..2} w[r+1] w[c+1] *
   prev(clamp(2x + c, 0, sw - 1), clamp(2y + r, 0, sh - 1))`, `w = {1, 3, 3, 1} / 8`, rows first.
3. Level of detail: `r = max(roughness - 0.04, 0) / 0.96` with `roughness = clamp(factor * texture.g, 0.04, 1)`
   (the engine's value, `shaders/material_shading.h:757`); `lod = clamp(log2(W0) * r * clamp(2 * ior - 2, 0, 1),
   0, levels - 1)`, `W0` = level-0 width in pixels. (Decision 07 writes `roughness` unremapped: FINDING, a
   roughness-0 pane would get lod 0.41 at 1280 px.)
4. Exit point. `thickness_w = thicknessFactor * min(|M col 0|, |M col 1|, |M col 2|)`
   (`shaders/visibility_resolve.metal:180`). Thin-walled (`thickness_w == 0`): `uv_r = uv_0` = the pixel centre,
   no projection. Otherwise `d = refract(-V, N, 1 / max(ior, 1))` (GLSL definition; zero vector -> `-V`),
   `P_exit = P + normalize(d) * thickness_w`, `clip = viewProjection * (P_exit, 1)`,
   `uv_r = (clip.x / clip.w * 0.5 + 0.5, -clip.y / clip.w * 0.5 + 0.5)` (`shaders/reflection_common.h:248`).
5. Foreground test: `z_s` = view depth of the nearest opaque hit of the pixel-centre ray of texel
   `floor(uv_r * (W0, H0))` (the tool's own ray cast; the engine's `depth.pfm` is only a cross-check); when
   `z_s < z_f * (1 - 1e-3)` then `uv_r = uv_0`.
6. Sample: trilinear, clamp to edge, texel centres at `(i + 0.5) / size`: bilinear in `floor(lod)` and
   `min(floor(lod) + 1, levels - 1)`, mixed by `lod - floor(lod)`; no emulation of fixed-point sampler weights.
7. Missing background (never applied to thin-walled pixels): `w = 0` when `clip.w <= 1e-6`; else
   `m = min(u, 1 - u, v, 1 - v)`, `w = clamp(m / 0.05, 0, 1)`; `L_t = w * sample(clamp(uv_r, 0, 1), lod) +
   (1 - w) * L_env`, `L_env` = the declared isotropic environment of the snapshot (the term the engine adds
   today, `shaders/material_shading.h:1279`).
8. Weight: `T_rgb = t * (1 - metallic) * (1 - max_rgb E) * tint * A`, `E = clamp(f0 * A_dfg + f90 * B_dfg)` at the
   clamped roughness and `N.V` (`bsdfTransmissionEnvWeight`, `shaders/materials/bsdf.h:616-618`), `tint` = base
   colour, `A_c = c^(x / d)` per channel with the guards of `transmissionBeerLambert`
   (`src/renderer/transmission_math.h:87-91`), `x = thickness_w` (liquids: ticket 28). Scalar layer
   transmittance `t_l = dot(T_rgb, (0.2126, 0.7152, 0.0722))`.
9. Reflection term `R`: the declared environment model `L_env * (E + (1 - max E)(1 - t) base (1 - metallic))`
   through `declared_pixel` (`tools/f15_transmission_reference.py:1002`). A snapshot with analytic lights is
   refused (exit 2): the lit terms are gated by LIT-1..3, not here.
10. Image: `b = R + T_rgb * L_t`; outside the mask `b = opaque`. Controls (flags): `lod-zero`, `no-offset`,
    `no-foreground-test`, `edge-clamp` (step 7 replaced by the clamped sample), `tint-removed`,
    `attenuation-distance-doubled`, `thickness-from-hint`.

F16 path matrix: the tool is CPU-only; the columns apply to it only as inputs it must accept.
- meshlet | indexed overflow | forced Apple9 | --rt on/off | fog/atmosphere/clouds: N/A — the tool reads
  whatever `opaque.pfm` holds; the tickets that use it choose the engine configuration. Fog on the transparent
  fragment itself is not modelled here (reference of FOG-1, ticket 17): snapshots with fog are refused.
- reconstruction: N/A — captures are at render resolution before the upscale; a jittered capture is accepted
  when the snapshot carries the jitter (thin-walled pixels use the pixel centre in either case).
- mirrored instances: the ray cast returns world-space normals; self-test with a negative-scale instance.
- runtime activation | partial render | async-compute and graph-transients: N/A — no engine code.
- scenes without the feature: a snapshot without a raster-transport instance returns the opaque capture
  unchanged (self-test).

Fixture (self-tests, all synthetic, no GPU, seedless and deterministic):
- S1 filter: 64x36 constant image 0.37 -> every level constant; unit impulse at (10, 6) of a 64x36 zero image
  -> level 1 holds exactly `{9, 3, 3, 1} / 64` on texels (5, 3), (4, 3), (5, 2), (4, 2); mean of level l equals
  the mean of level l-1 for even sizes (partition of unity).
- S2 level of detail: W0 = 1280: (roughness, ior) (0.04, 1.5) -> 0; (0.2, 1.5) -> 1.7203; (0.5, 1.5) -> 4.9459;
  (0.5, 1.33) -> 3.2643; (1.0, 1.5) -> 10 (clamped).
- S3 plane-parallel slab, analytic: camera (0, 1, 4) -> (0, 1, 0), fov_y 60 degrees, 1280x720; backdrop plane
  z = -3 with radiance `f(x, y) = 1 + 0.5 sin(2 pi x / 1.6) sin(2 pi y / 1.6)`; the "opaque capture" is `f` at
  the backdrop hit of each pixel-centre ray, computed in closed form. Slab front face = plane through (0, 1, 0)
  with normal yawed 0 and 30 degrees, 2 x 2 m, `thickness_w` in {0, 0.1, 0.3}, ior in {1.33, 1.5}, roughness 0,
  white, environment 0 (R = 0). Expected: `T * f(Q)`, `Q` = backdrop hit of the camera ray through `P_exit`,
  closed form. Beside it the tool prints the exact two-refraction solution (path `h / cos(theta_t)`, exit
  direction `-V`): the gap is the declared approximation, published, never asserted.
- S4 absorption: `c^(x/d)` for c in {0.25, 0.6, 1}, d in {0.5, 1, inf}, x in {0, 0.3}: equal to the values of
  `tests/test_transmission_math.cpp` for the same inputs.
- S5 edge fade: m in {-0.01, 0, 0.025, 0.05, 0.2} -> w = {0, 0, 0.5, 1, 1}; behind the camera -> 0.
- S6 foreground: S3 plus a synthetic opaque occluder that covers a 40-pixel-wide column at half the slab's view
  depth: every pixel whose `uv_r` falls in the column returns the unrefracted sample.
- S7 negative controls: each control flag changes the S3/S5/S6 result by more than the self-test tolerance.

Reference (of the reference): deterministic, noise 0. Tool and versions: Python 3.13, numpy, Mitsuba 3.9.1
(ray casts only). Modelled approximations: exactly steps 1-10 (one refraction, thickness hint, opaque
background only, scalar transmittance behind, declared environment fallback, half-float pyramid).
Independent validation: S1-S7 use closed forms that share no code with steps 2-7; the pyramid twin is also
compared with the engine's levels (ticket 23).

Gates (decision 12 names this tool as the reference of RAS-1; it has no gate of its own):
- [ ] no decision-12 gate applies to the tool.
Ticket-specific acceptance:
- [ ] `selftest` S1 (exact), S2 (5 values to 4 decimals), S4 (float32 equality with the C++ doctest values),
      S5 (exact) pass.
- [ ] S3 and S6 pass with the tool self-test tolerance of "Proposed additions"; S7: every control fails it.
- [ ] `pyramid` on the `pyr-checker` capture of ticket 23 meets PYR-1 for every level (one GPU capture, reused).
- [ ] the tool refuses, with distinct exit codes, snapshots with textures on the glass, analytic lights, fog,
      or more than one transparent surface on more than 10 % of the mask.

Feasibility: S3's pattern has a period of 1.6 m = 142 px at the backdrop (89 px/m at 7 m); bilinear
interpolation of a sinusoid of period p pixels has a relative error below `(pi / p)^2 / 2 = 2.4e-4`, so a
tolerance of 1e-3 is reachable and still more than one order below the controls (a 0.1 m thickness at 30
degrees of incidence moves the lookup by about 0.03 m on the backdrop: 0.12 rad of phase, a change of about
3 % of the radiance).

Identity: N/A — no engine change; `tools/f15_reference.py` and `tools/f15_transmission_reference.py` are
imported, not edited (their own tests must stay green).
Determinism: bit-reproducible (no random number is drawn).
Cost: CPU only: `render` of a 1280x720 snapshot under 30 s; no GPU, no D2 band (no engine code), no struct.

Commands:
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I
  tools/test_f16_raster_reference.py` (about 1 min, CPU).
- `uv run ... python -I tools/f16_raster_reference.py selftest`.
- `python3 -I tools/f16_raster_reference.py pyramid build/f16/pyr/opaque.pfm --compare build/f16/pyr`
  (captures of ticket 23; no new GPU run).
- `uv run ... python -I tools/test_f15_transmission_reference.py` (unchanged tests of the imported module).
No GPU process is started by this ticket; the GPU lock is not taken.

Timebox and fallback: 1 day. If Mitsuba ray casts on the snapshot meshes prove unusable for open planes,
fallback: analytic intersection for the rig primitives only (planes, boxes, spheres), declared in the tool.

Out of this ticket: the rigs and keys (25b); the engine implementation (26, 27, 27b); liquids' path length
(28) and per-channel ior (29) extend steps 4 and 8 in their own tickets; fog on the fragment (17); lit
reflection terms (14-16).

Effect on existing checks: none — no file used by `tools/visual_check.sh`, the F13/F14 corpus,
`tools/f15_check.py` or Sponza D2 changes.

## Proposed additions (for the planner)
- Tool self-test tolerance (not an engine gate): S3 and S6 relative error <= 1e-3 with absolute floor 1e-4.
- Numbers defined here because decision 07 leaves them open: edge-fade width 0.05 of the screen dimension
  (linear ramp), foreground depth margin 1e-3 relative, level count = full chain, clamp 65504, the roughness
  remap of step 3. They are part of the declared model once accepted.
