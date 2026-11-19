# 15b: Sun visibility on transparent fragments (part b): CSM cascade lookup without RT (LIT-2 @csm)
Roadmap: F16.1   Blocked by: 14a — the fragment signature `TRANSPARENCY_FRAGMENT_ARGS` (which already declares `TF_SHADOW` and `TF_TEX_CASCADE0..3`), the light list and the remapped `sunIndex`; 02 — slot 20 `TF_SHADOW`, textures 3–6 `TF_TEX_CASCADE0..3` and the flag `TRANSPARENCY_PARAM_SUN_CSM` (R1: cited, not declared here); 03 — `--debug-transparency-corrupt visibility` and the support id `no_csm_shadow_from_blended_casters_on_transparent_fragments` (03's round-2 name); 04 — bench rig and runner keys; 01a — GPU lock and band tool; 01b — baselines (`build/reference-f16-base`, forced-Apple9 baselines) (R5: the former gate-only edge to 44c is removed with the lit OVF-1 gate, which ticket 19 runs on this ticket's rig)   Blocks: 19 (runs the lit OVF-1 gate on `lit-shadow/alpha=0.5@csm`, R5), 43
Status: ready (round 2 corrected). Second of two files split from ticket 15; independent of 15a; about half an agent-day.

Objective: when `--shadows csm` runs without RT, the sun term of a transparent fragment is multiplied by the hard comparison against
the CSM cascade depth maps (no transmittance map, decision 06); with `--shadows off` the visibility is 1; a blended receiver with alpha
1 then equals the OPAQUE one within LIT-2 in the `@csm` configuration.

Contracts touched:
- `shaders/fog.metal:13-20` `fogCsm` moves verbatim to a new header `shaders/shadow_csm_lookup.h` as `inline float csmVisibility(...)`
  (same body, same nearest sampler, same `biasWorld / depthRange` rule); `fog.metal` includes it and calls it where it called
  `fogCsm`. The fog kernels must stay 0 ULP (acceptance); if the move changes one bit (fast-maths contraction across the inline
  boundary), the kernels keep their own copy and the header holds an identical second copy for the fragment (declared duplication).
- `shaders/transparency.metal` `transparency_lit_fs` (14a's frozen signature, nothing added): when `p.flags &
  TRANSPARENCY_PARAM_SUN_CSM` (2, ticket 02) the visibility is `csmVisibility(worldPos, shadow, cascade0..3)` with `TF_SHADOW` and
  `TF_TEX_CASCADE0..3` (02's slots, already in 14a's signature), passed as `sunVisibility` with `shadowLight = p.sunIndex`. No new
  entry point, no new pipeline descriptor.
- Host, `TransparencyPasses`: `TF_SHADOW` (20) = `ShadowPasses::readResources().params` and `TF_TEX_CASCADE0..3` (textures 3–6) =
  `.maps[0..3]` (`src/platform/metal/shadow_passes.h:26-31`), bound in both of 02's tables (the indexed one when 13b exists:
  whichever of 13b / 15b lands second binds it there), the pattern of the CSM fog bindings (`src/platform/metal/atmosphere_passes.cpp:343-344`);
  14a's dummies otherwise. The flag is set when `--shadows csm` and not (`rt_ && rt_->active()`); `--debug-transparency-corrupt
  visibility` (03) clears it on the host.
- Graph: "Transparency" reads the four cascade maps at StageFragment when the flag is set (the CSM fog's reads,
  `atmosphere_passes.cpp:352`, at StageDispatch); writers are the CSM caster passes (render, earlier encoders): queue barrier with a
  Fragment consumer, legal (F2.3). The graph key already contains `shadows_->version()` (`src/app/engine.h:309`).
- Decision 10 / 18b: blended casters are never in the depth maps, so a blended surface casts no shadow on a transparent fragment here
  (declared: support id `no_csm_shadow_from_blended_casters_on_transparent_fragments` in `alphaBlend`, 03, review m7); the rig has no
  blended caster.

F16 path matrix:
- meshlet: LIT-2 @csm below. indexed overflow: the lit OVF-1 gate on `lit-shadow/alpha=0.5@csm` (same fragment through 13b's draw)
  is run by ticket 19 (R5: it needs 13b's draw and 44c's D07 fix, neither of which this ticket needs; 19 is blocked by both).
- forced Apple9: `lit-shadow@csm` pair with `--force-family apple9 --pipeline-sync`, same gate on the pair (N2: the CSM settings are
  not preset-dependent).
- `--rt on/off`: this ticket is the `--rt off` half; `--rt on --shadows csm` traces the ray of 15a (declared mixed mode).
- reconstruction: native = gate; MetalFX temporal: N/A — `--shadows csm` is a lighting flag (`src/core/launch_options.cpp:1360`; N10);
  MetalFX denoised: excluded (B3, A6).
- fog / atmosphere / clouds: the fog's CSM path shares the moved function: acceptance below; LIT-2 runs with the three off.
- mirrored instances: N/A — the lookup depends on the world position only.
- runtime activation: no pipeline of its own (22's readiness set holds 14a's pipelines). partial render: N/A.
- async-compute and graph-transients: `lit-shadow-alpha1@csm` with each flag == plain capture, 0 ULP.
- scenes without the feature: the fog kernels 0 ULP; `visual_check` 0 px; D2 band (D2 runs `fog.metal`, RT froxel source).

Fixture: 15a's `lit-shadow-opaque` / `lit-shadow-alpha1` (and, for 19's OVF-1, `lit-shadow/alpha=0.5` with its `/bg=1` twin)
(casters opaque, only the pane blended, N11), with
`@csm` flags `--rt off --shadows csm --shadow-map-size 8192 --lighting legacy --gi off --reflections off --ao off --lighting-denoise
off --atmosphere off --fog off --clouds off` (1280×720, 128 frames, capture frame 127, fixed timestep, seed 1, static).

Reference: the engine's own opaque path (`-opaque`, same flags): the resolve owns sun × visibility with the opaque CSM visibility
(PCSS on the cascades, `src/platform/metal/shadow_passes.cpp`); deterministic for a static scene (no temporal term in the CSM path:
the opaque capture with seeds 1 and 2 must be identical, recorded). ROI: the pane mask minus the 1-pixel silhouette band and the
2-pixel shadow-boundary band; kept fraction reported, void below 90 %.

Gates (decision 12, frozen, copied verbatim):
- [ ] LIT-2 alpha 1 = opaque, sun shadows on — as LIT-1, additionally minus a 2-pixel shadow-boundary band: p99 <= 1 %, max <= 3 %, on
      `lit-shadow@csm` — negative control: visibility term forced to 1 (`--debug-transparency-corrupt visibility`); expected: the umbrae
      (about 17 % of the pane) lit, `e` > 100 % there.
Ticket acceptance:
- [ ] Fog kernels after the move: the F14 fog rig `fog-depths` in CSM mode (`--scene procedural --bench 6 --reflection-scene
      fog-depths --rt off --shadows csm --lighting legacy --atmosphere on --fog on --clouds off`, 64 frames, capture 63) is 0 ULP
      before / after; the fog cases of `tools/f13_f14_check.py` (`:307-330`) keep their states.
- [ ] API + shader validation 0 messages on `lit-shadow-alpha1@csm`; `fallbackDraws == 0`.

Feasibility: outside the bands the visibility is 0 or 1 in both paths, so LIT-2 reduces to LIT-1. `--shadow-map-size 8192` keeps a
texel below 2.2 mm for a cascade radius up to 9 m, against a pixel footprint of 8–14 mm on the pane; the PCSS penumbra of the opaque
path for the 0.25–1.0 m caster gaps is below 2 px. Bias: the fragment uses `cascades[c].biasWorld` as `fogCsm` does; the smallest
caster gap (0.25 m) is far above it. What breaks it: a cascade selection different from the opaque path's (a seam inside the ROI),
the bias in the wrong units, a transmittance-map read (decision 06 excludes it), the flag set with RT active.
Identity: scenes without blended materials 0 px; fog kernels 0 ULP; base module.
Determinism: bit-reproducible.
Cost: estimate below 0.05 ms per full-screen-equivalent of coverage at 1080p (one nearest depth tap in at most four cascades); inside
"lit blended coverage <= 1.2 ms" (decision 13). Memory: none. No struct growth. D2 band required once (5-replica paired rotation,
A1): `fog.metal` is shading code Sponza D2 runs.
Commands (runner takes the lock; every capture `--pipeline-sync`; command lines checked against `src/core/launch_options.cpp`, R19:
`--shadows csm` without RT is accepted with `--lighting legacy`; `--shadow-map-size 8192` is within the bound of `:1419-1421`;
`--reflection-scene` requires `--bench 6`, `:1374`; the rig's environment is 0, `:1391`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (5 min CPU)
- `python3 -I tools/f16_check.py --run --expect green --only lit-shadow@csm --out build/f16-check/t15b` (4 captures, 2 min GPU);
  `--family apple9 --only lit-shadow@csm`; `--validate --only lit-shadow@csm`
- the `fog-depths` CSM capture before / after through `python3 tools/gpu_lock.py` and `cmp` (1 min); `python3 -I tools/f13_f14_check.py
  --run --only fog-slicing --only fog-slicing-height --only fog-homogeneous-oracle` (5 min GPU)
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (+ the two graph flags, 9 min); D2 band
  `python3 -I tools/f16_band.py run --out build/f16-band/t15b --arm base=build/f16-base/phosphor --arm new=build/release/phosphor`
  (10 min, quiet, AC).
Timebox and fallback: N/A beyond the declared duplication above.
Out of this ticket: the lit OVF-1 gate on this rig (19, R5); the RT ray (15a); blended casters in the depth maps (18b); soft shadows and the transmittance map on transparent
receivers (declared limits of decision 06).

Round 1 changes: split from 15 (CSM part); B4/N11 (opaque casters), M8 (slots from 14a, no signature change), M3 (OVF-1 lit form; D07
dependency), M2/A6, N10, A11, N17 (01a/01b, 04).

## Round 2 changes

- R5 (round-2 OIT review m3 applied to the edges that relied on 14a ← 13b): the lit OVF-1 gate on `lit-shadow/alpha=0.5@csm` moves to
  ticket 19, which is blocked by 13b and 44c and reruns it on this rig; the gate-only edge 15b ← 44c is removed.
- m7: "a blended surface casts no shadow on a transparent fragment (CSM)" gets the support id
  `no_csm_shadow_from_blended_casters_on_transparent_fragments` (03's round-2 name).
- m11: stale "13" references renamed (13b, 13a); "44 (D07)" renamed 44c.
- R1: `TF_SHADOW`, `TF_TEX_CASCADE0..3` and `TRANSPARENCY_PARAM_SUN_CSM` cited from ticket 02.
- R19: command lines checked against the launcher.
