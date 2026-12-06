# 15b: Sun visibility on transparent fragments (part b): CSM cascade lookup without RT (LIT-2 @csm)
Roadmap: F16.1   Blocked by: 18b — blended casters are out of every CSM depth map (decision 10), so the transparent receiver is never compared against its own depth; before 18b the BLEND pane is an ordinary caster (`shaders/shadows.metal:149-153`) and the hard lookup would self-shadow part of the pane (round-3 OIT review M6, directive S6); 14a — the fragment signature `TRANSPARENCY_FRAGMENT_ARGS` (which already declares `TF_SHADOW` and `TF_TEX_CASCADE0..3`), the light list and the remapped `sunIndex`; 02 — slot 20 `TF_SHADOW`, textures 3–6 `TF_TEX_CASCADE0..3` and the flag `TRANSPARENCY_PARAM_SUN_CSM` (R1: cited, not declared here); 03 — `--debug-transparency-corrupt visibility` and the support id `no_csm_shadow_from_blended_casters_on_transparent_fragments` (03's round-2 name); 04 — bench rig and runner keys; 01a — GPU lock and band tool; 01b — baselines (`build/reference-f16-base`, `build/f16-baseline/exact`, forced-Apple9 baselines) (R5: the former gate-only edge to 44c is removed with the lit OVF-1 gate, which ticket 19 runs on this ticket's rig)   Blocks: 19, 43, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device before the final battery (merges: 3a0865e3, 15b1 f2b5c5af; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): LIT-2 `lit-shadow@csm` is excluded from row 18 (device-verified only on the fix branch, D11: p99 0.000812, max 0.00333, control 21.2), carried like rows 7-17 (tree identical to 475d7393; the final tip adds only c064b50a, inert under --pipeline-sync, and the archive script); its 7 support keys are met and 18.15b.e1 / g6-g9 / h1 / h2, 22.15b.e2 / i PASS; verified on M5 for its gates (LIT-2 `lit-shadow@csm` carried from the fix-branch device run, triage-2026-12-03.md:233). Planning status before writing: ready (round 3 corrected). Second of two files split from ticket 15; independent of 15a; about half an agent-day.

Objective: when `--shadows csm` runs without RT, the sun term of a transparent fragment is multiplied by the hard comparison against
the CSM cascade depth maps (no transmittance map, decision 06) with the opaque receiver's cascade choice and bias rule (directive S6); with `--shadows off` the visibility is 1; a blended receiver with alpha
1 then equals the OPAQUE one within LIT-2 in the `@csm` configuration.

Contracts touched:
- New header `shaders/shadow_csm_lookup.h` with `inline float csmSurfaceVisibility(float3 worldPos, float3 geometricNormal, float
  viewDepth, constant GPUShadowParams& shadow, depth2d<float> m0, depth2d<float> m1, depth2d<float> m2, depth2d<float> m3)`: one hard
  comparison with the **opaque receiver's rules** (directive S6, round-3 OIT review M6), copied as code from the opaque CSM kernel
  (whose helpers are file-static in `shaders/shadows.metal`, so they are not included):
  1. cascade: the first `c` with `splitNear <= viewDepth <= splitFar` (the rule of `shadow_csm_pcss`, `shaders/shadows.metal:486`), not
     `fogCsm`'s first cascade whose box contains the point (`shaders/fog.metal:15-16`), so the transparent and the opaque receiver never
     pick different cascades; outside every cascade: 1 (as both kernels);
  2. receiver point: `n` = `geometricNormal` flipped towards the sun (`shadow.lightDirection.xyz`, `src/renderer/gpu_types.h:876`), point
     `worldPos + n · cascades[c].normalBiasWorld` (`shaders/shadows.metal:396-398`; 2 mm, `src/renderer/shadow_settings.h:19`);
  3. bias: `(biasWorld + texelWorld · slope · 0.25) / max(depthRange, 1e-6)` with `slope = sqrt(1 − (n·L)²) / max(|n·L|, 0.2)`
     (`shaders/shadows.metal:402-403`);
  4. one nearest tap (the sampler of `shadowMapRead`, `shaders/shadows.metal:381-390`) and `shadowDepthVisible(clip.z, depth, bias)`
     (`src/renderer/shadow_math.h:29-31`): 1 or 0, no PCSS filter (decision 06: hard comparison) and no cascade blend.
  `fogCsm` (`shaders/fog.metal:13-20`) and `shaders/shadows.metal` are **not edited**: the fog keeps its point rule (a froxel has no
  normal) and both files stay byte-identical (`git diff --exit-code` acceptance), so no fog or opaque shadow kernel can change.
- `shaders/transparency.metal` `transparency_lit_fs` (14a's frozen signature, nothing added): when `p.flags &
  TRANSPARENCY_PARAM_SUN_CSM` (2, ticket 02) the visibility is `csmSurfaceVisibility(worldPos, n_g, d, shadow, cascade0..3)` with
  `TF_SHADOW` and `TF_TEX_CASCADE0..3` (02's slots, already in 14a's signature), `n_g = normalize(cross(dfdx(worldPos),
  dfdy(worldPos)))` (15a's derivative normal, flipped towards the sun inside the function) and the view depth `d = 1 / in.position.w`
  (reverse-Z infinite projection: clip w is the view depth; 17's rule), passed as `sunVisibility` with `shadowLight = p.sunIndex`. No
  new entry point, no new pipeline descriptor.
- Host, `TransparencyPasses`: `TF_SHADOW` (20) = `ShadowPasses::readResources().params` and `TF_TEX_CASCADE0..3` (textures 3–6) =
  `.maps[0..3]` (`src/platform/metal/shadow_passes.h:26-31`), bound in both of 02's tables (the indexed one when 13b exists:
  whichever of 13b / 15b lands second binds it there), the pattern of the CSM fog bindings (`src/platform/metal/atmosphere_passes.cpp:343-344`);
  14a's dummies otherwise. The flag is set when `--shadows csm` and not (`rt_ && rt_->active()`); `--debug-transparency-corrupt
  visibility` (03) clears it on the host.
- Graph: "Transparency" reads the four cascade maps at StageFragment when the flag is set (the CSM fog's reads,
  `atmosphere_passes.cpp:352`, at StageDispatch); writers are the CSM caster passes (render, earlier encoders): queue barrier with a
  Fragment consumer, legal (F2.3). The graph key already contains `shadows_->version()` (`src/app/engine.h:309`).
- Decision 10 / 18b (a blocker): blended casters are never in the depth maps, so a blended surface casts no shadow on a transparent
  fragment here (declared: support id `no_csm_shadow_from_blended_casters_on_transparent_fragments` in `alphaBlend`, 03, review m7),
  and the transparent receiver itself is in no depth map; the rig has no blended caster other than the receiver pane. With 18b the
  alpha-1 pane is an applied blended caster in Cascaded mode, so the transmittance map is active in `lit-shadow-alpha1@csm` (it changes
  the PCSS filter bias of the opaque floor only, `shaders/shadows.metal:424`, outside the pane ROI; the transparent lookup reads no
  transmittance map, decision 06).

F16 path matrix:
- meshlet: LIT-2 @csm below. indexed overflow: the lit OVF-1 gate on `lit-shadow/alpha=0.5@csm` (same fragment through 13b's draw)
  is run by ticket 19 (R5: it needs 13b's draw and 44c's D07 fix, neither of which this ticket needs; 19 is blocked by both).
- forced Apple9: `lit-shadow@csm` pair with `--force-family apple9 --pipeline-sync`, same gate on the pair (N2: the CSM settings are
  not preset-dependent).
- `--rt on/off`: this ticket is the `--rt off` half; `--rt on --shadows csm` traces the ray of 15a (declared mixed mode).
- reconstruction: native = gate; MetalFX temporal: N/A — `--shadows csm` is a lighting flag (`src/core/launch_options.cpp:1360`; N10);
  MetalFX denoised: excluded (B3, A6).
- fog / atmosphere / clouds: N/A — `fogCsm` is not edited (byte-identical `shaders/fog.metal`, acceptance); LIT-2 runs with the three
  off.
- mirrored instances: N/A — the lookup depends on the world position, the view depth and the derivative normal flipped towards the
  sun, none of which depends on winding or the mirrored flag (no facing input).
- runtime activation: no pipeline of its own (22's readiness set holds 14a's pipelines). partial render: N/A.
- async-compute and graph-transients: `lit-shadow-alpha1@csm` with each flag == plain capture, 0 ULP.
- scenes without the feature (directive S9: on the visibility path): `tools/f16_exact.sh` (five visibility-path cases: Sponza D2 and
  `grid-sky` run the fog kernels) PFM `cmp`-identical to `build/f16-baseline/exact`; `shaders/fog.metal` and `shaders/shadows.metal`
  byte-identical; `visual_check` ×4 is the forward regression only.

Fixture: 15a's `lit-shadow-opaque` / `lit-shadow-alpha1` (and, for 19's OVF-1, `lit-shadow/alpha=0.5` with its `/bg=1` twin)
(casters opaque, only the pane blended, N11), with
`@csm` flags `--rt off --shadows csm --shadow-map-size 8192 --lighting legacy --gi off --reflections off --ao off --lighting-denoise
off --atmosphere off --fog off --clouds off` (1280×720, 128 frames, capture frame 127, fixed timestep, seed 1, static).

Reference: the engine's own opaque path (`-opaque`, same flags): the resolve owns sun × visibility with the opaque CSM visibility
(PCSS on the cascades, `src/platform/metal/shadow_passes.cpp`); deterministic for a static scene (no temporal term in the CSM path:
the opaque capture with seeds 1 and 2 must be identical, recorded). ROI: the pane mask minus the 1-pixel silhouette band and the
2-pixel shadow-boundary band; kept fraction reported, void below 90 %.

Gates (decision 12, frozen, copied verbatim):
- [x] LIT-2 alpha 1 = opaque, sun shadows on — as LIT-1, additionally minus a 2-pixel shadow-boundary band: p99 <= 1 %, max <= 3 %, on
      `lit-shadow@csm` — negative control: visibility term forced to 1 (`--debug-transparency-corrupt visibility`); expected: the umbrae
      (about 17 % of the pane) lit, `e` > 100 % there. — final battery (attempt 6): carried from the fix-branch device run (`.scratch/f16/battery/triage-2026-12-03.md:233`, D11: p99 0.000812, max 0.00333, control 21.2); `lit-shadow@csm` is excluded from row 18 of the final binary
Ticket acceptance:
- [x] `git diff --exit-code <start> -- shaders/fog.metal shaders/shadows.metal` is empty (the fog and opaque CSM kernels cannot change)
      and the F15 CSM keys `transmissive-shadow-*@csm` keep their states. — final battery (attempt 6): at the 15b merge 3a0865e3 `git diff 3a0865e3^1 3a0865e3 -- shaders/fog.metal shaders/shadows.metal` is empty (checked 2026-12-06; later tickets 17, 18b, 44a, 44b change those files by design); F15 `@csm` states equal 01b (row 8, attempt 5, carried)
- [x] Cascade doctest (`tests/test_transparency_validation.cpp`): with the bench camera's near plane and the default
      `ShadowSettings` (`distance` 120, `splitLambda` 0.6, `src/renderer/shadow_settings.h:17`), `shadowCascadeSplits`
      (`src/renderer/shadow_settings.cpp:37-47`) puts every pane corner (view depths 3.3–6.7 m) in cascade 0 and below the start of
      its blend region (`splitFar − 0.1 · (splitFar − splitNear)`, about 11.1 m; `shaders/shadows.metal:491`), so the opaque reference
      blends no second cascade inside the ROI.
- [x] API + shader validation 0 messages on `lit-shadow-alpha1@csm`; `fallbackDraws == 0`.

Feasibility: outside the bands the visibility is 0 or 1 in both paths, so LIT-2 reduces to LIT-1. `--shadow-map-size 8192` keeps a
texel of about 2–2.5 mm in cascade 0 (radius of the 0.1–12.4 m slice, about 9–10 m), against a pixel footprint of 8–14 mm on the
pane; the PCSS penumbra of the opaque path for the 0.25–1.0 m caster gaps is below 2 px. Bias (round-3 OIT review M6): the transparent
receiver is in no depth map (18b), so it never compares against its own depth; the opaque reference pane is a caster of its own map
and is protected by the normal offset (2 mm · n·L = 1.7 mm along the light at cos θ = 0.85) plus the slope term (0.5 mm + 0.25 ·
2.5 mm · 0.62 ≈ 0.9 mm), against a depth error inside a texel of at most half a texel × tan θ ≈ 1.25 mm · 0.62 ≈ 0.8 mm: no acne on
either side. Both receivers use the same normal offset, so the lookup lands on the same texel up to rounding and the umbra edges move
by at most 2 mm · sin θ ≈ 1.1 mm (well inside one pixel and the 2-pixel band). The smallest caster gap (0.25 m) is far above every
bias. What breaks it: `fogCsm`'s cascade selection (a seam inside the ROI), a missing normal offset (1.7 mm shift of every umbra edge,
inside the band, but acne on the pane if 18b's rule regressed), the bias in the wrong units, a transmittance-map read (decision 06
excludes it), the flag set with RT active. The opaque path's cascade blend over the last 10 % of a cascade is not reproduced (hard
comparison, decision 06): outside this fixture a transparent receiver in that region can differ from an opaque one (declared with
decision 06's "unfiltered" row; Proposed addition 1).
Identity: scenes without blended materials 0 px (`visual_check`, F13/F14 corpus, `f15_check` states unchanged; `fog.metal` and
`shadows.metal` byte-identical); base module.
Determinism: bit-reproducible.
Cost: estimate below 0.05 ms per full-screen-equivalent of coverage at 1080p (one nearest depth tap in one cascade, a cascade search
of at most four comparisons); inside "lit blended coverage <= 1.2 ms" (decision 13). Memory: none. No struct growth. D2 band not
required: no function Sponza runs changes (`fog.metal` and `shadows.metal` untouched; the new header is included only by
`transparency.metal`, whose pass is absent on Sponza); `tools/f16_exact.sh` `sponza-d2` `cmp`-identical instead.
Commands (runner takes the lock; every capture `--pipeline-sync`; command lines checked against `src/core/launch_options.cpp`, R19:
`--shadows csm` without RT is accepted with `--lighting legacy`; `--shadow-map-size 8192` is within the bound of `:1419-1421`;
the rig's environment is 0, `:1391`; `--debug-transparency-corrupt visibility` requires `--shadows rt|csm`, 03's refusal):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (5 min CPU)
- `python3 -I tools/f16_check.py --run --expect green --only lit-shadow@csm --out build/f16-check/t15b` (4 captures, 2 min GPU);
  `--family apple9 --only lit-shadow@csm`; `--validate --only lit-shadow@csm`
- `git diff --exit-code <start> -- shaders/fog.metal shaders/shadows.metal` (`<start>` = the commit this ticket's work starts from,
  recorded in the PR; 18b's edits of `shadows.metal` are already in it; seconds);
  `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f15_check.py --run --only
  'transmissive-shadow-*@csm' --expect green` (8 min GPU)
- `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t15b` and `cmp` of the five PFM against
  `build/f16-baseline/exact` (≈2 min); `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` ×4
  (plain and `EXTRA_ARGS=` each graph debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`,
  decision 12 "Regression"; ≈12 min).
Timebox and fallback: N/A (one comparison in a new header; nothing moved).
Out of this ticket: the lit OVF-1 gate on this rig (19, R5); the RT ray (15a); blended casters in the depth maps (18b, a blocker); the
fog's CSM lookup (unchanged); soft shadows, cascade blending and the transmittance map on transparent receivers (declared limits of
decision 06).

Proposed additions (for the planner):
1. Decision 06's sun row says "hard comparison" for the CSM lookup; the consequence that a transparent receiver inside the opaque
   path's 10 % cascade-blend region uses one cascade only is not named in 03's support table. Either 03 adds an id (e.g.
   `csm_lookup_on_transparent_fragments_hard_single_cascade`) or the planner states that `lighting_sun_one_unfiltered_shadow_ray`
   covers both sun modes. No gate depends on it (the fixture lies in cascade 0, doctest above).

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

## Round 3 changes

- OIT review M6 / directive S6: blocked by 18b (the blended pane is then in no CSM depth map, so the transparent receiver never meets
  its own depth), and the lookup uses the opaque receiver's rules — cascade by view depth (`shaders/shadows.metal:486`), normal offset
  `normalBiasWorld` along the geometric normal flipped to the sun (`:396-398`), slope-scaled bias (`:402-403`), one nearest tap with
  `shadowDepthVisible` — in a new header `shaders/shadow_csm_lookup.h`; Feasibility states the bias margin (1.7 mm + 0.9 mm against at
  most 0.8 mm of in-texel depth error).
- Consequence: `fogCsm` is no longer moved; `shaders/fog.metal` and `shaders/shadows.metal` stay byte-identical (acceptance), so the
  former fog-kernel 0 ULP check, the F13/F14 fog runs, the declared-duplication fallback and the D2 band are replaced by a `git diff`
  check and `tools/f16_exact.sh` (D2 runs no changed function).
- Cascade-boundary seam: a doctest proves the pane lies in cascade 0 below the opaque path's blend region; the single-cascade property
  outside the fixture goes to Proposed addition 1.
- OIT review m14: `visual_check` runs four times (plain and each of the three graph debug flags).
- Directive S9: "scenes without the feature" on the visibility path (`tools/f16_exact.sh`, five cases incl. Sponza D2 and `grid-sky`).
- Directive S13: Blocks line regenerated (45, 46 added; 18b's Blocks line now names 15b).

## Round 4 changes (planner, targeted review)

- Round 4 m5: precondition before LIT-2 is read: the `shadow` signal equals exactly 1 on the unoccluded part of the opaque reference pane (PCSS blocker search and filter, `shaders/shadows.metal:404-424`); a failing precondition voids the run, not the gate.

Orchestrator note (2026-11-27, brief 15b, after 15a's merge ffbe66ec; binding for this ticket's brief and for 16 / 17 / 19 / 26):
LEDGERED CHOICE against this ticket's "`shaders/transparency.metal` `transparency_lit_fs` ... No new entry point, no new pipeline
descriptor": the hard CSM lookup lives in its own module `shaders/transparency_lit_csm.metal` (`transparency_lit_csm_fs`,
`transparency_lit_csm_fs_vc`; header `shaders/shadow_csm_lookup.h`) with its own pipeline pair (`transparencyLitCsmMeshDesc` /
`transparencyLitCsmIndexedDesc`), selected once per run in `requestLit` / `prewarmLit` before 15a's RT pair. TRIO RULE: the
sun-visibility source is a per-run pipeline pair (lit 14a / RT 15a / CSM 15b); orthogonal terms (16 GI, 17 fog, 26) are runtime flags
inserted identically into all six bodies (lit, lit_vc, rt, rt_vc, csm, csm_vc); sibling host statements are pinned in order, never by
adjacency to another ticket's statements; merge order 15a -> 15b -> 16, 16 re-anchors on 15b. Reasons: an in-body CSM branch collides
with 15a's merged twin construction and changes 14a / 14b / 15a test lines; the modes are exclusive per run; CSM never runs with GI
(`--gi` requires `--rt on`). Costs, accepted: two more archive descriptors per (union, list bits) in the constant-28 class (decision
13's +8 % archive row, W10-R5), six bodies kept in step by the P1 pins of 15a and 15b, the cascade maps' longer lifetime in the
transient heap (brief 15b R8, judged against decision 13's 20 MiB row).

## Orchestrator note (2026-11-28, F4 (ii) coupling)

If the device battery applies the pre-fixed ICB fallback (2') through 26's F4 (ii), the same commit also sets `OVERFLOW_MODEL = "scalar"` in `tools/f16_keys/26.py` (ticket 26a1's runner switch for its `@overflow` keys), when 26a1 is merged. The same rule holds for 26's battery and 17's (5').
