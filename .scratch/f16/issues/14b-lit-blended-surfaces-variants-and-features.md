# 14b: Lit blended surfaces (part b): COLOR_0 and texture-transform variants, feature and textured measurements
Roadmap: F16.1   Blocked by: 14a — the fragment `transparency_lit_fs`, its signature `TRANSPARENCY_FRAGMENT_ARGS` and pipelines that this ticket specialises; 09b — the stages `transparency_mesh` / `transparency_vs` whose `_vc` twins this ticket adds (N7); 03 — the support ids `textured_surfaces_use_raster_derivatives` and `transparent_fragments_use_fast_resolve_module` (03's round-2 name); 04 — bench rigs, runner keys and the report-only key class (`"gated": False`); 01a — GPU lock and band tool; 01b — baselines (`build/reference-f16-base`, `build/f16-baseline/exact`, forced-Apple9 baselines)   Blocks: 19, 43, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device before the final battery (merges: daa5d68c, 14b1 072b2155; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): LIT-1 `vc-lit-blend` 1/1 (2/2 controls fail), `vc-unlit-blend` and `lit-textured-tt` keys met with failing controls, 18/18 keys; 18.14b1.b1 and 18.14b.d4-d8 PASS; PARTIAL: device gates met; open boxes: one LIT-1 statistics box open. Planning status before writing: ready (round 3 corrected). Second of two files split from ticket 14 (about one agent-day).

Objective: the Transparency pipelines are specialised exactly like the scene's opaque pipelines — `TEXTURE_TRANSFORM` (26) when a live
material carries per-slot KHR_texture_transform, `VERTEX_COLOR` (27) with the `_vc` stage twins when the scene has COLOR_0 — so that a
blended surface's coverage and colour include COLOR_0 and transformed textures; LIT-1 holds on a featureless COLOR_0 rig, and the
feature and textured cases, which decision 12 does not gate, are measured and published.

Contracts touched:
- `shaders/transparency.metal` (09b's stages, N7): `transparency_mesh_vc` and `transparency_vs_vc` (the stage-out gains
  `float4 color`, the pattern of `VertexOutVC`, `shaders/meshlet.metal:479-488`, and of the `_vc` vertex twins of
  `shaders/forward_plain.inc`), and `transparency_lit_fs_vc` = 14a's `TRANSPARENCY_FRAGMENT_ARGS` with the `_vc` stage-in; the
  fragment sets `surface.vertexColor = in.color` (`shaders/material_shading.h:50`, read only under `kVertexColor`); no slot is added
  or changed (02's tables, R1).
- `src/pipeline/forward_variants.cpp:136-160` `applyVertexColorTwins`: the rename is tied to the forward names (`:142`, `:153`): add
  the pairs `{transparency_mesh, transparency_lit_fs}` and `{transparency_vs, transparency_lit_fs}` so that `withVertexColor`
  (`:163-167`) renames both stages of a transparent pipeline (the indexed `_vc` descriptor exists whether or not 13b has landed: 13b's
  indexed draw uses it once both are in); the RT twin of 15a (`transparency_lit_rt_fs`) is added by 15a.
  `src/platform/metal/pipeline_cache.cpp:428-430` already strips `_vc` for `runsShadeSurface`.
- Pipeline construction in `TransparencyPasses` (14a): after `withMaterialFeatures(desc, union & MATERIAL_FEATURES_ALL)`, apply
  `withTextureTransform` when `union & FEATURE_UNION_TEXTURE_TRANSFORM` and `withVertexColor` when `union & FEATURE_UNION_VERTEX_COLOR`,
  in the order of `FeaturePipelines::handleFor` (`src/platform/metal/feature_pipelines.h:75-85`), the union being
  `SceneStore::pipelineFeatureUnion()` (`src/renderer/scene_store.h:170-172`); served final-only as in 14a (never `serve()`'s base
  fallback, `feature_pipelines.h:54-57`); the specialised descriptors join 22's readiness set (R7) through 09a's request list.
- Generator `tools/f15_vertex_color_check.py`: gains `--alpha-mode opaque|blend`, `--base-alpha A` (default 1) and `--no-plane` (the
  scene without the coloured plane: the backdrop-only twin `vc-unlit-blend/bg=1` that 19's OVF-1 precondition needs); without these
  arguments it writes byte-identical files (regression acceptance below).
- Archive: targeted update with the descriptors of the fixtures below (`--constant 28`), at most 6 more; budget as in 14a.
- No GPU struct, graph pass or argument-table change.

F16 path matrix:
- meshlet: LIT-1 on `vc-lit-blend`, acceptance below.
- indexed overflow: N/A here (R5): the unlit OVF-1 gate on `vc-unlit-blend/alpha=0.5` needs 13b's indexed draw; ticket 19 (blocked by
  13b and this ticket) runs it (0 ULP, control `overflow-opaque`) with 13b's precondition on `vc-unlit-blend/bg=1`.
- forced Apple9: `vc-lit-blend` pair with `--force-family apple9 --pipeline-sync`, same gate on the pair (N2: no preset-dependent pass).
- `--rt on/off`: gate at `--rt off`; `vc-lit-blend` rerun with `--rt on`: same gate.
- reconstruction: native = gate; MetalFX temporal: not tested for lit surfaces (N10, N21); MetalFX denoised: excluded (B3, A6; 20a tests
  the reactive-1 rule).
- fog / atmosphere / clouds: N/A — no term changes; 17 owns fog.
- mirrored instances: N/A here (19). runtime activation: 22 (a toggle of a COLOR_0 material uses these pipelines; the edit is applied
  only when they are final, R7).
- partial render: N/A — no imageblock change.
- async-compute and graph-transients: `vc-lit-blend-alpha1` with each flag == plain capture, 0 ULP.
- scenes without the feature (directive S9: on the visibility path): `tools/f16_exact.sh` (five visibility-path cases, Sponza D2 among
  them) PFM `cmp`-identical to `build/f16-baseline/exact`; the F15 COLOR_0 check `tools/f15_vertex_color_check.py` (opaque, visibility
  path) unchanged; descriptors of featureless scenes byte-identical (`ctest -R pipelines`). `visual_check` ×4 is the forward regression
  of decision 12 only.

Fixtures (1280×720, 128 frames, capture frame 127, fixed timestep, seed 1, static, `--pipeline-sync`):
- `vc-lit-blend-opaque` / `vc-lit-blend-alpha1` / `vc-lit-blend-nocolor`: the generated COLOR_0 plane of `tools/f15_vertex_color_check.py`
  (4 × 4 m, 5 × 5 vertices, two triangles per quad, colour c(i, j) = (i/4, j/4, (i+j) % 2, 1), metallic 0, roughness 1, no texture),
  seen head-on under the declared corpus rig of that tool, loaded with `--scene <dir>/plane.gltf --bench 4 --corpus-rig`;
  `--alpha-mode blend` for `-alpha1` (base alpha 1), `opaque` for `-opaque`; `-nocolor` the same without COLOR_0. Featureless and
  untextured (COLOR_0 is not a material feature: `withMaterialFeatures` keeps the fast module on both sides).
- `vc-unlit-blend` / `vc-unlit-blend-nocolor`: the tool's UNLIT plane (KHR_materials_unlit, base white) with BLEND alpha 1;
  `vc-unlit-blend/alpha=0.5` the same with `--base-alpha 0.5`, in front of the tool's backdrop; `vc-unlit-blend/bg=1` with
  `--no-plane` (used by 19).
- `lit-features-opaque` / `lit-features-alpha1` (bench of 04): 14a's `lit-grid` rig with the F15 `specular-grid-sun` materials
  (`src/testbench/material_validation.cpp:652-653`: ior per column, KHR_materials_specular per row).
- `lit-textured-opaque` / `lit-textured-alpha1` / `lit-textured-alpha1/tt-twin=1` (bench of 04): the `lit-grid` rig with a procedural
  512² base-colour checker (0.2 / 0.9, 16 checks per side, period 64 texels) and a constant tangent-space normal texture; column 0
  carries KHR_texture_transform offset (1/16, 0) (one check: colours swap); the `tt-twin=1` variant has no transform on column 0 and
  the inverted checker (0.9 / 0.2) there.

Reference: LIT-1 — the engine's own opaque path (`vc-lit-blend-opaque`, same flags: 14a's LIT-1 configuration with `--corpus-rig`);
fast module on both sides; no noise. Acceptance — the CPU reference of `tools/f15_vertex_color_check.py` (barycentric interpolation of
the vertex colours at the world point under each pixel centre, independent of the engine), unchanged. Band: 1-pixel silhouette band
of the plane.

Gates (decision 12, frozen, copied verbatim):
- [x] LIT-1 alpha 1 = opaque, shadows off — `e` over the surface mask minus a 1-pixel silhouette band: p99 <= 1 %, max <= 3 %, on
      `vc-lit-blend` — negative controls: sun term dropped from the blended path (`--debug-transparency-corrupt sun`; the plane is
      sun-lit, expected `e` ≈ 100 % on most of the mask), and `vc-lit-blend-nocolor` against `vc-lit-blend-opaque` (COLOR_0 ignored:
      expected `e` > 50 % where the colour is below 0.5), each must exceed max 3 %.
Ticket acceptance:
- [x] `vc-unlit-blend` (alpha 1): max |engine − CPU reference| <= 0.004 over the sampled pixels (the F15 predicate) — control:
      `vc-unlit-blend-nocolor` must fail it (error > 0.1).
- [x] `lit-textured-alpha1` column 0 vs `lit-textured-alpha1/tt-twin=1` column 0: max abs <= 2e-3 over the column mask minus a 1-pixel
      band (identical texels, bilinear weights of `uv + 1/16` vs `uv` differ by rounding only) — control: `lit-textured-alpha1` with
      the transform but the non-inverted checker on the twin side must differ (> 0.5 on half the checks).
- [ ] `lit-features` and `lit-textured`: LIT-1 statistics (p99, max, mean of `e`) measured and published in `docs/opt-log.md`, **not
      gated** (decision 12: feature scenes resolve the opaque side in the exact module while transparent fragments run the fast module;
      textured surfaces differ by raster vs analytic derivatives); runner keys of the report-only class of 04 (`"gated": False`).
      Support ids (03's names, R1 / R27): `transparent_fragments_use_fast_resolve_module` and `textured_surfaces_use_raster_derivatives`
      in the `alphaBlend` entry. — open at the final battery (attempt 6): LIT-1 statistics are measured on the final binary (18.1 `lit-stats`: `lit-features` p99 0.00090 / max 0.00241, `lit-textured` p99 0.0684 / max 0.845, not gated) but not published in `docs/opt-log.md` (no entry)
- [x] The generator without the new arguments writes byte-identical files (`cmp` against the base tree's output).
- [x] `fallbackDraws == 0`; API + shader validation 0 messages on `vc-lit-blend-alpha1` and `lit-textured-alpha1`.

Feasibility: `vc-lit-blend` differs from 14a's gated rigs only by the colour stream, which enters both paths through the same
`surface.vertexColor` multiplication; interpolation differs by float rounding (head-on plane, constant colour per vertex). The twin
check of the transform compares two samplings of the same texels; the half-float row adds 2^-11.
Identity: featureless scenes unchanged (descriptors byte-identical, `visual_check` 0 px, `f15_check` and the F15 COLOR_0 check
`tools/f15_vertex_color_check.py` unchanged for opaque materials); fixtures new. Resolve module: fast on both sides of LIT-1.
Determinism: bit-reproducible.
Cost: no shader work beyond the existing COLOR_0 and transform code paths of `shadeSurface`, compiled only in scenes that use them.
No memory, no struct growth. D2: no code Sponza runs changes (`forward_variants.cpp` changes descriptor construction only for
transparency names: the D2 `PIPELINES` line must show the same request and hit counts as the base); band not required.
Commands (runner takes the lock; `--pipeline-sync` by the runner; command lines checked against `src/core/launch_options.cpp`, R19:
`--corpus-rig` requires `--bench 4` and a glTF `--scene`, `:1382`; no F10+ flag):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (5 min CPU; `tests/test_forward_variants.cpp`
  gains the transparency `_vc` pairs)
- `python3 -I tools/f16_check.py --run --expect green --only vc-lit-blend --only vc-unlit-blend --only lit-textured-tt --out
  build/f16-check/t14b` (8 captures + 3 controls, 3 min GPU); `--report-only --only lit-features --only lit-textured` (4 captures,
  2 min); `--family apple9 --only vc-lit-blend`; `--validate`
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` ×4 (plain and `EXTRA_ARGS=` each graph
  debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈12 min);
  `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t14b` and `cmp` against `build/f16-baseline/exact`
  (≈2 min); `tools/archive_check.sh build/release build/reference-f16-base` (01b's Release references), `tools/variant_check.sh
  build/release` (15 min); `python3 -I tools/f15_vertex_color_check.py
  --run` (regression, 3 min).
Timebox and fallback: N/A (existing variant mechanisms).
Out of this ticket: the unlit OVF-1 gate on `vc-unlit-blend/alpha=0.5` (19, R5); the RT fragment twin's `_vc` form (15a); fog (17);
decals on blended surfaces (declared excluded); corpus baselines (43).

Proposed additions (for the planner):
1. `tools/f16_check.py` (ticket 04) must accept glTF-scene keys (`--scene <gltf> --bench 4 --corpus-rig`) for the `vc-*` keys.

Round 1 changes: split from 14 (part b); the exact-module fragment of the former 14b is removed (spec "Lighting of transparent
fragments", decision 06 "Module"; O-M6); `lit-features` and `lit-textured` reported, not gated (decision 12, O-M5); LIT-1 gated on a
featureless COLOR_0 rig; OVF-1 unlit form with a control that can fail (M3); M2/A6 and N10 in the path matrix; N7 stage twins;
N17 dependencies (01a/01b, 04).

## Round 2 changes

- R5 (gate-only edge 14b ← 13b named by the decals-closure review): removed; the unlit OVF-1 gate on `vc-unlit-blend/alpha=0.5` moves
  to ticket 19 with 13b's background precondition (round-2 OIT review m9) on the new `vc-unlit-blend/bg=1` twin (`--no-plane`).
- m7: the "transparent-module" declaration has the support id `transparent_fragments_use_fast_resolve_module` (03's round-2 name,
  R27); the raster-derivative id is 03's `textured_surfaces_use_raster_derivatives`.
- m11: stale "13" references renamed (13b).
- R1: no slot is declared here; Proposed addition 1 about the report-only key class removed (04 has it).
- R19: commands checked (`--corpus-rig` rule).

## Round 3 changes

- OIT review m13: `archive_check` uses `build/reference-f16-base` (01b, Release); `build/reference-release` is produced by no ticket.
- OIT review m14: `visual_check` runs four times (plain and each of the three graph debug flags, decision 12 "Regression").
- Directive S9: "scenes without the feature" runs on the visibility path (`tools/f16_exact.sh` five cases incl. Sponza D2, the F15
  COLOR_0 check); `visual_check` is kept as the forward regression only.
- Directive S13: Blocks line regenerated (46 added; 19, 43, 45 are the tickets whose Blocked-by lines name 14b).
