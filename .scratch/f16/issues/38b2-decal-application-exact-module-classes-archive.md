# 38b2: Decal application in the exact-module resolve and the material-binning classes; targeted archive update of every DECALS pipeline
Roadmap: F16.4   Split from ticket 38b (directive N16): 38b1 = hook, sites, readiness, constant decals, DEC-1..3 on featureless rigs;
38b2 = exact-module copies, binning classes, archive.
Blocked by: 38b1 — the hook, the `FEATURE_UNION_DECALS` marker, the readiness rule, the decal stage, rigs and keys; 01a — GPU lock,
`tools/f16_archive_metrics.py` (descriptor count and slice offsets), `tools/f16_exact.sh`; 01b — `build/reference-f16-base`,
`build/f16-baseline/exact` and the forced-Apple9 baselines; 03 — `--decals off` (the HDR control) and the `decals` support ids this
ticket first verifies (`class_pipelines_compile_on_demand_with_material_binning`; `volumetric_subsurface_walk_ignores_decal_base_color`,
which 03 lists under 38b1, is verified on this ticket's feature rig); 04 — the runner
and bench class in which the `decal-features-restir` rig and its keys are registered.
Blocks: 38c (its activation check needs the resolve and guides `DECALS` descriptors in the archive), 45, 46
Status: ready (round 2 corrected)

Objective: a scene with decals AND material features (exact resolve module) or with `--material-binning on` is decorated exactly like
the featureless scenes of 38b1: the exact-module resolve pipelines (specialised and all-lobes), the feature guides kernels, the legacy
class pipelines and the feature class bins carry `DECALS`; DEC-1 holds in the exact module on `decal-features-restir`; every `DECALS`
pipeline of 38b1 and 38b2 that a product run can request at activation is in the archive (targeted update, <= 24 descriptors).

## Contracts touched
- `src/platform/metal/feature_pipelines.h:41`: `tt` also keeps `FEATURE_UNION_DECALS`, so the all-lobes fallback of a feature scene
  (`:44-47`) carries `DECALS` while the specialised pipeline compiles (otherwise the all-lobes frame would be undecorated and the
  readiness rule of 38b1 would defer it). `:63-68` `requestBoth`: forwards `FEATURE_UNION_DECALS` with the all-lobes request (today
  `:67` forwards only `FEATURE_UNION_TEXTURE_TRANSFORM`), so a harvest records the all-lobes `DECALS` twin.
- `src/platform/metal/visibility_renderer.cpp`:
  - legacy class handles `servedResolve_[i]` (`:221-230`, constant 21, featureless scenes with `--material-binning on`): served with
    38b1's `decalShade` instead of `shadeMask`; `useBinning_` (`:276-277`) then requires the `DECALS` class handles final, otherwise
    the generic dispatch (which carries `DECALS`) serves the frame: decorated either way;
  - harvest path `requestBoth` (`:241-247`): `decalShade`, so both lighting paths' exact `DECALS` pipelines are harvested;
  - class bins `binPipeline` (`:100-123`): key bit 61 = decals (bits 0-15 mask, 16 overflow, 17-18 sss, 19 texture transform, 20-28
    drop-lobes (a 9-bit feature mask), 60 vertex colour: `:103`), `describe` applies `withDecals` after `withVertexColor` (`:111-112`). While a class bin is
    not final the frame uses the union-served generic dispatch (`:259-261`), which carries `DECALS`: decorated, never a wrong image.
- `src/platform/metal/direct_lighting_passes.cpp:127-128`: unchanged from 38b1 (the marker already rides `shadeUnion`); with lobes
  the guides kernel is served specialised or all-lobes with `DECALS` through the `:41` change.
- Readiness rule of 38b1 (`decalsReady`, directive R20) extended: the class handles in use (legacy classes or feature bins) are site
  handles, requested through 38b1's `FeaturePipelines::request` and tested with `isFinal` before the marker reaches `serve`; with the
  changes above every handle the frame can be served by carries `DECALS`, so the frames counted by 38b1 under `--material-binning on`
  disappear (`decals.deferred_frames_total == 0` under `--pipeline-sync`).
- Exact module: no source edit. `shaders/material_passes_exact.metal:10-12` re-includes `visibility_resolve.metal` in `phx_exact`;
  the hook and the `kDecals` site statements of 38b1 are inside the exact region (`material_shading.h:35` .. `:1415`), so
  `phx_exact::visibility_[lit_]resolve` + constant 29 apply the same code with safe maths. Only those two kernels have an exact twin
  (`src/pipeline/forward_variants.cpp:86-89`); `material_lighting_guides` runs fast maths in every scene (F15 state).
  `--debug-material-module fast|exact|exact-all` keep their meaning for the `DECALS` pipelines.
- Pipeline descriptors (all = an existing descriptor + constant 29 = 1), the full archive list of the decal resolve sites:
  | # | descriptor | from |
  |---|---|---|
  | 2 | `visibility_resolve`, `visibility_lit_resolve` (base module, generic) | 38b1 |
  | 1 | `material_lighting_guides` (base module) | 38b1 |
  | 8 | `visibility_resolve` / `visibility_lit_resolve` x constant 21 = 0..3 (legacy classes) | 38b2 |
  | 4 | `phx_exact::visibility_resolve` / `phx_exact::visibility_lit_resolve` with constant 22 = the rig's union and = `MATERIAL_FEATURES_ALL` | 38b2 |
  | 2 | `material_lighting_guides` with constant 22 = the rig's union and = `MATERIAL_FEATURES_ALL` | 38b2 |
  Total 17 (<= 24). Not archived (declared, as the spec says): feature class bins with `DECALS` (`tools/material_class_archive.py`
  accepts only planned class pipelines, `:8-15`), compiled on demand; `visibility_adaptive` / `visibility_tile` never get `DECALS`
  (N3). Overflow fragments and receivers: 38c (own targeted update).
- Targeted archive update: harvest `decal-footprint` (R and U), `decal-footprint` with `--material-binning on`, and
  `decal-features-restir` with `--harvest-pipelines RAW`; normalise as `tools/harvest_pipelines.sh`;
  `tools/filter_pipeline_harvest.py RAW --constant 29 --skip-present shaders/pipelines.mtl4-json --output KEPT` (`:1-15`);
  `tools/merge_pipeline_harvests.py --output MERGED shaders/pipelines.mtl4-json KEPT...`; `jq -S . MERGED >
  shaders/pipelines.mtl4-json`. The `pipelines script` unit test is regenerated with it; `tools/material_class_archive.py check`
  must still pass (no new MATERIAL_FEATURES value: the rig's union is clearcoat = 2, already archived — 43 specialised function
  descriptors of `shaders/pipelines.mtl4-json` on this tree carry constant 22 = 2, `jq` count — so the `archived_permutations` budget
  of `tools/material_class_archive.py:64-93` is unchanged; constant 29 is not constant 22).
- Graph, barriers, graph key: unchanged from 38b1 (same passes; the class-binned resolve passes read the masks like "Material
  resolve": the read added by 38b1 is declared on every resolve pass the binning path records, `visibility_renderer.cpp:556-610`).
- Declared exclusion verified here (review round 2 m5): the volumetric-subsurface RT walk recomputes the subsurface colour from
  `materials[]` (`shaders/material_shading.h:1262-1264`, `shaders/subsurface_walk.metal:266`), so a decal's base colour does not reach
  the walk's diffuse on a subsurface receiver; 03's id `volumetric_subsurface_walk_ignores_decal_base_color` (declared by 38b1).
- Consumers: as 38b1; new here the lobe guide (`visibility_resolve.metal:518`): unchanged by decals (feature parameters are not decal
  channels), proven by `--debug-lobe-guide 1` PASS on the feature rig.

## F16 path matrix
- meshlet: every item. indexed overflow: 38c (its feature receiver `forward_di_receiver_guide_fs`).
- forced Apple9 (N2): `decal-features-restir` with `--force-family apple9 --pipeline-sync`: DEC-1 verdict on the guide captures,
  `guide-*` 0 ULP native vs Apple9 (no preset in the guides kernel), `fallbackDraws == 0`, effective capabilities apple9.
- `--rt on/off`: R (`--rt on`) for the feature rig; the binning rig in U (`--rt off`) and R.
- reconstruction: native. MetalFX temporal (N10, U mode; the unlit path also runs the exact module for feature scenes):
  `decal-features-unlit` pair with `--post --upscaler temporal`: 0 px. MetalFX denoised: excluded (owner B3).
- fog / atmosphere / clouds: N/A here (38b1 covers the shared code; the exact module does not change those passes).
- mirrored instances: N/A here (38b1 `decal-footprint-mirrored`; same code in the exact module).
- runtime activation: the archive part is verified by 38c's activation check (its blocker); here `tools/archive_check.sh` passes and
  a `decal-footprint` run without `--pipeline-sync` reports 0 archive misses for the 17 descriptors once warm.
- partial render: N/A — compute kernels.
- async-compute and graph-transients: `decal-features-restir` with each flag: `guide-albedo` 0 ULP against the plain run.
- scenes without the feature: descriptors without constant 29 unchanged, 0 px (below).

## Fixture (decal stage, modes and base command of 38b1; 1280x720, 128 frames, capture of frame 127, seed 1, `--pipeline-sync`)
- `decal-features-restir` (A) / `decal-features-restir-ref` (B): rig `decal-equals-material-restir` of 38b1 with the sphere material
  given a clearcoat (factor 1, roughness 0.1, no texture) on BOTH sides (feature union = clearcoat != 0: exact-module resolve, guides
  kernel specialised); the decal changes only the base parameters (colour, roughness, metallic, occlusion 1). `-unlit` twin (U) for
  the MetalFX temporal item.
- `decal-footprint` (38b1) with `--material-binning on`, in U and in R (legacy classes, featureless).
- `decal-features-binned-restir`: `decal-features-restir` A with `--material-binning on` (feature class bins with `DECALS`, compiled
  on demand).

## Reference
DEC-1: the engine itself (rig B), as 38b1. Binning: the same rig without `--material-binning` (the generic dispatch of 38b1, itself
gated by DEC-1..3). No noise. Independent validation: `--debug-material-module exact-all` on `decal-footprint` gives the guides of the
default run bit for bit (the guides kernel is fast in both) and DEC-2 of 38b1 holds on its exact-module HDR-independent guides.

## Gates (frozen before measurement; verbatim from decisions/12)
- [ ] DEC-1 decal = material | the same object with the decal's parameters as its material; both sides carry a decal (the reference
      side's decal is parked out of view) so both run `DECALS` pipelines; occlusion 1 | HDR in unlit (no lighting module), clustered DI
      and ReSTIR DI modes (each with GI, reflections, AO and denoise off, no local lights); guides and the `direct` signal in DDGI and
      RT-reflection modes (secondary hits do not see decals: declared, the HDR difference is published) | 0 px — negative control:
      decal applied after the guides. Realised on `decal-features-restir` (R, exact module): HDR 0 px and the four `guide-*` captures
      0 px; and on `decal-features-unlit` (U, exact module): HDR 0 px. Negative controls (directive R21, review round 2 M2, as 38b1):
      the guide captures of the R pair — "decal applied after the guides" (`--debug-decals-corrupt after-guides`), key
      `dec-equal-features-after-guides`, must differ; the HDR of the R and U pairs — the `--decals off` arm (A with `--decals off`
      against B), key `dec-equal-features-decals-off`, must differ (> 0 px on the sphere: stage grey against (0.8, 0.2, 0.1)).
Ticket acceptance:
- [ ] `decal-features-restir`: `--debug-lobe-guide 1` PASS on both sides (the lobe guide is unchanged by decals).
- [ ] Binning: `decal-footprint` with `--material-binning on` (U: HDR; R: HDR and `guide-*`) 0 px against the same rig without it;
      `decal-features-binned-restir` 0 px against `decal-features-restir` A; `decals.deferred_frames_total == 0` under
      `--pipeline-sync` in every run. Negative control `binning-no-marker` (the class handles served without the marker, a test-only
      environment switch `PHOSPHOR_DIAGNOSTIC_DECAL_CLASS_NO_MARKER=1`): the binned run must count deferred frames and differ.
- [ ] Archive: the harvest-filter-merge adds exactly the 17 descriptors of the table (`tools/f16_archive_metrics.py --script`:
      2663 + earlier F16 additions + 17 <= 2876), `tools/material_class_archive.py check` passes, `tools/archive_check.sh` passes,
      `tests/test_pipeline_script` green; a `decal-footprint` run in R without `--pipeline-sync` reports `archiveMisses == 0` after
      warm-up — negative control: the same run with `--no-pipeline-archive` reports the misses as compiles.
- [ ] API + shader validation clean on `decal-features-restir`; `GPU allocations` 0 in measured frames.

## Feasibility
The exact module is the same source compiled with safe maths, contraction off and precise builtins: the argument of 38b1 (both sides
execute the same machine code on equal inputs once the decal statement has written bit-equal parameters) holds within that module; it
is the module F15 proved bit-equal between class and all-lobes pipelines. Binning changes which pipeline resolves a pixel, not the
decal arithmetic: a class pipeline of the base module is the same specialisation family as the generic kernel for featureless scenes
(the F15 class equivalence, 0 px / 0 ULP); for feature bins the exact module makes class and all-lobes bit-equal (F15.2).

## Identity
0 px within the exact module (`decal-features-*`) and within the fast module (binning of featureless rigs).

## Determinism
Bit-reproducible (same arguments as 38b1).

## Cost
Host-side serving changes only; no shader edit. Scenes with decals and features pay the exact module's cost already paid without
decals plus 38b1's hook. Budget: covered by 38b1's measurement on `cost-decals` (featureless); not re-measured. D2 band: N/A — no
shader change, and for scenes without decals the served masks and descriptors are unchanged (proof: `tools/f16_exact.sh` 5 PFM
byte-identical, D2 `PIPELINES` line equal to the base). Archive: +17 descriptors (phase budget 2663 -> <= 2876, decision 13);
slice offset measured by 45. Struct growth: none.

## Commands (one GPU process under the shared lock; every capture uses `--pipeline-sync` unless stated)
```
F16="uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --out build/f16-check"
$F16 --run --expect green --only dec-equal-features --only decal-features-unlit-temporal --only decal-features-lobe-guide   # ~12 captures, ~4 min
$F16 --run --expect red   --only dec-equal-features-after-guides --only dec-equal-features-decals-off      # both must differ
$F16 --run --expect green --only decal-binning-unlit --only decal-binning-restir --only decal-features-binned              # ~3 min
$F16 --run --expect red   --only decal-binning-no-marker
$F16 --run --expect green --family apple9 --only dec-equal-features                                                        # ~2 min
# targeted archive update (~5 min, 4 harvest runs)
B="build/release/phosphor --scene procedural --bench 2 --render-path visibility --geometry-path mesh --resolution 1280x720 --frames 32 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync"
U="--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off"
R="--rt on --shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise off"
python3 tools/gpu_lock.py $B --material-scenario decal-footprint-unlit $U --harvest-pipelines build/f16-harvest/38b2-u.json
python3 tools/gpu_lock.py $B --material-scenario decal-footprint $R --harvest-pipelines build/f16-harvest/38b2-r.json
python3 tools/gpu_lock.py $B --material-scenario decal-footprint $R --material-binning on --harvest-pipelines build/f16-harvest/38b2-bin.json
python3 tools/gpu_lock.py $B --material-scenario decal-features-restir $R --harvest-pipelines build/f16-harvest/38b2-feat.json
# RAW below = each of the four files, normalised with jq -S '.libraries |= map(.path = "@PHOSPHOR_METALLIB@")' as tools/harvest_pipelines.sh does
python3 -I tools/filter_pipeline_harvest.py RAW --constant 29 --skip-present shaders/pipelines.mtl4-json --output KEPT
python3 -I tools/merge_pipeline_harvests.py --output MERGED shaders/pipelines.mtl4-json KEPT && jq -S . MERGED > shaders/pipelines.mtl4-json
cmake --build build/release -j 8 && ctest --test-dir build/release -R "pipeline" --output-on-failure      # archive rebuild ~8 min CPU, outside any timing window
python3 -I tools/material_class_archive.py check --plan build/release/generated/pipeline/material_class_plan.json --archive shaders/pipelines.mtl4-json
python3 -I tools/f16_archive_metrics.py --script shaders/pipelines.mtl4-json --archive build/release/shaders/phosphor-archive.metallib
python3 tools/gpu_lock.py tools/archive_check.sh build/release build/reference-f16-base && python3 tools/gpu_lock.py tools/hitch_check.sh build/release   # ~10 min
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base   # also EXTRA_ARGS=--debug-async-compute, --debug-graph-transients
python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact-38b2 && for f in build/f16-exact-38b2/*.pfm; do cmp "$f" build/f16-baseline/exact/$(basename "$f"); done
python3 tools/battery_pause.py --rest 120 --low 40 --high 60    # between blocks
```
GPU about 45 min; CPU archive build about 8 min (never inside a timing window).

## Timebox and fallback
One day. If an exact-module `DECALS` pipeline does not reproduce DEC-1 bit for bit, diagnose with `--debug-material-module exact-all`
against the fast module; no threshold change. If the archive budget would be exceeded, the phase stops and asks (owner H3).

## Effect on existing checks
`visual_check`, F13/F14 corpus, `f15_check`, Sponza D2: no pipeline without a decal row receives constant 29; the archive diff contains
only the 17 added entries with constant 29 (checked by `jq` on the diff); `tools/material_class_archive.py check` and the F15.2
permutation equivalence keep their results (class pipelines without decals unchanged); 0 px.

## Out of this ticket
The hook, featureless rigs, DEC-2 / DEC-3: 38b1. Overflow fragments, receivers and their archive entries, activation hitch: 38c.

## Names cited from 03 (directive R1)
- Support id `volumetric_subsurface_walk_ignores_decal_base_color` (03's `decals` entry). The binning id `class_pipelines_compile_on_demand_with_material_binning` already exists in 03 (the stale proposal of
  round 1 is removed, review round 2 m14).

## Round 1 changes
M15 + N16 (split from 38b: exact module, binning classes, archive), B1 (feature rig in R and U, environment 0, no local light), N3
(adaptive / tile descriptors removed from the archive list), N2 (forced Apple9 on guide captures), N10 (MetalFX temporal on U),
N17 (Blocked by 38b1, 01, 04 with reasons), A1 (no band of its own: no shader change).

## Round 2 changes
- Review round 2 M2 (inherited) / directive R21: the HDR of `decal-features-restir` and `decal-features-unlit` gets the `--decals off`
  control (`dec-equal-features-decals-off`); after-guides stays on the guide captures.
- Review round 2 m14: the stale support-id proposal removed (03 has the binning id).
- Review round 2 risk note (checklist column 1): the clearcoat union is already an archived MATERIAL_FEATURES value (43 descriptors on
  this tree), so `material_class_archive.py check` keeps its permutation count.
- Review round 2 m5: the subsurface-walk base-colour exclusion cites 03's id `volumetric_subsurface_walk_ignores_decal_base_color`.
- Directive R20: class handles join `decalsReady` through `FeaturePipelines::request` + `isFinal`. R4 / R6: Blocked by 01a / 01b, and 03
  (control option, support ids). R19: the harvest and capture commands use modes U and R of 38b1, accepted by
  `src/core/launch_options.cpp` (`:1334-1335` allows `--material-binning on` with lighting; `:1371-1372` `--rt on` in R; `:1391`
  environment 0).
