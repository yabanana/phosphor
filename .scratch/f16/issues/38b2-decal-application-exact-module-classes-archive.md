# 38b2: Decal application in the exact-module resolve and the material-binning classes; targeted archive update of every DECALS pipeline
Roadmap: F16.4   Split from ticket 38b (directive N16): 38b1 = hook, sites, readiness, constant decals, DEC-1..3 on featureless rigs;
38b2 = exact-module copies, binning classes, archive.
Blocked by: 38b1 — the hook, the `FEATURE_UNION_DECALS` marker, the readiness rule, the decal stage, rigs and keys; 01a — GPU lock,
`tools/f16_archive_metrics.py` (descriptor count and slice offsets), `tools/f16_exact.sh`; 01b — `build/reference-f16-base`,
`build/f16-baseline/exact` and the forced-Apple9 baselines; 03 — `--decals off` (the HDR control) and the `decals` support ids this
ticket first verifies (`class_pipelines_compile_on_demand_with_material_binning`; `volumetric_subsurface_walk_ignores_decal_base_color`,
which 03 lists under 38b1, is verified on this ticket's feature rig); 04 — the runner
and bench class in which the `decal-features-restir` rig and its keys are registered.
Blocks: 38c, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device (wave 9, 2026-11-25: engine side a76e21de, runner side brief 38b4 merged later, 8d78fdfb; residues W5-R2, W9-R1): doctests, MSL syntax, the base-AIR gate, the CPU archive build with four material modules and the metal-tt single-entry probe green; review running; no box is ticked — DEC-1 in the exact module and with binning, the controls, the harvest and the archive update wait for the final battery. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): DEC-1 3/3 (3 controls, all fail), 14/14 keys (`decal-binning-unlit` / `-restir` with the `binning-no-marker` control failing, `decal-features-lobe-guide`); 22.38b2.e (API layer only: mode R runs `--rt on`), 6.1 archive_check and row 25 (2830 descriptors against 2876) PASS; the harvest-diff checks and the archive-miss counts of the six no-sync product runs have no battery step, and the validation / GPU-allocation clause of `decal-features-restir` stays open; PARTIAL: device gates met; open boxes: archive harvest-diff / miss-count checks without step; shader validation not run on its RT rig (battery rule); GPU allocations 0 not evidenced on the capture rig. Planning status before writing: ready (round 3 corrected) — one agent-day, one result (every resolve site that a product run with decals can be served by
carries `DECALS`, and the archive holds the harvested set), one owner. Nothing built yet.

Orchestrator note (2026-11-25, brief 38b1, reviewed; binding for this ticket's brief): 38b1 applies decals through `#ifdef PHOSPHOR_DECAL_MODULE` blocks compiled only in a NEW shader module (`shaders/material_passes_decals.metal`, functions `phx_decal::…`, plus function constant 29), not through `if (kDecals)` branches in existing functions, so the existing modules' AIR stays byte-identical (gate 38B1-BASE-AIR). The decal arithmetic lives in `src/renderer/decal_apply.h` (C++ / MSL, `PHOSPHOR_FP_STRICT`); `shaders/decal_hook.h` only copies values (a doctest forbids arithmetic there). Where this ticket's text below says otherwise, this note wins: the "exact module: no source edit" and "no shader change; D2 band N/A" lines no longer hold — this ticket adds a module `material_passes_exact_decals.metal` built with `-fmetal-math-mode=safe` (a FLAG: also the per-file flag tables of `tools/archive_check.sh` and `src/platform/metal/shader_reloader.cpp`), its descriptor families are `phx_decal::…` and an exact-decal prefix (the guides kernel with constant 22 is `phx_decal::material_lighting_guides`), and in `binPipeline` → `describe` (`visibility_renderer.cpp`) `inExactModule` runs LAST, so the decal mapping must also map `phx_exact::X` (else an exact bin gets a fast kernel; `tools/exact_module_archive.py` keys on `phx_exact::`). Until this ticket lifts 38b1's rule, scenes with material features, `--material-binning on` and `--debug-material-module exact-all` are counted and warned, never decorated — the Reference and the "Timebox and fallback" DEC-1 diagnosis below cannot rely on `exact-all` decorating before then.

Objective: a scene with decals AND material features (exact resolve module) or with `--material-binning on` is decorated exactly like
the featureless scenes of 38b1: the specialised exact-module resolve pipelines, the specialised feature guides kernel, the legacy
class pipelines and the feature class bins carry `DECALS`; DEC-1 holds in the exact module on `decal-features-restir`; every `DECALS`
pipeline of 38b1 and 38b2 that a product run requests at activation is in the archive (targeted update: the harvested set, directive
S4), and none that no product run requests.

## Contracts touched
- `src/platform/metal/feature_pipelines.h`: NOT changed (review round 3 M3, directive S4). Under 38b1's readiness rule the marker
  reaches `serve` only once the specialised `DECALS` handle is final, so `serve` returns it at `:43` and never asks for an all-lobes
  handle (`:44-47`): an all-lobes `DECALS` twin would never be requested by a product run, so neither the `tt` filter (`:41`) nor
  `requestBoth` (`:63-68`) forwards the marker, and no all-lobes `DECALS` descriptor is archived.
- `src/platform/metal/visibility_renderer.cpp`:
  - legacy class handles `servedResolve_[i]` (`:228-237`, constant 21, featureless scenes): served with 38b1's `decalShade` only while
    `binning_` (`--material-binning on`) is set, with `shadeMask` otherwise — `serve` is called for the four classes every frame
    (`:233`), and a featureless scene without binning must keep requesting nothing (`serve` returns the base handle for mask 0, `:37`);
    these class handles join `decalsReady` (below), so `useBinning_` (`:276-277`, all class handles final) uses class pipelines only
    when they carry `DECALS`;
  - harvest path `requestBoth` (`:241-247`): unchanged (it keeps `shadeMask`; the harvest of this ticket records only what the product
    runs below request, directive S4);
  - class bins `binPipeline` (`:100-123`): key bit 61 = decals (bits 0-15 mask, 16 overflow, 17-18 sss, 19 texture transform, 20-28
    drop-lobes (a 9-bit feature mask), 60 vertex colour: `:103`), set while `decalsReady`; `describe` applies `withDecals` after
    `withVertexColor` (`:111-112`). The bins are requested directly (`pipelines_.request`, not `serve`): while a `DECALS` bin is not
    final, `useBinning_` is false (`:272-274`) and the union-served generic dispatch (`:259-261`), which carries `DECALS`, serves the
    frame: decorated, never a wrong image, no fallback use counted. Feature bins are therefore not members of `decalsReady`.
- `src/platform/metal/direct_lighting_passes.cpp:127-128`: unchanged from 38b1 (the marker already rides `shadeUnion`); with lobes the
  guides kernel is served specialised with `DECALS` (slot 200) once final.
- Readiness rule of 38b1 (`decalsReady`, directive R20) extended: with `--material-binning on` on a featureless scene the four legacy
  class handles with `DECALS` are site handles, requested through 38b1's `FeaturePipelines::request` and tested with `isFinal` before
  the marker reaches their `serve` call (a non-final compute handle served with the marker would call `noteFallbackUse()`,
  `feature_pipelines.h:56`); every handle the frame can be served by then carries `DECALS`, so the frames counted by 38b1 under
  `--material-binning on` disappear (`decals.deferred_frames_total == 0` under `--pipeline-sync`).
- Exact module: no source edit. `shaders/material_passes_exact.metal:10-12` re-includes `visibility_resolve.metal` in `phx_exact`;
  the hook and the `kDecals` site statements of 38b1 are inside the exact region (`material_shading.h:35` .. `:1415`), so
  `phx_exact::visibility_[lit_]resolve` + constant 29 apply the same code with safe maths. Only those two kernels have an exact twin
  (`src/pipeline/forward_variants.cpp:86-89`); `material_lighting_guides` runs fast maths in every scene (F15 state).
  `--debug-material-module fast|exact|exact-all` keep their meaning for the `DECALS` pipelines.
- Pipeline descriptors (all = an existing descriptor + constant 29 = 1): the archive receives THE HARVESTED SET of the product runs
  below (directive S4: the count is the harvest's result, not fixed in advance). Expected families, each tied to the run that requests
  it:
  | family | requested by the product run |
  |---|---|
  | `visibility_resolve` (base module, generic) | `decal-footprint-unlit` (U) |
  | `visibility_lit_resolve` (base module, generic) and `material_lighting_guides` (base module) | `decal-footprint` (R) |
  | `visibility_resolve` x constant 21 = 0..3 (legacy classes) | `decal-footprint-unlit` with `--material-binning on` (U) |
  | `visibility_lit_resolve` x constant 21 = 0..3 (legacy classes) | `decal-footprint` with `--material-binning on` (R) |
  | `phx_exact::visibility_resolve` with constant 22 = the rig's union (clearcoat, 2) | `decal-features-unlit` (U) |
  | `phx_exact::visibility_lit_resolve` and `material_lighting_guides`, each with constant 22 = 2 | `decal-features-restir` (R) |
  Not archived (declared): any all-lobes (`MATERIAL_FEATURES_ALL`) `DECALS` descriptor (never requested, above); feature class bins with
  `DECALS` (`tools/material_class_archive.py` accepts only planned class pipelines, `:8-15`), compiled on demand (the generic dispatch
  serves meanwhile); `visibility_adaptive` / `visibility_tile` never get `DECALS` (N3); feature unions other than the rig's (compiled on
  demand, counted in `decals.deferred_frames_total`). Overflow fragments and receivers: 38c (own targeted update).
- Targeted archive update: harvest the six product runs of the table with `--harvest-pipelines RAW` (each WITHOUT any harvest-only
  request: the request list is the product run's); normalise as `tools/harvest_pipelines.sh`;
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
  each of the six harvested product runs, re-run without `--pipeline-sync`, reports 0 archive misses once warm.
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
- [x] DEC-1 decal = material | the same object with the decal's parameters as its material; both sides carry a decal (the reference
      side's decal is parked out of view) so both run `DECALS` pipelines; occlusion 1 | HDR in unlit (no lighting module), clustered DI
      and ReSTIR DI modes (each with GI, reflections, AO and denoise off, no local lights); guides and the `direct` signal in DDGI and
      RT-reflection modes (secondary hits do not see decals: declared, the HDR difference is published) | 0 px — negative control:
      decal applied after the guides. Realised on `decal-features-restir` (R, exact module): HDR 0 px and the four `guide-*` captures
      0 px; and on `decal-features-unlit` (U, exact module): HDR 0 px. Negative controls (directive R21, review round 2 M2, as 38b1):
      the guide captures of the R pair — "decal applied after the guides" (`--debug-decals-corrupt after-guides`), key
      `dec-equal-features-after-guides`, must differ; the HDR of the R and U pairs — the `--decals off` arm (A with `--decals off`
      against B), key `dec-equal-features-decals-off`, must differ (> 0 px on the sphere: stage grey against (0.8, 0.2, 0.1)).
Ticket acceptance:
- [x] `decal-features-restir`: `--debug-lobe-guide 1` PASS on both sides (the lobe guide is unchanged by decals).
- [x] Binning: `decal-footprint` with `--material-binning on` (U: HDR; R: HDR and `guide-*`) 0 px against the same rig without it;
      `decal-features-binned-restir` 0 px against `decal-features-restir` A; `decals.deferred_frames_total == 0` under
      `--pipeline-sync` in every run. Negative control `binning-no-marker` (the class handles served without the marker, a test-only
      environment switch `PHOSPHOR_DIAGNOSTIC_DECAL_CLASS_NO_MARKER=1`): the binned run must count deferred frames and differ.
- [ ] Archive: the harvest-filter-merge adds the harvested set (directive S4): every added descriptor carries constant 29 = 1 and
      belongs to a family of the table; none carries constant 22 = `MATERIAL_FEATURES_ALL`, none is `visibility_adaptive` /
      `visibility_tile` or a feature class bin (checked by `jq` on the diff); the count is reported and `tools/f16_archive_metrics.py
      --script` stays <= 2876 (45 row 10 is the record); `tools/material_class_archive.py check` passes, `tools/archive_check.sh`
      passes, `tests/test_pipeline_script` green; each of the six product runs without `--pipeline-sync` reports `archiveMisses == 0`
      after warm-up — negative control: the same runs with `--no-pipeline-archive` report the misses as compiles. — open at the final battery (attempt 6): harvest-diff `jq` checks and the archive-miss counts of the six no-sync product runs (with the `--no-pipeline-archive` control) have no battery step; row 25 (2830 descriptors <= 2876), 6.1 archive_check and ctest PASS
- [ ] API + shader validation clean on `decal-features-restir`; `GPU allocations` 0 in measured frames. — open at the final battery (attempt 6): shader validation not run (RT rig, 22.38b2.e API layer only) and GPU allocations 0 not evidenced (capture runs report 90-91 one-shot readback allocations, no warmed twin)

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
byte-identical, D2 `PIPELINES` line equal to the base). Archive: the harvested set (expected order: a dozen-odd descriptors; the
measured count is recorded here and in 45 row 10 against the phase budget 2663 -> <= 2876, decision 13); slice offset measured by 45.
Struct growth: none.

## Commands (one GPU process under the shared lock; every capture uses `--pipeline-sync` unless stated)
```
F16="uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --out build/f16-check"
$F16 --run --expect green --only dec-equal-features --only decal-features-unlit-temporal --only decal-features-lobe-guide   # ~12 captures, ~4 min
$F16 --run --expect red   --only dec-equal-features-after-guides --only dec-equal-features-decals-off      # both must differ
$F16 --run --expect green --only decal-binning-unlit --only decal-binning-restir --only decal-features-binned              # ~3 min
$F16 --run --expect red   --only decal-binning-no-marker
$F16 --run --expect green --family apple9 --only dec-equal-features                                                        # ~2 min
# targeted archive update (~7 min, 6 harvest runs = the product runs of the table)
B="build/release/phosphor --scene procedural --bench 2 --render-path visibility --geometry-path mesh --resolution 1280x720 --frames 32 --warmup 0 --fixed-timestep --lighting-seed 1 --no-ui --no-vsync --no-gpu-timing --pipeline-sync"
U="--rt off --shadows off --lighting legacy --gi off --reflections off --ao off --lighting-denoise off"
R="--rt on --shadows rt --lighting restir --gi off --reflections off --ao off --lighting-denoise off"
python3 tools/gpu_lock.py $B --material-scenario decal-footprint-unlit $U --harvest-pipelines build/f16-harvest/38b2-u.json
python3 tools/gpu_lock.py $B --material-scenario decal-footprint $R --harvest-pipelines build/f16-harvest/38b2-r.json
python3 tools/gpu_lock.py $B --material-scenario decal-footprint $R --material-binning on --harvest-pipelines build/f16-harvest/38b2-bin.json
python3 tools/gpu_lock.py $B --material-scenario decal-footprint-unlit $U --material-binning on --harvest-pipelines build/f16-harvest/38b2-bin-u.json
python3 tools/gpu_lock.py $B --material-scenario decal-features-restir $R --harvest-pipelines build/f16-harvest/38b2-feat.json
python3 tools/gpu_lock.py $B --material-scenario decal-features-unlit $U --harvest-pipelines build/f16-harvest/38b2-feat-u.json
# RAW below = each of the six files, normalised with jq -S '.libraries |= map(.path = "@PHOSPHOR_METALLIB@")' as tools/harvest_pipelines.sh does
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
only added entries with constant 29, the harvested set (checked by `jq` on the diff); `tools/material_class_archive.py check` and the F15.2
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

## Round 3 changes
- Review round 3 M3 / directive S4: the all-lobes `DECALS` twins are dropped — 38b1's readiness rule means `serve` returns the final
  specialised handle (`feature_pipelines.h:43`) and never requests an all-lobes one (`:44-47`); the `:41` (`tt`) and `:63-68`
  (`requestBoth`) edits and the harvest-only `requestBoth` call-site edit (`visibility_renderer.cpp:241-247`) are removed; the harvest
  runs only the six product runs that request each family (U and R, featureless and clearcoat, with and without binning, so the guides
  twin is harvested from the R feature run that requests it); the archive acceptance is "the harvested set", no fixed count.
- Precision found while re-reading the code for M3: `serve` is called for the four legacy classes every frame
  (`visibility_renderer.cpp:233`), so the classes get the marker only while `--material-binning on` (else a featureless decal scene
  would request four class pipelines it never uses); the legacy class handles are members of `decalsReady`, the feature class bins are
  not (they are requested directly and `useBinning_` falls back to the decorated generic dispatch).
- Review round 3 m8 / directive S13: Blocks = the reverse of the Blocked-by lines (38c, 45, 46).
- Checklist re-run: (1) one day, one owner; (2) `feature_pipelines.h:37,41,43,44-47,56,63-68`, `visibility_renderer.cpp:100-123,
  228-237,233,241-247,259-261,272-277` re-verified; (7) the archive acceptance can no longer fail by construction (no fixed count, no
  unrequested descriptor); (11) harvest and capture commands use modes U and R of 38b1 (`src/core/launch_options.cpp:1334-1335`,
  `:1371-1372`, `:1391`; R19); (13) Blocked by unchanged.
