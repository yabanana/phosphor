# 44b: Inherited defects D02 and D03 (rest) — stale support-table declaration and "124-byte" comments
Roadmap: F15 residue carried into F16 (audit D02, D03; owner J2, 2026-11-19: fixed in F16 with a test that fails first, separate commit)
Blocked by: 44a — the support-table transmission sentence "opaque and alpha-masked casters stop the ray"
(`src/renderer/material_support.cpp:147`) becomes false only once 44a lands, and 44a's declared COLOR_0 id is added here; 01a — GPU lock,
`tools/f16_exact.sh`; 01b — `build/reference-f16-base`, `build/f16-baseline/exact` for the identity proof
Blocks: 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device before the final battery (merges: ce18558e; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): 21.1 no `124-byte` in shaders or src PASS, 21.3 `f15_glass_receiver_check` cache@csm PASS, ctest 182/182 (D02 doctest), row 4 0 px; PARTIAL: the `cachebefore@csm` control of its first gate is not among 21.3's runs. Planning status before writing: ready (round 3 corrected). Split from the former ticket 44; about two hours. The `static_assert` half of D03 is in ticket 02
(the spec freezes it there unconditionally).

Objective: the support table no longer declares `csm_static_cache_keeps_casters_opaque` and its transmission text matches the code after
44a; no source comment calls a payload "124-byte". No image changes.

## Contracts touched
- D02. `src/renderer/material_support.cpp:156` (the id `csm_static_cache_keeps_casters_opaque` in the transmission approximation string)
  and `:149` (comment "--shadow-cache on keeps them opaque") against `src/platform/metal/shadow_passes.cpp:282-289` (the transmittance
  map exists with the static cache since F15 round 2: "also with the static cache: the map is never cached"). After 44a the sentence
  "opaque and alpha-masked casters stop the ray" (`material_support.cpp:147`) becomes "non-transmissive casters (opaque or alpha-masked)
  stop the ray". If 44a declared COLOR_0 alpha on masked transmissive CSM casters (no vertex-colour transmit twin), the id
  `csm_transmittance_map_ignores_color0_alpha` is appended to the same string. Only consumer of the id: the support report JSON
  (`materials[].features[].approximation`); `rg -n "csm_static_cache_keeps_casters_opaque"` over `src tools tests` finds only
  `material_support.cpp:156` (history under `.scratch/f15` is not edited).
- Test: new doctest in `tests/test_gltf_materials.cpp` next to the support-report tests (`:727`): the transmission entry of
  `currentSupportTable()` does not contain `csm_static_cache_keeps_casters_opaque`; written first (fails on the unchanged tree).
- D03 (rest). Comments only: `shaders/reflections.metal:416` and `shaders/shadows.metal:516` ("124-byte" payload) and
  `src/platform/metal/feature_pipelines.h:91` ("its 124-byte payload"); the pin is 128 (`shaders/rt_common.h:47`). Historical records in
  `docs/opt-log.md` are not edited (they describe the payload of their date).

## F16 path matrix
N/A for every column (meshlet, indexed overflow, forced Apple9, `--rt`, reconstruction, fog, mirrored, runtime activation, partial
render, async / transients): no rendering code changes. The comments are in MSL and C++ sources: the metallib is rebuilt and must stay
behaviourally identical (identity below). Scenes without the feature: all scenes, 0 px.

## Fixture
The doctest above (no GPU). For the D02 claim itself, the existing F15 fixture that proves the static cache transmits:
`tools/f15_glass_receiver_check.py` case `cache@csm` (`:41-44`, `CACHE_MODES` `:424`).

## Reference
The code: `shadow_passes.cpp:282-289` (map with the static cache) and the F15 measurement of `cache@csm` (bound 5 %).

## Gates (contract checks; no decision-12 id)
- [ ] D02: the new doctest fails before the edit and passes after it — negative control: the doctest run against the unchanged string
      (recorded); `tools/f15_glass_receiver_check.py` case `cache@csm` within its 5 % bound as it stands — negative control: its
      `cachebefore@csm` arm (`:425`, pre-fix binary) must fail. — open at the final battery (attempt 6): negative control `cachebefore@csm` (pre-fix arm) not in 21.3's run (edge@csm and cache@csm only); cache@csm within its 5 % bound and ctest 182/182 PASS
- [x] D03: `rg -n "124-byte" shaders src` returns nothing (covers `shaders/reflections.metal:416`, `shaders/shadows.metal:516`,
      `src/platform/metal/feature_pipelines.h:91`) — negative control: the same command on the unchanged tree lists the three lines.
- [x] `ctest` green; `tools/test_f15_corpus.py`, `tools/f15_check.py` and the corpus tools do not read the removed id (`rg`).

## Feasibility
Text edits; the doctest reads a string.

## Identity
0 px and 0 ULP everywhere, both resolve modules: comments and a declaration string only. Proof: `visual_check` 8 benches 0 px against
`build/reference-f16-base`; `tools/f16_exact.sh` 5 PFM `cmp`-identical to `build/f16-baseline/exact`; the support report JSON of a
transmission scene differs only by the removed id (and the reworded sentence is a comment).

## Determinism
N/A (no rendering change).

## Cost
None at run time; no struct or payload growth; D2 band not required (the MSL edits are comments; the exactness PFMs and
`visual_check` above are the evidence that behaviour is unchanged).

## Commands
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (2 min, no GPU).
- `rg -n "124-byte" shaders src`; `rg -n "csm_static_cache_keeps_casters_opaque" src tools tests` (seconds).
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f15_glass_receiver_check.py --run --out
  build/f16-defects/glass-receiver-44b` (about 10 min; takes the GPU lock).
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (3 min);
  `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t44b` (2 min).

## Timebox and fallback
N/A (two hours, no risk).

## Out of this ticket
The behaviour change of D01 (44a); the `RtPayloadLite` `static_assert` (02); D07 (44c).

## Round 1 changes
- B2 / A9: split from the former 44; owner J2 recorded as answered.
- m9: the D03 gate covers `src/platform/metal/feature_pipelines.h:91` (`rg -n "124-byte" shaders src`).
- N17: Blocked by 44a (the reworded sentence and the COLOR_0 id follow 44a's result) and 01 (identity tools).

## Round 2 changes
- Directive R4 / R6: Blocked by 01a (lock, exactness script) and 01b (base references) instead of 01. No other review item concerns
  this ticket (review round 2 checklist: all columns met). The commands use no new launcher flag (R19: `visual_check`,
  `f16_exact.sh` and `f15_glass_receiver_check.py` in their F15 forms).

## Round 3 changes
- Directive S13 / review round 3 m8 (Blocks asymmetries): the Blocks line now names 45, whose Blocked-by line lists 44b, besides 46.
- No other round-3 item concerns this ticket. Checklist re-run: (13) Blocked by 44a, 01a, 01b with reasons; nothing else changed.
