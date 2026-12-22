```json plan-ticket
{
 "id": "56",
 "title": "Lighting: remove duplicate state machines, unused ledger state and empty cache lookups",
 "epic": "R3",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "07",
   "why": "case list and comparison against the parent revision"
  }
 ],
 "needs": [
  "gpu-window"
 ],
 "decisions": [],
 "lane": "lighting",
 "size_waiver": "deletions only, in three groups with no common code. One independent commit per group, each small enough to review alone.",
 "owns": [
  "src/renderer/shadow_settings.h",
  "src/renderer/shadow_settings.cpp",
  "src/renderer/radiance_cache.h",
  "src/renderer/radiance_cache.cpp",
  "src/renderer/rt_scene.h",
  "src/renderer/rt_scene.cpp",
  "src/platform/metal/acceleration_structures.h",
  "src/platform/metal/acceleration_structures.cpp",
  "src/renderer/reflection_settings.h",
  "src/platform/metal/reflection_passes.cpp",
  "src/platform/metal/gi_passes.cpp",
  "tests/test_shadows.cpp",
  "tests/test_gi.cpp",
  "tests/test_rt_scene.cpp",
  "tests/test_reflections.cpp",
  "CMakeLists.txt",
  "docs/implementation/F10-CONTRACT.md"
 ],
 "shares": [
  "src/platform/metal/gi_passes.cpp",
  "src/renderer/shadow_settings.h",
  "src/renderer/shadow_settings.cpp",
  "src/platform/metal/acceleration_structures.h",
  "src/platform/metal/acceleration_structures.cpp",
  "src/renderer/reflection_settings.h",
  "src/platform/metal/reflection_passes.cpp",
  "tests/test_shadows.cpp",
  "tests/test_gi.cpp",
  "tests/test_rt_scene.cpp",
  "tests/test_reflections.cpp",
  "CMakeLists.txt",
  "docs/implementation/F10-CONTRACT.md"
 ],
 "anchors": [
  {
   "file": "src/renderer/shadow_settings.h",
   "find": "class ShadowStaticCache {",
   "why": "state machine used only by tests"
  },
  {
   "file": "src/renderer/radiance_cache.h",
   "find": "class RadianceCache {",
   "why": "state machine used only by tests"
  },
  {
   "file": "src/renderer/rt_scene.h",
   "find": "std::vector<u64> versions, resources;",
   "why": "versions is written and never read"
  },
  {
   "file": "src/platform/metal/acceleration_structures.h",
   "find": "void requestRebuild(u32 mesh);",
   "why": "one of three functions without a caller"
  },
  {
   "file": "src/platform/metal/reflection_passes.cpp",
   "find": "if(gi&&options.gi!=GiMode::Off)params.flags|=REFLECTION_ENABLE_GI|REFLECTION_ENABLE_CACHE;",
   "why": "the cache flag is set also when nothing fills the cache"
  }
 ],
 "tests": [
  {
   "id": "rf.56.reflection_flags_follow_the_cache_writer",
   "level": "L1",
   "mutant": "return GI|CACHE for GiMode::DDGI: the test reports flag 4 where no pass writes the cache"
  },
  {
   "id": "rf.56.retirement_waits_for_the_last_reader",
   "level": "L1",
   "mutant": "drop the comparison with lastReader in collectRetired: a BLAS is returned while slot 1 still reads it"
  }
 ],
 "gates": [
  {
   "id": "RF56-1",
   "level": "L2",
   "metric": "pixels that differ, DDGI with reflections, --debug-lighting on against off",
   "threshold": "0",
   "control": "--gi cache against --gi ddgi on the same scene: must differ"
  },
  {
   "id": "RF56-2",
   "level": "L2",
   "metric": "pixels that differ from the parent revision, case list of ticket 07 plus RT, CSM and DDGI scenes without diagnostics",
   "threshold": "0",
   "control": "one light intensity changed: must differ"
  }
 ],
 "state": "draft"
}
```

## Classification
| Finding | Severity | Priority | Nature | Step |
|---|---|---|---|---|
| L08-11 | S3 | P2 | behaviour-preserving | 1 |
| L08-14 (option A) | S4 | P3 | behaviour-preserving | 2 |
| L08-12 (option A) | S3 | P2 | bugfix of a diagnostic that changes the product path | 3 |
| L07-10 | S4 | P3 | not in this ticket, see Out of scope | - |

Certainty: deduced from the source by searching every caller in `src`, `shaders`, `tests`, `tools` and `bench`.

## Objective
The lighting code contains only state machines, functions and lookups that a product path uses.

## Evidence
- `ShadowStaticCache` (`src/renderer/shadow_settings.h:54-85`, `.cpp:150-200`): only `tests/test_shadows.cpp:229-265` uses it. The product writes the same policy again with other arrays (`src/platform/metal/shadow_passes.cpp:73-86,324-364`), so those tests prove nothing about the product. F10-CONTRACT.md:141 presents the class as the API.
- `RadianceCache` with key and hash (`src/renderer/radiance_cache.h`, 47 lines, and `.cpp`, 95 lines): only `tests/test_gi.cpp:157-182` uses them. `src/platform/metal/gi_passes.cpp:7` includes the header and uses nothing from it. The GPU table is another implementation (`shaders/radiance_cache.metal`).
- `RtScene::Snapshot::versions` is written (`src/renderer/rt_scene.cpp:179,183,202`) and never read. `requestRefit`, `requestRebuild` and `maintenancePending` of `AccelerationStructures` (`acceleration_structures.h:75,100,101`) have no caller. `updateVertices` calls the ledger directly (`.cpp:1138-1139`).
- Reflections request cache lookups with any GI mode (`src/platform/metal/reflection_passes.cpp:245`, lookup at `shaders/reflection_common.h:292`). In DDGI the cache is written only with `--debug-lighting` (`src/platform/metal/gi_passes.cpp:137`). Counterexample: DDGI with SSR; without diagnostics every lookup misses after at most 8 probes, with diagnostics it can hit and return another radiance.

## Contracts
- Kept: `geometryBufferRef`. It has two callers, `src/platform/metal/direct_lighting_passes.cpp:372` and `src/platform/metal/reference_snapshot.cpp:55`; the first declares a graph dependency of "World emissive lights".
- Kept: `ShadowCacheRevision` and `ShadowCacheKey` only if a product file uses them (`ShadowCacheRevision` is used by `shadow_passes.cpp:77`; `ShadowCacheKey` is not).
- Kept: BLAS retirement by last reader, compaction with version check, `RtScene::requestRebuild` (used by `updateVertices` and tests), `topologyRevision`.
- Kept: the mathematical oracles (`di::merge`, `bruteForce`, `ClusterGrid`, `ProbeGrid`): they check formulas, not a second copy of a policy.
- Kept: the independent GPU checker still writes and validates the cache under `--debug-lighting`.

## Solution
Delete the two classes and their tests; delete `versions` and the three functions; choose the reflection flags with one pure function in `reflection_settings.h`: `Off` gives 0, `DDGI` gives `REFLECTION_ENABLE_GI`, `Cache` and `ReSTIR` give both flags.

Rejected: make the product use `ShadowStaticCache`. The cache itself may disappear (decision D13, ticket 95b), and the class has a reader and completion protocol that the render graph already guarantees. Rejected: move the classes into `tests/`: a test of a test proves nothing.

## Removable
- Step 1: 142 lines in two files, about 80 lines in `shadow_settings`, four test cases, one line of `CMakeLists.txt`.
- Step 2: one vector per snapshot, three public functions.
- Step 3: at most 8 useless probes per SSR hit in DDGI.

## Callers, dependencies, risks
- Coverage: hash bounds, eviction and ageing of the radiance cache lose their CPU twin. The GPU checker covers window and duplicates (`shaders/gi_checks.metal:156-184`), not ageing. This is stated, not hidden.
- Ticket 95b may remove `ShadowCacheRevision` too. Ticket 59 edits `reflection_passes.cpp` in other functions.
- `tests/test_rt_scene.cpp` does not read `versions`; it only calls the public API.

## Metrics
Initial: 142 + about 80 lines and 4 ledger items without product callers. Target: 0. Compare with `./phosphor quality dead-code` and `./phosphor quality diff --base`.

## Steps
### Step 1 — Remove the two duplicate state machines
- **Do:** delete `radiance_cache.h/.cpp`, their line in `CMakeLists.txt`, the include in `gi_passes.cpp`, `ShadowStaticCache` with its action, decision and key types, and the tests that use only them. Rewrite F10-CONTRACT.md:136-150 so that it describes the revisions that `shadow_passes.cpp` keeps.
- **Green:** the build and all remaining tests pass; `rg "RadianceCache\b|ShadowStaticCache" src tests` finds nothing.
- **Stop if:** the build needs a type of the deleted header in `gi_passes.cpp`, or a tool or bench includes one of the two headers.

### Step 2 — Trim the RT ledger
- **Do:** delete `versions` and the three functions; add `rf.56.retirement_waits_for_the_last_reader` if the existing tests do not already fail with its mutant.
- **Green:** `tests/test_rt_scene.cpp` passes without a changed expectation.
- **Stop if:** an expectation must change.

### Step 3 — Request cache lookups only where the cache is written
- **Do:** add the flag function and use it at `reflection_passes.cpp:245`.
- **Red:** with the function returning today's value, `rf.56.reflection_flags_follow_the_cache_writer` reports the cache flag in DDGI.
- **Green:** the four modes give 0, GI, GI and cache, GI and cache.
- **Stop if:** RF56-2 shows a difference without diagnostics.

## Verification
- Regression: the whole suite; `./phosphor quality mutation` on `rt_scene.cpp` for the retirement rule.
- Formal: step 3 is a finite table (four modes, two diagnostic states): in DDGI the writer pass exists only with diagnostics, so without the flag the result does not depend on them.
- Device (coordinator): RF56-1, RF56-2, API validation.

## Done when
Writer (L0, L1), exit code 0 for each:
1. `cmake --build build && ctest --test-dir build --output-on-failure`
2. `cmake --build build --target metal_syntax_check`
3. `./phosphor quality review --base <parent commit> --formal`: no new finding in the owned files.

Coordinator (L2): RF56-1, RF56-2.

## Rollback
Each step is one commit and reverts alone. No data format changes.

## Out of scope
- `texXfUv`, `bsdfSpecEnv`, `msEnvWeight`, `MaterialTextureRef::channel` and two unused locals (L07-10): ticket 56a.
- `directionBin` in the cache key (L08-12, option B): ticket 56a. The cached radiance does not depend on it (`shaders/gi_common.h:174-225`), but without it more samples share a cell, so the image of the cache and ReSTIR modes changes.
- `topologyRevision` and diagnostic pipelines requested at load (L08-14, option B): ticket 56a.
- Unread fields of `GPUShadowParams`: no ticket (L03-09). Static cache decision: ticket 95b.

## Cold-read answer key
- Files touched: the list in `owns`, in three commits.
- First red test: `rf.56.reflection_flags_follow_the_cache_writer`, because DDGI returns the cache flag.
- Proof that the ticket is written: `ctest --test-dir build --output-on-failure` and the `rg` of step 1.
- Stops: a caller found outside the tests; an expectation of the ledger tests that must change.
