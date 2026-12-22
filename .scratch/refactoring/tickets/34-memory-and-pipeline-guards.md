```json plan-ticket
{
 "id": "34",
 "title": "One rule for the all-lobes mask, one table of format names, no null upload slice",
 "epic": "R1",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [],
 "needs": [],
 "decisions": [],
 "lane": "memory-pipelines",
 "owns": ["src/renderer/feature_pipelines.h","src/platform/metal/upload_ring.h","src/platform/metal/upload_ring.cpp","src/pipeline/pipeline_key.cpp","tests/test_pipeline_key.cpp","tests/test_union_owner_readiness.cpp"],
 "shares": ["src/renderer/feature_pipelines.h","src/pipeline/pipeline_key.cpp","tests/test_union_owner_readiness.cpp"],
 "anchors": [
  {"file":"src/renderer/feature_pipelines.h","find":"(void)handleFor(cache, slot, MATERIAL_FEATURES_ALL | (mask & FEATURE_UNION_TEXTURE_TRANSFORM), makeDesc);","why":"the harvest request that loses the vertex-colour marker"},
  {"file":"src/pipeline/pipeline_key.cpp","find":"const char* formatToken(rg::Format f) {","why":"second copy of the format names, without RGBA32Uint"},
  {"file":"src/platform/metal/upload_ring.h","find":"// allocate() never fails: if the ring is full it returns a one-off buffer","why":"the promise that does not hold"}
 ],
 "tests": [
  {"id":"rf.34.harvest_requests_what_serve_requests","level":"L1","mutant":"requestBoth keeps only FEATURE_UNION_TEXTURE_TRANSFORM: with the vertex-colour marker its all-lobes key differs from the one serve() requests"},
  {"id":"rf.34.format_names_are_distinct","level":"L1","mutant":"delete the RGBA32Uint case from formatName: the canonical string of that output contains no format name"}
 ],
 "gates": [
  {"id":"RF34-1","level":"L1","metric":"golden hashes of tests/test_pipeline_key.cpp that change","threshold":"0","control":"rename one format in formatName: a golden hash must change"}
 ],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | step | certainty |
|---|---|---|---|---|---|
| L05-10 | S4 | P3 | bugfix | 1 | deduced from the source |
| L05-13 | S4 | P3 | bugfix (no collision today) | 2 | compiler warning `-Wswitch` |
| L05-11 | S4 | P3 | contract change (error instead of null access) | 3 | deduced |

The first two steps also remove a second copy of a rule; that is the main reason to do them.

## Objective
Three local promises of memory and pipeline code hold on their rare paths.

## Evidence
- L05-10: `FeaturePipelines::requestBoth` (`src/renderer/feature_pipelines.h:116`) builds the all-lobes mask with one marker. `serve` (line 51) and `requestServed` (line 108) keep both markers. The only caller passes both (`src/platform/metal/visibility_renderer.cpp:304`). Effect: a harvest of a scene with vertex colours records a pipeline that `serve` does not ask for.
- L05-13: `formatToken` (`src/pipeline/pipeline_key.cpp:11`) has no `RGBA32Uint` and returns "Invalid"; the format is used at `src/platform/metal/shadow_passes.cpp:45`. A second missing format would give the same text, and `PipelineCache::request` reuses the handle found by key (`pipeline_cache.cpp:508`). `rg::formatName` (`src/rendergraph/render_graph.cpp:46`) has the same names and is complete.
- L05-11: `upload_ring.h:23` says `allocate` never fails. `GpuMemory::newBuffer` can return null, and `upload_ring.cpp` uses the pointer at lines 26, 36 and 60 without a check.

## Contracts
- Keys of descriptors without `RGBA32Uint` do not change: the golden hashes of `tests/test_pipeline_key.cpp:55` stay. The key of the shadow receiver changes; no file stores it (keys are used for lookup at run time and in one log line).
- `serve` and `requestServed` request exactly the pipelines they request today.
- Callers of the upload ring still never check a slice.

## Solution
1. One free function `allLobesMask(mask)` in `feature_pipelines.h` replaces the three expressions.
2. `pipeline_key.cpp` uses `rg::formatName`; `formatToken` is deleted.
3. `UploadRing` throws `std::runtime_error` with ring label and byte count when `newBuffer` returns null; the header comment says so.

Rejected for 2: adding the missing case. Two tables of the same names would remain. Rejected for 3: a null slice; every caller writes at once and would need a check.

## Removable
- `formatToken`: 24 lines. Two copies of the marker expression.

## Callers, dependencies, risks
- `rg::formatName` becomes part of the key format. Add one line to its comment in the ticket that next edits `render_graph.cpp`; the golden hashes already detect a rename.
- Step 1 can add a pipeline to the next harvest. The committed script is not regenerated here; a missing entry costs a compile, as today.
- Shared files: the readiness test with 61. This ticket goes first; 61 lists it in `blocked_by`.

## Metrics
- Formats with the token "Invalid": 1 today, 0 after. Copies of the all-lobes expression: 3 today, 1 after.

## Steps
### Step 1 — One rule for the all-lobes mask
- **Do:** add `rf.34.harvest_requests_what_serve_requests` in `tests/test_union_owner_readiness.cpp`, next to the `requestServed` case and with the same counting cache. For every combination of the two markers and three lobe masks, compare the keys requested by `requestBoth` and by `serve` when nothing is final. Then add `allLobesMask`.
- **Red:** the keys differ for each mask with the vertex-colour marker.
- **Green:** unit tests pass.
- **Stop if:** `serve` or `requestServed` requests change in the existing case.

### Step 2 — One table of format names
- **Do:** add `rf.34.format_names_are_distinct` in `tests/test_pipeline_key.cpp`: for every `rg::Format` from `R8Unorm` to `Depth32FloatStencil8`, the canonical string of one output contains no "Invalid" and no "unknown", and all strings differ. Then replace `formatToken`.
- **Red:** the string of `RGBA32Uint` contains "Invalid".
- **Green:** the test and the golden hashes pass.
- **Stop if:** a golden hash changes.

### Step 3 — Report a failed upload allocation
- **Do:** check the three `newBuffer` results in `upload_ring.cpp`; correct the header comment.
- **Red:** none on the CPU: the class needs a Metal device. Review the three sites.
- **Green:** `metal_syntax_check` passes.
- **Stop if:** a caller catches the exception and continues with an empty slice.

## Verification
- Regression: `tests/test_pipeline_key.cpp`, `tests/test_pipeline_script.cpp`, `tests/test_union_owner_readiness.cpp`.
- Device: no gate. Step 3 changes only a path that crashes today; steps 1 and 2 are decided on the CPU.

## Done when
1. `cmake --build build && ctest --test-dir build --output-on-failure` exits 0 (writer).
2. `cmake --build build/linux --target metal_syntax_check` exits 0 (writer).
3. `grep -n formatToken src/pipeline/pipeline_key.cpp` prints nothing (writer).

## Rollback
Three independent commits, each revertible alone.

## Out of scope
- Heap sizing, the constant-time allocation count and the release order: ticket 16. Pipelines after a failed reload: ticket 17.
- Compiles still queued at exit (L05-12): not planned, the cost was never measured.

## Cold-read answer key
- Files touched: the six files of `owns`.
- First red test: `rf.34.harvest_requests_what_serve_requests` fails because the vertex-colour marker is missing in the all-lobes key.
- Command that proves the ticket is written: `ctest --test-dir build --output-on-failure`.
- Stops: changed requests of `serve`; changed golden hash; swallowed exception.
