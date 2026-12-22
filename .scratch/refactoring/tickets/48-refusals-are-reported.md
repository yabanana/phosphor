```json plan-ticket
{
 "id": "48",
 "title": "The scene store and the decal table say what they refuse to draw",
 "epic": "R2",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [],
 "needs": ["gpu-window"],
 "decisions": ["D20"],
 "lane": "scene-api",
 "owns": ["src/renderer/scene_store.h","src/renderer/scene_store.cpp","src/renderer/decal_scene.cpp","tests/test_scene_store.cpp","tests/test_testbenches.cpp"],
 "shares": ["src/renderer/scene_store.h","src/renderer/scene_store.cpp","src/renderer/decal_scene.cpp","tests/test_scene_store.cpp","tests/test_testbenches.cpp"],
 "anchors": [
  {"file":"src/renderer/scene_store.cpp","find":"        if (!mi || !xf || !mi->isVisible() || mi->meshHandle >= meshCount_) return d;","why":"four conditions share one silent return; the last one is a mistake of the caller"},
  {"file":"src/renderer/scene_store.cpp","find":"            const u32 idx = mi->materialIndex < libRegion_ ? mi->materialIndex : 0u;","why":"silent fallback to library material 0, in the same function"},
  {"file":"src/renderer/decal_scene.cpp","find":"    table.dropped  = 0;","why":"the count of the previous call is still readable just before this line"}],
 "tests": [
  {"id":"rf.48.invalid_references_are_counted","level":"L1","mutant":"drop the exception for ~0u in the material check: the row with an unset index and no MaterialComponent counts a refusal"},
  {"id":"rf.48.benches_have_no_refusals","level":"L1","mutant":"set materialIndex to 7 and remove the MaterialComponent of the TorusDemo ground plane: refusals() of bench 1 is not 0"}],
 "gates": [
  {"id":"RF48-1","level":"L2","metric":"[WARN] lines outside the battery allowlist over the existing F16 fixture runs","threshold":"0 new lines","control":"a local build where decal-mask-64 creates 65 decals prints exactly one new [WARN] line over the whole run, which the unchanged allowlist refuses"}],
 "state": "draft"
}
```

## Classification
- L14-03 (option A) · S3 · P2 · contract change: a silent refusal becomes a warning, the drawn result is the same · certainty: empirical (probe, mesh handle 999).
- L11-08 · S3 · P2 · contract change of the log only, D20 option A (also its default) · certainty: deduced from the source.

## Objective
A scene that contains an instance with an invalid reference, or more decals than the limit, says so in the log.

## Evidence
- `src/renderer/scene_store.cpp:1180` (`decide`): missing component, invisible instance and mesh handle out of range return the same empty decision. Only the last one is a caller mistake.
- `scene_store.cpp:1213`: a library index beyond `libRegion_` becomes material 0 without a message.
- Hierarchy mistakes already warn in the same function (`scene_store.cpp:1188-1202`), so silence reads as "nothing wrong".
- `src/renderer/decal_scene.cpp:133-140` (`extractDecals`): beyond `DECAL_MAX` = 64 (`src/renderer/gpu_types.h:1643`) only `++table.dropped`. The value reaches the JSON report (`src/diagnostics/bench_report.cpp:263`), never the log. An off-screen decal can therefore exclude a visible one unnoticed.
- Counterexample: `../proofs/L14-runtime-mesh.cpp`, an instance with mesh handle 999: no bucket, no message.

## Contracts
- The drawn result does not change: an invalid mesh stays undrawn, an invalid library index still draws material 0, and the 64 decals with the smallest (sortOrder, entity id) are kept.
- States that stay silent: missing component; invisible instance; `materialIndex == ~0u` (unset); any `materialIndex` when the entity has a `MaterialComponent`, which takes priority.
- The checks run only where a decision is taken (build and changed entities), never over all instances per frame.
- The log stays bounded when an invalid instance changes every frame: one line per scene, whatever the number of refusals.
- The battery refuses any `[WARN]` line missing from `tools/testdata/metal_log_allowlist.txt`. No bench creates more than 64 decals, so the allowlist must not need a change.

## Solution
**Store.** `SceneStore::Impl` gets one counter, `u32 refusals_`, and `SceneStore` one reader, `u32 refusals() const`. `decide` loses its `const` (both callers are not const) and handles the two mistakes where it already sees them:

```cpp
if (!mi || !xf || !mi->isVisible()) return d;
if (mi->meshHandle >= meshCount_) {
    if (refusals_++ == 0) LOG_WARN("SceneStore: entity %u uses mesh %u but the scene has %u: not drawn (further refusals are only counted)", e, mi->meshHandle, meshCount_);
    return d;
}
```

The material branch does the same when `materialIndex` is neither `~0u` nor below `libRegion_`, with `material 0 is drawn`. `SceneStore::clear()` sets the counter to 0; a run-time rebuild does not.

**Decals.** No new state: before the reset read `const bool hadExcess = table.dropped > 0`; at the end, if `table.dropped > 0 && !hadExcess`, log `decals: 65 valid, 64 drawn: the largest (sortOrder, entity) are dropped` with the real numbers.

Rejected:
- A shared warn-once type with one memory for each entity and reason: a template and an array to name mistakes after the first. The first line already sends the developer to the code; the count says how many remain.
- Culling decals per view before the selection (D20 option B): decals would appear and disappear while the camera moves.
- Making `MeshInstanceComponent` visible by default: many tests and tools rely on `flags = 0`.
- Throwing on an invalid handle: a run would stop where today it draws the rest of the scene.

## Removable
Nothing. One counter is added; it separates "first refusal" from "later refusal", which decides whether a line is printed.

## Callers, dependencies, risks
- Callers of `SceneStore` and `extractDecals` need no edit.
- Shared files: 13, 14, 30, 55, 78 and 79 change the store; 54 and 64 the decal files. Integrate one at a time.
- Risk: a fixture that today relies on a silent fallback starts to warn. The bench test covers the eight benches; RF48-1 covers the scripted fixtures.
- Limit: `refusals()` counts refused decisions, not distinct entities. A scene whose decal count crosses 64 repeatedly logs at each crossing.

## Metrics
- Silent caller mistakes: 3 (mesh, library material, decal excess) → 0. New types: 0.

## Steps
### Step 1 — Refused instances
- **Do:** add `refusals()` (stub: 0) and the two tests. `rf.48.invalid_references_are_counted`, with the `World` helper of `tests/test_scene_store.cpp`, has one fresh store per row: mesh 999; library material 7 without component; then the four silent states. The first two expect a value above 0, the others 0; `clear()` brings it back to 0.
- **Red:** the two invalid rows read 0.
- **Green:** all rows pass, and `rf.48.benches_have_no_refusals` reads 0 for the eight benches.
- **Stop if:** a bench has a refusal on unmodified code. Report the bench and do not weaken the rule.

### Step 2 — Excess decals
- **Do:** add the two lines to `extractDecals`.
- **Red:** none on the CPU: the logger has no sink that a test can read. The control of RF48-1 shows the line and that it appears once.
- **Green:** the decal suites pass unchanged, with the capacity case of 70 decals.
- **Stop if:** `extractDecals` would have to allocate.

## Verification
- CPU: the two tests, plus the store and decal suites as characterisation of the drawn result.
- Formal: not needed; the counter has two distinguishable states, zero and not zero.
- Device, by the coordinator: RF48-1. No image gate: no GPU record changes.

## Done when
1. `ctest --test-dir build -R phosphor_tests --output-on-failure` exits 0 (writer).
2. RF48-1 passes and its control fails (coordinator).

## Rollback
The two steps are independent commits.

## Out of scope
- The four fault setters of `SceneStore` (L14-12): not promoted, a single setter would only rename them.
- Visible-by-default creation: ticket 91. Lights with unsupported transforms: ticket 90.

## Cold-read answer key
- Files touched: the store pair, `decal_scene.cpp`, two test files.
- First red test: `rf.48.invalid_references_are_counted`: the invalid rows read 0 from the stub.
- Command that proves the ticket is written: `ctest --test-dir build -R phosphor_tests`.
- Stops: a bench has a refusal today; `extractDecals` would allocate.
