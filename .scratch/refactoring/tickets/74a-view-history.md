```json plan-ticket
{
 "id": "74a",
 "title": "ViewHistory and SurfaceEpochs: the validity of history is decided by portable, tested types",
 "epic": "R4",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {"id":"74","why":"its phases give the two moments of use: begin while preparing, publish after the submit"} ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D01"],
 "lane": "engine-orchestration",
 "owns": ["src/renderer/view_history.h","src/renderer/view_history.cpp","src/app/engine.h","src/app/engine.cpp","CMakeLists.txt","tests/test_view_history.cpp","tests/CMakeLists.txt"],
 "shares": ["src/app/engine.h","src/app/engine.cpp","CMakeLists.txt","tests/CMakeLists.txt"],
 "anchors": [
  {"file":"src/app/engine.h","find":"std::array<HiZHistory,HistoryRegistry::MaxViews> histories_{};","why":"camera metadata kept next to the registry, by hand"},
  {"file":"src/app/engine.cpp","find":"const bool viewCameraCut=scriptedCut || (hizHistory().valid &&","why":"the cut rule with its two thresholds"},
  {"file":"src/app/engine.cpp","find":"if(!(signal==previousSurfaceSignal_)){++surfaceSignalEpoch_;previousSurfaceSignal_=signal;}","why":"the composition of the signal epoch"},
  {"file":"src/app/engine.cpp","find":"if(store_->materialsChanged())++surfaceMaterialEpoch_;","why":"one of the three epoch rules"},
  {"file":"src/app/engine.cpp","find":"hizRegistry_.write(currentView_,frame.index+1,&projected[0][0]);","why":"the publication"}
 ],
 "tests": [
  {"id":"rf.74a.cut","level":"L1","mutant":"compare the camera distance with >= 4: the row at exactly 4 m becomes a cut"},
  {"id":"rf.74a.lost","level":"L1","mutant":"store the shown camera in begin(): a frame that is prepared and never published changes the next cut decision"},
  {"id":"rf.74a.epochs","level":"L1","mutant":"leave dirtyRoots() out of the geometry rule: a sync that only moves a parent does not advance the epoch"}
 ],
 "gates": [
  {"id":"RF74a-1","level":"L2","metric":"differences reported by refactor_identity.py compare in images and history counters, against the parent revision, over the case list of ticket 07","threshold":"0","control":"a scratch build that skips publish() must change the history lines of the meshlet check"}
 ],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L01-08, history part | S3 | P2 | behaviour-preserving | fields and uses counted; no text pin exists on them |

The only owner extracted after the phases of 74: it is portable, small and testable by value, and no test covers its rules today.

## Objective
Whether a view may use its history, and whether the surfaces changed, is decided in two portable types that have tests, not in lines spread over a frame function.

## Evidence
- Nine fields: `hizRegistry_`, `histories_`, `currentView_`, `shaderGeneration_`, `surfaceLightingEpoch_`, `surfaceGeometryEpoch_`, `surfaceMaterialEpoch_`, `surfaceSignalEpoch_`, `previousSurfaceSignal_`.
- The rules are written inline in `src/app/engine.cpp`: shader generation 1606-1610, view 1814, cut 1842-1844, begin 1846, invalidation from the reconstruction 1871-1873, geometry rule 2073 (seven conditions on the store), material 2074, signal 2077-2078, publication 2298-2304, reset 1422-1424.
- `HistoryRegistry` has tests; the camera record beside it (`HiZHistory`, position, front, scene time) and all the epoch rules have none, because `src/app` is not linked into the tests.
- The nine fields are two things: per-view history (three fields) and surface change counters that are the same for every view (six).

## Contracts
- Cut: more than 4 m, or a cosine below 0.9063, only against a valid history; a scripted cut always counts.
- A frame that is not submitted publishes nothing. The next frame compares with the last shown camera.
- A bench switch invalidates every view and clears the camera records. A new shader generation advances the scene epoch, except the first time.
- The geometry epoch advances on the same seven conditions, the signal epoch when any of the six members changes. Values are only compared for equality, but they are printed in capture metadata (2127-2129): keep start value and steps.
- The Hi-Z registry keeps the jittered matrix. The reconstruction keeps its own registry.
- The surface block runs only when the shadow module exists (2046): keep it so.

## Solution
```cpp
struct ShownCamera { glm::vec3 position{0}; glm::vec3 front{0, 0, -1}; double sceneTime = 0; };
class ViewHistory {   // registry + shown camera per view + current view
public:
    void select(u32 view);
    bool cameraCut(const glm::vec3& position, const glm::vec3& front) const;
    HistoryRegistry::Decision begin(HistoryRegistry::Extent, u64 scene, bool cut, bool reset);
    void invalidate(const char* reason);      // the current view
    void reset(const char* reason);           // every view, a new scene
    void publish(u64 submission, const float* jitteredViewProjection, const ShownCamera&);
};
bool sceneGeometryChanged(const SceneStore&); // the seven conditions, in one place
class SurfaceEpochs { /* geometry, material, lighting, signal */ };
```
- Rejected: one class for the nine fields. The epochs do not depend on the view; joining them would suggest that they do.
- Rejected: moving the record of the shown camera into `HistoryRegistry`. Eight other modules use the registry and do not need a camera.

## Removable
Nine fields of `Engine` become two. The accessors `hizHistory()` and `history()` disappear. Net lines: not quantified.

## Callers, dependencies, risks
- 32 adds the `PendingViews` mask to `Engine`: it says which views still owe a cut, so it moves into `ViewHistory` with the other per-view state. 45 changes what counts as a change for each signal, 58 joins `read` and `write`. They come first where they are planned; the reference of the tests is the rule at the working revision.
- `checkMeshlets` prints valid, generation and reason (2490): it reads them through a const accessor.
- The other uses of `currentView_` only read it.

## Metrics
- Initial: 9 fields, 10 places with a rule, 0 tests of the rules. Target: 2 fields, 0 rules in `engine.cpp`, 3 tests.
- `./phosphor quality diff --base <sha>`.

## Steps
### Step 1 — ViewHistory
- **Do:** add the type with a `cameraCut` that returns false and a `publish` that does nothing. The test rows: no history; 4 m exactly and just above; cosine just below and above 0.9063; prepared but not published; reset.
- **Red:** the rows that expect a cut, and the one that expects the published camera, fail.
- **Green:** `./build/linux/tests/phosphor_tests -tc="RF 74a:*"` passes; the engine uses the type.
- **Stop if:** a reader needs the history of a view that is not the current one.
### Step 2 — SurfaceEpochs
- **Do:** add `sceneGeometryChanged` and the epochs as stubs. The test drives a real `SceneStore`: nothing changed, instance edit, parent moved, motion, structure, material edit, light edit, new shader generation.
- **Red:** every row with a change fails on the stubs.
- **Green:** the same command passes; the six fields leave `Engine`.
- **Stop if:** the order of the updates matters for a printed epoch value.

## Verification
- Regression: `tests/test_temporal.cpp` and `tests/test_gi_lighting_epoch.cpp` unchanged.
- Formal: state model with prepare, publish and lose. Invariant: the camera record equals the camera of the last published frame of that view. It holds because only `publish` and `reset` write it; the test covers the sequences of length three.
- Device (coordinator): RF74a-1, with `--temporal-views 2`, `--history-reset-every` and `--switch-every` among the cases.

## Done when
1. `ctest --test-dir build/linux -R phosphor_tests` passes and `metal_syntax_check` exits 0.
2. `grep -c "0.9063\|previousSurfaceSignal_" src/app/engine.cpp` prints 0.
3. RF74a-1 is recorded.

## Rollback
Two independent commits; revert in reverse order.

## Out of scope
- Which change invalidates which signal: 45. Fog history: 46. Registry interface: 58.
- Scene, window and renderer owners: not promoted until a caller needs one.

## Cold-read answer key
- Files touched: the seven of `owns`.
- First red test: `rf.74a.cut`, because the stub never reports a cut.
- Command that proves the ticket is written: `./build/linux/tests/phosphor_tests -tc="RF 74a:*"` and `metal_syntax_check`.
- Stops: a reader of another view; an epoch value that depends on the order of the updates.
