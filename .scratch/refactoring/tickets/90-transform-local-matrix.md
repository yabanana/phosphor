```json plan-ticket
{
 "id": "90",
 "title": "The local matrix is the only transform the engine reads",
 "epic": "R5",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [
  {"id":"13","why":"it fixes when the GPU receives the component matrix of a slot that stops being computed; the matrix may become the only source only after that"},
  {"id":"30","why":"parent identity must be reliable before the local matrix becomes the only pose"},
  {"id":"07","why":"its case list and compare command are the identity check, run on the parent revision"}],
 "needs": ["gpu-window"],
 "decisions": ["D18"],
 "lane": "scene-api",
 "owns": ["src/scene/components.h","src/renderer/scene_extract.h","src/renderer/scene_extract.cpp","src/scene/gltf_loader.cpp","src/app/engine.cpp","tests/test_scene_extract.cpp"],
 "shares": ["src/scene/components.h","src/renderer/scene_extract.h","src/renderer/scene_extract.cpp","src/scene/gltf_loader.cpp","src/app/engine.cpp","tests/test_scene_extract.cpp"],
 "anchors": [
  {"file":"src/renderer/scene_extract.cpp","find":"            position  = xform.position;","why":"the only product read of the TRS position"},
  {"file":"src/renderer/scene_extract.cpp","find":"            direction = glm::normalize(glm::mat3(xform.worldMatrix) * glm::vec3(0.0f, 0.0f, -1.0f));","why":"direction already comes from the matrix; a zero scale gives NaN"},
  {"file":"src/scene/components.h","find":"    glm::mat4 worldMatrix{1.0f}; // cached, computed from above","why":"comment that is false for glTF entities"},
  {"file":"src/scene/gltf_loader.cpp","find":"            // The exact affine matrix is authoritative; do not decompose a","why":"the loader already treats the matrix as the source; the position copy is two lines above"},
  {"file":"src/app/engine.cpp","find":"    activeBench_->setup(*ecs_, *gpuScene_, *textures_);","why":"after this line the engine reports unsupported lights once per load"}],
 "tests": [
  {"id":"rf.90.light_follows_the_matrix","level":"L1","mutant":"read xform.position again: the light is at (1,2,3) instead of (4,5,6)"},
  {"id":"rf.90.trs_matrix_matches_update","level":"L1","mutant":"multiply the scale before the rotation in Trs::matrix(): the 16 floats differ for a rotated non-uniform scale"},
  {"id":"rf.90.zero_scale_light_is_finite","level":"L1","mutant":"remove the zero-length test: the direction is NaN and isfinite fails"},
  {"id":"rf.90.unsupported_lights_are_counted","level":"L1","mutant":"omit MotionComponent from the test: the count is 2 instead of 3"}],
 "gates": [
  {"id":"RF90-1","level":"L3","metric":"files and counters that differ over the case list of ticket 07 between this revision and its parent, same build type and flags","threshold":"0","control":"a build that adds 0.5 to the light position read from the matrix: the lit benches must differ"}],
 "state": "draft"
}
```
## Classification
- L03-10 · S3 · P2 · **bugfix** (Step 2): position and direction of a light come from different fields · certainty: deduced from the source.
- L14-02 · S3 · P2 · **contract change** (Steps 1 and 3): the matrix is declared authoritative and the engine stops reading TRS · certainty: empirical (source census).
- D18 option A, which is also its default: one construction function, and lights read the matrix. The TRS fields stay as inputs. Option B, their removal, is in tickets 90a and 90b.

## Objective
Every engine and loader decision about a transform depends on the local matrix alone.

## Evidence
- `src/scene/components.h:11-22` (`TransformComponent`): position, rotation, scale and a matrix "computed from above". Nothing enforces the relation.
- The glTF loader breaks it on purpose (`src/scene/gltf_loader.cpp:263-266`, `:312-313`): it writes the matrix and the position, and leaves rotation and scale at identity. `updateMatrix()` on such an entity silently drops its rotation and scale.
- Product readers of the matrix: `scene_store.cpp`, `decal_scene.cpp`, `emitter_table.cpp`, `scene_extract.cpp`, `scene_viewer.cpp`. Product readers of the position: one, `scene_extract.cpp:53` (`extractLights`).
- Counterexample: a point light with `position = (1,2,3)` and a matrix translated to (4,5,6) is lit from (1,2,3). An instance with the same component is drawn at (4,5,6).
- A light with `HierarchyComponent` or `MotionComponent` is treated in local space without a message; decals reject the same case with a reason (`src/renderer/decal_scene.cpp:31-32`). A zero scale gives a NaN direction (`scene_extract.cpp:55`).

## Contracts
- Matrix formula, unchanged: `translate(position) * mat4_cast(rotation) * scale(scale)`, column vectors, metres.
- For an entity with a parent `worldMatrix` holds the matrix local to the parent, in spite of its name. Ticket 13 does not rename it, and neither does this ticket.
- Light forward is local -Z. Shear and reflection of an imported matrix are kept, never decomposed.
- The fields `position`, `rotation`, `scale` and `updateMatrix()` still exist after this ticket, as inputs of the callers that use them.
- For a transform built by `updateMatrix()` the fourth column equals `position` by value (a negative zero may become a positive zero), so no existing bench may change.

## Solution
- `struct Trs { glm::vec3 position; glm::quat rotation; glm::vec3 scale; glm::mat4 matrix() const; }` in `components.h`, with identity defaults. `updateMatrix()` becomes `worldMatrix = Trs{position, rotation, scale}.matrix()`, so the formula exists once. Animation keeps a `Trs` of its own and writes a matrix.
- `extractLights` reads the position from the fourth column. When the transformed forward has zero length it keeps the existing default direction (0,-1,0).
- `u32 unsupportedLights(const ECS&)` in `scene_extract` counts lights with a hierarchy, with a motion, or with a zero-length forward. The engine calls it once per scene load and logs one `LOG_WARN` if it is not zero. It adds no state.

Rejected:
- Keeping TRS authoritative and decomposing imported matrices: it loses shear and reflection.
- Lights that follow a parent on the CPU: a new feature without a use case (L03-10 option B).
- A dirty flag that recomputes the matrix lazily: a third state to keep consistent.

## Removable
- Now: the position copies of the loader (2 lines) and the second source of the light position.
- After tickets 90a and 90b: 3 fields and 1 method of `TransformComponent`.

## Callers, dependencies, risks
- `extractLights(*ecs_, lights_)` in `engine.cpp` keeps its signature. `rt_proxy`, the store and the decal table are not edited.
- Shared files: 11 and 12 (loader), 31 and 74 (`engine.cpp`), 55 (`components.h`).
- Risk: a caller that moves a light by `position` and forgets `updateMatrix()`. The census of `src/testbench` found none; `many_lights.cpp`, the only bench that animates light positions, calls it.

## Metrics
- Product reads of `position` for lights: 1 → 0. Definitions of the TRS formula: 1 → 1, now reusable without a component.
- Calls of `updateMatrix()` in `src/testbench`: 110 lines in 20 files, unchanged here.

## Steps
### Step 1 — Trs value type (behaviour-preserving)
- **Do:** add `Trs` and make `updateMatrix()` use it.
- **Red:** with `Trs::matrix()` as a stub returning identity, `rf.90.trs_matrix_matches_update` fails. It compares all 16 floats with the formula written out in the test, for a translated, rotated, non-uniformly scaled case.
- **Green:** the test and the full CPU suite pass.
- **Stop if:** any existing expected value changes.

### Step 2 — Lights read the matrix
- **Do:** edit `extractLights` as described; stop writing `transform.position` in the two places of the loader.
- **Red:** `rf.90.light_follows_the_matrix` reads (1,2,3) and expects (4,5,6). `rf.90.zero_scale_light_is_finite` reads NaN.
- **Green:** both pass, together with the light tests of `tests/test_gltf_unlit_lights.cpp`, `tests/test_lighting_validation.cpp` and `tests/test_scene_extract.cpp`.
- **Stop if:** an existing light test needs a new value: a caller relies on the divergence. Report the caller.

### Step 3 — Report lights the engine cannot place
- **Do:** add `unsupportedLights` and the call after the bench setup. Message: `3 lights use a hierarchy, a motion or a zero scale: they are lit from their local matrix`. Change the field comment to `the transform the engine reads; local to the parent when there is one`.
- **Red:** with a stub returning 0, `rf.90.unsupported_lights_are_counted` (one light of each kind and one valid light) expects 3.
- **Green:** 3; the valid light is not counted.
- **Stop if:** a bench triggers the warning.

## Verification
- CPU: the four tests; the whole suite as characterisation.
- Formal: for `T * R * S` the fourth column is the translation, because the fourth columns of R and S are (0,0,0,1). The proof is by substitution; the test checks the floating-point values.
- Device, by the coordinator: RF90-1. No timing gate: the same number of values is read.

## Done when
1. `ctest --test-dir build -R phosphor_tests --output-on-failure` exits 0 (writer).
2. `grep -n "xform.position" src/renderer/scene_extract.cpp` prints nothing (writer).
3. `cmake --build build --target metal_syntax_check` exits 0 (writer); RF90-1 passes (coordinator).

## Rollback
Revert Step 3, then Step 2, then Step 1. The loader edit and the light edit are one commit: the loader without its position copy needs the new reader.

## Out of scope
- Removal of the TRS fields (D18 option B): tickets 90a and 90b, not scheduled; they wait for a redesign of the scene API. This ticket is complete without them.
- Renaming `worldMatrix`: not promoted.
- Ownership of a child's world matrix: ticket 13. Object creation: ticket 91.

## Cold-read answer key
- Files touched: `components.h`, the `scene_extract` pair, `gltf_loader.cpp`, `engine.cpp`, `tests/test_scene_extract.cpp`.
- First red test: `rf.90.trs_matrix_matches_update` fails because the stub returns identity.
- Command that proves the ticket is written: `ctest --test-dir build -R phosphor_tests`.
- Stops: an existing light value changes; a bench triggers the warning.
