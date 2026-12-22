```json plan-ticket
{
 "id": "90b",
 "title": "TransformComponent holds one matrix",
 "epic": "R5",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [
  {"id":"90a","why":"every caller, the two battery patches included, must have stopped using the fields"}],
 "needs": ["owner"],
 "decisions": ["D18"],
 "lane": "scene-api",
 "owns": ["src/scene/components.h","tests/test_scene_extract.cpp","bench/f5_spike/s6_hierarchy.cpp","bench/f5_spike/k3_transforms.cpp"],
 "shares": ["src/scene/components.h","tests/test_scene_extract.cpp"],
 "anchors": [
  {"file":"src/scene/components.h","find":"struct TransformComponent {","why":"the component that loses three fields and a method"},
  {"file":"src/scene/components.h","find":"    void updateMatrix() {","why":"deleted; the formula already lives in Trs::matrix()"},
  {"file":"bench/f5_spike/s6_hierarchy.cpp","find":"// into a mat4 on the CPU exactly like TransformComponent::updateMatrix.","why":"comment that names the deleted method"}],
 "tests": [
  {"id":"rf.90b.light_from_the_matrix_alone","level":"L1","mutant":"read the third column instead of the fourth in extractLights: the light is not at (4,5,6)"}],
 "gates": [],
 "state": "draft"
}
```

## Classification
- L14-02 · S3 · P2 · contract change of the C++ component; no observable result changes · certainty: empirical (compiler probe).
- D18 option B, second half. **Not scheduled**: like 90a it starts only when the owner decides to redesign the scene API. Under the default of D18 it is not done.

## Objective
A transform that disagrees with its matrix can no longer be written.

## Evidence
- `src/scene/components.h:11-22` (`TransformComponent`): four fields for one fact, and a method that the caller must remember to call.
- The glTF loader wrote a matrix with identity rotation and scale (`src/scene/gltf_loader.cpp:263-266`): calling `updateMatrix()` on such an entity lost its rotation and scale.
- Compiler probe of ticket 90a on the snapshot: with the fields deleted, every error is a use of a removed member, and every remaining use belongs to ticket 90 or 90a. After both, the deletion must compile without other edits in `src`.
- The size falls from 104 to 64 bytes: `vec3` 12, `quat` 16, `vec3` 12, `mat4` 64.

## Contracts
- `worldMatrix` keeps its name and meaning: the matrix the engine reads, local to the parent when there is one.
- `Trs` and `Trs::matrix()` stay as ticket 90 left them; they are the only definition of the formula.
- Default value: identity matrix, as today.
- Component access and change tracking do not change.

## Solution
`struct TransformComponent { glm::mat4 worldMatrix{1.0f}; };` with the comment on its meaning. It stays a struct and not an alias, because the ECS selects arrays by type.

Rejected:
- Keeping deprecated fields for a while: there is no external user, and the compiler finds every use.
- Renaming `worldMatrix` to `local` here: it would touch the loader, the store, the decals and many tests for a name; the comment states the fact.

## Removable
3 fields, 1 method, and the invariant "the matrix corresponds to the fields" (L14-I2), which was false in general and enforced nowhere.

## Callers, dependencies, risks
- Direct users: none left after 90a.
- The page of ticket 93, if it exists, tells the reader to call `updateMatrix()` after a change. Its owner replaces that sentence with `Trs{...}.matrix()`; the ticket names it, it does not edit it.
- The battery patches `34.c.patch` and `34.c-fixture.patch` already write the matrix: ticket 90a updates them. Check with `git grep -n updateMatrix tools`.
- Risk: a file that is not in the compilation database, such as a spike built only on the Mac. Build all targets once.

## Metrics
- `sizeof(TransformComponent)`: 104 → 64. For 1M entities the dense array is 40 MB smaller. An effect on the time of the scene sync is possible and not claimed; it was not measured.
- Fields that must agree without being enforced: 3 → 0.

## Steps
### Step 1 — Deletion
- **Do:** delete the fields and the method. In `tests/test_scene_extract.cpp` turn `rf.90.light_follows_the_matrix` into `rf.90b.light_from_the_matrix_alone`: the same case without the contradictory position, which cannot be written any more.
- **Red:** none: the compiler is the check. No permanent test asserts that a field is absent.
- **Green:** every target of the portable build compiles and the suite passes. `rf.90.trs_matrix_matches_update` stays; it compares `Trs::matrix()` with the formula written in the test.
- **Stop if:** a file outside `owns` fails to compile. Ticket 90a is then incomplete: return it, do not patch the file here.

### Step 2 — Comments of the spikes
- **Do:** in the two spike files replace the name of the deleted method with `Trs::matrix()`.
- **Red:** `grep -rn "updateMatrix\b" src tests bench` lists the comments.
- **Green:** the command prints nothing.
- **Stop if:** a spike uses the component in code and not in a comment.

## Verification
- CPU: the suite and the exact dumps of tickets 03 and 90a, unchanged against the parent revision.
- Formal: the property "matrix and fields agree" becomes unnecessary, because the state that violates it does not exist.
- Device: none of its own. The records sent to the GPU come from `worldMatrix`, which the dumps compare.

## Done when
1. `cmake --build build` and `ctest --test-dir build --output-on-failure` exit 0 (writer).
2. `cmake --build build --target metal_syntax_check` exits 0 (writer).
3. The dumps equal those of the parent revision (writer).
4. `git grep -n "updateMatrix\b" -- src tests bench tools` prints nothing (writer).

## Rollback
Revert the commit: 90 and 90a work with and without the fields.

## Out of scope
- Rename of the matrix field: not promoted. Object creation: ticket 91. Guide text: ticket 93. Battery patches: ticket 90a.

## Cold-read answer key
- Files touched: `components.h`, one test file, comments in two spike files.
- First red test: none new; the compiler finds a remaining use, and the adapted light test fails on its mutant.
- Command that proves the ticket is written: `cmake --build build` followed by `ctest --test-dir build`.
- Stops: a file outside `owns` does not compile.
