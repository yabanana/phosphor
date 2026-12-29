```json plan-ticket
{
 "id": "88",
 "title": "Test oracles call the product formula or say that they do not",
 "epic": "R4",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {"id":"02","why":"it removes the text pin on the body of oitInsert, which would reject the simplification of step 3"}
 ],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "test-oracles",
 "owns": ["src/renderer/volume_math.h","shaders/clouds.metal","src/renderer/oit_rows.h","tests/test_volumes.cpp","tests/test_oit_rows.cpp","tests/test_oit_overflow.cpp","tests/test_atmosphere.cpp","tests/test_lobe_select.cpp"],
 "shares": ["src/renderer/volume_math.h","shaders/clouds.metal","src/renderer/oit_rows.h","tests/test_volumes.cpp","tests/test_oit_rows.cpp","tests/test_oit_overflow.cpp","tests/test_atmosphere.cpp"],
 "anchors": [
  {"file":"shaders/clouds.metal","find":"color=Tcloud*sceneAtmosphere+front.transmittance*value.rgb+front.radiance*(1-Tcloud);","why":"product formula to share"},
  {"file":"tests/test_volumes.cpp","find":"const glm::dvec3 corrected=Tc*sceneAtmosphere+Ta*Lc+La*(1-Tc);","why":"local copy of the formula"},
  {"file":"src/renderer/oit_rows.h","find":"const bool marked = rows.r3.z < 0.0f;","why":"redundant variable"},
  {"file":"tests/test_oit_rows.cpp","find":"TEST_CASE(\"F16 09b V1: the fragment of the unlit stream\") {","why":"test that checks only a test helper"},
  {"file":"src/renderer/volume_math.h","find":"VM_FN float volumeTemporalSource(float current, float previous, float historyWeight) {","why":"neighbour of the new shared function"}
 ],
 "tests": [
  {"id":"rf.88.cloud_over_air","level":"L1","mutant":"drop the factor (1 - cloudT) from the front radiance term: the result differs from the analytic transport"},
  {"id":"rf.88.mark_sequences","level":"L1","mutant":"test carry.z != 1 instead of != 0: a sequence of four fragments is marked"}
 ],
 "gates": [
  {"id":"RF88-1","level":"L3","metric":"differing pixels, parent revision versus candidate, clouds with atmosphere and the overflow rigs, same case list on both","threshold":"0","control":"candidate with the cloud term of rf.88.cloud_over_air removed: more than 0 differing pixels"}
 ],
 "state": "draft"
}
```

## Classification

| Finding | Severity | Priority | Nature | Certainty |
|---|---|---|---|---|
| L12-07 | S3 | P3 | behaviour-preserving (steps 1–2) | deduced from the source |
| L12-08 | S4 | P3 | behaviour-preserving (step 3) | proven on a model over the reals, plus a CPU probe |

## Objective
A change of a product formula covered here turns its test red.

## Evidence
- `tests/test_volumes.cpp:92-106` proves the cloud composite with a local expression. The product expression is at `shaders/clouds.metal:146`. Counterexample: removing `(1-Tcloud)` from the shader leaves the test green.
- `tests/test_oit_rows.cpp:85-94`: `unlitRow` claims to be `transparency_unlit_fs` "statement for statement". No pipeline descriptor uses that fragment (`tests/test_raster_transport.cpp:464-465` says so), and the copy has drifted: the shader clamps with `oitHalfRange` (`transparency_draw.metal:251`). V1 (`:313-351`) tests only this helper. P1 and O1–O3 use it to build input rows and then call the product `oitInsert`; they are valid.
- `tests/test_atmosphere.cpp:73-94` tests a lookup written in the test; `tests/test_lobe_select.cpp:65-80` tests the estimator identity, not its use.
- `src/renderer/oit_rows.h:83` and `:101`: `marked` never changes the result when rows are ordered and depths are positive. A marked pixel has four occupied rows, so the carried row always has z ≠ 0 and `overflow` is already true.

## Contracts
- The composite is linear HDR before exposure. With front transmittance 1 and front radiance 0 it must equal `Tcloud*scene+cloud`, the branch at `clouds.metal:138`.
- The sign of `z3` still marks overflow and stays set for later fragments.
- Domain of step 3: finite fragment depth > 0, given by the infinite reverse-Z projection. The transparent depth state is `GreaterEqual` against a cleared 0 (`transparency_passes.cpp:63`), so it does not enforce this by itself.

## Solution
1. Add to `volume_math.h`, per channel:
```cpp
VM_FN float cloudOverAir(float scene, float cloudT, float frontT, float cloud, float frontRadiance) {
    return cloudT * scene + frontT * cloud + frontRadiance * (1.0f - cloudT);
}
```
The shader and the test call it; the analytic transport stays as the independent oracle.
2. Delete V1. Rename `unlitRow` as an input builder and remove the claim of being a copy.
3. Mark the two remaining cases as derivations in their titles, naming the product code they do not cover.
4. Replace `(marked || overflow)` by `overflow`.

Rejected: emulating more shader statements in tests. The copies drift, as V1 did.

## Removable
One variable and one term in `oitInsert`; test V1 (39 lines) and its copied claim. One shared function is added.

## Callers, dependencies, risks
- `oitInsert` callers: `transparency_lit.metal` and its variants, `transparency_burst.metal`, `particles_raster.metal`. All pass `in.position.z`.
- 83 deletes `transparency_unlit_fs` itself. 26 and 57 also edit `clouds.metal`: rebase on them.
- Risk: moving the expression into a function can change fused operations. The image gate decides.

## Metrics
- Initial: 0 of 3 listed formulas linked; 1 redundant variable.
- Target: the cloud formula linked, the other two labelled, 0 redundant variables. No time saving is claimed.

## Steps
### Step 1 — Link the cloud composite
- **Do:** add `cloudOverAir` as a stub returning `scene`; call it from the test, then from both branches of the shader.
- **Red:** `rf.88.cloud_over_air` reports the scene radiance instead of the analytic value.
- **Green:** the test passes in float with a tolerance derived from float rounding; the old wrong formula still fails.
- **Stop if:** the header cannot be included after `atmosphere_common.h` without a clash.

### Step 2 — Separate builders and derivations from oracles
- **Do:** delete V1, rename the helper, edit the two titles.
- **Red:** before deletion, change the clamp in the shader in a scratch copy: V1 stays green, which shows it protects nothing.
- **Green:** P1 and O1–O3 pass with unchanged values.
- **Stop if:** an O-case changes value.

### Step 3 — Remove the redundant mark
- **Do:** add `rf.88.mark_sequences`: every order of up to six fragments with distinct and equal positive depths, compared with a count-based oracle (marked if and only if more than four fragments). Then remove `marked`.
- **Red:** the mutant `carry.z != 1.0f` fails the new case.
- **Green:** the new case and M1–M4 pass before and after the removal.
- **Stop if:** any caller can pass a depth of 0 or less, or insert an empty row into a marked pixel. Then keep the variable and close the step as a declared defence.

## Verification
- Regression: the two `rf.88` cases, M1–M4, P1, O1–O3.
- Formal: `../proofs/L12-oit-mark.py`; assumptions: real arithmetic, ordered rows, depth > 0. Both negative controls must stay satisfiable.
- CPU: full suite. Shaders compile only on macOS.
- Device, by the coordinator: RF88-1 and the overflow counters equal to the parent revision.

## Done when
- `ctest --test-dir build --output-on-failure` exits 0.
- The coordinator records RF88-1.

## Rollback
Each step reverts alone. After reverting step 1, the shader and the test must both return to their local expressions.

## Out of scope
- Deleting `transparency_unlit_fs`: 83. Alpha coverage rule: 81. Emulated kernels of `test_transparent_order.cpp`: they already compare with a product reference.

## Cold-read answer key
- Files touched: the eight owned files.
- First red test: `rf.88.cloud_over_air` fails because the stub returns the scene value.
- Command that proves the ticket is written: `ctest --test-dir build --output-on-failure`.
- Stops: include clash, changed O-case, non-positive depth.
