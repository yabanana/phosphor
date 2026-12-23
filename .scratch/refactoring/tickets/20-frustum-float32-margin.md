```json plan-ticket
{
 "id": "20",
 "title": "The culling sphere covers the float32 rounding of positions far from the origin",
 "epic": "R1",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"RF20-1 captures the parent revision with its case list and compare command"}
 ],
 "needs": ["gpu-window"],
 "decisions": ["D01"],
 "lane": "geometry",
 "owns": ["src/renderer/cull_math.h","src/renderer/meshlet_cull_math.h","tests/test_cull_math.cpp","tests/test_meshlet_cull.cpp"],
 "shares": ["src/renderer/meshlet_cull_math.h","tests/test_meshlet_cull.cpp"],
 "anchors": [
  {"file":"src/renderer/cull_math.h","find":"w.r = sphere[3] * cullScaleBound(m);","why":"instance sphere radius: the only place that needs the margin"},
  {"file":"src/renderer/meshlet_cull_math.h","find":"w.r = b.radius * cullScaleBound(m);","why":"the duplicated meshlet sphere that must share the same function"},
  {"file":"src/renderer/cull_math.h","find":"if (dist + r < 0.0f) return CULL_REASON_FRUSTUM;","why":"the test that stays unchanged"},
  {"file":"src/platform/metal/gi_passes.cpp","find":"const float reach=glm::length(","why":"a consumer of the radius that is not a culling test"}
 ],
 "tests": [
  {"id":"rf.20.visible-vertex-kept","level":"L1","mutant":"set CULL_ROUNDING to 0: at 1 km thousands of adversarial vertices inside the viewport are rejected"},
  {"id":"rf.20.margin-still-culls","level":"L1","mutant":"set CULL_ROUNDING to 1: no sphere of the adversarial band is rejected any more"},
  {"id":"rf.20.one-sphere","level":"L1","mutant":"keep the old formula in meshletWorldSphere: its radius differs from cullWorldSphere at 1 km"}
 ],
 "gates": [
  {"id":"RF20-1","level":"L2","metric":"pixels different from the parent revision, captured with the case list of ticket 07 on the indexed and mesh paths; captures with an animated GI volume are listed apart","threshold":"0 outside the declared list","control":"halve the culling sphere: the captures must differ. CULL_ROUNDING = 1 cannot change an image through the culling, but it moves the probe volume of an animated scene with DDGI: use it as the control of those captures"},
  {"id":"RF20-2","level":"L2","metric":"mismatches of --debug-gpu-scene and --debug-meshlets between GPU and CPU reference","threshold":"0","control":"--debug-meshlets-corrupt id must fail"}
 ],
 "state": "draft"
}
```

## Classification
- Finding L06-04 · severity S4 within 1 km of the origin, S2 beyond 10 km · priority P2 · certainty: empirical, real headers compiled on the CPU.
- Nature: bugfix (step 1). Step 2 is behaviour-preserving (one function instead of two copies).

## Objective
No instance or meshlet with a vertex inside the viewport is rejected because of float32 rounding, at any distance from the origin where the raster path itself is usable.

## Evidence
- `src/renderer/cull_math.h:136-137` (`cullSphere`) and `src/renderer/meshlet_cull_math.h:120-122` (`meshletFrustumCulled`) reject with `dist + r < 0`. The header (lines 20-23) declares the test conservative: true over the reals, false in float32.
- The 2^-16 inflation of `cullScaleBound` is relative to the radius. The rounding error is relative to the coordinates.
- Proof: `../proofs/L06-cull-float32.cpp`, 400,000 adversarial spheres per row, 1920x1080. Visible vertices rejected and largest distance inside the screen:

| Distance | Rejected | Inside by |
|---|---|---|
| 10 m | 107 | 0.002 px |
| 100 m | 3,255 | 0.056 px |
| 1 km | 16,868 | 0.68 px |
| 10 km | 24,799 | 7.1 px |
| 100 km | 26,505 | 48 px |

- The counts are not frequencies of real scenes: every sphere is placed next to a plane.
- Second proof, `../proofs/L06-cull-margin.cpp`, with the case the first one missed: geometry authored far from its mesh origin and moved back near the world origin. There the sphere centre is small and its rounding error is large, so a margin on the plane terms alone (the fix first proposed in the review) still rejects 21,654 vertices of 200,000 trials at 1 km. The margin must include the terms `M * c`.

## Contracts
- Conservative culling: rejecting a sphere proves that every vertex the raster path computes is outside, for both products the shaders use, `VP * (M * v)` and `(VP * M) * v`.
- C++ and MSL evaluate the same expression with contraction off (`PHOSPHOR_FP_STRICT`). `cullSphereEval` and `cullSphere` keep the same reason for the same input.
- The Gershgorin bound and its 2^-16 inflation stay: review L13 measured that both are needed.

## Solution
One change in the sphere, none in the tests. `cullWorldSphere` adds to the radius `CULL_ROUNDING * S`, with `CULL_ROUNDING = 2^-20` and `S` the sum over the three rows of `|m0 cx| + |m4 cy| + |m8 cz| + |m12|`. `meshletWorldSphere` calls the same helper with its centre and radius as four scalars (not by reading past `center[3]`).
The plane needs no term of its own: near a decision boundary `|d| <= |n . c| + r`, and `r` already carries a 2^-16 inflation.
Measured with the prototype: 0 violations in 20 combinations (4 placements: far instance, far mesh coordinates, cancelling translation, far camera; 5 distances from 10 m to 100 km) and both vertex products, 200,000 trials each. The test still rejects 22,158 to 72,518 spheres per row. All 22 existing cases of `test_cull_math.cpp` and `test_meshlet_cull.cpp` pass unchanged.

Rejected: a margin inside `cullSphere` and `meshletFrustumCulled`. It needs a third shared function, misses the cancelling case without the sphere term, and breaks the borderline check at `tests/test_cull_math.cpp:312`. Rejected: camera-relative coordinates. They change every vertex path and are justified only by worlds beyond 1 km, where the raster positions are already inexact.

## Removable
Seven lines: the duplicated body of `meshletWorldSphere` (`meshlet_cull_math.h:107-113`).

## Callers, dependencies, risks
- Culling: `shaders/gpu_scene.metal:88`, `shaders/meshlet.metal:334`, `shaders/transparency_draw.metal:98`, `cull_reference.cpp:58`, `meshlet_cull_reference.cpp:60,76`.
- Shadow casters: `shaders/shadows.metal:127`, `shadow_passes.cpp:276,457`. A larger sphere keeps more casters.
- Transparent order uses only the centre (`transparent_order_math.h:83`): no change.
- `gi_passes.cpp:67-75` uses the radius to size the probe volume of animated scenes. The volume grows by the margin, so images of GI scenes with motion can change in the last bits. Those captures form the declared list, each with its largest pixel difference.
- D01: if a capture frozen by F17 is on that list, the ticket waits until the F17 identity gates are closed.
- Hi-Z: a larger radius moves the nearest depth towards the camera and widens the rectangle, both conservative.
- The coefficient is empirical: 2^-23 with both terms was already enough in the probe; 2^-20 leaves a factor 8.

## Metrics
- Initial: violations in the table above. Target: 0 in the adversarial test.
- Extra candidates: the added radius is at most about 2^-20 times the coordinate sum (1 mm at 1 km per axis). Report `culled by frustum` counters before and after; no timing target.

## Steps
### Step 1 — Adversarial test and margin in the instance sphere
**Do:** port the generator of `../proofs/L06-cull-margin.cpp` (arguments `narrow` and `wide`) to `tests/test_cull_math.cpp` with a fixed seed, the four placements and both vertex products, once with spheres within 1e-4 radii of the plane and once within 1e-5 of the coordinate size; then add `CULL_ROUNDING` and the term in `cullWorldSphere`.
**Red:** `rf.20.visible-vertex-kept` (narrow band) fails today by value: 23,532 violations of 200,000 trials at 1 km in the probe.
**Green:** 0 violations; `rf.20.margin-still-culls` (wide band) counts more than 1,000 rejected spheres per row; the existing cases pass unmodified.
**Stop if:** an existing expectation must be loosened.

### Step 2 — One sphere for instances and meshlets
**Do:** make `meshletWorldSphere` call the shared helper.
**Red:** `rf.20.one-sphere` fails after step 1 because the two radii differ at 1 km.
**Green:** equal bits for 10,000 random matrices; the adversarial test also passes through `meshletFrustumCulled`.
**Stop if:** the MSL syntax check rejects the address space of the scalars.

## Verification
- Regression: the four placements are the counterexamples; keep the cancelling one, it is the only one that distinguishes the two fixes.
- Formal: a standard error bound (gamma_n over the 4-term products) can replace the empirical constant; assumption: no overflow and no subnormal terms. Not required for acceptance.
- CPU: `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure` and `cmake --build build/linux --target metal_syntax_check`.
- Device, later, by the coordinator: RF20-1 and RF20-2. The MSL side is unverified until then.

## Done when
- `cmake --build build --target phosphor_tests && ctest --test-dir build -R "^phosphor_tests$" --output-on-failure` passes with the three new tests.
- Setting `CULL_ROUNDING` to 0 makes `rf.20.visible-vertex-kept` fail.
- RF20-1 and RF20-2 recorded by the coordinator.
- If the declared list is not empty: new base recorded, with the parent sha and the list of changed captures.

## Rollback
Revert the commit; C++ and MSL change together because the header is shared. Then take the base again if this ticket had renewed it.

## Out of scope
- Raster precision far from the origin: no ticket, only if a world larger than 1 km becomes a requirement.
- Other numeric contracts: ticket 49.

## Cold-read answer key
- Files touched: two headers and their two test files.
- First red test: `rf.20.visible-vertex-kept`.
- Command that proves it: the `ctest` line of Done when.
- Stops: an existing test that must be loosened; MSL address-space errors.
