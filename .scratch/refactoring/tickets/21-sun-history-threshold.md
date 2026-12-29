```json plan-ticket
{
 "id": "21",
 "title": "Sun history: accept by distance from the surface plane, not by 3D distance",
 "epic": "R1",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its tool and case list capture the parent revision"}
 ],
 "needs": ["gpu-window"],
 "decisions": ["D01"],
 "lane": "lighting",
 "owns": ["src/renderer/shadow_math.h","shaders/shadows.metal","tests/test_shadows.cpp","docs/implementation/F10-CONTRACT.md","src/app/engine.cpp","src/platform/metal/shadow_passes.h","src/platform/metal/shadow_passes.cpp","tools/f16_csm_check.py","tools/test_f16_csm_check.py"],
 "shares": ["src/renderer/shadow_math.h","shaders/shadows.metal","tests/test_shadows.cpp","docs/implementation/F10-CONTRACT.md"],
 "anchors": [
  {"file":"src/renderer/shadow_math.h","find":"return dx*dx+dy*dy+dz*dz <= p.temporalPositionThreshold*p.temporalPositionThreshold &&","why":"the absolute 3D test to replace"},
  {"file":"shaders/shadows.metal","find":"const uint2 q=uint2(old);","why":"the reprojection keeps a whole pixel: the stored point differs by up to one footprint"},
  {"file":"shaders/shadows.metal","find":"const float w=exp(-distance/max(p.temporalPositionThreshold*4,1e-5f))*mix(0.125f,0.5f,varianceStrength);","why":"the spatial filter uses the same absolute length"},
  {"file":"tests/test_shadows.cpp","find":"SUBCASE(\"moved receiver without prior pose\") { h.position[0]+=0.03f; }","why":"the test that encodes the 3D rule"}
 ],
 "tests": [
  {"id":"rf.21.static_plane_accepts_at_any_distance","level":"L1","mutant":"restore dx*dx+dy*dy+dz*dz <= threshold^2: acceptance on the floor at 20 m falls from 100% to 0%"},
  {"id":"rf.21.parallel_surface_is_rejected","level":"L1","mutant":"compare with 0.05*depth instead of 0.02 m: a surface 3 cm behind is accepted at 20 m"},
  {"id":"rf.21.filter_weight_ignores_lateral_distance","level":"L1","mutant":"pass the full 3D distance to the weight: two coplanar points 1 m apart get a weight below 0.01"}
 ],
 "gates": [
  {"id":"RF21-1","level":"L2","metric":"accepted / (accepted + rejected) of the shadow counters, static camera with temporal jitter, floor and wall beyond 20 m","threshold":"open:share of pixels on silhouettes, counted on the capture of the parent revision","control":"the build before this ticket: the same ratio is near 0 beyond 20 m"},
  {"id":"RF21-2","level":"L3","metric":"per-pixel variance of the sun mask over 64 static frames and mean error against the accumulated reference","threshold":"open:variance and error of the parent revision, captured by this ticket before step 1","control":"history disabled: variance of one raw sample"},
  {"id":"RF21-3","level":"L2","metric":"GPU time of the pass \"Solar temporal moments\", parent against candidate, same scene and resolution at saturated clocks","threshold":"open:time of the parent revision and the spread between two of its runs","control":"--debug-gpu-cost raises the time of a known pass"}
 ],
 "state": "draft"
}
```

## Scope decision (coordinator, 2026-12-22)
The bilinear read of the history is part of this ticket. It adds `src/app/engine.cpp`, `src/platform/metal/shadow_passes.{h,cpp}`, `tools/f16_csm_check.py` and its test to the owned files, and the gate RF21-3 for the cost of four history taps instead of one. The sample count is the bilinear sum over the accepted taps, and the solar filter clamps for CSM and RT alike: RT captures can change by one float16 step. This supersedes "Bilinear reprojection of the history" under Out of scope and the file list of the cold-read key.

## Classification
L08-02 · S2 · P1 · bugfix (steps 1 and 2), certainty: proven on the CPU model with the real `shadowHistoryMatches` and `temporalJitter`.

## Objective
A static receiver keeps its sun history at every distance, and a different surface is still rejected.

## Evidence
- `shadowHistoryMatches` (`src/renderer/shadow_math.h:104-115`) accepts only if the 3D distance between the current and the stored point is at most `temporalPositionThreshold` = 0.02 m (`src/renderer/shadow_settings.h:21`).
- The previous pixel is `uint2(old)` (`shaders/shadows.metal:693`) with jittered matrices (`src/app/engine.cpp:1878`): the stored point lies anywhere in the pixel, so its distance grows with the pixel footprint.
- Condition: sun shadows on, CSM or RT (the temporal pass is the same), and temporal jitter on. Jitter exists only when the temporal upscaler is ready (`src/platform/metal/post_processor.cpp:332-336`).
- Counterexample, camera, scene and light all still, 1920x1080, vertical FOV 60 degrees (`../proofs/L08-shadow-history.cpp`, output `../proofs/L08-shadow-history.out`): floor seen from 1.7 m: 75% accepted at 9 m, 6.2% at 12 m, 0% from 20 m. Front wall: 87.5% at 30 m, 12.5% at 45 m, 0% at 60 m. Without jitter: 100% everywhere (control).
- `shadow_filter` divides the same kind of distance by four times the same constant (`shaders/shadows.metal:745-747`): the spatial filter fades with distance too.
- Candidate rule tried on the same model: accepted 100% on floor and wall from 1 to 200 m and on a faceted cylinder of radius 0.3 m; a parallel surface 3 cm behind accepted 0 times at every distance.

## Contracts
- Kept: identity (slot, generation, view, light, revisions), the 0.95 normal test, the clip and finite tests, the bound on `samples`, no clipping of the mean to the raw neighbourhood.
- Kept: a point more than 2 cm in front of or behind the current surface is rejected.
- Both points project into the same previous pixel. If they are also on the same plane, they differ only laterally by less than one footprint: that is the resolution of the signal, not another surface.
- `GPUShadowParams` (872 bytes) and both history layouts do not change. C++ and MSL keep one shared function.
- F10-CONTRACT.md:101-111 says "world position": the text changes to "distance from the current surface plane".

## Solution
In `shadow_math.h` add `shadowPlaneDistance(s, x, y, z)` = `|dot(P - s.position, s.geometricNormal)|`, in metres. `shadowHistoryMatches` compares it with `temporalPositionThreshold`. `shadow_filter` uses the same function for its weight. No new constant.

Rejected: a tolerance relative to depth, as in ReSTIR DI (`shaders/restir_common.h:455-456`, 0.02 x depth): it is 40 cm at 20 m, so it would accept a different parallel surface. Rejected: a threshold proportional to the footprint: at grazing angles the footprint is metres long and the test stops separating surfaces.

## Removable
No state. One distance rule instead of two copies of it (test and filter).

## Callers, dependencies, risks
- Callers: `shadowTemporalImpl` (both kernels), `shadow_filter`, `tests/test_shadows.cpp`.
- D01 (decided 2026-12-22): F17 is paused, so this ticket does not wait for its gates. It changes images on purpose: it is integrated alone and refreezes the base with the list of the changed captures.
- Tickets 45a and 63 edit the same function later; 22 edits `shadows.metal` in other functions.
- Risk: a receiver that slides inside its own plane is no longer rejected by position. Today the epoch rejects it (`shadow_passes.cpp:367,392`); after ticket 45a the sample is still right, because visibility belongs to the world point.
- Image: changes intentionally beyond about 6 m (less noise). Near surfaces may change within noise.

## Metrics
Initial: the acceptance table above. Target: 100% on the static planes of the model, 0% on the parallel surface. Measured by the test and by the shadow counters 3 (accepted) and 4 (rejected).

## Steps
### Step 1 — Reject by plane distance
- **Do:** port the model of `../proofs/L08-shadow-history.cpp` into `tests/test_shadows.cpp` (floor and wall, 6 to 60 m, 16 jitter samples), then change `shadowHistoryMatches`. Move the existing subcase "moved receiver without prior pose" from `h.position[0]` to `h.position[1]` (along the +Y normal).
- **Red:** `rf.21.static_plane_accepts_at_any_distance` reports 0% at 20 m on the floor.
- **Green:** 100% on every static plane, 0% on the parallel surface, all identity subcases still reject.
- **Stop if:** the parallel surface is accepted at any distance, or a faceted surface of radius 0.3 m drops below the old acceptance.

### Step 2 — Use the same distance in the spatial filter
- **Do:** replace `length(shadowPoint(q)-shadowPoint(s))` in `shadow_filter` with `shadowPlaneDistance`; keep the slot, generation and normal tests and the variance strength. Move the weight formula into `shadow_math.h` so the test can call it.
- **Red:** `rf.21.filter_weight_ignores_lateral_distance` fails: the weight of coplanar points 1 m apart is about exp(-12.5).
- **Green:** the weight equals the variance term on a plane and still decays across a 10 cm step.
- **Stop if:** near-field images change by more than the noise of two runs of the parent.

### Step 3 — Update the contract text
- **Do:** edit the two sentences of F10-CONTRACT.md that name the world-position test (lines 103, 111), and delete the sentence at 104-105 that still promises a 3x3 clip of the history: the shader no longer does it (`shaders/shadows.metal:698-702`).
- **Green:** the text states the plane rule, the 2 cm value and the reason.
- **Stop if:** another document freezes the 3D rule as a gate.

## Verification
- Regression: every subcase of "F10 shadow history is isolated by view light incarnation revision and geometry".
- Formal: the claim "same pixel and same plane implies lateral distance below one footprint" is geometric; assumption: the previous matrix is the one used to write the history. `./phosphor quality review --formal` must report no new item.
- Device (coordinator): API validation clean; RF21-1 and RF21-2; penumbra profile of `tools/f10_quality.py` not worse than its frozen policy.

## Done when
Writer (L0, L1), exit code 0 for each:
1. `cmake --build build && ctest --test-dir build --output-on-failure`
2. `cmake --build build --target metal_syntax_check`
3. `./phosphor quality review --base <parent commit> --formal`: no new finding in the owned files.

Coordinator (L2, L3): RF21-1, RF21-2. New base recorded with the tool of ticket 07: sha of the parent and list of the changed captures (scenes with sun shadows and temporal jitter). Any other changed capture is a failure.

## Rollback
Revert steps 2 and 1 separately. No layout, option or asset depends on them; the F10 text and the base go back together with step 1.

## Out of scope
- Motion as an epoch: ticket 45a. Tags stored per pixel: ticket 63.
- Tolerances of ReSTIR DI and GI: not touched.

## Cold-read answer key
- Files touched: the four in `owns`.
- First red test: `rf.21.static_plane_accepts_at_any_distance`, because the floor at 20 m is accepted 0% of the time.
- Proof that the ticket is written: `ctest --test-dir build --output-on-failure`.
- Stops: a parallel surface accepted; near-field images outside the noise of the parent.
