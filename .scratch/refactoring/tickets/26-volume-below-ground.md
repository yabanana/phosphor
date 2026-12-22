```json plan-ticket
{
 "roadmap": [],
 "id": "26",
 "title": "Atmosphere, fog and clouds keep the sky and the sun below ground level",
 "epic": "R1",
 "kind": "kernel",
 "blocked_by": [
  {
   "id": "07",
   "why": "its tool and case list capture the parent revision"
  }
 ],
 "needs": [
  "gpu-window"
 ],
 "decisions": [
  "D01"
 ],
 "lane": "volumes",
 "owns": [
  "shaders/atmosphere_common.h",
  "src/renderer/atmosphere.cpp",
  "tests/test_atmosphere.cpp"
 ],
 "shares": [
  "src/renderer/atmosphere.cpp",
  "tests/test_atmosphere.cpp"
 ],
 "anchors": [
  {
   "file": "shaders/atmosphere_common.h",
   "find": "if(r<p.bottomRadius-0.5f)return {0,0,true,false};",
   "why": "first early return: an invalid path half a metre below the sphere"
  },
  {
   "file": "shaders/atmosphere_common.h",
   "find": "if(r<p.bottomRadius)return 0;",
   "why": "second early return: black sun transmittance below the sphere"
  },
  {
   "file": "src/renderer/atmosphere.cpp",
   "find": "if(radius<s.bottomRadius-1e-3)return {0,0,true,false};",
   "why": "the CPU oracle has the same defect"
  },
  {
   "file": "src/renderer/atmosphere.cpp",
   "find": "const double ground=bottom[0]>1e-3?bottom[0]:bottom[1]>1e-3&&radius<s.bottomRadius?bottom[1]:-1;",
   "why": "the oracle takes the exit point of the sphere as ground"
  }
 ],
 "tests": [
  {
   "id": "rf.26.below_ground_transmittance",
   "level": "L1",
   "mutant": "restore the return for radius below bottomRadius - 1e-3 in atmosphereSegment"
  },
  {
   "id": "rf.26.below_ground_exit_is_not_ground",
   "level": "L1",
   "mutant": "restore the bottom[1] clause in the choice of the ground distance"
  },
  {
   "id": "rf.26.downward_ray_stays_blocked",
   "level": "L1",
   "mutant": "delete the return for a downward ray at or below the sphere"
  }
 ],
 "gates": [
  {
   "id": "RF26-1",
   "level": "L3",
   "metric": "mean linear radiance of the sky pixels with the camera at y = -10 m, relative to y = +2 m, atmosphere on, fog off",
   "threshold": "open:the relative bound comes from the A/A spread of the +2 m capture; zero radiance is a failure in any case",
   "control": "the same capture on the parent revision has a black sky"
  },
  {
   "id": "RF26-2",
   "level": "L3",
   "metric": "pixels that differ from the parent revision in cases where no view ray or lit froxel goes below y = -0.25 m: the cases of ticket 07 without lit fog, plus the atmo-*, fog-homogeneous-oracle and fog-slicing* cases of tools/f13_f14_check.py",
   "threshold": "0 px",
   "control": "fog-moving-light* and fog-disocclusion*, whose froxels go below the ground past the floor, must differ from their parent captures"
  }
 ],
 "state": "draft"
}
```

## Classification
- Findings: L10-01. Severity S2, priority P1. Nature: bugfix. Certainty: proved on the CPU; the visual effect is deduced, not captured.

## Objective
A point below the planet sphere sees the same sky, sun and moon as a point at ground level, unless the ray goes into the planet.

## Evidence
- `shaders/atmosphere_common.h:27` (`atmoSegment`) returns an invalid path below `bottomRadius - 0.5`; `:64` (`atmoTransmittance`) returns 0 below `bottomRadius`.
- The planet centre is 6,360,000 m below y = 0. At that radius the float spacing is 0.5 m, so the second test starts to fail between y = -0.25 m and y = -0.5 m.
- Counterexample: y = -2 m, direction (0, 1, 0). The CPU function `atmosphereTransmittance` returns 0; at y = +2 m it returns the clear-sky value.
- Proof of the threshold: `../proofs/L10-planet-precision.py` (no point fails for y >= -0.25 m, all sampled points in [-0.5, -0.25) fail).
- Visible callers: `fog.metal` loses the sun and the moon in a froxel below the threshold; `clouds.metal` (`cloudSegments`) gets an empty interval. The surfaces next to them stay lit, because their sun comes from `groundReference()`.
- Sponza reaches y = -1.01 m: 2 primitives of 103 go below -0.25 m.
- The volume oracle cannot see it: `src/renderer/atmosphere.cpp:70` has the same return, so GPU and reference agree on black.

## Contracts
- Upward rays: transmittance below ground equals the ground-level value up to the extra path, which has ground-level density (`atmoMedium` already clamps the height at 0).
- Downward rays at or below the sphere stay blocked (`ground=true`).
- Points above the sphere: same value, bit for bit, on the CPU; same image on the GPU.
- No new parameter, no new state, no camera or scene offset.

## Solution
Chosen: delete the two early returns of the shader and the matching one of the CPU function, and use only the entry distance `bottom[0]` for the ground hit. A point inside the sphere looking up has a negative entry distance, so no ground is found; `atmoTransUv` already clamps the radius before the table lookup.

Rejected:
- Clamping the point to the sphere at every call: it adds code at each caller and moves the point.
- Moving the planet centre down by the scene's lowest point: it adds a scene-dependent parameter and changes every image.

## Removable
Two branches in the shader, one branch and one clause in the CPU function. No state.

## Callers, dependencies, risks
- D01 (decided 2026-12-22): F17 is paused, so this ticket does not wait for its gates. It changes images on purpose: it is integrated alone and refreezes the base with the list of the changed captures.
- GPU callers: `atmosphere.metal`, `fog.metal`, `clouds.metal`. CPU callers: `volume_oracle.cpp`, `atmosphere_passes.cpp` (always 2 m above ground, not affected).
- Tickets 57 and 96b also change `atmosphere.cpp`: land this one first.
- Risk: the shader header is Metal only. The CPU tests cover the formula, gate RF26-1 covers the shader.

## Metrics
Early returns for a point below ground: 2 in the shader and 1 on the CPU, to 0. Speed: no change expected.

## Steps
### Step 1 — Failing tests on the CPU function
- **Do:** in `tests/test_atmosphere.cpp` compare `atmosphereTransmittance` at y = -2 m and y = -10 m, straight up and at 10 degrees of elevation, with the value at y = 0; allow the ground extinction times the extra path (10 m or 58 m at y = -10 m); check that a downward ray returns 0.
- **Red:** `rf.26.below_ground_transmittance` and `rf.26.below_ground_exit_is_not_ground` fail: the value is 0.
- **Green:** `rf.26.downward_ray_stays_blocked` already passes on the base.
- **Stop if:** the two upward tests pass on the base revision.

### Step 2 — Correct the CPU function
- **Do:** delete the early return of `atmosphereSegment` and the `bottom[1]` clause.
- **Green:** the three tests and every existing case of `test_atmosphere.cpp` and `test_volume_oracle.cpp` pass with unchanged tolerances.
- **Stop if:** an existing case needs a new tolerance.

### Step 3 — Correct the shader
- **Do:** delete the two early returns in `shaders/atmosphere_common.h`; keep the line for downward rays.
- **Green:** the Metal syntax check passes; the segment code has the same branches as the CPU function.
- **Stop if:** another caller relies on `valid=false` below ground.

## Verification
- CPU: the three tests with their mutants. Keep `../proofs/L10-planet-precision.py` as the record of the float model.
- Device (coordinator): `--planet-camera-height 0 --camera-climb -5` with the fixed time step reaches y = -10 m after 120 frames, without a new option. A volume-oracle run there must also require a radiance above zero, because agreement alone passed before the fix.

## Done when
`ctest --test-dir build --output-on-failure` is green, `cmake --build build --target metal_syntax_check` is green, and gates RF26-1 and RF26-2 pass.
This ticket changes images on purpose: the new base is recorded with the sha of the parent and the list of the changed captures (only cases with volumes on and view rays or froxels below y = -0.25 m, which includes `fog-moving-light*`, `negative-f14-fog-stale` and `fog-disocclusion*`).

## Rollback
Revert the commit. No data, layout or option changes.

## Out of scope
- Numeric limits of other volume parameters: ticket 49.
- Fog history: ticket 46. Unused volume state: ticket 57.

## Cold-read answer key
- Files touched: `shaders/atmosphere_common.h`, `src/renderer/atmosphere.cpp`, `tests/test_atmosphere.cpp`.
- First red test: `rf.26.below_ground_transmittance`.
- Command that proves it: `ctest --test-dir build --output-on-failure`.
- Stops: an existing tolerance would have to change, or a caller needs the invalid path.
