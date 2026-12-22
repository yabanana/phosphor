```json plan-ticket
{
 "roadmap": [],
 "id": "96b",
 "title": "Celestial environment from a precomputed transmittance table",
 "epic": "R6",
 "kind": "kernel",
 "blocked_by": [
  {"id":"26","why":"it changes the segment function the table is built with"},
  {"id":"46","why":"it changes the same host file and decides which epochs survive"},
  {"id":"57","why":"it rewrites the comparison that guards the quadrature"}
 ],
 "needs": ["gpu-window","quiet-window"],
 "decisions": [],
 "lane": "volumes",
 "owns": ["src/renderer/atmosphere.h","src/renderer/atmosphere.cpp","src/platform/metal/atmosphere_passes.cpp","tests/test_atmosphere.cpp"],
 "shares": ["src/renderer/atmosphere.h","src/renderer/atmosphere.cpp","src/platform/metal/atmosphere_passes.cpp","tests/test_atmosphere.cpp"],
 "anchors": [
  {"file":"src/platform/metal/atmosphere_passes.cpp","find":"L+=atmosphereSingleScattering(atmosphere,point,ray,celestial.sunDirection,celestial.sunIrradiance,24).radiance;","why":"the quadrature that runs every frame"},
  {"file":"src/renderer/atmosphere.cpp","find":"const auto source=irradiance*atmosphereTransmittance(s,point,light,128)*","why":"the inner integral the table replaces"}
 ],
 "tests": [
  {"id":"rf.96b.table_matches_direct_quadrature","level":"L1","mutant":"swap the two axes of the table lookup"},
  {"id":"rf.96b.table_keeps_the_planet_shadow","level":"L1","mutant":"read the table without testing the ground intersection"}
 ],
 "gates": [
  {"id":"RF96b-1","level":"L3","metric":"CPU time per frame of the volume preparation with the default running clock, parent and tip interleaved","threshold":"open:lower than the parent by more than the A/A spread of the same quiet window","control":"the direct quadrature on the tip must return to the parent time"},
  {"id":"RF96b-2","level":"L3","metric":"largest linear difference of the captures with atmosphere and GI at noon, sunset and night","threshold":"open:fixed before the run from the error of the CPU test","control":"a table with one altered row must exceed it"}
 ],
 "state": "draft"
}
```

## Classification
- Findings: L10-04. Severity S3, priority P3. Nature: optimisation with a bounded numeric change. Certainty: cost and error measured in an isolated CPU program, not in the engine.

## Activation
Entry of the optimisation catalogue, not a planned step. It starts only if step 1 shows, on a real scene with the running clock, that the CPU limits the frame and that `updateEnvironment` is a measurable part of it. Until then it stays a draft, no other ticket waits for it, and the 316 us measured in isolation are not a reason to start.

## Objective
Compute the sky radiance used by GI, reflections and particles without integrating the sun path 240 times per frame.

## Evidence
- `updateEnvironment` (`atmosphere_passes.cpp:168`) integrates 5 directions, 2 lights and 24 steps, and every step integrates the light path again with 128 steps (`atmosphere.cpp`, `atmosphereSingleScattering`): 30,720 evaluations of the medium.
- Its key contains the sun and moon directions, so with the running clock it runs every frame.
- Cost: median 316 us per call, `../proofs/L10-celestial-cost.cpp`.
- The inner integral depends only on height and on the angle to the light, like the GPU transmittance LUT, and on physical settings that never change after construction.
- Isolated measure of the replacement, `../proofs/L10-transmittance-table.cpp` (command in its header; 1440 moments of one day, sun and moon, 256 x 64 table in double precision, bilinear reads; a table read with swapped axes fails):

| quantity | value |
|---|---|
| median time, sun and moon | 8.8 us |
| time to build the table, once | 32 ms |
| largest error / peak green radiance | 4.2e-4 (light 2.4 degrees below the horizon) |
| same quantity for the direct quadrature, 24 against 192 outer steps | 5.6e-3 |
| largest relative error where radiance > 0.1 % of peak | 0.99 % |

Tables of 512 x 128 and 1024 x 256 build in 129 ms and 513 ms, with errors over peak of 5.0e-4 and 3.6e-4: no useful gain.

## Contracts
- Same directions, same number of outer steps, same star term, same ground reference.
- The planet's shadow is tested geometrically for every step, not read from the table, so night stays exactly zero where it is zero today.
- `environmentEpoch` and `externalRevision` advance in the same frames as today.
- `atmosphereTransmittance` and the references used by the volume oracle stay direct: a reference must not read the table it checks.
- The table is immutable after construction and has one owner.

## Solution
Chosen: an `AtmosphereTransmittanceTable` built once from the existing mapping (`atmosphereTransmittanceRay`, `atmosphereTransmittanceUv`) and given to the light term of the single-scattering integral.

Rejected:
- A table of the final radiance by sun elevation: wrong. The five fixed directions make the result depend on the azimuth; along the real sun path the error reaches 38 % of the peak.
- A table by time of day: valid for the sun only (0.24 % of peak with 512 entries). The moon's declination changes with its phase and needs a second dimension.
- Reading the GPU LUT back: a new CPU-GPU dependency.
- Updating the environment every N frames: it changes the temporal contract of GI.

## Removable
Nothing is removed: the ticket adds one immutable table (256 x 64 x 24 bytes = 393,216 bytes) to save CPU time. If RF96b-1 does not show a gain in the engine, do not adopt it.

## Callers, dependencies, risks
- Consumers of the result: GI, visibility background and lighting, reflections, particles. None changes.
- Tickets 26, 46 and 57 change the same files and come first.
- Risk: 32 ms more at load. Measure the load; if it matters, build the table on a worker or use fewer inner steps, with the same test.

## Metrics
Median cost in isolation: 316 us, to 8.8 us. Cost in the engine and load time: to be measured (RF96b-1).

## Steps
### Step 1 — Decide whether to start
- **Do:** record CPU and GPU frame time and the time of `updateEnvironment` on the parent, atmosphere on, running clock.
- **Green:** the CPU time is the longer one and `updateEnvironment` exceeds the A/A spread of the frame.
- **Stop if:** either condition is false: record the result in `docs/opt-log.md` and change nothing.

### Step 2 — Test against the direct quadrature
- **Do:** test the environment radiance of 1440 moments of one day, for sun and moon, table against direct.
- **Red:** `rf.96b.table_matches_direct_quadrature` does not compile: the table does not exist.
- **Green:** the direct function passes a comparison with itself at 192 outer steps within 1e-2 of the peak (measured 5.6e-3): this is its own discretisation error.
- **Stop if:** the discretisation error is smaller than the table error: the table would then dominate the total error.

### Step 3 — Add the table
- **Do:** build the table and read it in the light term when the caller supplies one.
- **Green:** absolute error at most 1e-3 of the peak (measured 4.2e-4); both tests kill their mutants.
- **Stop if:** the bound needs a table larger than 256 x 64.

### Step 4 — Use it and measure
- **Do:** build it in the constructor of the volume passes and use it in `updateEnvironment` only.
- **Green:** gates RF96b-1 and RF96b-2 pass.
- **Stop if:** the CPU time of the frame does not fall beyond the spread: revert and record the result in `docs/opt-log.md`.

## Verification
- CPU: the two tests, the archived proof, and the existing atmosphere and oracle cases with unchanged tolerances.
- Device (coordinator): three captures and the timing, in a quiet window.

## Done when
`ctest --test-dir build --output-on-failure` is green, both gates pass and the load time with and without the table is recorded.
The result changes within the bound: the new base is recorded with the sha of the parent and the list of the changed captures (cases with atmosphere on).

## Rollback
Stop passing the table in `updateEnvironment`; then revert the commit.

## Out of scope
- Directional light transmittance (5 us per call): not worth a change.
- The quality of the five-direction approximation. Volume cleanup: ticket 57.

## Cold-read answer key
- Files touched: the four owned files.
- First red test: `rf.96b.table_matches_direct_quadrature`.
- Command that proves it: `ctest --test-dir build --output-on-failure`, then the CPU timing.
- Stops: the CPU does not limit the frame, no measured gain in the engine, or an error above the bound.
