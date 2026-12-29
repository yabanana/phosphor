```json plan-ticket
{
 "id": "23",
 "title": "DDGI: rays cover the whole sphere and probes in narrow gaps become active",
 "epic": "R1",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its tool and case list capture the parent revision"}
 ],
 "needs": ["gpu-window"],
 "decisions": ["D01"],
 "lane": "lighting",
 "owns": ["shaders/gi_common.h","shaders/ddgi.metal","src/renderer/probe_grid.cpp","tests/test_gi.cpp","src/testbench/lighting_validation.cpp","tests/test_lighting_validation.cpp","docs/implementation/F12-CONTRACT.md"],
 "shares": ["shaders/gi_common.h","shaders/ddgi.metal","tests/test_gi.cpp","src/testbench/lighting_validation.cpp","tests/test_lighting_validation.cpp","docs/implementation/F12-CONTRACT.md"],
 "anchors": [
  {"file":"shaders/gi_common.h","find":"float z=1.0f-2.0f*(float(ray)+0.5f)/float(count);","why":"z is fixed per ray index"},
  {"file":"src/renderer/probe_grid.cpp","find":"const float z = 1 - 2 * (float(ray) + 0.5f) / float(count);","why":"CPU twin of the same rule"},
  {"file":"shaders/ddgi.metal","find":"else if(frontDistance<p.minFrontDistance) delta=away*min(p.relocationStep,p.minFrontDistance-frontDistance);","why":"front-face relocation without a stop"},
  {"file":"src/renderer/probe_grid.cpp","find":"else if (closestFront < config_.minFrontDistance)","why":"CPU twin of the relocation"}
 ],
 "tests": [
  {"id":"rf.23.every_cap_is_sampled","level":"L1","mutant":"restore the constant 0.5 in place of the per-frame offset: a 9 degree cap on +Z receives 0.000 of the exact irradiance with 64 rays"},
  {"id":"rf.23.layers_stay_equal_area","level":"L1","mutant":"use one random offset per ray instead of one per frame: two rays of a frame fall in the same layer"},
  {"id":"rf.23.narrow_gap_probe_becomes_active","level":"L1","mutant":"remove the travel budget: a probe in a 0.12 m gap is active in 0 of 400 frames"},
  {"id":"rf.23.escape_from_a_wall_ignores_the_budget","level":"L1","mutant":"apply the budget to the inside case: the slab escape of the existing test stops before the surface"}
 ],
 "gates": [
  {"id":"RF23-1","level":"L3","metric":"indirect irradiance on receivers that face +Z in the scene polar-panel (step 1) against the path reference of tools/f12_reference.py","threshold":"open:noise of the F12 reference, measured before the comparison","control":"the parent build: must fail; the same panel on the X axis: both builds must pass"},
  {"id":"RF23-2","level":"L2","metric":"GI invariant checker failures over 300 frames","threshold":"0","control":"--debug-gi-corrupt probe: the checker must print its failure line, not only exit nonzero"}
 ],
 "state": "draft"
}
```

## Classification
L08-05 · S2 · P1 · bugfix, two independent causes (step 1 ray support, step 2 relocation) · certainty: both proven on the CPU model.

## Objective
Over time every direction is sampled with equal weight, and a probe between two close surfaces ends its relocation in a bounded number of frames.

## Evidence
- `giProbeDirection` (`shaders/gi_common.h:33-38`) and `probeRayDirection` (`src/renderer/probe_grid.cpp:86-94`) keep `z` constant per ray index; the frame rotates only the azimuth.
- Counterexample over the 4096-frame period (`../proofs/L08-probe-rays.cpp`, output `../proofs/L08-probe-rays.out`): with 64 rays no ray ever falls within 10.14 degrees of +Z or -Z. A 9 degree source gives 0.000 of the exact value on +Z and 1.009 on +X (control). With 256 rays: 5.07 degrees, 1.267 and 1.001. The error is systematic: hysteresis does not reduce it. The two caps are 1/64 of the sphere (1.6%) with 64 rays: the error is large only for light concentrated around the Z axis.
- An emissive source cannot show this defect: the atlas removes the emission of the first segment (`shaders/ddgi.metal:57-59`), so it gives zero before and after. The source must be a lit, non-emissive surface or an opening on the sky.
- Every relocation makes the probe inactive for that frame (`shaders/ddgi.metal:88-91`, `src/renderer/probe_grid.cpp:169-175`). Between two walls closer than twice `minFrontDistance` (0.1 m) the probe bounces: 0 active frames out of 400.
- Fix models, same settings (defaults: spacing 2 m, step 0.1 m, maxRelocation 0.45). Ray offset: caps of 5, 9, 12 and 20 degrees on +Z, -Z and +X all within 0.9945-1.0015 of the exact value with 64 rays. Travel budget: slab, corridor and corner with half-widths 0.055 to 0.3 m, worst case 53 inactive frames out of 2000, then always active; unobstructed cases unchanged.

## Contracts
- Kept: equal weight `4 pi / N` per ray, unit directions, one ray per equal-area layer, bitwise the same formula in C++ and MSL, period of 4096 frames.
- Kept: a probe that moves is inactive for that frame and does not reuse rays traced from its old position; offset bounded by `maxRelocation`; a radiometric reset keeps offsets; `reset(generation)` clears offset and travel.
- Kept: a probe inside geometry may always move towards the exit.
- Rely on: `GPUProbeState.relocationTravel` (metres) is already accumulated by both twins and checked only for sign and finiteness (`shaders/gi_checks.metal:150`).

## Solution
1. Ray support: `z = 1 - 2 (ray + xi) / count`, with `xi = fract(float(frame % 4096) * 0.569840291)`, the same for all rays of the frame. The azimuth is unchanged. The pair (0.754877666, 0.569840291) is the two-dimensional low-discrepancy sequence whose first term is already used.
2. Relocation: the front-face move happens only while `relocationTravel + step <= maxRelocation * min(spacing)` (0.9 m with the defaults). The inside case is not limited.

Rejected: "stop when the closest distance no longer grows". Simulated: it still oscillates (half-width 0.09 m: active in 249 of 400 frames; 0.06 m: 0 of 400). Rejected: a random rotation of the whole set: it needs a 3x3 matrix per frame for the same support.

## Removable
No code removed. No field added: an existing diagnostic word becomes the bound.

## Callers, dependencies, risks
- Callers: `ddgi_trace` (`shaders/ddgi.metal:28`), `ProbeGrid::update`, the tests that build rays with frame 0.
- At frame 0 the first ray is exactly +Z: it is a valid unit vector.
- Per frame the mean of z is no longer zero (at most 1/64 with 64 rays): the average over frames is. Hysteresis 0.95 averages it.
- The active probe may stay closer to a wall than `minFrontDistance`. This is the honest limit of a gap narrower than twice that distance.
- D01 (decided 2026-12-22): F17 is paused, so this ticket does not wait for its gates. It changes images on purpose: it is integrated alone and refreezes the base with the list of the changed captures.
- **Limit with a moving scene.** Any motion changes the generation, and `ddgi_classify` then clears offset and travel (`src/platform/metal/gi_passes.cpp:97,101`, `shaders/ddgi.metal:71`). Until ticket 45a, "the probe becomes active" holds only while the scene is still. After 45a a used budget is not restored: only the front-face nudge is lost, never the escape.

## Metrics
Initial: unsampled cap 10.14 degrees (64 rays), 0 of 400 active frames in the gap. Target: cap ratio within 2% on all axes, at most 53 inactive frames in the modelled gaps. Rays per probe and passes unchanged.

## Steps
### Step 1 — Sample inside each layer
- **Do:** port the cap test of `../proofs/L08-probe-rays.cpp` into `tests/test_gi.cpp`, then change both twins with the same constant. Add the scene `polar-panel` to `LightingValidation`: black walls, one white panel of 9 degrees seen from a probe along +Z, lit by a spot light.
- **Red:** `rf.23.every_cap_is_sampled` reports 0.000 on +Z and -Z with 64 rays.
- **Green:** all axes and caps within 2%; the test "F12 isotropic radiance integrates to pi irradiance independent of rays" still passes.
- **Stop if:** the two twins differ in any bit for the same (ray, count, frame).

### Step 2 — Bound the front-face relocation
- **Do:** add the budget condition to `ddgi_classify` and `ProbeGrid::update`; keep the clamp to `maxRelocation`.
- **Red:** `rf.23.narrow_gap_probe_becomes_active` reports 0 active frames of 400 at half-width 0.06 m.
- **Green:** the probe is active from the bounded frame on; the wall-escape tests of `tests/test_gi.cpp` pass unchanged.
- **Stop if:** a probe that starts inside a wall stops before reaching the surface.

### Step 3 — Update the contract
- **Do:** state both rules in the estimator and relocation paragraphs of F12-CONTRACT.md (lines 90-127), with the numbers above.
- **Green:** the text no longer claims a uniform rotation.
- **Stop if:** an F12 gate depends on the old directions.

## Verification
- Counterexamples: axis caps on +Z, -Z and +X; gaps of half-width 0.055, 0.06, 0.09 and 0.3 m; probe inside a 0.9 m slab.
- Formal: termination by a ranking argument. Every front-face move adds its length to `relocationTravel`, which has a fixed upper bound; a move shorter than 1e-6 m counts as no move. Assumption: the geometry around the probe is still.
- Device (coordinator): RF23-1, RF23-2, API validation. The irradiance of every GI scene may change.

## Done when
Writer (L0, L1), exit code 0 for each:
1. `cmake --build build && ctest --test-dir build --output-on-failure`
2. `cmake --build build --target metal_syntax_check`
3. `./phosphor quality review --base <parent commit> --formal`: no new finding in the owned files.

Coordinator (L2, L3): RF23-1, RF23-2. New base recorded with the tool of ticket 07: sha of the parent and list of the changed captures (scenes with GI). Any other changed capture is a failure.

## Rollback
Steps 1 and 2 revert independently, each with its CPU twin and its test. No saved data stores ray directions.

## Out of scope
- Reset of atlas and offsets on motion: ticket 45a.
- Direction bin of the radiance cache: ticket 56a.
- Probe count, spacing and ray budget: not touched.

## Cold-read answer key
- Files touched: the seven in `owns`.
- First red test: `rf.23.every_cap_is_sampled`, because the polar cap has weight zero.
- Proof that the ticket is written: `ctest --test-dir build --output-on-failure`.
- Stops: twins that differ; a wall escape cut by the budget.
