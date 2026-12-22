```json plan-ticket
{
 "id": "96",
 "title": "Experiment: visible-normal sampling for the isotropic reflection lobe",
 "epic": "R6",
 "kind": "spike",
 "state": "draft",
 "lane": "materials and BSDF",
 "roadmap": [],
 "needs": ["gpu-window","quiet-window"],
 "blocked_by": [
  {"id":"07","why":"the tool that captures the parent revision and compares two folders"},
  {"id":"28","why":"changes the same weights in reflection_common.h"}
 ],
 "decisions": ["D21"],
 "owns": ["shaders/reflection_common.h","tests/test_bsdf_energy.cpp"],
 "shares": ["shaders/reflection_common.h","tests/test_bsdf_energy.cpp"],
 "anchors": [
  {"file":"shaders/reflection_common.h","find":"inline ReflectionDirection reflectionDirection(GPUDISurface s,float2 u){","why":"the NDF proposal"},
  {"file":"shaders/reflection_common.h","find":"inline ReflectionDirection reflectionDirectionVndf(GPUDISurface s, float2 u) {","why":"the visible-normal proposal, today only for transmissive pixels"},
  {"file":"shaders/reflection_common.h","find":"inline float reflectionLobePdf(float3 n, float3 v, float3 wi, float a) {","why":"the density used by the coat mixture: must match the proposal"},
  {"file":"docs/implementation/F13-CONTRACT.md","find":"This is explicitly NDF sampling, not the variance-reducing VNDF routine of","why":"the contract that a positive result changes"}
 ],
 "tests": [
  {"id":"rf.96.same-mean","level":"L1","mutant":"Leave the NDF density in the VNDF weight: the mean differs from the NDF estimator"},
  {"id":"rf.96.mixture-pdf","level":"L1","mutant":"Change the proposal without reflectionLobePdf: the coat mixture mean differs"}
 ],
 "gates": [
  {"id":"RF96-1","level":"L3","metric":"error of the reflection signal against a converged reference, denoiser off and on, equal sample count, several seeds","threshold":"open:lower than NDF beyond the spread between seeds, for the scenes listed","control":"NDF against NDF with other seeds shows no difference"},
  {"id":"RF96-2","level":"L2","metric":"GPU time of the reflection pass, alternated runs at saturated clocks","threshold":"open:not worse than NDF beyond the run-to-run spread of the session (D21)","control":"two runs of the same build differ less than the spread"}
 ]
}
```

## Classification
- Optimisation opportunity 1 of review L07 (variance, not a bug) · priority P3 · nature: optimisation experiment under decision D21 · certainty: variance measured on the CPU, device effect unknown. No bottleneck has been shown on a real workload, so this belongs in the catalogue of optimisation candidates unless the owner asks for the experiment.

## Objective
Decide with measurements whether the isotropic reflection lobe should be sampled from the visible normals instead of the normal distribution.

## Evidence
- `reflectionDirection` (`shaders/reflection_common.h:30-41`) draws the half vector from D(h) n·h. Its weight contains (v·h) / (n·h), unbounded at grazing views, and a sample with v·h <= 0 is lost.
- `reflectionDirectionVndf` (`:132-151`) exists and serves transmissive pixels without a coat; the anisotropic lobe already uses visible normals (`:116`).
- The contract prescribes the present choice: `docs/implementation/F13-CONTRACT.md:75-76`. The F13/F14 closure note records many rejected proposals at N·V slightly above 0 as unbiased noise.
- CPU simulation with the real functions (`../proofs/L07-vndf.cpp`; white furnace of the lobe). Means agree within 0.002.

| roughness | N·V | useful samples NDF → VNDF | standard deviation NDF → VNDF | largest weight NDF → VNDF |
|---|---|---|---|---|
| 0.2 | 0.1 | 0.889 → 0.977 | 0.727 → 0.173 | 111.8 → 1.0 |
| 0.5 | 0.3 | 0.745 → 0.932 | 0.860 → 0.275 | 9.3 → 1.0 |
| 1.0 | 0.7 | 0.500 → 0.587 | 0.472 → 0.380 | 1.4 → 1.0 |
| any | 1.0 | equal | equal | equal (control) |

- The table is the variance of the lobe weight alone. The variance of the incoming radiance is not in it, so the gain in the image can be much smaller.

## Solution
Work on a branch that is not merged unless the gates pass.
1. Give `reflectionDirection` the body of `reflectionDirectionVndf`, and `reflectionLobePdf` the matching density D G1(v) / (4 n·v).
2. Keep the random numbers per sample and the sample count.
3. Measure, decide, record. If adopted, delete the NDF proposal and the separate Vndf function in the same change: one proposal per lobe.
Rejected: a run-time switch in the product (two estimators to maintain); more samples with the NDF (costs rays); bounded VNDF variants (only after this result).

## Callers, dependencies, risks
- Direct callers of `reflectionDirection`: the base kernels (`shaders/reflections.metal:403`, `:469`) and `reflectionDirectionLobe`. `shaders/ao.metal` includes the header but does not call it.
- The coat: `reflectionCoatWeight` and the mixture in `reflectionDirectionLobe` call `reflectionLobePdf` for both lobes. A proposal changed without its density is biased and looks plausible.
- `proposalSolidAngle` stores the density. Its readers found in the review use it as an endpoint key only (`denoise.metal`, `denoise_settings.cpp`).
- The denoiser was tuned on NDF noise: judge with the denoiser on as well.
- Every image with stochastic reflections changes. Pixel identity is not a gate; the converged mean is.

## Steps
### Step 1 — Estimator on the CPU
**Do:** Port the comparison of `../proofs/L07-vndf.cpp` to the harness of ticket 06, including a coat mixture.
**Red:** With the new proposal and the old `reflectionLobePdf` the mixture mean is wrong.
**Green:** Means agree within the statistical error for the grid above; the largest weight is at most 1 for f0 = 1.
**Stop if:** the means differ: fix the density before any device run.

### Step 2 — Device measurement
**Do:** The coordinator measures RF96-1 and RF96-2 on a smooth and a rough floor at grazing view, the rough metal grid, a coated material, and Sponza. Same seeds for both variants, alternated order.
**Red:** The same-build control must show no difference; otherwise the setup is not quiet enough.
**Green:** Both numbers with their spread are recorded, whatever they say.
**Stop if:** the machine is not quiet or the clocks are not saturated.

### Step 3 — Decision
**Do:** Apply D21. Adopt: merge, delete the old proposal, update the contract text. Reject: keep NDF, record the numbers, delete the branch.
**Red:** Not applicable to a rejected result; for an adopted one the tests of step 1 stay in the suite.
**Green:** One proposal per lobe remains.
**Stop if:** the error falls but the time grows beyond the spread: D21 says NDF stays.

## Verification
- L1: "RF 96" in `phosphor_tests`. L2 and L3: the gates above, one GPU process at a time.

## Done when
- The decision is recorded with numbers, in the log used for optimisation experiments, and no dead variant is left in the shaders.
- If adopted: new base recorded with the tool of ticket 07, sha of the parent and list of the changed captures.

## Rollback
Before adoption: delete the branch. After: one revert restores the proposal and its density together.

## Out of scope
- Composition of the lobes (82). Specular history (25). Unread reflection passes (59). Sample counts and the RT band.

## Cold-read answer key
- What must change together with the proposal? Its density, also inside the coat mixture.
- Does a lower CPU variance decide? No: the device error and the pass time do (D21).
- What is the default if the result is unclear? NDF stays.
