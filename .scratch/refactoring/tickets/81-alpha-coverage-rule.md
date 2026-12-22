```json plan-ticket
{
 "id": "81",
 "title": "One alpha coverage rule and one transmission tint rule for shadows and rays",
 "epic": "R4",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {"id":"22","why":"it makes the third copy of the tint rule right and adds the CPU stand-in that this ticket reuses"},
  {"id":"65","why":"it applies decision D22 first, on the visibility alpha test alone"},
  {"id":"95b","why":"if the static cache is removed, two of the copies disappear with it"}
 ],
 "needs": ["owner","gpu-window"],
 "decisions": ["D22"],
 "lane": "lighting",
 "size_waiver": "the subject is one rule copied across three Metal modules; the text tests that enforce the copies must change in the same commit.",
 "owns": ["shaders/layer_resolve.h","shaders/shadow_receiver_own.h","shaders/shadows.metal","shaders/shadow_cache.metal","shaders/rt_intersections.metal","tests/test_rt_blend.cpp","tests/test_csm_blend.cpp","tests/test_csm_masked_transmissive.cpp"],
 "shares": ["shaders/layer_resolve.h","shaders/shadow_receiver_own.h","shaders/shadows.metal","shaders/shadow_cache.metal","shaders/rt_intersections.metal","tests/test_rt_blend.cpp","tests/test_csm_blend.cpp","tests/test_csm_masked_transmissive.cpp"],
 "anchors": [
  {"file":"shaders/rt_intersections.metal","find":"inline bool rtAlphaMaskedTest(","why":"first body of the ray coverage"},
  {"file":"shaders/rt_intersections.metal","find":"inline float rtCoverageAlpha(","why":"declared copy of the same arithmetic"},
  {"file":"shaders/shadows.metal","find":"static bool shadowTransmitCutOut(","why":"one of the raster copies"},
  {"file":"shaders/shadow_cache.metal","find":"fragment void shadow_cache_depth_fragment_vc(","why":"one of the cache copies"},
  {"file":"tests/test_rt_blend.cpp","find":"bool coverageCopyInStep(const std::string& raw) {","why":"the text test that keeps two copies in step"},
  {"file":"shaders/layer_resolve.h","find":"struct LayerAlphaLevel0 {","why":"home of the level-0 layer rule"}
 ],
 "tests": [
  {"id":"rf.81.coverage_matches_every_old_copy","level":"L1","mutant":"swap the base-colour slot for the transmission slot in the shared function: the recorded uv and alpha differ from the reference"},
  {"id":"rf.81.tint_matches_every_old_copy","level":"L1","mutant":"omit the factor (1 - metallic): factor 1 instead of 0.25 for metallic 0.75"},
  {"id":"rf.81.color_alpha_stays_with_the_caller","level":"L1","mutant":"multiply the vertex colour alpha inside the shared function: the transmittance map no longer ignores COLOR_0"}
 ],
 "gates": [
  {"id":"RF81-1","level":"L2","metric":"pixels that differ from the parent revision, case list of ticket 07 plus MASK, BLEND, layer stacks, per-slot transforms, COLOR_0, under CSM, CSM with cache and RT","threshold":"0","control":"alphaCutoff changed by 0.1 in one material: must differ"},
  {"id":"RF81-2","level":"L3","metric":"GPU time of the shadow passes and of the ray-traced sun pass","threshold":"open:spread of three runs of the parent in a quiet window","control":"the known-cost pass of --debug-gpu-cost: must be detected"}
 ],
 "state": "draft"
}
```

## Classification
L08-13 · S3 · P2 · behaviour-preserving for the image, **contract change** for the gate (D22 = B) · certainty: deduced from the source, line by line.

## Objective
The alpha coverage and the transmission tint of a surface at level 0 are each written once.

## Evidence
- Coverage = base alpha x texture alpha (slot transform, level 0) x layer coverage. Six raster copies: `shaders/shadows.metal:222-225`, :290-293, :371-374, :385-388; `shaders/shadow_cache.metal:104-109`, :162-167.
- Two ray copies: `rtAlphaMaskedTest` (`shaders/rt_intersections.metal:64-113`) and `rtCoverageAlpha` (:130-176). The comment at :126-128 declares the second a copy.
- The duplicate-hit filter exists twice in the same file (:18-21 and :119-124).
- Transmission factor and tint: `shaders/shadows.metal:409-417`, `shaders/rt_intersections.metal:44-52`, `shaders/shadow_receiver_own.h:27-34`.
- Concrete damage: the receiver copy did not get the slot transforms (L08-03, ticket 22).
- The copies are enforced: `tests/test_rt_blend.cpp` (`coverageCopyInStep`), `tests/test_csm_blend.cpp:436-445` and the 18A, 18B and 44A marks exist so that the compiled text of older paths stays identical.

## Contracts
- Kept: the vertex colour alpha multiplies coverage only in depth casters with colour and in rays. The transmittance map and the coverage of blended casters ignore it (support ids `csm_transmittance_map_ignores_color0_alpha`, `csm_coverage_of_blended_casters_ignores_color0_alpha`).
- Kept: the ray path transforms the three vertex uvs and uses the cone LOD for a primary ray. Only its duplicated body goes, not this difference.
- Kept: the hit order rule and the bounded list of `RtPayload` (128 bytes).
- Kept: samplers. The cache module uses its own linear repeat sampler, the others `kRtAlphaSampler`.
- Changed: "the compiled text is identical" becomes "the image is identical", with the text comparison as a diagnosis.

## Solution
In `shaders/layer_resolve.h`, next to `layerCoverage`:
- `coverageAlphaLevel0<Texture>(m, materials, textures, s, extensions, uv)` returns the product above, without vertex colour and without cutoff;
- `transmissionFactorTint<Texture>(m, e1, textures, s, extensions, uv, factor, tint)`.

The six raster sites, the layer branch of the ray and the three tint sites call them. `rtAlphaMaskedTest` becomes the primitive test plus `rtCoverageAlpha(...) >= m.alphaCutoff`. `rtAccumulateTransmittance` uses `rtBlendSeen`.

Rejected: a CPU test that compares the copies (option A): it keeps eight places to edit. Rejected: one function with flags for colour, LOD and cutoff: three booleans to save one multiplication at the caller.

## Removable
Five of six raster bodies, one of two ray bodies (about 45 lines), one of two duplicate filters, two of three tint bodies, the text test that compares the ray copies. If ticket 95b removes the static cache, two raster sites vanish with the file.

## Callers, dependencies, risks
- Not merged with ticket 22: that bug needs three arguments in a copy that already exists, this ticket needs D22, 65 and 95b. If D22 arrives first, ticket 22 does step 4 of this ticket.
- Default of D22 is "the copies stay": without the owner's word this ticket does not start.
- `shadow_receiver_own.h` must include `layer_resolve.h`; `shaders/lighting_guides.metal` then compiles more text. Check that it does not define a conflicting name.
- Fast maths may order the products differently after inlining: RF81-1 decides, not the source. Pipeline names do not change, so the pipeline script stays valid; the archive must be rebuilt. Ticket 02 owns the common support for text tests.

## Metrics
Initial: 8 coverage bodies, 3 tint bodies, 2 filters. Target: 1 raster and 1 ray coverage body (the ray one calls the shared rule for stacks), 1 tint body, 1 filter. Measure with `./phosphor quality duplication --min-tokens 40` and `./phosphor quality diff --base`.

## Steps
### Step 1 — Pin the two rules by value
- **Do:** with the stand-in header of ticket 22, add a CPU table of materials (texture or not, slot transform or not, metallic 0 and 0.75) and compare the shared functions with the formula written in the test.
- **Red:** with stubs that return 1 the table reports the first textured material.
- **Green:** all rows match, and each mutant of `tests` fails.
- **Stop if:** `layer_resolve.h` cannot be compiled by the stand-in without copying product code: keep the layer factor out of the CPU table and say so.

### Step 2 — Replace the raster copies
- **Do:** edit `shadows.metal` and `shadow_cache.metal`; delete the line-by-line comparison in `test_csm_blend.cpp` and `test_csm_masked_transmissive.cpp`. No text test replaces it: Done when has a search.
- **Green:** the suite passes; the 18B and 44A branch marks still hold.
- **Stop if:** RF81-1 differs for a raster caster.

### Step 3 — Replace the ray copies
- **Do:** edit `rt_intersections.metal`; delete `coverageCopyInStep`; keep the tests on hit order.
- **Green:** the suite passes.
- **Stop if:** RF81-1 differs, or the compiler fails on `RtPayload` as recorded in `shaders/rt_common.h:41-47`.

### Step 4 — Share factor and tint
- **Do:** edit the three sites.
- **Green:** `rf.22.receiver_uses_the_caster_uv` still passes.
- **Stop if:** a glass scene changes any pixel.

## Verification
- Counterexamples: MASK with a rotated base-colour slot; blended caster with COLOR_0 alpha 0.5 (the map must ignore it); MASK and transmissive together; a layer stack with cutoff.
- Formal: not needed; equality is checked by value on the CPU and by pixel on the device.
- Device (coordinator): RF81-1 with `tools/visual_check.sh` and `tools/variant_check.sh`; the text comparison of the compiled shaders as a diagnosis; RF81-2 in a quiet window.

## Done when
Writer (L0, L1), exit code 0 for each:
1. `cmake --build build && ctest --test-dir build --output-on-failure`
2. `cmake --build build --target metal_syntax_check`
3. `./phosphor quality review --base <parent commit> --formal`: no new finding in the owned files.

`rg "coverageAlphaLevel0|transmissionFactorTint" shaders` lists every raster site, the ray and the receiver. Owner: D22 = B. Coordinator (L2, L3): RF81-1, RF81-2.

## Rollback
One commit per step; steps 2, 3 and 4 revert independently with their test edits. The archive is rebuilt from the committed script.

## Out of scope
- Coverage with gradients (`shaders/meshlet.metal`, `shaders/reflection_probes.metal`, `shaders/transparency_footprint.h`): other sampling rule, tickets 82 and 83.
- Coverage of a sampled emitter (`shaders/restir_common.h:137`): follow-up of this ticket.
- Static cache decision: ticket 95b. Particle kernels: ticket 86.

## Cold-read answer key
- Files touched: the eight in `owns`.
- First red test: `rf.81.coverage_matches_every_old_copy`, because the stub returns 1.
- Proof that the ticket is written: `ctest --test-dir build --output-on-failure`.
- Stops: no D22; one different pixel.
