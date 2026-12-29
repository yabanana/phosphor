```json plan-ticket
{
 "id": "84",
 "title": "Denoiser: one formula for the weights, compiled by C++ and by MSL",
 "epic": "R4",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {"id":"25","why":"it creates src/renderer/denoise_math.h and changes the length rule this ticket shares"}
 ],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "reflections",
 "owns": ["src/renderer/denoise_math.h","shaders/denoise.metal","src/renderer/denoise_settings.h","src/renderer/denoise_settings.cpp","tests/test_denoise.cpp"],
 "shares": ["src/renderer/denoise_math.h","shaders/denoise.metal","src/renderer/denoise_settings.cpp","tests/test_denoise.cpp"],
 "anchors": [
  {"file":"shaders/denoise.metal","find":"inline float denoiseLobe(float cosine,float roughness){","why":"the specular lobe bound, first formula to move"},
  {"file":"shaders/denoise.metal","find":"inline float denoiseWeightSym(GPUDISurface a,GPUDISurface b,float la,float lb,float va,float vb,constant GPUDenoiseParams& p){","why":"the symmetric copy of the weight"},
  {"file":"shaders/denoise.metal","find":"kernel void denoise_corrupt_history_view(","why":"a kernel nothing requests"},
  {"file":"src/renderer/denoise_settings.cpp","find":"bool reuse=denoiseCompatible(s,old,p,spec,lobe);glm::vec3 previous=v3(old.color);","why":"the CPU twin that keeps the surface tests on an endpoint match"},
  {"file":"src/renderer/denoise_settings.h","find":"bool endpointMatched=false);","why":"the boolean that cannot express a rough endpoint match"}
 ],
 "tests": [
  {"id":"rf.84.weights-match-the-frozen-formula","level":"L1","mutant":"multiply the depth term by 2 inside the shared header: the comparison with the formula typed in the test fails"},
  {"id":"rf.84.smooth-endpoint-skips-surface-tests","level":"L1","mutant":"pass surfaceChecks true for a smooth endpoint: a tilted normal gives length 1 instead of 2"},
  {"id":"rf.84.rough-endpoint-keeps-the-soft-test","level":"L1","mutant":"treat a rough endpoint like a smooth one: a radiance step under a soft change keeps the history instead of dropping it"}
 ],
 "gates": [
  {"id":"RF84-1","level":"L3","metric":"differing pixels against the parent revision, custom denoiser, all four signals, base and lobe kernels, moving and static camera","threshold":"0 pixels","control":"scale the shared depth term by 2: the image must change"}
 ],
 "state": "draft"
}
```

## Classification
- Finding: L09-08. Severity S3 · priority P2.
- Nature: steps 1, 3 and 4 behaviour-preserving; step 2 corrects the CPU twin only, the GPU does not change.
- Certainty: read from the source.

## Objective
Each denoiser formula is written once and the CPU tests exercise the text the kernels compile.

## Evidence
- The spatial weight is written five times in `shaders/denoise.metal`: `:242-249`, `:286-293`, `:401-405`, `:457-461`, `:490-495`. The CPU twin at `src/renderer/denoise_settings.cpp:130-144` is a sixth. A test of the twin proves nothing about the kernels.
- The temporal rule is written twice: `shaders/denoise.metal:199-211` and `denoise_settings.cpp:95-104`.
- The twins already differ. For an endpoint-matched history the kernel turns the surface tests off (`denoise.metal:180`); the CPU calls `denoiseCompatible` with its default, which keeps them (`denoise_settings.cpp:90`).
- The kernel skips the soft-change test only for a **smooth** interface (`denoise.metal:180`, `:188`). The CPU has one boolean for both cases (`denoise_settings.h:57-61`), so a rough endpoint match cannot be expressed.
- `denoise_corrupt_history_view` (`denoise.metal:504-506`) has no request; the pipeline in use is `denoise_history_corrupt_safe` (`src/platform/metal/denoise_passes.cpp:101`).

## Contracts
- GPU image unchanged in every mode. Parameter block, history records and bindings unchanged.
- The merged kernels keep reading each guide once; only the arithmetic moves.
- Do **not** add the strict floating-point macros of `fp_strict.h`: the kernels are compiled with fast math and contraction today, and changing that changes the image. Bit equality between CPU and GPU is not claimed.
- The CPU twin keeps its extra guards against non-finite inputs.

## Solution
- Four small scalar functions in `src/renderer/denoise_math.h`: `denoiseNormalWeight(cosine, phi)`, `denoiseDepthWeight(a, b, threshold, step)`, `denoiseLuminanceWeight(a, b, variance, phi, floor)`, `denoiseRoughnessWeight(cosine, a, b, boundRoughness, threshold)`.
- Four, not one, because the three-signal kernel shares the normal and depth terms and repeats only the luminance term. The symmetric filter passes the mean variance and the smaller roughness as arguments.
- `denoiseTemporalStep(...)` returns `{frames, length, alpha, momentsAlpha}` from scalars, next to the length rule of ticket 25.
- The CPU boolean becomes `enum class EndpointMatch { None, Rough, Smooth }`.
- Math functions go through small macros, as in `src/renderer/cull_math.h`.

Rejected:
- One weight function taking whole surfaces: the merged kernels do not hold surfaces, they read packed guides.
- Comparing the compiled AIR as the acceptance test: the image is the observable result. AIR stays a diagnostic aid.

## Removable
- Four of the five shader copies plus the CPU copy of the weight; one of two copies of the temporal rule; the unused kernel. Lines: not quantified before the change.

## Callers, dependencies, risks
- Kernels: temporal, à-trous, merged four-iteration, three-signal, energy experiment, and their lobe variants (`denoise_lobe.metal` includes this file).
- CPU: `denoiseTemporal` and `denoiseSpatialWeight` are called only by tests.
- Risk: fast math may reorder an expression once it sits in a function and move the last bit. That is why the threshold is 0 pixels and each formula moves in its own commit.
- Ticket 45 touches the same rules at a higher level; serialise.

## Metrics
| Copies | Today | Target |
|---|---|---|
| Spatial weight, shader and CPU | 6 | 1 |
| Temporal step, shader and CPU | 2 | 1 |
| Kernels without a request in `denoise.metal` | 1 | 0 |

## Steps
### Step 1 — Shared spatial weights
- **Do:** add `rf.84.weights-match-the-frozen-formula`, which compares `denoiseSpatialWeight` with the formula typed out in the test over a grid of cosines, depths, luminances and roughnesses. Then move one term at a time into the header and call it from the CPU and all five shader sites.
- **Red:** none: characterisation, green before and after.
- **Green:** the test passes; the shader library compiles.
- **Stop if:** two shader copies turn out to differ in a term. Report the difference; do not pick one.
### Step 2 — The CPU twin follows the kernel
- **Do:** introduce the enumeration with `Rough` and `Smooth` both mapped to today's behaviour, and add the two endpoint tests; then implement the kernel's rules.
- **Red:** `rf.84.smooth-endpoint-skips-surface-tests` reports length 1 where 2 is expected.
- **Green:** both tests pass and the existing endpoint case still passes.
- **Stop if:** the kernel's smooth-interface limit is not reachable from portable code (`kTransmissionSmoothAlpha`).
### Step 3 — Shared temporal step
- **Do:** move the frame count, length and both alphas into `denoiseTemporalStep` and call it from both sides.
- **Red:** none: the tests of ticket 25 characterise it.
- **Green:** all denoiser tests pass.
- **Stop if:** any expected value of an existing test changes.
### Step 4 — Unused kernel
- **Do:** delete `denoise_corrupt_history_view`.
- **Green:** the shader library and the pipeline-script test pass.
- **Stop if:** the name appears in the pipeline script or in a tool.

## Verification
- CPU: the grid test, the endpoint tests, the whole denoiser suite. Mutating a shared formula must now fail a CPU test: try it once per function and record the result.
- Device, for the coordinator: RF84-1 after each of steps 1 and 3, then API validation.

## Done when
- `cmake -S . -B build/cpu -G Ninja && cmake --build build/cpu --target phosphor_tests` exits 0, then `build/cpu/tests/phosphor_tests -tc="rf.84.*"` reports 3 passed.
- `cmake --build build/cpu --target metal_syntax_check` exits 0 (Linux; on macOS build the `phosphor` target instead, which also compiles the shaders).
- Coordinator only: RF84-1 at 0 pixels, control failing.

## Rollback
One commit per moved term and per step; each reverts alone.

## Out of scope
- The compatibility rule (`denoise.metal:120-149`, `denoise_settings.cpp:52-82`): the two copies agree today and use the same records. Sharing it removes no decision: no ticket.
- Exposure constants copied in `shaders/post.metal:23-24` and `:50-52` from `src/renderer/exposure.h:6-9`: the copies agree and the device check compares them (`src/platform/metal/post_processor.cpp:363-388`). No ticket.
- Removing the energy experiment or other diagnostic variants: no finding asks for it.

## Cold-read answer key
- Files touched: the five in `owns`.
- First red test: `rf.84.smooth-endpoint-skips-surface-tests` fails because the CPU keeps the surface tests.
- Command that proves the ticket is written: `build/cpu/tests/phosphor_tests -tc="rf.84.*"`.
- Stops: two shader copies differ; smooth limit not portable; an old expected value changes; the kernel name is in use.
