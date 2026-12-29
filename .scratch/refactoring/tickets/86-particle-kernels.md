```json plan-ticket
{
 "id": "86",
 "title": "The particle step kernels and the birth position are written once",
 "epic": "R4",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "02",
   "why": "the tests that compare kernel copies as text are replaced under its rule for source comparisons"
  },
  {
   "id": "07",
   "why": "case list and comparison against the parent revision"
  }
 ],
 "needs": [
  "owner",
  "gpu-window"
 ],
 "decisions": [
  "D22"
 ],
 "lane": "particles",
 "owns": [
  "shaders/particle_step_body.h",
  "shaders/particles.metal",
  "shaders/particles_collide.metal",
  "shaders/particles_corrupt.metal",
  "src/renderer/particle_math.h",
  "tests/test_particle_math.cpp",
  "tests/test_particle_step.cpp",
  "tests/test_particle_check.cpp",
  "tests/test_particle_collide.cpp"
 ],
 "shares": [
  "tests/test_particle_step.cpp",
  "tests/test_particle_collide.cpp"
 ],
 "anchors": [
  {
   "file": "src/renderer/particle_math.h",
   "find": "/// A copy, not a call: any edit of particleSamplePosition or particleSpawn changes the AIR of shaders/particles.metal and",
   "why": "the stated reason of the copy: compiled bytes, not behaviour"
  },
  {
   "file": "shaders/particles_collide.metal",
   "find": "kernel void particle_update_depth(",
   "why": "copy of particle_update with four insertions"
  },
  {
   "file": "shaders/particles_corrupt.metal",
   "find": "// Copy of particle_spawn: the per-emitter drop block stores 0.",
   "why": "second copied kernel of the negative controls"
  },
  {
   "file": "tests/test_particle_collide.cpp",
   "find": "TEST_CASE(\"F16 34 j: particle_update_depth is the base kernel plus the stated insertions\") {",
   "why": "text test that keeps the copy aligned"
  },
  {
   "file": "tests/test_particle_check.cpp",
   "find": "TEST_CASE(\"F16 31b: the corrupt kernels are the base kernels with one change each\") {",
   "why": "text test that keeps the other two copies aligned"
  }
 ],
 "tests": [
  {
   "id": "rf.86.spawn-bits",
   "level": "L1",
   "mutant": "sample the box with e.seed inside particleSamplePosition instead of the seed argument: the reseeded positions change and the hash differs from 77dee69d"
  }
 ],
 "gates": [
  {
   "id": "RF86-1",
   "level": "L2",
   "metric": "verdicts of tools/f16_particle_check.sh and tools/f16_particle_collision_check.sh (GPU pool against the CPU twin, collision counters)",
   "threshold": "PASS",
   "control": "the order, drop and seed corruptions must still FAIL"
  },
  {
   "id": "RF86-2",
   "level": "L2",
   "metric": "particle rig images against the parent revision, captured with the case list of ticket 07 plus tools/f16_particle_image_check.sh",
   "threshold": "0 different pixels",
   "control": "--debug-particles-corrupt seed must change pixels"
  }
 ],
 "state": "draft",
 "size_waiver": "nine files, three of them .metal: each entry file loses the copy that the shared body replaces, and the two text tests of the copies go in the same commit"
}
```

## Classification
- L11-06 · S3 · P2 · behaviour-preserving (all steps) · certainty: deduced from source for the copies; empirical for the proposed form (see Evidence).

## Objective
One change to the particle step or to the birth position is made in one place, and the negative controls differ from the product by one template argument.

## Evidence
- `particle_update_depth` (`shaders/particles_collide.metal:71-105`) repeats `particle_update` (`shaders/particles.metal:45-71`).
- `particle_compact_write_reversed` and `particle_spawn_uncounted` (`shaders/particles_corrupt.metal:24-63`) repeat `particles.metal:104-117` and `:122-150`.
- `particleSpawnPosition` (`src/renderer/particle_math.h:190-226`) repeats `particleSamplePosition` (`:99-133`) and three statements of `particleSpawn` (`:158-183`). The comment at `:188` gives the reason: a call would change the AIR.
- Counterexample to that reason: a scratch prototype of the Solution on the reviewed revision compiled with `-Wall -Werror` and gave, without a GPU:
  - the AIR text of the kernels changes, but the update, compaction and spawn bodies keep their size (156, 65, 68 and 560 lines before and after) and differ in the order of independent instructions;
  - 983,040 words written by `particleSpawn` and `particleSpawnPosition` on the CPU have the same hash with the old and the new header, at -O0 and -O2.
- The finding also named `particle_light` / `particle_light_rt`. The same prototype there went from 109 to 111 lines: sharing removes nothing, so they stay as they are.

## Contracts
- Kernel names, buffer and texture slots, group sizes and `particleKernelName` do not change.
- A scene without depth collision binds neither the depth copy nor the normal guide.
- The pool, the counters and the compaction order are those of the CPU twin, bit for bit.
- No floating-point type, division or library call in the kernels outside `particle_math.h` and `particle_collide.h`; exactly one loop, bounded at 16 iterations.
- `particleSpawnPosition(e, seed, birthIndex, out)` keeps its signature, so `shaders/particles_raster.metal` does not change.

## Solution
New `shaders/particle_step_body.h` with three `static inline` functions. `threadgroup` variables can be declared only in a kernel, so the entry declares `threadgroup uint sums[32]` and passes it.
```
struct ParticleIntegrateStep {
    __attribute__((always_inline)) bool operator()(constant GPUParticleParams& p, const device GPUEmitter& e,
                                                   device GPUParticle& q) thread {
        return particleIntegrate(q, e, p.gravity[0], p.gravity[1], p.gravity[2], p.dt);
    }
};
template <typename Step> void particleUpdateBody(..., threadgroup uint* sums, ..., thread Step& step);
//   survive = slot < p.emitterCount && step(p, emitters[slot], q);
template <bool Reversed> void particleCompactWriteBody(...);   // rank = Reversed ? simd_sum(f) - 1u - excl : excl
template <bool CountDrops> void particleSpawnBody(...);        // dropped = CountDrops ? count - valid : 0u
```
- `particles_collide.metal` defines `ParticleDepthStep { depth, guide, uint collided }`: it saves the old position, integrates, and calls `particleDepthCollide` when the particle survives and its emitter collides. The entry adds `simd_sum(step.collided)` to the counter after the body, as today.
- Without `always_inline` the compiler left `operator()` as a separate function in the AIR.
- `particle_math.h`: `particleSamplePosition(e, seed, birthIndex, out)` takes the seed; `particleSpawnPosition` samples and applies the three matrix rows; `particleSpawn` calls it with `e.seed`. All keep `PHOSPHOR_FP_STRICT`.

Rejected: one kernel with function constants and conditional textures. It saves two entry points but makes the product pipeline depend on constants and needs new archive entries.

## Removable
- 3 copied kernel bodies, 1 copied sampler, 3 text comparators in the tests (`kernelMatches`, `reversedMatches`, `uncountedMatches`).

## Callers, dependencies, risks
- Host code does not change: it requests kernels by name.
- `tests/test_particle_step.cpp:187-219` scans `particles.metal` and requires exactly one loop there; the loop moves to the body header, so the scan must read both files.
- `tests/test_particle_fog.cpp:386` (S1) compares `particleSpawn` with `particleSpawnPosition`. After this ticket one calls the other: S1 still detects a sampler that ignores the seed argument, but no longer a change common to both. The frozen value of `rf.86.spawn-bits` detects that.
- `cmake/App.cmake:106` globs `shaders/*.h`: configure again after creating the header.
- D22 (AIR identity as a gate) belongs to the owner. This ticket needs the answer "identical image and pool; AIR only as a diagnosis". With the other answer it is not executable.
- Risk: on the device, instruction order may change timing slightly. No gain or loss is claimed.

## Metrics
- Prototype line counts, five product files together: 576 → 541. `particle_math.h` 258 → 230, `particles.metal` 150 → 103, `particles_corrupt.metal` 63 → 39, `particles_collide.metal` 105 → 96, new header 73. Targets, not limits; compare with `./phosphor quality diff --base`.
- Places to edit for a change of the update loop: 2 → 1; of the sampler: 2 → 1.

## Steps
### Step 1 — Freeze the birth values
- **Do:** in `tests/test_particle_math.cpp` add `rf.86.spawn-bits`. For shape 0..3, for seed in {77, 1234, 0, 0xffffffff}, build a zeroed `GPUEmitter` with `generation = 3`, `shapeExtent = {1.5, 0.25, 3}`, `velocity = {0.3, -0.2, 4}`, `speedJitter = 0.3`, `sinSpread = 0.4`, lifetimes 1 and 2.5, `sizeStart = 0.1`, `sizeJitter = 0.2`, `localToWorld = {0.36, 0.48, -0.8, 0, -0.8, 0.6, 0, 0, 0.48, 0.64, 0.6, 0, 10.1, -3.3, 0.7, 1}` (floats). For birth 0..4095 mix the 12 words of `particleSpawn(e, 5, birth, p)`, then the 3 words of `particleSpawnPosition(e, seed ^ 9, birth, o)`, into a 32-bit FNV-1a hash (start 2166136261, prime 16777619, four bytes per word, low byte first).
- **Red:** write the expected value as 0 first; the case fails and prints the hash.
- **Green:** the hash on the base revision is `77dee69d`.
- **Stop if:** the base gives another value: the emitter differs from this description.

### Step 2 — One birth position
- **Do:** change `particle_math.h` as in Solution and the four calls at `tests/test_particle_math.cpp:287-298` (pass `sphere.seed` and so on).
- **Green:** the hash is unchanged; the full `phosphor_tests` passes.
- **Stop if:** the hash changes.

### Step 3 — One body per kernel
- **Do:** write the header and the thin entries, point the token scan of `test_particle_step.cpp` at body plus entries, and delete the three comparators with their cases' text comparisons; keep the checks on kernel names and on `particleDepthCollide`.
- **Green:** all cases pass; the ctests `f16_34_msl_particles_collide` and `f16_31b_msl_particles_corrupt` pass.
- **Stop if:** a slot, a kernel name or the loop bound must change.

## Verification
- Regression: the hash above; the CPU twin cases; the MSL syntax ctests.
- Formal: none new. The compaction order is proved in `../proofs/L11-order.py` for the particle order; the bodies here are moved, not changed.
- Diagnosis, not a gate: compare the AIR of old and new kernels with `xcrun metal -S -emit-llvm` and explain any difference other than instruction order.
- Device, coordinator: RF86-1 and RF86-2 with API validation; then the archive is regenerated by the normal build.

## Done when
- `build/tests/phosphor_tests -tc="rf.86.*"` reports 1 case passed; `ctest --test-dir build -L f16` passes.
- `rg -n "Copy of particle_|A copy, not a call" shaders src` and `rg -n "simd_" shaders/particles_corrupt.metal` print nothing; `rg -c "simd_sum" shaders/particles_collide.metal` prints 1.
- RF86-1 and RF86-2 pass.

## Rollback
Steps 2 and 3 are separate commits and revert independently; Step 1 stays.

## Out of scope
- `particle_light` and `particle_light_rt`: kept, reason in Evidence.
- Particle order kernels and the pool barriers: ticket 40 for the barriers; nothing planned for the order kernels.
- Emission rate: ticket 27.

## Cold-read answer key
- Files touched: the nine files of `owns`; `particles_raster.metal` and `particles_light.metal` are not among them.
- First red test: `rf.86.spawn-bits` with 0 as expected value; it must give `77dee69d` before and after the change.
- Command that proves it: `build/tests/phosphor_tests -tc="rf.86.*"`.
- Stops: another hash; a changed slot or kernel name; D22 answered with AIR identity.
