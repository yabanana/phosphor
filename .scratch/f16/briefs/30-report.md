# Ticket 30 report: status `written` (ready script GREEN at 113664b047)

## Steps and commits
1. red `ba1cf58f`: `tests/f16/30.cmake` (only `test_particle_math.cpp`) + `tests/test_particle_math.cpp` with the two source-text doctests (forbidden tokens after stripping comments, strings and preprocessor lines; every function body starts with `PHOSPHOR_FP_STRICT`), scanner canaries asserted inside the tests. `ready --red` recorded: 1 failing test (`phosphor_tests`) at ba1cf58f.
2. code `b7031cdd`: `ParticleEmitterComponent` (components.h, after `LightComponent`), `particle_math.h`, `emitter_table.{h,cpp}`, `particle_resim.{h,cpp}`, 2 lines in `CMakeLists.txt`, the 3 test files, 3 lines in `tests/f16/30.cmake`.
3. `113664b0`: clang-tidy fix (no `std::move` of a trivially copyable component in tests), then ready GREEN; this report.

## Deviations / decisions (all within the ticket's silence)
- `PARTICLE_FN`/`PARTICLE_DEV`/`PARTICLE_THREAD` header-local macros (correction of addition 8), undefined at the end of the header; `PHOSPHOR_FP_STRICT`, `PHOSPHOR_SQRT`, `PHOSPHOR_MAX` come from cull_math.h.
- `ParticleResim::Params` has only `dt`, `gravity[3]`, `collider` (the other GPUParticleParams fields are derived from the table or irrelevant on the CPU; no `corrupt`).
- `step` takes `std::span<const GPUEmitter>` plus an `EmitterTable` overload. `pool()` is the span `[0, alive)`.
- Counters are per slot, accumulated over generations: `alive_e = spawned - dropped - died` (`spawned` counts every birth index consumed, dropped included).
- Table never shrinks (span covers the slot high-water mark, invalid slots have flags 0, spawnCount 0). `spreadAngle` clamped to [0, pi/2] when filled. Emitters beyond 65536 slots are skipped and counted (`unslotted()`).
- `sync` must be called at most once per ECS frame (the `removed` list is consulted on every call; it detects remove + re-add of the component without destroying the entity).
- Transform = `TransformComponent::worldMatrix` as is (hierarchy not applied; not asked).
- Activation doctest: two variants (removed before step 300, re-created before 301: the old particles die in step 300 because the slot is invalid; destroyed and re-created before one sync: they die by generation mismatch). The ticket's "die in step 301" matches neither literally; both are asserted.
- Held-frame control: the `advancing` rig advances the clock with `sync(dt>0)` without a step; the pool differs at n = 1 (births start at 70); the 10 vs 80 spawn count of the first step is the test-local formula. With the real table the first-step count is 10 in both runs (the 70 consumed births show in `firstBirthIndex`), not 80.
- Random channels (not fixed by the ticket): 0 speed, 1 lifetime, 2 size, 3-5 BOX, 16+ SPHERE/DISC tries, 48+ cone tries (header comment).

## Final signatures (namespace phosphor, `particle_math.h`)
- `u32 particleHash(u32 seed, u32 index, u32 channel)`
- `float particleUnit(u32 seed, u32 birthIndex, u32 channel)`
- `u32 particleEmitterSlot(u32 word)`, `u32 particleEmitterGeneration(u32 word)`, `u32 particleEmitterWord(u32 slot, u32 generation)`
- `bool particleOrphan(u32 word, const PARTICLE_DEV GPUEmitter& slotEmitter)`
- `void particleSamplePosition(const PARTICLE_DEV GPUEmitter& e, u32 birthIndex, PARTICLE_THREAD float* out)`
- `void particleSampleCone(const PARTICLE_DEV GPUEmitter& e, u32 birthIndex, PARTICLE_THREAD float* d)`
- `void particleSpawn(const PARTICLE_DEV GPUEmitter& e, u32 slot, u32 birthIndex, PARTICLE_DEV GPUParticle& p)`
- `bool particleIntegrate(PARTICLE_DEV GPUParticle& p, const PARTICLE_DEV GPUEmitter& slotEmitter, float gx, float gy, float gz, float dt)` (true = survives; dt > 0 only; orphan = no arithmetic)
- Other: `EmitterTable::sync(const ECS&, float dt) -> span<const GPUEmitter>`, `totalSpawn()`, `slotOf`, `emitTime(slot)`, `emitted(slot)`, `unslotted()`, `capacities()`; `ParticleResim(u32 capacity)`, `step`, `pool()`, `alive()`, `stepIndex()`, `dropped(slot)`, `counters(slot)`.

## Measured maxima (doctest MESSAGE, run with `-s`)
- PAR-2: 29161 comparisons, oldest n = 240; max |x_n - x(t_n)| = 0.32695 m; max (error - bound) = -0.004 m (bound |g| dt t/2 + 4e-3, 0.331 m at 4 s); max error/bound = 0.9878. Control gravity-sign-flipped: error ~155 m at n = 240 (> 100, > bound).
- Discrete closed form: max 5.38581e-05 m (bound 4e-3 m).
- Sampling: max | dot(d,d) - 1 | = 1.67764e-07 (bound 4e-7); cone check `d.z >= cos - 1e-6` holds for all 200000 samples; histogram worst bin 2.71 sigma (bound 3).
- Pool rig: first drop at step 103; max alive 4096; dropped E0/E1/E2 = 0 / 205 / 2793; two runs byte-identical at all 600 steps; pause run byte-identical to the un-paused run at every n after the pause and at n = 600.

## Allocation (addition 7)
Growing members: `emitters_`, `slots_` (high-water slot count, emplace on a new slot), `entityToSlot_` (insert when an entity is bound), `fresh_` (scratch, cleared each sync, grows with the number of new entities in one sync). A sync on an unchanged ECS (also dt = 0) allocates nothing: doctest checks the span data pointer and `capacities()` (emitters, slots, fresh, map buckets) across 3 syncs after warm-up.

## Once-recorded controls (local patches, not committed; Opus runs them)
1. pause-kills: in `src/renderer/particle_resim.cpp` replace line 13 `if (!(params.dt > 0.0f)) return;` by
   `if (!(params.dt > 0.0f)) { for (u32 i = 0; i < alive_; ++i) { const u32 s = particleEmitterSlot(pool_[i].emitter); if (s >= emitters.size() || particleOrphan(pool_[i].emitter, emitters[s])) pool_[i].flags |= PARTICLE_FLAG_DEAD; } u32 w = 0; for (u32 i = 0; i < alive_; ++i) if (!(pool_[i].flags & PARTICLE_FLAG_DEAD)) pool_[w++] = pool_[i]; alive_ = w; return; }`
   Expected failing doctest: "pause: an emitter removed during the pause keeps its particles..." (`changed`, `e2Missing` non-zero).
2. negative zero (integration at dt = 0): same line 13 replaced by `const bool paused_ = !(params.dt > 0.0f);` and every use of `params.dt` in the update loop replaced by `0.0f` when paused (simplest: delete line 13 and call `step` with dt = 0 so `particleIntegrate(..., 0.0f)` runs); the doctest "negative zero" and "pause" fail (-0.0 becomes +0.0). The in-test control (`particleIntegrate` at dt = 0 changes the bytes) is asserted in the test itself.
3. division-canary: add `x = x / 2.0f;` inside any function of `particle_math.h` (e.g. before `return` in `particleUnit`: `float x = 1.0f; x = x / 2.0f;`): the test "no division..." fails; a comment `a/b` does not (asserted in the test on local strings). Also a function without `PHOSPHOR_FP_STRICT` makes the second doctest fail.
Test-local, asserted inside the tests: gravity-sign-flipped, held-frame emit-clock, negative-zero integration control, scanner canaries.

## Uncertain points
- `src/renderer/particle_math.h` particleSpawn: `vz = 0.0f + speed * d[2]` follows the ticket literally; a fast-math GPU build could drop `+ 0.0f` (only a -0 sign difference).
- `src/renderer/emitter_table.cpp` sync: remove + re-add detection relies on `ComponentChanges::removed` and a single sync per frame.
- ParticleEmitterComponent defaults (components.h) are mine.
- 31a: in MSL the particle passed to `particleIntegrate`/`particleSpawn` must be in device memory (`PARTICLE_DEV` reference); copy to threadgroup/thread storage is not accepted.

## MSL syntax check
`xcrun metal -std=metal4.0 -fsyntax-only -x metal -I src -I shaders src/renderer/particle_math.h` exit 0; output: only `warning: #pragma once in main file [-Wpragma-once-outside-header]`, 1 warning generated.

## Ready script
```
f16_ticket_ready: 00:10:16 build: bash tools/f16_build.sh f16-writer
f16_ticket_ready: 00:10:17 build: bash tools/f16_build.sh f16-writer-asan
f16_ticket_ready: 00:10:30 ctest release
f16_ticket_ready: 00:13:59 ctest asan
f16_ticket_ready: 00:16:53 shaders: bash tools/syntax_check_macos.sh
f16_ticket_ready 30: GREEN at 113664b047
```

## Merge-review fix (item 9)
- Change: `src/renderer/emitter_table.cpp:113` resets `unslotted_ = 0` at the start of the new-entity phase of every `sync` (before it, `++unslotted_` at line ~121 re-counted every slotless emitter at every sync); the comment of `unslotted()` in `emitter_table.h:55` now says "last sync". HierarchyComponent / MotionComponent behaviour untouched (W4-R10, 31a decides).
- Doctest (appended to `tests/test_emitter_table.cpp`): "F16.3 unslotted() is the number of emitters without a slot in the last sync": 65537 emitters, three syncs (dt > 0, dt > 0, dt = 0) of the same ECS, each must report `unslotted() == 1`.
- Evidence it fails on the old code: red commit 05dcfea5 built and run before the fix: `CHECK( 2 == 1 )` at the second sync and `CHECK( 3 == 1 )` at the third (accumulation); after the fix all pass.
- Commits: 05dcfea5 (red doctest), 02db2367 (fix); no `--red` rerun (red evidence is Opus's, ba1cf58f).
- Ready (`python3 -I tools/f16_ticket_ready.py 30 --canonical`): `f16_ticket_ready 30: GREEN at 02db236780`
