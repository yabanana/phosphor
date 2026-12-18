# 30: Emitter component, emitter table and CPU particle re-simulator (PAR-2)
Roadmap: F16.3   Blocked by: 02 — `GPUParticle` (48 B), `GPUEmitter` (208 B, with `spawnFirst` at 200 and `sinSpread` at 204) and `GPUParticleParams` (256 B) are frozen there   Blocks: 31a, 31b, 32, 34, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged (wave 4, 449e783a + bc89cf3d, verified on M5 2026-11-24; residues W4-R10, W4-R12, W4-R13): every check
ticked below is verified on macOS; open: the ctest run in the Linux build (CI job `core-linux` at the PR). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): PAR-2 1/1 (1/1 controls fail: `par2-ballistic`, control `gravity-flipped`), row 2.1 ctest 182/182 (the `particle_math` and re-simulator doctests); the Linux ctest run stays at the PR (CI `core-linux`); PARTIAL: device gates met; open boxes: Linux CI pending (runs at the PR). Original status: ready
(round 3 corrected). Portable code only (`phosphor_core`): no Metal header, no GPU process (so not blocked by 01 / 04).

Objective: an emitter placed in the ECS produces, every step, one deterministic emitter table (stable slots,
generations, spawn counts, birth counters), and a portable CPU re-simulator advances a particle pool from that table
with the step contract below; the re-simulator matches the closed-form ballistic trajectory inside the stated bound
(PAR-2). Everything the GPU kernels of ticket 31a must reproduce bit for bit is defined here, once.

Step contract (normative for 31a, 31b, 32, 34). Particle arithmetic is restricted to `+ − ×`, comparisons, integer
operations, exact `u32 → float` conversion and the correctly rounded square root (`PHOSPHOR_SQRT`,
`src/renderer/cull_math.h:52,63`): no division, no `sin/cos/exp/pow`, no `normalize` on the particle path.
1. update, only on a step with `dt > 0`, pool index `i < alive` in order: the particle dies when its emitter slot is
   not `EMITTER_FLAG_VALID` or its stored generation differs from the slot's (orphan kill); else `v = (v +
   g·gravityScale·dt) × k`, `k = max(0, 1 − drag·dt)`, `x = x + v·dt`, `age = age + dt` (semi-implicit Euler, each
   product and sum in this order), and it dies when `age >= lifetime`. A dead particle gets `PARTICLE_FLAG_DEAD`.
   On a step with `dt = 0` (pause, R13) the update writes nothing: no orphan kill, no arithmetic on any particle (an
   evaluation of `v + 0` would turn a `−0.0` component into `+0.0` and change the bytes), so each particle's 48 bytes
   stay as they are; an orphan of an emitter removed during a pause dies at the next step with `dt > 0`.
2. stable compaction: survivors keep their relative order at `[0, alive')`.
3. spawn, emitters in ascending slot order: emitter `e` appends `spawnCount_e` particles; particle `j` has
   `birthIndex = firstBirthIndex_e + j` and pool index `alive' + spawnFirst_e + j`; an index `>= capacity` is
   dropped and counted in `dropped_e` (a dropped particle still consumes its birth index). A newborn has `age = 0`
   and is not integrated in its birth step.
4. random numbers: `u(c) = float(hash(seed_e, birthIndex, c) >> 8) × 2^-24`, `hash` an integer-only counter-based
   mix. Position by `shape`: POINT the origin; BOX `shapeExtent ⊙ (2u − 1)`; SPHERE and DISC by rejection in the
   cube / square (at most 8 tries, each with fresh channels; all rejected → the origin), radius `shapeExtent[0]`;
   then `localToWorld`. Velocity (emitter space): `(velocity.x, velocity.y, 0) + s·d`, speed `s = velocity.z ×
   (1 + speedJitter·(2u − 1))`, direction `d = (a·sinSpread, b·sinSpread, sqrt(1 − (a² + b²)·sinSpread²))` with
   `(a, b)` uniform in the unit disc by the same rejection: a unit vector in the cone of half angle `spreadAngle`
   around the emitter's local +Z, without trigonometry on the particle path; then the 3×3 part of `localToWorld`.
   `lifetime = lifetimeMin + (lifetimeMax − lifetimeMin)·u`; `size = sizeStart × (1 + sizeJitter·(2u − 1))`.
   This reading of `velocity` / `spreadAngle` is this ticket's (ticket 02 freezes the fields, not their sampling).
5. spawn count: the table keeps `emitTime_e` (double, `+= double(dt)`); `spawnCount_e = floor(rate_e × emitTime_e)
   − emitted_e`. `dt = 0` (pause) gives 0 spawns, unchanged emit clocks and an unchanged pool (byte for byte, rule 1),
   also when an emitter was removed during the pause (its particles die at the next `dt > 0` step).
6. step clock (directive R13): the step index `n` counts the executed steps with `dt > 0`, starting at 0 with the first
   one. A frame in which no step executes (31a: the particle pipelines are not final yet, a "held" frame) and a paused
   step (`dt = 0`) leave `n`, every `emitTime_e` and the pool unchanged; `EmitterTable::sync` is called with `dt = 0` in
   both cases (slots and generations still follow the ECS). Hence a run whose particle pipelines become final later
   reaches the same pool at the same `n`. Every script of a particle rig that changes emitters after their creation
   (destroy, re-create) is keyed on `n`, never on the frame index; the creation of a rig's first emitters, which
   precedes any step, is keyed on frames. `ParticleResim` and `particle_resim_cli` (31a) count `n` the same way.

Contracts touched:
- `src/scene/components.h:95` (after `LightComponent`, `:87-95`): new `ParticleEmitterComponent` with the authored
  parameters of `GPUEmitter` plus `rate`; the transform comes from `TransformComponent` (`:11-22`).
- read from ticket 02's frozen table (◆ rows): `GPUEmitter::spawnFirst` (offset 200, prefix of `spawnCount` over the
  lower slots) and `GPUEmitter::sinSpread` (204, computed on the CPU with `std::sin`, so the GPU never evaluates
  it); `GPUEmitter::reserved0` (196) is written 0 (the former "capacity share" was removed, P-F7); the per-step block
  `GPUParticleParams` (256 B: `dt`, `gravity[3]`, `capacity`, `emitterCount`, `totalSpawn`, `corrupt`, `nearPlane`,
  `viewRow`, `viewProjection`, `inverseViewProjection` (N13), …), whose CPU fill is `ParticleResim::Params` here (the
  same fields, used by the re-simulator) and is uploaded by ticket 31a. This ticket adds no struct.
- new `src/renderer/particle_math.h` (shared C++/MSL, follows `src/renderer/transform_math.h:27-49`: every function
  starts with `PHOSPHOR_FP_STRICT`; MSL side `METAL fp contract(off)` + `clang fp reassociate(off)` as
  `cull_math.h:51`, C++ side `clang fp contract(off)` as `cull_math.h:62`): `particleHash`, `particleUnit`,
  `particleSpawn`, `particleIntegrate`, accessors for `GPUParticle::emitter` (bits 0–15 index, 16–31
  generation). Picked up by the shader dependency glob `cmake/App.cmake:71-75`.
- new `src/renderer/emitter_table.{h,cpp}` (const ECS access as `extractLights`,
  `src/renderer/scene_extract.cpp:40-76`; registered in `CMakeLists.txt` next to `:106`): `EmitterTable::sync(const
  ECS&, float dt)` → `std::span<const GPUEmitter>` in slot order and `totalSpawn`. Unlike lights (rebuilt from the
  dense array, whose order changes on removal: `src/scene/ecs.h:108-139`), emitters keep a slot per entity; the
  generation is bumped when the slot's entity or its incarnation changes (`ecs.h:279`; ids are recycled,
  `ecs.h:287`). Read through the const array view (`ecs.h:230-239`), which registers and marks nothing; removals
  from `ComponentChanges::removed` (`ecs.h:31-39`). At most 65 536 slots (16-bit index of `GPUParticle::emitter`).
- new `src/renderer/particle_resim.{h,cpp}` (follows `src/renderer/cull_reference.cpp`, `CMakeLists.txt:71`):
  `ParticleResim{capacity}` with `step(table, params)`, `pool()`, `alive()`, `dropped(e)`; a `PlaneCollider` hook
  left empty for ticket 34 (34 puts the collision maths in its own header `src/renderer/particle_collide.h`, which
  is allowed one division; `particle_math.h` stays division-free).
- consumers: ticket 31a (kernels; the table is uploaded through the frame ring like the lights,
  `src/platform/metal/scene_renderer.cpp:217-223,236-240`; `sync` is called beside `extractLights` at
  `src/app/engine.cpp:1516`, before `ecs_->endFrame()` at `:1524`), 32, 33a, 33b, 34, 35a, 35b, the bench of ticket 04.
- function constants, pipelines, archive, graph passes, barriers, graph key: none (portable code).
- tests: new `tests/test_particle_math.cpp`, `tests/test_emitter_table.cpp`, `tests/test_particle_resim.cpp` in
  `tests/CMakeLists.txt` next to `test_cull_math.cpp` (`:16`); style of `tests/test_transform_math.cpp:1-40`.

F16 path matrix:
- meshlet / indexed overflow / forced Apple9 / `--rt` on-off / reconstruction and reactive mask / fog,
  atmosphere, clouds / partial render / async-compute and graph-transients: N/A — no GPU code, pass or image.
- mirrored instances: doctest "emitter with a negative-determinant transform": positions and velocities are the
  mirrored ones (the 3×3 part is applied as is; particles have no winding).
- runtime activation: doctest "emitter added at step 120, removed at 300, entity id reused at 301": the slot's
  generation changes, every particle of the old emitter dies in step 301, `firstBirthIndex` restarts at 0.
- scenes without the feature: doctest "empty ECS": `sync` returns an empty span and registers no component
  array; the engine is not touched by this ticket, so no image can move.

Fixture (doctests, CPU only, `dt = 1.0f / 60.0f` as `src/app/engine.cpp:627`, gravity (0, −9.81, 0)):
- `ballistic` (PAR-2): one emitter at the origin, identity transform, shape POINT, rate 60 /s, lifetime 4–4 s,
  `velocity = (2, 6, 0)`, `spreadAngle` 0, jitters 0, gravity scale 1, drag 0, seed 1, capacity 256; 240 steps;
  every particle is compared at every step of its life.
- `pool` (the PAR-1 rig, reused by ticket 31b): capacity 4096; every emitter rotated −90° about X (local +Z = world
  up). E0 at (−2, 1, 0): BOX extent (0.5, 0.5, 0.1), rate 600 /s, life 1–2 s, velocity (0, 0, 3), spread 0.35 rad,
  speed jitter 0.2, size 0.05 jitter 0.5, seed 11. E1 at (0, 1, 0): SPHERE radius 0.3, rate 1200 /s, life 0.5–3 s,
  velocity (1, 0, 2), spread 0.6 rad, drag 0.5, seed 12. E2 at (2, 1, 0): DISC radius 0.5, rate 900 /s, life
  1–3 s, velocity (0, 0, 0.5), spread 1.2 rad, gravity scale 0.2, seed 13. Script, keyed on the step index of rule 6
  (round-2 M5): E1's entity destroyed before step `n = 300` and a new emitter with the same parameters created before
  `n = 301` (id reused). Demand about 4800 > 4096, so drops occur from about step 110; 600 steps.
- `pause` (doctest, the CPU twin of ticket 31b's `particles-pool-pause`): the `pool` rig with 30 steps of `dt = 0`
  inserted after step `n = 400`, and a second run in which E2's entity is removed during those paused steps.

Reference: closed form of drag-free motion in double precision, `x(t) = x0 + v0 t + g t²/2` at `t_n = n·dt` with `dt =
double(1.0f / 60.0f)` (the float step value, exact in double, so the reference carries no dt rounding of its own), evaluated by the
doctest (no tool, noise 0). Modelled approximation: none (the reference is the continuous
solution; the bound carries the scheme's error). Independent validation: the same doctest checks the discrete
closed form of the scheme, `x_n = x0 + v0 n dt + g dt² n(n+1)/2`, which the re-simulator must match up to rounding.

Gates (frozen, decision 12):
- [x] PAR-2 reference validity — reference: closed-form ballistic trajectory with drag-free gravity; metric:
      position of the CPU re-simulation; threshold: within the analytic O(dt) bound stated in the ticket.
      Bound of this ticket (stated before any measurement; review m6 corrected the rounding term from the real
      magnitudes): `|x_n − x(t_n)| <= |g|·dt·t_n/2 + 4e-3 m` per component for every `n <= 240` (0.331 m at 4 s).
      Negative control `gravity-sign-flipped` (reference with `+g`): the error at 4 s is `|g|·t² = 157 m`, which must
      exceed the bound.
Ticket acceptance:
- [x] discrete closed form: `|x_n − (x0 + v0 n dt + g dt² n(n+1)/2)| <= 4e-3 m`, `n <= 240` (the same rounding term as
      PAR-2; the measured maximum is reported next to it, expected far below the worst case).
- [x] `pool` rig, 600 steps, two runs: pools byte-identical; alive never exceeds 4096; per emitter
      `spawned − dropped − died == alive_e` at every step; survivors of one emitter are in birth order.
- [x] pause (`pause` fixture): every `dt = 0` step leaves pool, alive, counters, emit clocks and `n` byte-identical and
      spawns 0; after the 30 paused steps the run continues to the pool of the un-paused `pool` run at the same `n`
      (byte-identical at `n = 600`); in the second run E2's particles are still in the pool during the pause and all
      die at the first `dt > 0` step after it — negative control `pause-kills` (local patch, recorded, not committed:
      orphan kills also on `dt = 0`): the second run's pool changes inside the pause and the check fails.
- [x] negative zero: a particle with a `−0.0f` velocity component keeps the bit pattern `0x80000000` across a `dt = 0`
      step (doctest on raw bytes) — negative control: the same doctest with the integration applied at `dt = 0` must fail.
- [x] step clock: a run with 7 held frames (sync called with `dt = 0`, no step) before the first step reaches, at every
      `n`, the pool of the run without held frames (byte-identical) — negative control: the same run with the emit
      clocks advanced during the held frames gives a different spawn count at `n = 1` (rate 600 /s, 7 frames = 70
      particles).
- [x] sampling: every velocity direction is inside its cone (`d.z >= cos(spreadAngle) − 1e-6`) and
      `|dot(d, d) − 1| <= 4e-7`; SPHERE and DISC positions inside their radius; 2^16 births × 8 channels of
      `particleUnit` fall in 16 bins within 3 σ.
- [x] `particle_math.h` contains no `/`, `exp`, `pow`, `sin`, `cos`, `normalize`, `length` in its CODE: a doctest reads
      the header (as `tests/test_material_validation.cpp:184-198` reads a source file), strips `//` line comments and
      `/* */` block comments first, then searches the tokens (`/` as an operator, the names as identifiers followed by
      `(`) — negative control `division-canary` (run once, recorded): a line `x = x / 2.0f;` added to the header makes the
      doctest fail, while a comment containing `a/b` does not. `particle_collide.h` (ticket 34) is outside this scan by
      design (one division, documented there).
- [ ] ctest green on macOS and in the Linux build; `metal_syntax_check` unaffected (no Metal host code).
      Partial (2026-11-24): macOS release + ASan green at bc89cf3d and `tools/syntax_check_macos.sh` green in the canonical ready;
      the Linux build runs at the PR (CI `core-linux`; a local container would need downloads).
      Evidence of the ticked checks: red at ba1cf58f (re-recorded by Opus, W4-R8: the two source-text cases fail, header missing);
      writer's measured maxima (PAR-2 0.9878 of the bound, control 155 m; discrete 5.4e-5 m; sampling 1.7e-7, worst bin 2.71 sigma);
      once-recorded controls run by Opus as local patches: `pause-kills` (1 of 2 pause cases fails), negative zero (3 cases fail),
      `division-canary` (2026-11-24: `x = x / 2.0f` in `particleUnit` makes the scan fail, a `// a/b` comment does not; restored). — open at the final battery (attempt 6): Linux build runs at the PR (CI `core-linux`); macOS ctest 182/182 (row 2.1)

Feasibility: the scheme is linear in `g` and its discrete closed form is exact, so the PAR-2 error is exactly
`g·dt·t/2` plus rounding. Rounding term (review m6: the round-2 figure assumed magnitudes below 32 m), worst case, one
ulp (2^-23 relative, a bound valid for any rounding) per float operation, errors added linearly, magnitudes of the
`ballistic` particle at its oldest (age 4 s: `y = 6·4 − 9.81·16/2 = −54.48 m`, `v_y = 6 − 9.81·4 = −33.24 m/s`; the x
component, `x = 8 m`, `v_x = 2 m/s`, is smaller on every term):
- position additions `x + v·dt`: 240 × 2^-23 × 54.48 m = 1.56e-3 m;
- velocity additions `v + g·dt`, each error carried into every later position step: Σ_{k=1}^{240} (241 − k) ·
  2^-23 · 33.24 m/s · dt <= 28 920 × 2^-23 × 33.24 / 60 = 1.91e-3 m;
- products `v·dt`: 240 × 2^-23 × 33.24 / 60 = 1.6e-5 m; the constant product `g·dt` (one rounding, repeated
  identically every step): 2^-23 × 9.81 × 4² / 2 = 9.4e-6 m; `k = 1` (drag 0) multiplies exactly;
- sum 3.49e-3 m, hence the 4e-3 m term (a random-walk estimate would be about √240 smaller; the bound keeps the worst
  case). Against the control: 157 m ≫ 0.331 m. What could break it: an FMA contraction by clang on arm64
  (prevented by the function-scope pragma, as measured for `src/renderer/transform_math.h:10-17`) or a newborn
  integrated in its birth step (excluded by rule 3).

Identity: N/A for images. Pools of two runs: 0 ULP (byte-identical). Resolve module: N/A.
Determinism: bit-reproducible with the same seeds, emitter script and `dt` sequence.
Cost: CPU only; `EmitterTable::sync` is O(emitters) per frame with no allocation once warm (O7). D2 band: N/A
(Sponza has no emitter and the engine is not touched). Budget of decision 13: N/A. Struct growth: none (two
reserved words of `GPUEmitter` get a meaning; `GPUMaterial`, `GPUDISurface`, `RtPayload`, `RtPayloadLite` untouched).
Commands (no GPU, no lock, about 3 min in total):
```
cmake --build build/release && ctest --test-dir build/release --output-on-failure -R "particle|emitter"
ctest --test-dir build/release --output-on-failure            # full suite, regression
cmake --build build/linux --target metal_syntax_check          # Linux session only
```
Timebox and fallback: 1 day. If the `pool` rig is not byte-reproducible on the CPU the ticket is partial and 31a
does not start (PAR-1 would compare against a moving reference).
Out of this ticket: GPU kernels (31a) and readback (31b); depth ordering (32); collision maths beyond the empty hook
(34); appearance, lighting, fog (33a, 33b, 35a, 35b); the bench scenarios (04, 31b); a per-emitter capacity share.

Effect on existing checks: `tools/visual_check.sh`, the F13/F14 corpus, `tools/f15_check.py`: untouched by
construction — no engine, shader, option or descriptor change; proof = `git diff --stat` limited to the files
above and the full ctest run (the `pipelines script` test stays green).

## Proposed additions (for the planner)
- Confirm the sampling reading of rule 4 (cone around the emitter's local +Z; `velocity.xy` a constant drift): decision 08 and
  the spec state the cone around local +Z and the CPU `sinSpread`, not the drift.

## Round 1 changes
m8 (the "no division" doctest strips comments and has a negative control; the collision division lives in ticket 34's own
header), ticket 02's frozen `spawnFirst` / `sinSpread` / `reserved0` and `GPUParticleParams` (256 B, N13) read instead of
requested, Blocks updated for the 31a / 31b split (N16). The review's verdict "pass (with m8)" otherwise stands.

## Round 2 changes
- Glass-particles review M5 / directive R13: rule 1 applies only to `dt > 0` steps (orphan kills deferred to the next
  `dt > 0` step; a `dt = 0` step writes no particle word, which also avoids the `−0 → +0` byte change); rule 5 states the
  pause invariant including an emitter removed during a pause; new rule 6 (step clock from the first executed step,
  held frames and paused steps do not advance it; post-creation emitter scripts keyed on the step index). The `pool`
  script is keyed on `n`; new `pause` doctest fixture, `pause-kills` and negative-zero controls, held-frame doctest.
- Code lines re-verified: `extractLights` at `src/app/engine.cpp:1516`, `ecs_->endFrame()` at `:1524`, `dt` at `:627`.
- Dependencies (R5): unchanged, 02 only (portable code, no GPU process).

## Round 3 changes
- Review m6 / directive S13: PAR-2's rounding term restated from the real magnitudes of the `ballistic` particle (|y| up to 54.48 m,
  |v| up to 33.24 m/s): worst case 3.49e-3 m (position additions 1.56e-3, propagated velocity additions 1.91e-3, products 2.6e-5), so the
  ticket's bound is `|g|·dt·t_n/2 + 4e-3 m` (0.331 m at 4 s), stated before any measurement; the discrete-closed-form acceptance uses the
  same term; the reference uses the float step value `double(1.0f / 60.0f)`.

