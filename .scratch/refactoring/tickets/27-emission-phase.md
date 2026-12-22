```json plan-ticket
{
 "id": "27",
 "title": "Particle emission accumulates a phase, so a change of rate acts from now on",
 "epic": "R1",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [],
 "needs": [
  "gpu-window"
 ],
 "decisions": [],
 "lane": "particles",
 "owns": [
  "src/renderer/emitter_table.h",
  "src/renderer/emitter_table.cpp",
  "tests/test_emitter_table.cpp",
  "tests/test_particle_resim.cpp",
  "tests/test_particle_step.cpp"
 ],
 "shares": [
  "src/renderer/emitter_table.h",
  "src/renderer/emitter_table.cpp",
  "tests/test_particle_step.cpp",
  "tests/test_emitter_table.cpp"
 ],
 "anchors": [
  {
   "file": "src/renderer/emitter_table.cpp",
   "find": "const double target = std::floor(static_cast<double>(c.rate) * s.emitTime);",
   "why": "the statement that applies the current rate to the whole past"
  },
  {
   "file": "src/renderer/emitter_table.cpp",
   "find": "s.emitTimeBefore = s.emitTime;",
   "why": "the value rewindStep restores"
  },
  {
   "file": "src/renderer/emitter_table.h",
   "find": "double   emitTimeBefore = 0.0;",
   "why": "the per-slot state to replace"
  },
  {
   "file": "tests/test_emitter_table.cpp",
   "find": "// Over 60 steps the births equal rate * time, whatever the per-step rounding.",
   "why": "the existing constant-rate guarantee, which must stay green"
  }
 ],
 "tests": [
  {
   "id": "rf.27.rate-change",
   "level": "L1",
   "mutant": "compute the count as floor(rate * total time) - emitted again: the resume after 10 s at rate 0 gives 1001 births in one step instead of at most 2"
  },
  {
   "id": "rf.27.rewind",
   "level": "L1",
   "mutant": "do not restore the phase in rewindStep: at rate 90 the second step, repeated after a rewind, gives 1 birth instead of 2"
  },
  {
   "id": "rf.27.extreme-rate",
   "level": "L1",
   "mutant": "remove the clamp of rate * dt to 4294967295: an infinite rate makes the phase NaN and the later finite rate never emits again"
  }
 ],
 "gates": [
  {
   "id": "RF27-1",
   "level": "L2",
   "metric": "verdict of tools/f16_particle_check.sh (GPU pool against the CPU twin on the particle rigs)",
   "threshold": "PASS with the references unchanged",
   "control": "the seed, order and drop controls of the same script must still FAIL"
  }
 ],
 "state": "draft"
}
```

## Classification
- Finding: L11-01 · severity S2 · priority P1 · bugfix (all steps) · certainty: empirical.

## Objective
The number of births of a step depends on the rate of that step and on a fraction below one birth, never on the emitter's past.

## Evidence
- `src/renderer/emitter_table.cpp:155-159`, `EmitterTable::sync`: `emitTime += dt`, `target = floor(rate * emitTime)`, births = `target - emitted`. `rate` (`src/scene/components.h:106`) is read again at every sync, so a new rate is applied to all the elapsed time.
- Counterexamples at dt = 1/60 s (`../proofs/L11-emission.cpp`, which compiles the real `emitter_table.cpp`):

  | Scenario | Observed | Expected |
  |---|---|---|
  | 100/s for 10 s | 1000 births, at most 2 per step | same |
  | 100/s, then 0 for 10 s, then 100/s | 1001 births in the first step | 1 or 2 |
  | 100/s, then 1000/s at t = 100 s | 90,016 births in one step (default pool: 65,536) | 16 or 17 |
  | 1000/s, then 100/s at t = 100 s | no birth for 900 s | first birth within 0.01 s |

- `static_cast<u64>(target)` is undefined behaviour when `rate` is infinite or the product reaches 2^64.
- No bench of the repository changes `rate` at run time; the field is an ordinary component value, so a game can.

## Contracts
- Constant rate and fixed dt: the same spawn count at every step as today (Step 2 checks the existing tests; the proof file covers 14 rates).
- `dt <= 0` keeps the phase and spawns nothing. A rate that is 0, negative or NaN spawns nothing and keeps the phase.
- `emitted(slot)` and `firstBirthIndex` keep their meaning: births consumed so far, dropped ones included, never reset while the slot is bound.
- `rewindStep()` restores the state before the last sync exactly.
- A released or rebound slot starts from phase 0 (`SlotState{}`).

## Solution
Replace `emitTime` / `emitTimeBefore` by `phase` / `phaseBefore` (`double`, always in [0, 1) after a sync). On a step with `dt > 0`:
```
double births = static_cast<double>(c.rate) * static_cast<double>(dt);
if (!(births > 0.0)) births = 0.0;                 // 0, negative, NaN
births = std::min(births, 4294967295.0);           // spawnCount is a u32; covers +infinity
s.phase += births;
const double whole = std::floor(s.phase);
s.phase -= whole;
count = std::min<u64>(static_cast<u64>(whole), ~0u);
```
`whole` is at most 4294967295, so the cast is defined. The accessor `emitTime(slot)` becomes `emitPhase(slot)`.

Rejected: restart the clock when the rate changes. It keeps the old formula but needs the previous rate and a base count per slot (two more fields) and a comparison that exists only for this case.

## Removable
- The rule "the rate must be constant", which no comment states. State: same number of fields (2 replaced by 2). Lines: not quantified.

## Callers, dependencies, risks
- No bench changes `rate`, so the reference images stay unchanged: the ticket does not wait for F17.
- Readers of `emitTime(`: `tests/test_emitter_table.cpp` (131, 144, 150), `tests/test_particle_resim.cpp` (347, 355, 466), `tests/test_particle_step.cpp` (322, 334, 430). No product caller.
- `ParticleResim` and the GPU read the counts from the same table, so they stay equal to each other by construction.
- Risk: with a variable dt the two formulas may place a birth one step apart. The proof covers a fixed dt only; the rigs use a fixed step.
- Ticket 44 may later make `rewindStep` unnecessary; this ticket keeps it.

## Metrics
- Births of the first step after the resume: 1001 → at most 2. After 100 → 1000/s: 90,016 → at most 17. Steps without births after 1000 → 100/s: 900 s → at most 0.01 s plus one step.
- Per-slot state: 4 emission fields before, 4 after. Compare with `./phosphor quality diff --base` on `src/renderer/emitter_table.cpp`: no new branch other than the invalid-rate guard.

## Steps
### Step 1 — Failing tests
- **Do:** in `tests/test_emitter_table.cpp` add `TEST_CASE("rf.27.rate-change: ...")` with the four scenarios of the table. Use the file's helpers `spec`, `addEmitter`, `frame` and `kDt`; change the rate through `ecs.getComponent<ParticleEmitterComponent>(e).rate`. Check the largest `spawnCount` of the 10 steps after the change (at most 2, at most 17) and, for 1000 → 100, that a birth occurs within 2 steps. Do not add the infinite-rate case yet: on the old code it is undefined behaviour.
- **Red:** the build succeeds; three of the four scenarios fail by value (1001, 90,016, no birth). The constant-rate scenario passes.
- **Green:** none; quote the failing values.
- **Stop if:** a scenario other than the constant one passes on the old code.

### Step 2 — Accumulate the phase
- **Do:** apply Solution in `emitter_table.h` and `emitter_table.cpp` (fields, sync, `rewindStep`, accessor, the "Spawn clock" comment at the top of the header). Rename the accessor in the three test files. Assertions that compared a clock now compare phases: `== 0.0` stays; equality with a stored value stays; the two that expected `kDt` (`test_particle_step.cpp:334`) or `kDt + kDt` (`test_emitter_table.cpp:131`) become `phase >= 0 && phase < 1`, because the count next to them already checks the births.
- **Green:** `rf.27.rate-change` passes; every existing case of the three files passes with its spawn counts unchanged.
- **Stop if:** an existing expected spawn count or `firstBirthIndex` must change.

### Step 3 — Rewind and invalid rates
- **Do:** add `rf.27.rewind` (rate 90: step, then step + `rewindStep` + step; the counts must be 1 then 2 in both a rewound table and a reference table without the undone step, for 20 steps) and `rf.27.extreme-rate` (rates +infinity, NaN, -5, then 100: counts 4294967295, 0, 0, then at most 2 per step with a birth within 2 steps).
- **Green:** both pass; run them once with each mutant of the JSON block and record the failing value.
- **Stop if:** the infinite rate changes `totalSpawn()` away from the saturated 4294967295.

## Verification
- Regression: the four scenarios above, the rewind and the invalid rates.
- Formal: invariant `0 <= phase < 1` after every sync, and births over n steps = floor(initial phase + sum of rate_i * dt_i) in real arithmetic. Assumption: real numbers; the floating-point equality with the old formula is empirical (`../proofs/L11-emission-phase.cpp`, 14 rates, 36,000 steps each, fixed dt, 0 different counts).
- CPU: the full `phosphor_tests` run, because the particle rigs compare absolute counts (for example 2998 drops in `particles-pool`).
- Device, coordinator: gate RF27-1. Expected: same verdicts and no regenerated reference.

## Done when
- `cmake --build build --target phosphor_tests && build/tests/phosphor_tests -tc="rf.27.*"` reports 3 cases passed, 0 failed.
- `ctest --test-dir build -R phosphor_tests` passes.
- `rg -n "emitTime" src tests` prints nothing.

## Rollback
Revert the commit. Table, tests and accessor name go back together; no file format or shader depends on them.

## Out of scope
- Cost with no emitter left and the repeated scans of the emitters: not promoted, recorded in `../review/L11.md`.
- Validation messages for authored component values: ticket 48.

## Cold-read answer key
- Files touched: the five files of `owns`.
- First red test: `rf.27.rate-change`, 1001 births where at most 2 are expected.
- Command that proves it: `build/tests/phosphor_tests -tc="rf.27.*"`.
- Stops: an existing spawn count changes; a scenario passes before the fix.
