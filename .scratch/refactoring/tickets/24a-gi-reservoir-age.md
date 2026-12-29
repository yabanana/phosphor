```json plan-ticket
{
 "id": "24a",
 "title": "ReSTIR GI: no age limit, and a sample cap that forgets as fast as the age did",
 "epic": "R1",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its tool and case list capture the parent revision"}
 ],
 "needs": ["gpu-window"],
 "decisions": ["D01"],
 "lane": "lighting",
 "size_waiver": "the kernel and its independent checker hold the same bound: apart, one of the two is wrong.",
 "owns": ["shaders/restir_gi.metal","shaders/gi_checks.metal","src/renderer/gi_reservoir.h","src/renderer/gpu_types.h","tests/test_gi.cpp","docs/implementation/F12-CONTRACT.md"],
 "shares": ["shaders/restir_gi.metal","shaders/gi_checks.metal","src/renderer/gi_reservoir.h","src/renderer/gpu_types.h","tests/test_gi.cpp","docs/implementation/F12-CONTRACT.md"],
 "anchors": [
  {"file":"shaders/restir_gi.metal","find":"const uint mergedAge=min(32u,max(dst.age,min(source.age,31u)+1u));","why":"the age is the maximum of the chain"},
  {"file":"shaders/restir_gi.metal","find":"uint m=min(source.M,32u),total=dst.M+m;","why":"the sample cap"},
  {"file":"shaders/gi_common.h","find":"if((p.reset && !currentAtlas) || !all(isfinite(point))","why":"the atlas returns 0 on the reset frame, so the first samples lack indirect light"},
  {"file":"tests/test_gi.cpp","find":"TEST_CASE(\"F12 history-chain age includes unselected zero and blocked source mass\") {","why":"the test that freezes the rule"}
 ],
 "tests": [
  {"id":"rf.24a.static_history_has_no_period","level":"L1","mutant":"restore the condition age < 32: mean M falls from 160 to 33 at frame 32 and to 5 at frame 33"},
  {"id":"rf.24a.reset_is_forgotten","level":"L1","mutant":"keep the cap at 32 without the age: the error exceeds the old rule by more than 2% in 11 of 200 frames"}
 ],
 "gates": [
  {"id":"RF24A-1","level":"L3","metric":"relative RMSE and mean error per frame of the indirect signal, frames 1 to 199 after a reset, --gi restir, against the path reference of tools/f12_reference.py","threshold":"no frame worse than the parent beyond the spread of three seeds; no peak with period 33","control":"cap 32 without age: slower convergence between frames 32 and 80"},
  {"id":"RF24A-2","level":"L2","metric":"GI checker failures over 300 frames","threshold":"0","control":"--debug-gi-corrupt pdf: must report failures"}
 ],
 "state": "draft"
}
```

## Classification
L08-04, GI part · S2 as upper bound (opt-in mode) · P2 · bugfix by removal of state, with one constant changed · certainty: proven on the CPU model with the real `giMerge`; the image effect is not measured.

## Objective
In ReSTIR GI the history never expires for the whole image at once, and samples taken before the probes converge are not kept longer than today.

## Evidence
- The rule: a merge stores the maximum age, a reservoir is reusable while `age < 32` (`shaders/restir_gi.metal:30,60-63`). After a reset all pixels expire together.
- Why GI differs from DI (ticket 24): the reservoir stores secondary radiance (`shaders/restir_gi.metal:116-123`) and never evaluates it again. On the reset frame that radiance has no indirect part (`shaders/gi_common.h:53`), then it grows while the atlas converges with hysteresis 0.95.
- Model (`../proofs/L08-gi-age.cpp`, output `../proofs/L08-gi-age.out`): 256 pixels, 60 runs, 200 frames, indirect light equal to direct light at regime. The error is against the truth of the same frame:

| Rule | Worst bias, frames 20-199 | Worst relative RMSE | Mean relative RMSE | Frames worse than today by over 2% |
|---|---|---|---|---|
| Today: age < 32, cap 32 | 0.078 | 0.426 | 0.126 | - |
| No age, cap 32 | 0.081 | 0.121 | 0.068 | 11 of 200 |
| No age, cap 16 | 0.069 | 0.120 | 0.075 | 0 of 200 |
| No age, cap 8 | 0.046 | 0.123 | 0.097 | 75 of 200 |

- The pulse is stronger than in DI: relative RMSE 0.109 at frame 31, 0.426 at frame 33.

## Contracts
- Kept: zero and blocked proposals count in M; no expiry depends on the selected endpoint; revisions, slot, position and normal tests.
- Kept: `GPUGiReservoir` stays 128 bytes, the freed word becomes padding. Ticket 56a shrinks the record.
- Changed: F12-CONTRACT.md:176 and :275-279 ("Both32 limits stay unchanged").

## Solution
Delete the age word and its limit from shader, CPU twin and checker. Use 16 instead of 32 as the sample cap in both twins. No option, no new field.

Rejected: no age with cap 32, as in DI: it keeps the wrong early samples longer. Rejected: drop the samples of the first frames after a reset: a new rule with a new state, and the atlas converges over tens of frames, not one.

## Removable
One word of state per reservoir (padding until ticket 56a), one expiry condition, one checker term (`shaders/gi_checks.metal:108`).

## Callers, dependencies, risks
- D01: this ticket changes images on purpose, so it starts after the F17 identity gates are closed.
- Callers of `giReservoirMerge`: temporal and spatial. The spatial pass uses the same cap, so the checker bound on M goes from 161 to 81.
- The model has no geometry and assumes equal direct and indirect light. With a larger indirect part the early error is larger for every rule. RF24A-1 decides on the image.
- Steady noise: 0.067 with cap 16 against 0.048 with cap 32. That is the price of forgetting; today's average is 0.126.

## Metrics
Initial: period 33, worst error 0.426. Target: no period, no frame worse than today. Counted by the test on the same model.

## Steps
### Step 1 — Remove the age and lower the cap
- **Do:** port the model into `tests/test_gi.cpp` with fewer runs and a fixed seed; edit shader, twin and checker; replace the test that freezes the rule; keep the exhaustive IID enumeration without the expiry branch.
- **Red:** `rf.24a.static_history_has_no_period` fails at frame 32.
- **Green:** both tests pass; the enumeration returns 2.
- **Stop if:** the enumeration differs from 2, or a stale sample was rejected only by its age.

### Step 2 — Update the contract
- **Do:** replace the age sentences of F12-CONTRACT.md with the cap and the reason above.
- **Green:** the text names the test.
- **Stop if:** a recorded gate reads the GI age.

## Verification
- Counterexamples: reset, then 200 static frames; a zero proposal in the history; a light switched off (the epoch resets, no old sample is read).
- Formal: with cap 16 and one fresh path per frame, at most (16/17)^k of the mass is older than k frames: 14% after 32 frames.
- Device (coordinator): RF24A-1, RF24A-2, API validation.

## Done when
Writer, exit code 0 for each:
1. `cmake --build build && ctest --test-dir build --output-on-failure`
2. `cmake --build build --target metal_syntax_check`
3. `./phosphor quality review --base <parent commit> --formal`: no new finding in the owned files.

Coordinator: RF24A-1, RF24A-2. New base recorded with the tool of ticket 07: sha of the parent and list of the changed captures (scenes with `--gi restir`). Any other changed capture is a failure.

## Rollback
One commit. No other record or buffer depends on it.

## Out of scope
- DI: ticket 24. Revision words and record size: ticket 56a. Reset causes: tickets 45 and 45a.

## Cold-read answer key
- Files touched: the six in `owns`.
- First red test: `rf.24a.static_history_has_no_period`, because M falls at frame 32.
- Proof that the ticket is written: `ctest --test-dir build --output-on-failure`.
- Stops: a biased enumeration; a frame worse than the parent in RF24A-1.
