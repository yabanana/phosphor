```json plan-ticket
{
 "id": "24",
 "title": "ReSTIR DI: remove the age limit that expires the whole image together",
 "epic": "R1",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [
  {"id":"07","why":"its tool and case list capture the parent revision"}
 ],
 "needs": ["gpu-window"],
 "decisions": ["D01"],
 "lane": "lighting",
 "size_waiver": "one rule written in GPU and CPU twins: a split would leave twins that disagree.",
 "owns": ["shaders/restir_common.h","shaders/restir_di.metal","src/renderer/reservoir.h","src/renderer/light_sampling.h","src/renderer/gpu_types.h","src/platform/metal/direct_lighting_passes.cpp","tests/test_light_sampling.cpp","tests/test_emissive_domain.cpp","docs/implementation/F11-CONTRACT.md"],
 "shares": ["tests/test_emissive_domain.cpp","shaders/restir_common.h","src/renderer/light_sampling.h","src/renderer/gpu_types.h","src/platform/metal/direct_lighting_passes.cpp","tests/test_light_sampling.cpp"],
 "anchors": [
  {"file":"shaders/restir_common.h","find":"const uint mergedAge = max(r.age, source.age + uint(advanceAge));","why":"the age is the maximum of the chain"},
  {"file":"shaders/restir_common.h","find":"return diZeroProposal(r,p) || (diValid(r, light, p) && r.age < p.maxHistoryAge);","why":"the expiry test"},
  {"file":"src/renderer/light_sampling.h","find":"u32 candidates, neighbors, radius, maxHistoryM, maxHistoryAge;","why":"the preset field to remove"},
  {"file":"tests/test_light_sampling.cpp","find":"TEST_CASE(\"F11 history-chain age advances when fresh or zero proposals win\")","why":"the test that freezes the rule"}
 ],
 "tests": [
  {"id":"rf.24.static_history_has_no_period","level":"L1","mutant":"restore the condition age < 16: mean M falls from 327 to 72 at frame 16 and to 40 at frame 17"},
  {"id":"rf.24.m_cap_bounds_old_mass","level":"L1","mutant":"remove min(source.M, maxM): the weight of a sample 40 frames old does not fall"},
  {"id":"rf.24.iid_reuse_stays_unbiased","level":"L1","mutant":"drop the history only when the old endpoint was selected: the five-frame expectation becomes 182666318/91265265 instead of 2"}
 ],
 "gates": [
  {"id":"RF24-1","level":"L3","metric":"relative RMSE of local direct light per frame over 40 static frames after a reset, frames 10 to 40","threshold":"open:spread of the candidate over three seeds; no frame may stand out with period 17","control":"the build before this ticket: a peak every 17 frames"},
  {"id":"RF24-2","level":"L2","metric":"lighting checker failures over 300 frames","threshold":"0","control":"--debug-lighting-corrupt light: the checker must print its failure line, not only exit nonzero"}
 ],
 "state": "draft"
}
```

## Classification
L08-04 · S2 · P1 · bugfix of a quality defect by removal of state · certainty: proven on the CPU model. The error rises from about 0.58 to 0.67 for two frames in 17, so S2 is the upper bound.

## Objective
On a static image the direct-light history never expires for all pixels in the same frame.

## Evidence
- A merge stores the maximum age of the chain (`shaders/restir_common.h:467,471,478`); reuse requires `age < maxHistoryAge` (:441, :445). Presets: 16 and 8 (`src/renderer/light_sampling.h:68-69`).- After a reset every pixel starts from age 0, so every pixel reaches the limit together.
- Counterexample, static scene, full preset (`../proofs/L08-age-pulse.cpp`, output `../proofs/L08-age-pulse.out`): mean M 327 at regime, 72 at frame 16, 40 at frame 17, then again every 17 frames. Relative RMSE rises from about 0.58 to 0.67. Without the age: M stays 327, RMSE 0.57-0.59.
- F11-CONTRACT.md:158-166 explains why the age must not depend on the selected endpoint. That is correct and stays true when no age exists.
## Contracts
- Kept: old mass decays. Each merge counts at most `maxHistoryM` old samples against the fresh ones, so the weight of an old sample falls geometrically.
- Kept: zero proposals count in M; no expiry depends on which endpoint won; identity, epoch, light and revision tests; the finite and positive checks.
- Kept: struct sizes (`GPUDIReservoir` 64, `GPUDIParams` unchanged). The freed words become padding.
- Not touched: `GPUFogParams.maxHistoryAge` (fog has its own rule, ticket 46) and the probe `age`.

## Solution
Delete the age word, the limit and the `advanceAge` argument from DI, in shader, CPU twin, preset and host upload.

Rejected: a different starting age per pixel. In the model it removes the pulse, but the mean M falls to about 240 and the state stays. Rejected: a longer limit: it only moves the pulse.

## Removable
One word of state per reservoir (its bytes stay as padding), one parameter, one preset field, one function argument, two expiry conditions. Lines: not quantified.

## Callers, dependencies, risks
- Callers of `diMerge`: temporal (`shaders/restir_di.metal:102`) and spatial (:146). CPU twins: `di::merge`, `di::reusable`.
- The age also hid stale radiance for at most 16 frames when an epoch failed to change. After this ticket only the epochs and the M cap protect. RF24-2 and the scenes with changing lights must show no ghost.
- D01 (decided 2026-12-22): F17 is paused, so this ticket does not wait for its gates. It changes images on purpose: it is integrated alone and refreezes the base with the list of the changed captures.
- GI has the same rule but not the same answer: its samples store radiance that is wrong just after a reset. Ticket 24a decides it with its own model.
- Correlation: a sample may survive longer in a static scene. The model shows no error growth over 70 frames; the gate checks it on the image.

## Metrics
Initial: period 17, M from 327 to 40, RMSE from 0.58 to 0.67. Target: no period, M stable at regime. Counted removals as above; compare with `./phosphor quality diff --base`.

## Steps
### Step 1 — Remove the age from DI
- **Do:** port the model into `tests/test_light_sampling.cpp`; delete the rule in `restir_common.h`, `restir_di.metal`, `reservoir.h`, `light_sampling.h`, `direct_lighting_passes.cpp`; rename the two words of `gpu_types.h` to padding. Replace the test "F11 history-chain age advances..." with `rf.24.m_cap_bounds_old_mass`; keep the exhaustive IID test without the expiry branch and keep its negative rule as control.
- **Red:** `rf.24.static_history_has_no_period` fails at frame 16 (M 72 against 327).
- **Green:** M is constant at regime; the IID expectation is 2 within 1e-6.
- **Stop if:** the IID expectation differs from 2, or any test needs an age to reject a stale sample whose epoch did not change.

### Step 2 — Update the contract
- **Do:** replace the age sentences of F11-CONTRACT.md:158-166 with the M-cap rule and its reason.
- **Green:** `rg maxHistoryAge` finds only the fog.
- **Stop if:** a recorded gate reads the age from a report.

## Verification
- Counterexamples: static scene for 70 frames; weights {1, 3} enumerated for five frames; a zero proposal in the history.
- Formal: geometric decay. With cap C and at least F fresh samples per frame, the share of the mass older than k frames is at most (C / (C + F))^k. Assumption: at least one fresh proposal per frame, which holds because rejected proposals count in M.
- Device (coordinator): RF24-1, RF24-2, API validation, images of the light-change scenes.

## Done when
Writer (L0, L1), exit code 0 for each:
1. `cmake --build build && ctest --test-dir build --output-on-failure`
2. `cmake --build build --target metal_syntax_check`
3. `./phosphor quality review --base <parent commit> --formal`: no new finding in the owned files.

Coordinator (L2, L3): RF24-1, RF24-2. New base recorded with the tool of ticket 07: sha of the parent and list of the changed captures (scenes with `--lighting restir`). Any other changed capture is a failure.

## Rollback
One commit. The struct sizes are unchanged, so no other buffer or test must be undone.

## Out of scope
- GI reservoirs: ticket 24a. Reset causes: tickets 45 and 45a.
- Memory of the reservoirs: ticket 95. Fog history: ticket 46.

## Cold-read answer key
- Files touched: those in `owns`.
- First red test: `rf.24.static_history_has_no_period`, because M falls at frame 16.
- Proof that the ticket is written: `ctest --test-dir build --output-on-failure`, and `rg maxHistoryAge src shaders` finds only the fog.
- Stops: biased enumeration; a stale sample that only the age rejected.
