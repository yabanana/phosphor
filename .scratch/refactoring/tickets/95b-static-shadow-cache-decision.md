```json plan-ticket
{
 "id": "95b",
 "title": "Static shadow cache: measure once, then remove it or keep it for a reason",
 "epic": "R6",
 "kind": "spike",
 "roadmap": [],
 "blocked_by": [],
 "needs": ["owner","gpu-window","quiet-window"],
 "decisions": ["D13"],
 "lane": "lighting",
 "owns": ["docs/opt-log.md"],
 "shares": ["docs/opt-log.md"],
 "anchors": [
  {"file":"src/platform/metal/shadow_passes.cpp","find":"g.addPass(\"Current stale static regions \"+suffix,PassType::Raster,","why":"the static pass, recorded even when no tile is stale"},
  {"file":"src/platform/metal/shadow_passes.cpp","find":"g.addPass(\"Compose nearest shadow depth \"+suffix,PassType::Raster,","why":"sixth pass of each cascade"},
  {"file":"src/renderer/shadow_settings.h","find":"u32 contactSteps = 16, cacheCapacity = 256, cacheUpdateBudget = 8;","why":"256 tiles at 8 per frame: 32 frames to fill"}
 ],
 "tests": [],
 "gates": [
  {"id":"RF95b-1","level":"L3","metric":"GPU time of all sun-shadow passes, median of three runs per variant, static scene after 64 warm-up frames","threshold":"open:adopt the cache only if its median is below the no-cache median by more than the spread of three no-cache runs","control":"the known-cost pass of --debug-gpu-cost: must be detected at the size of the claimed gain"},
  {"id":"RF95b-2","level":"L2","metric":"pixels that differ between cache off and cache on in the measured scenes","threshold":"0","control":"--debug-lighting-corrupt cache: must differ"}
 ],
 "state": "draft"
}
```

## Classification
L08-09 · S3 · P2 · decision by measurement (D13). Certainty: the submission counts are deduced from the source; the time effect is not known.

## Objective
The project knows whether the static shadow cache saves GPU time, and records one decision.

## Evidence
- The cache is off by default and requires `--shadows csm`.
- With the cache each cascade records 6 passes instead of 1 (`src/platform/metal/shadow_passes.cpp:536-604`): initialize, static depth, dynamic depth, publish, validate, compose. Total 24 against 4.
- `drawCascade` (:498-535) submits every caster bucket for the static class and again for the dynamic class, without an exit when no tile is stale. Casters of the wrong class or of clean tiles are rejected in the shader (`shaders/shadow_cache.metal:49-53`, and per fragment at :103).
- So with all tiles valid, the vertex or mesh work is submitted twice, and only fragments are saved.
- The tile key contains the whole cascade (:331): a camera that moves the cascade by one texel makes all tiles stale. The refill takes 32 frames (256 tiles, 8 per frame).
- F10-CONTRACT.md:184-190 and :217 leave the benefit unproven.
- Size: `shaders/shadow_cache.metal` has 214 lines; the host has 23 lines that name the cache plus the graph and planning functions; the pipeline script names it in 11 lines.

## Contracts
- The experiment changes no default and no product file on the main branch. The variant code lives on a throwaway branch.
- The result is recorded even if it is negative (rule of `docs/opt-log.md`).
- One GPU process at a time, saturated clocks, quiet machine, same binary configuration.

## Solution
Compare three variants on the same frames:
- V0: `--shadow-cache off` (reference);
- V1: `--shadow-cache on` as it is;
- V2: V1 plus an early exit on the CPU: if `updateMask` and the fallback mask of a cascade are empty, the static pass draws nothing (about 5 lines, throwaway).

Decision rule, fixed before the run: if neither V1 nor V2 beats V0 by more than the spread in at least one real scene, the recommendation is to remove the cache (D13 = B). If only V2 wins, recommend option A with V2 as the new code. The owner decides.

Rejected: improve the cache first and measure later. It would add code to a feature without a proven benefit.

## Removable
If removed: `shaders/shadow_cache.metal` (214 lines), six pass types, 256 tile records and 4 maps per view, six pipelines, one option, two copies of the alpha coverage rule (ticket 81).

## Callers, dependencies, risks
- The removal is not part of this ticket: it needs its own ticket after the decision, with the list of tools that pass `--shadow-cache` (search in `tools/` and `tests/`).
- DVFS: compare only with `--no-vsync --gpu-timing-serial`.
- A scene without static casters favours V0; a scene with a fixed camera favours V1. Both must be in the set.
- If the owner gives no decision, the cache stays optional and unchanged.

## Metrics
| Quantity | V0 | V1 |
|---|---|---|
| Passes for 4 cascades | 4 | 24 |
| Submissions of each caster bucket per cascade | 1 | 2 |
| Frames to refill after a cascade shift | 0 | 32 |

GPU times: to be measured. None is available today.

## Steps
### Step 1 — Prepare the command lines
- **Do:** write the matrix: scenes `cache-stress` (static camera), the same with a moving caster, a real scene with a moving camera; three variants; three runs each. Check that the scenes have static and dynamic casters (report fields of the shadow state).
- **Green:** every line is accepted by the option parser and names the same frame range.
- **Stop if:** a scene has no static caster: replace it.

### Step 2 — Measure
- **Do:** coordinator, quiet window: run V0, V1, V2 in rotating order with per-pass timing; run RF95b-2 once per scene.
- **Green:** the control pass is detected and the spread of V0 is recorded.
- **Stop if:** the spread of V0 is larger than the difference: report "no measurable benefit", do not repeat until it looks better.

### Step 3 — Record and ask
- **Do:** add one entry to `docs/opt-log.md` with raw medians, spread, scenes, revision and the recommendation; ask the owner for D13.
- **Green:** the entry lets another person repeat the run.
- **Stop if:** the owner does not answer: leave the option as it is.

## Verification
- Counterexample to look for: a static camera and a scene with heavy alpha-tested fragments, the best case for the cache.
- Negative control for time: a known-cost pass. Negative control for correctness: the corrupted cache.
- Formal: not applicable; the question is a measured cost.

## Done when
- `docs/opt-log.md` contains the entry with the 27 runs, the 9 medians, the spread and the commit.
- RF95b-1 and RF95b-2 have a recorded result, positive or negative.
- D13 has an answer from the owner, or the entry says that the default stays.

## Rollback
Nothing to roll back in the product. Delete the throwaway branch.

## Out of scope
- Removal or repair of the cache: follow-up of this ticket after D13.
- `ShadowStaticCache`, the unused CPU twin: ticket 56. Shared coverage rule: ticket 81. Passes with shadows off: ticket 95a.

## Cold-read answer key
- File touched: `docs/opt-log.md`.
- First check: V0 against V0, to know the spread before any comparison.
- The spike is complete when the entry exists, even with a negative result.
- Stops: no static casters in a scene; difference below the spread.
