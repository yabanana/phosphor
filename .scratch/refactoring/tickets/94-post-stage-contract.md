```json plan-ticket
{
 "id": "94",
 "title": "Post chain: the host enforces the stage contract and exposure is applied in one place",
 "epic": "R5",
 "kind": "contract",
 "roadmap": [],
 "blocked_by": [],
 "needs": ["owner","gpu-window"],
 "decisions": ["D01","D23"],
 "lane": "post",
 "owns": ["src/platform/metal/post_f17_chain.h","src/platform/metal/post_f17_chain.cpp","src/platform/metal/post_f17_fixture.cpp","src/renderer/post/post_chain_rules.h","shaders/visibility_resolve.metal","tests/f17/test_post_chain_rules.cpp","tests/f17/test_post_stage_stub_sites.cpp"],
 "shares": ["src/renderer/post/post_chain_rules.h","shaders/visibility_resolve.metal"],
 "anchors": [
  {"file":"src/platform/metal/post_f17_chain.h","find":"// B2 presence: addToGraph only after present() was true;","why":"a rule that is only a comment today"},
  {"file":"src/platform/metal/post_f17_chain.h","find":"PostFixtureOutputs *fixtureOut = nullptr;","why":"the field used by one call out of five"},
  {"file":"src/platform/metal/post_f17_chain.cpp","find":"F17 chain: a stage returned an invalid texture","why":"the only check on a stage output"},
  {"file":"src/renderer/post/post_chain_rules.h","find":"if (!postChainRequested(r)) return PostChainPlan{};","why":"the switch between the two exposure paths"},
  {"file":"shaders/visibility_resolve.metal","find":"return half4(0.02h, 0.025h, 0.035h, 1.0h);","why":"the constant that replaces the declared background"},
  {"file":"tests/f17/test_post_chain_rules.cpp","find":"F17 06: every effect off gives the inactive plan","why":"the expectation that D23 option B changes"}
 ],
 "tests": [
  {"id":"rf.94.wrong-format-is-refused","level":"L1","mutant":"compare only width and height: an RGBA32Float output of the right size is accepted"},
  {"id":"rf.94.corruption-reaches-its-owner-only","level":"L1","mutant":"return the name for every stage: the bloom stage receives coc-sign"},
  {"id":"rf.94.reconstruction-does-not-change-the-plan","level":"L1","mutant":"keep reconstruction as a compared field: two equal plans differ and the version grows"},
  {"id":"rf.94.empty-chain-pre-exposes","level":"L1","mutant":"keep the early return for a request without effects: the plan is inactive"}
 ],
 "gates": [
  {"id":"RF94-1","level":"L3","metric":"display image with no effect, before and after step 5, SDR and EDR, native and temporal","threshold":"open:the rounding error declared by the owner for D23","control":"--debug-post-corrupt identity-offset, which adds 1/255 before the display pass, must fail"},
  {"id":"RF94-2","level":"L3","metric":"GPU time of the display passes with no effect, paired runs, saturated clocks","threshold":"open:the F17 chain budget","control":"base against base must show no difference"},
  {"id":"RF94-3","level":"L3","metric":"sky pixels with reflections on and post off, against the declared environment radiance","threshold":"open:half-float rounding of the target","control":"the parent revision shows 0.02, 0.025, 0.035 whatever the environment"}
 ],
 "state": "draft"
}
```

## Classification
- Steps 1-3: L14-09 · S3 · P2 · contract made explicit, same image. Step 4: L09-07 · S3 · P2 · behaviour-preserving, fewer graph rebuilds.
- Step 5: L09-07 and D23 · S3 · P2 · contract change. Step 6: L06-10 · S4 · P3 · bugfix.
- Certainty: read from the source. `PostChain` has no caller in `src/app` at this revision: the area is under development, not broken.

## Objective
A post stage that breaks the contract is stopped by the host, and exposure is applied once, before the chain.

## Evidence
- Eleven rules live in comments (`src/platform/metal/post_f17_chain.h:53-63`). The host checks only that a returned texture is valid (`post_f17_chain.cpp:153`), not the format and size of B2.
- `io.corrupt` carries any name to every stage (`post_f17_chain.cpp:123`); B8 asks each author to ignore foreign names. The owner of each name is already in a table (`src/renderer/f17_names.h:172-196`).
- `fixtureOut` is non-null in one call out of five (`post_f17_chain.h:50`, `.cpp:131-133`).
- `reconstruction` is "recorded for the report only" (`src/renderer/post/post_chain_rules.h:51`) yet it is compared: a change of value alone bumps the version and rebuilds the graph (`post_f17_chain.cpp:75-76`). `fusedDisplay` (`:90`) is read only by tests.
- Two exposure paths: the chain multiplies first (`shaders/post_chain.metal`), the display pass multiplies when the chain is off (`src/platform/metal/post_processor.cpp:582-598`).
- `visibility_present_fs` returns a constant for pixels without geometry (`shaders/visibility_resolve.metal:427-428`), although the engine sets the declared environment (`src/app/engine.cpp:1960`) and the resolve writes it (`:60`, `:399`). Visible with reflections on and post off (`engine.cpp:2759-2760`).

## Contracts
- Stage order, pass names, capture ids, parameter blocks and option names do not change.
- With an effect on, no step changes the image. With no effect, only step 5 does, within RF94-1. With reflections off the present background stays 0.02, 0.025, 0.035: the same values are the default of `background_` (`src/platform/metal/visibility_renderer.h:225`). Rules that code cannot check stay as comments: B4, B6, B7.

## Solution
- `postStageOutputMatches(desc, plan)` compares format, width and height; the host throws an error that names the stage.
- `postCorruptionFor(stage, name)` returns the name only to its owner. Names without a stage (grain, identity) reach none.
- The fixture gets its own small interface that returns colour, depth, motion and unit exposure together.
- `reconstruction` and `fusedDisplay` leave the plan.
- **D23 option B:** when `--post` is on, the pre-exposure pass always runs and an empty stage list is the normal case. The display pass then always reads the unit exposure. The present shader returns `p.background`.

Rejected:
- **D23 option A**, two paths: no extra pass without effects, but every later change to exposure must be made and verified twice.
- Tone mapping the present background: it changes every image without reflections.

## Removable
- Two plan fields, one `PostStageIO` field, the redundant store at `post_f17_chain.cpp:83`, rules B2, B8 and B11 as author duties, one of two exposure paths.

## Callers, dependencies, risks
- D01: start only when the F17 tickets that own these files are integrated. The real stages then exist; re-read every anchor.
- F17 has gates that require **no** F17 pass when every effect is off. Step 5 contradicts them on purpose: it needs D23 and **starts only after the F17 gates are closed**. Steps 1-4 and 6 do not wait for that.
- Step 5 costs one full-screen pass and stores the default image in half precision before tone mapping. If RF94-1 or RF94-2 fails, drop step 5 and keep the others. `tests/f17/test_post_stage_stub_sites.cpp:55` counts the text of `fixtureOut` and must change with step 3.

## Metrics
- Rules enforced by the host, of B2, B8 and B11: 0 today, target 3. Plan fields that do not affect the graph: 2 today, target 0.
- Places that apply exposure: 2 today, target 1 (step 5 makes the second a multiplication by 1; its removal has no ticket yet).

## Steps
### Step 1 — Output format and size
- **Do:** add the predicate as a stub returning true, with its test; implement it and call it after each stage.
- **Red:** `rf.94.wrong-format-is-refused` reports true for an RGBA32Float output.
- **Green:** the test passes for wrong format, width and height, and for a correct output.
- **Stop if:** a real stage returns another format on purpose.
### Step 2 — Corruption names
- **Do:** add the filter as a stub returning the name, with its test over all 23 names, the 4 stages and the fixture; implement it with the existing table.
- **Red:** `rf.94.corruption-reaches-its-owner-only` reports `coc-sign` at the bloom stage.
- **Green:** each name reaches its owner or nobody.
- **Stop if:** one name must act in two stages.
### Step 3 — Fixture interface
- **Do:** give the fixture its own interface and remove `fixtureOut`.
- **Green:** CPU tests and syntax check pass, with the site test updated.
- **Stop if:** another stage writes `fixtureOut`.
### Step 4 — Plan holds only decisions
- **Do:** remove the two fields; the report reads the reconstruction from the frame data.
- **Red:** `rf.94.reconstruction-does-not-change-the-plan` reports two different plans.
- **Green:** the plans are equal.
- **Stop if:** a stage reads either field.
### Step 5 — One exposure path (D23 option B)
- **Do:** only after the F17 gates are closed, make the plan active whenever the pre-exposure pipeline is ready; update the inactive-plan expectation.
- **Red:** `rf.94.empty-chain-pre-exposes` reports an inactive plan.
- **Green:** active, with zero stages.
- **Stop if:** an F17 gate is still open, D23 is not answered with B, or RF94-1 fails.
### Step 6 — Declared background without post
- **Do:** return `half4(half3(p.background), 1)` in the present shader.
- **Red:** no CPU test can run this shader; the control of RF94-3 is the failing case.
- **Green:** the shader library compiles; RF94-3 passes.
- **Stop if:** the image with reflections off changes.

## Verification
- CPU: the four tests and the F17 rule tests. The name × stage table is covered exhaustively. Device, for the coordinator: RF94-1 to RF94-3, API validation clean.

## Done when
- `cmake -S . -B build/cpu -G Ninja && cmake --build build/cpu --target phosphor_tests` exits 0, then `build/cpu/tests/phosphor_tests -tc="rf.94.*"` reports 4 passed.
- `cmake --build build/cpu --target metal_syntax_check` exits 0 (Linux; on macOS build the `phosphor` target instead, which also compiles the shaders).
- Coordinator only: the three gates recorded with their controls. Steps 1-4 leave the case list of ticket 07 identical to the parent revision. Steps 5 and 6 change images: new baseline recorded, sha of the parent, list of the changed captures.

## Rollback
One commit per step. Step 5 reverts alone.

## Out of scope
- Removing the exposure multiply from `shaders/post.metal` and `post_processor.cpp` once step 5 holds: no ticket until RF94-1 has passed. One activity predicate instead of three (`post_chain_rules.h:71-75`, `post_settings.h:135-139`, `launch_options_f17.h:370-375`): the headers include each other in the wrong direction. Ticket 77 moves the options. A fixture that is requested but not ready falls back to pre-exposure without a warning (`post_chain_rules.h:81-82`): no ticket.

## Cold-read answer key
- Files touched: the seven in `owns`.
- First red test: `rf.94.wrong-format-is-refused` fails because the stub accepts everything.
- Command that proves the ticket is written: `build/cpu/tests/phosphor_tests -tc="rf.94.*"`.
- Stops: another format on purpose; a shared corruption name; D23 not B; the default image changes.
