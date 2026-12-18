# 46b residue audit: working draft (orchestrator, 2026-12-02; final text goes to docs/F16_HANDOFF.md)

Evidence is collected per item of `.scratch/f16/issues/46-phase-closure.md:75-110` while battery attempt 2 runs.

## Item 7: thresholds
- `tools/f16_thresholds.json` (39 ids) written once, 333754a6 (2026-11-25), never changed since (`git log -- tools/f16_thresholds.json`).
- Decision 12 last changed 2026-11-19 (09163496), before the threshold file and before any F16 measurement.
- `tools/test_f16_check.py` test_thresholds_equal_the_literal_copy_of_decision_12 + control test_control_threshold_edit_is_detected:
  OK on CPU 2026-12-02 18:1x; also part of ctest (battery row 1 PASS).
- No gate fixed or changed after a measurement.

## Item 6: TODO / later / pending
- `rg TODO|FIXME|arrives with|until F1[67]` over src shaders tools docs/plans/F16.md: 4 hits, all in tools/testdata/xctrace/*.xml (trace
  data, not markers).
- `later` added by F16 (`git diff -U0 main...HEAD`): 61 lines, all temporal-order wording ("every later consumer", "later tickets bind"),
  battery/test prose or the two pending placeholders below; no deferred work.
- Battery pending items (tools/f16_battery/pending.json): P1, P5-P11 fired and resolved; P4a / P4b not fired = no ICB fallback applied,
  OVERFLOW_MODEL not scalar (conditions that did not occur: nothing to run). P3 and P2 had NOT fired although their condition (27b, 17
  merged) held: fixed by the orchestrator 2026-12-02: P3 66208649 (cost row 6 measured in row 24), P2 92fe164f (blend-fog clip activated;
  temporal row of gate_table becomes active; clips run in the targeted rerun).
- Registry (tools/f16_check.py load_registry at 92fe164f): active 418, support 153, retired 40, pending 3: `lit-grid-half/bg=1` (14a),
  `vc-unlit-blend/bg=1` (14b), `fog-pane@csm` (17): 04's ungated placeholders (gate None), whose owners registered the evaluated keys
  under other names (19's `lit-grid-half/bg=1@ovf-bg` / `vc-unlit-blend/bg=1@ovf-bg`, 17's `fog-pane@csm-fog`); no gate reads them.

## Item 3: spec (read-only reviewer, `.scratch/f16/battery/46b/item3-spec.md`; spot-checked by the orchestrator)
- 40 user stories: 39 covered (gate key with control, doctest, Python test or battery row), 1 unclear = story 32 (the handoff must
  name the declared limitations; the four D5 limitations of the 2026-12-02 delegated decisions are not support-table ids: name them
  in the handoff).
- Composition order: 12 clauses covered; no doctest pins the order of the F16 block in Engine::declareFrameGraph
  (src/app/engine.cpp:2545-2548: atmosphere -> addF16GlassPasses -> addF16ParticlePasses -> addF16TransparencyPasses -> reconstruction,
  verified) — it rests on code order and the colour-version chain; gates FOG-1 / OIT-1 / PAR-3 / reactive keys would catch a swap.
- Owner placeholders: all resolved (00-owner-batch / delegated decisions). Out of Scope: changed only by 057a3abb (2026-11-19, owner
  batch), untouched since. Stale citations in 46-phase-closure.md: capsule exclusion is spec.md:559-560 (not :545-546), the eleven
  approximations spec.md:532-553 (not :517-538). spec.md:5 status wording stale ("subject to the refinement rounds").

## Item 4: audit.md R01-R37, D01-D07 (reviewer, `.scratch/f16/battery/46b/item4-audit.md`)
- 36 CLOSED, 7 PARTIAL (all waiting for device rows: R02 row 17 + 43.f freeze; R05 row 20 + ROADMAP:458 edit (46b); R30 resolve module
  per ticket (item 5); R31 rows 25/26; R32 rows 11/19; R33 row 24 quiet window (W1-R2); D01 44A-FIXTURE row 21), 1 OPEN: D05 —
  SEQUENCING.md has no F16 entry and docs/plans/F16.md no dependency statement (F8, F12, F15 per dependencies.json:200-207): 46b TODO.
- D04 closed: shaders/subsurface_walk.metal:31-37 unchanged since 06750122. MetalFX denoised refused at src/core/launch_options_f16.cpp:209.
- Owner A-K: every recorded answer matches the code (21 OUT, no code; 28, 29, 44a/b/c merged); K2-K4 outcomes are device results.
- TODO 46b: rewrite stale status lines: "ready" although merged: 10, 11, 12, 13b, 14a, 14b, 15a, 15b, 16, 17, 18a, 18b, 19, 20a, 20b,
  22, 24, 25b, 26, 26b, 27, 27b, 28, 29, 33b, 35a, 35b, 38c, 39, 40, 41, 43, 44a, 44b, 45; stale runner-brief text: 42, 32, 34, 38b1,
  38b2, 33a; 44c "gate boxes not yet reconciled". ROADMAP:458 (F8.7 motion-quality suite) edit.

## Items 1, 2, 8 (reviewer, `.scratch/f16/battery/46b/item1-2-8.md`)
- Item 1 (ROADMAP F16.1-F16.4, 18 phrases): 16 covered, 2 declared (radiance cache read as DDGI field, owner E7; F16.5 candidate).
- Item 2 (plan words; current plan + old per-task words of 0c801de8): 54 covered, 4 declared exclusions (capsule collision, thick curved
  glass vs ground truth, particles outside TLAS/shadows, MetalFX temporal denoised), 3 PARTIAL:
  (a) GRAZING ANGLE glass case: old plan 0c801de8:docs/plans/F16.md:60 "Vetro piano/spesso, sfondo mancante e grazing angle"; writer
      finding F-m18..21 disposition says "grazing-angle case added to ticket 27 rigs" — NOT done (orchestrator verified: no grazing
      rig or key in src/testbench/transparency_validation.cpp, tools/f16_keys/27*.py, tickets 27/27b; rigs at yaw +25/-35, 27b ~68 deg).
  (b) glass "no illegal feedback": structural only (separate transients, Fragment reads, tests/test_raster_transport.cpp G1, validation
      row 22), no gate / negative control.
  (c) decals "no target sampling while written": no keyed check or control.
- Item 8: 17 covered, 2 partial (no f16_keys key asserts the F16 support ids in a real run's report except route-support — the rest is
  doctest-level; `attached_decal_local_transform_change_not_a_history_revision` waits for ticket 42's clip outcome in row 20), 1 = the
  handoff text itself (not written yet). All 79 per-id rows covered by builder doctests.
- Controls of class "manual" to review by hand: 09b1.d3, the pause-kills control, 12.c2, 09b1.e2.
- Stale anchors in 46-phase-closure.md: docs/plans/F16.md:43-81 (old text now in 0c801de8), spec.md:517-538 -> 532-553, :545-546 -> 559-560.

## Item 5: tickets (reviewer, `.scratch/f16/battery/46b/item5-tickets.md`; gate carriers matched by a token heuristic)
- Stale status lines: as item 4 plus 19 (says 19b being written; 19b, 19c merged) and stale details in 09b, 13a, 25. 01a, 02, 44c
  "gate boxes not yet reconciled" (still true). 20 of 425 gate boxes ticked: boxes are ticked in 46b from the battery record.
- No gate without a manifest carrier at group level. Weak / superseded carriers to state in the handoff: 04 G13 and the red-mode runs
  of 05, 10, 33a G5 (superseded by the green row 18 run, no red control step); 25b G5/G6 indirect via RAS-2 keys; 01a G1 (no base vs
  base2 A/A step); 44c G2/G3 no reading step; 44a G2/G4 to verify inside 44A-FIXTURE; 43 G8 manual. Shader validation API-layer only
  on the RT rigs of 34b, 35a, 37, 38b1, 38b2, 38c, 39, 40, 41, 42b (F15 rule). Manual local-patch controls: 09a, 09b1, 10, 12b, 13b,
  26, 27, 27a1, 27b, 28, 29, 31c, 32, 33b, 34, 39, 40, 42, 43, 44a.
- No ticket fallback fired; K1 = B3 exclusion (21 OUT); K2 (42) waits for the clip; K4 (11) not taken; 01a quiet-window attempts VOID
  so far (W1-R2, W3-R10): row 24 decides.
- Proposed additions still open (report as open, owner-unconfirmed): 04, 05 (moot), 24 x2, 30, 33b, 34, 38b1, 38c, 40, 41, 42 x2,
  43 x2, 44a, 45 x4, 46 x2; 21's moot.
- D05 written (uncommitted, commit with docs/F16_HANDOFF.md because SEQUENCING links it): docs/plans/SEQUENCING.md current-path rows + F16 deps sentence; docs/plans/F16.md Dipendenze bullet.
- Grazing case: merged 4628b342 + 2a9655fa (writer, CPU tests OK, C++ unbuilt): /grazing=1 yaw 70.6 deg -> 79.96 deg incidence; key ras-thin-smooth/grazing=1@report (report-only, invariants). Build + device run in the targeted reruns (row 18 key).
