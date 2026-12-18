# Review of draft briefs 16 / 16b (2026-11-27, Opus, independent) — apply AFTER 15a merges (16) and after 25b merges (16b count)

Reviewer probes: scratchpad/review16-a, -b, -c. ORCHESTRATOR DECISIONS (binding for the applier):

R13 DECISION: keep the runtime uniform branch (ticket: no new pipeline descriptor, no archive change); GI-off identity stays a device
acceptance; run GI-off lit-grid-alpha1 early in the final battery (before 15b / 17 stack more runtime branches).
F1 (16b BLOCKER): re-anchor the runner doctest count on the tip at application time (12b merged: 86 at :793; 25b being written goes
86 -> 114 and inserts after :779 — 16b re-types to <count at its base> + 11 at the then-current line, insertion after the last bench
line, allow_test_change = the single count line); line count; step 0 / stop rule; comment tail extended after the last clause.
F2: forced-Apple9 grid is 16x8x16 with 32 rays (gi_passes.cpp:57 caps rays, :59 --gi-grid override wins); fix 16 R17, 16b RB9 / "What
you cannot check"; RB6: on the forced pair only --frames can fix a noisy reference.
F3: orchestrator procedure (5) (ICB texture slots 1-2 through executeCommandsInBuffer) runs first with MTL_DEBUG_LAYER=1
MTL_SHADER_VALIDATION=1 (failure may be a validation error / GPU fault, not a pixel diff); note LIT-3 meshlet runs never encode the
indexed draw unless indexedOverflowAllowed_ or S7.
F4: cite 15a amendment A1 (10 P4 needle now encodeComposite(ctx);},reads);); drop the claim that 10's P4 needs a single reads);.
F5: G2: assert the queue barrier at the Transparency position lists s.states / s.irradiance / s.moments in Barrier::resources
(render_graph.h:428); control: none listed. (The hasQueueBarrier Dispatch->Fragment "includes" check cannot catch a regression.)
F6: add F16 22c* to the stop list, hard constraint (5) and step 3's filter; add F16 18a* to step 3.
F7 (16b): RB6 — --lighting-seed reaches only the sun-cone sample (gi_common.h:191-192 via ddgi.metal:44); probe ray directions are
seed-independent (giProbeDirection, gi_common.h:33-38): the seed-1 / seed-2 rule measures sun-cone noise only; frame-indexed ray noise
cancels in LIT-3; ledger note.
F8 (16b): tests += f16_keys_12_python, f16_keys_18a_python, f16_keys_18b_python (re-derive consumers at application time).
F9: H4 comment "fifth translation unit" (.cpp, _lit, _particles, _rt, _gi).
Also at application time: re-anchor 16 on 15a's MERGED code (its bindSunRaySlots, RT twins, H-blocks) and on 15b if 15b merges first
(15b adds a CSM twin module — 16's GI block must then go into every lit body incl. the CSM twins; 15b review pending).

Clean per reviewer: departures R3/R6/R10/R12; RB2-RB10; bindings and metal-cpp citations; producers and ordering; cross-frame hazards;
texture() bounds; GI modes; Apple9; lifetime; identity; pins vs the four identical edits; probe compile; P1-P4 / G1 / G2 typed values;
RB5 masks 3076 / 1680 / 1680, roi 3032 / 1534 / 1534; launcher; validator; gate controls; Common rules.

ADDENDUM 2026-11-27 (after the 15b review): TRIO RULE applies to 16 — merge order 15a -> 15b -> 16; 16 re-anchors on 15b (CSM module added to S4, 16-SHADER-FILES, 16-INCLUDERS (four includers), 16-BASE-AIR, 16 P1; GI block in both CSM bodies); 16 P2 pins sibling statements in order, never by adjacency to bindSunRaySlots / prepareSunRay (see 15b-brief-review-2026-11-27.md).
