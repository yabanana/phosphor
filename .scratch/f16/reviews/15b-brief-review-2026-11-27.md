# Review of draft briefs 15b / 15b1 (2026-11-27, Opus, independent) — apply AFTER 15a merges

Reviewer probes: scratchpad/rev15b-2..4. ORCHESTRATOR DECISIONS (binding for the applier):

TRIO RULE (15a / 15b / 16, also 17 / 19 / 26 that touch lit bodies):
 (a) the sun-visibility source is a per-run pipeline pair (lit / RT / CSM), selected in requestLit / prewarmLit — 15b KEEPS its separate
     CSM module and CSM pair (R2), ledgered as a choice against the ticket's "no new entry point, no new pipeline descriptor" (reasons:
     anchor collision with 15a's edit, modes exclusive per run, CSM never runs with GI since --gi requires --rt on; costs: archive
     descriptors vs decision 13's +8 % row and W10-R5, six bodies kept in step by the P1 pins, memory F3); record R2 as an Orchestrator
     note in ticket 15b at its brief commit;
 (b) orthogonal terms (16 GI, 17 fog) are runtime flags inserted identically into EVERY body: lit, lit_vc, rt, rt_vc, csm, csm_vc;
 (c) sibling host statements are pinned in order, never by adjacency to 15a's statements (15b P4 and 16 P2: separate inOrderOnce needles
     e.g. {"bindSunRaySlots(rasterTable_,false);", "bindSunCsmSlots(rasterTable_);", "enc->setRenderPipelineState(lit);"}, the indexed
     twin, prepareSunRay / prepareSunCsm, declareSunRayReads / declareSunCsmReads, the lane's params.sunRay / params.sunCsm);
 (d) merge order 15a -> 15b -> 16; 16 re-anchors on 15b (adds the CSM module to its S4, 16-SHADER-FILES, 16-INCLUDERS (four includers),
     16-BASE-AIR and 16 P1; its GI block goes into both CSM bodies).
F1 (15b1 HIGH): tools/test_f16_keys_15a.py lines: B4 :93 and :95-98; step 0 `sed -n 93p`, `sed -n 95,98p`; allow_test_change "93-98";
   re-anchor the count line at application time (86 at :793 now; 25b being written goes to 114 — 15b1 re-types to its base's count + its keys).
F3 (memory): bound = min(4 x res^2 x 4 B, frame-sized transients live in the extension window); battery item (4) records
   graph.heap_bytes (bench_report.cpp:308) against pre-15b and judges it against decision 13's "Transparency pass present, negligible
   coverage <= 20 MiB" row (13-budgets.md:39); ledger as a decision-13 risk; alternatives recorded (opaque mask invalid; pane crop changes
   lookups; per-cascade declaration only as an OPT candidate if the budget breaks).
F4 (ICB): procedure (2) also runs with --validate (MTL_DEBUG_LAYER / shader validation); PRE-FIXED fallback, applied by the orchestrator
   if the device shows argument-table textures not visible to ICB-executed draws: under sunCsm() pair.indexed = 14a's
   transparencyLitIndexedDesc (overflow / indexed fragments unshadowed; declared support id; ledger; mesh draw unchanged) — write the
   exact fallback edit text in the orchestrator procedure (not applied now); ticket 19's OVF-1 @csm expectation follows it.
F5: regenerate H3's first-hunk context from 15a's MERGED code (declareSunRayReads after 33b's particleDrawnRef_ line); cite 15a A1 as the
   reason 10 P4 survives declareSunCsmReads(reads); (needle encodeComposite(ctx);},reads);); drop the "all green on replica" claim or redo
   it with REQUIRE semantics.
F6: 15b1 Test rules bullet = 15a / 33b1 form.
F7: R2 reasoning: (a) identity-by-construction stops once 16 merges; real reasons (b), (c) + archive growth noted (see trio rule).
F8: restore 15a's Stop clause about hunk context lines; fix H2 comment ("never together with setSunRaySource" false: --rt off --shadows csm
   calls setSunRaySource(nullptr) then setSunCsm(true)); transparencyLitCsmDesc prefix guard (rfind(kLitFragment,0)!=0 -> logic_error)
   or accept as 15a's pattern (choose and say); R7 cites its departure from 15a.md:1950's interface note (as 16's R3 does).
Clean per reviewer: validator; P1 / P2 / P4 pins on live files; 15a composition (P6 needles); lane pins; graph barrier reasoning;
parameter word; selection rules; gate controls; red step; 15b1 numbers (splits, blend start, corners, controls, count 86 -> 93).
