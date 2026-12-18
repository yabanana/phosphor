# Review of draft briefs 35b / 35b1 (2026-11-28) — orchestrator decisions

All 14 review findings applied by the applier (drafts committed with placeholders and 17-dependent `__[LN]35B_` sentinels).

PENDING DECISION FOR LAUNCH (not yet applied to the draft): finding 12 is DROPPED. Revert the applier's change that moves `particleDepth_ = nullptr;` between 33b P4's counter statement and the early return, the fourth item-13 line for `tests/test_particle_raster.cpp:1213`, its `allow_test_change` entry, the 35B-DELETED-LINES expectation (back to 2 deleted lines in `test_particle_raster.cpp`), the item-14 P3 order/canary change and the step 1/2 note that 33b P4 is red. Reason: the stale pointer is never read (draws are encoded only in frames where `bindParticleFrame` set it); changing 33b's pinned test for a cosmetic reset is not worth it. Record it as a ledger note.

Launch order: after 17 merges (re-type sentinels and `@@` lines per the checklist); 35b1 after 35b and 17b.

## Launch corrections found by the 26b review (2026-12-01)
- 35b1 registers `particles`, `particles-seeds-0`, `particles-seeds-1` clip groups but lacks `tools/test_f16_clip_check.py` line 72: add it to `allow`, add `allow_test_change` {file tools/test_f16_clip_check.py, lines 72, reason: 04's registry assertion lists the registered clip groups}, add `':!tools/test_f16_clip_check.py'` to 35B1-TOOLS-ONLY's exclusion list (cmd and control); new line 72 = the base list + the 3 particles names (with 26b's 11 `glass*` names if 26b merged first), comment naming 42b, 20b1, 26b (if merged) and 35b1.
- 35b1 item 5 must insert its clip section right BEFORE 42b's header `# --- clip group decal (F16 ticket 42, runner side: brief 42b) ---` (after 26b's glass section if merged), followed by two blank lines: 20b1's and 42b's Section tests (`tools/test_f16_clip_blend.py:466`, `tools/test_f16_clip_decal.py:720`) assert 42b's registration is the last line before `if __name__`.
