# Review of draft briefs 35b / 35b1 (2026-11-28) — orchestrator decisions

All 14 review findings applied by the applier (drafts committed with placeholders and 17-dependent `__[LN]35B_` sentinels).

PENDING DECISION FOR LAUNCH (not yet applied to the draft): finding 12 is DROPPED. Revert the applier's change that moves `particleDepth_ = nullptr;` between 33b P4's counter statement and the early return, the fourth item-13 line for `tests/test_particle_raster.cpp:1213`, its `allow_test_change` entry, the 35B-DELETED-LINES expectation (back to 2 deleted lines in `test_particle_raster.cpp`), the item-14 P3 order/canary change and the step 1/2 note that 33b P4 is red. Reason: the stale pointer is never read (draws are encoded only in frames where `bindParticleFrame` set it); changing 33b's pinned test for a cosmetic reset is not worth it. Record it as a ledger note.

Launch order: after 17 merges (re-type sentinels and `@@` lines per the checklist); 35b1 after 35b and 17b.
