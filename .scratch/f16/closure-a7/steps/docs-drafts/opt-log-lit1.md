## 2026-12-06 -- F16 tickets 14b and 19: LIT-1 statistics (report only, no threshold)

Final battery, attempt 6 (binary a2eb6287, sha256 6861463b): the row-18 evaluations `build/f16-final-a6/f16-check/a1/<key>/evaluation.json`
(`report_only` true, `void` false; metric `tools/f16_lit_compare.py`, relative error e per pixel inside the ROI = mask minus the band).

- `lit-features` (14b): p99 0.0904 %, max 0.2409 %, mean 0.0358 % (ROI 163 364 px of a 172 584 px mask, floor 0.0236, kept 0.9466).
- `lit-textured` (14b): p99 6.838 %, max 84.52 %, mean 0.3256 % (ROI 235 356 px of a 248 480 px mask, floor 0.0236, kept 0.9472).
- `cull-lit/normal-tex=1` (19): p99 0.0931 %, max 0.0954 %, mean 0.0377 %, mean L1 0.0327 %, mean L2 0.0339 %, L1/L2 symmetry 1.25e-05
  (ROI 103 416 px of a 105 656 px mask, floor 0.0372, kept 0.9788).

The three keys carry no threshold (ticket 14b / 19: statistics published, not gated); step `STEPS.14b-stats` / `STEPS.19-stats` reprint them from the
attempt's own evaluations, `STEPS.lit1-opt-log` checks that this entry exists.
