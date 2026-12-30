# Round 2 — resolution note of the lane `motion-blur` (epic F17.3)

Tickets in scope: 30, 31, 32, 33, 34, 35, 35b, 36, 37, 38, 38b. Written on 2026-12-18 in the worktree `plan-f17`. Nothing
was built or run except the linter and `python3 -I` with the standard library (a float64 model of the amended stage, the
row model of the pane band, the segment simulation, arithmetic). The answer per finding is the section `## Resolution`
appended to `reviews/30-r2.md` … `reviews/38b-r2.md`.

## 1. Counts

| severity | findings | fixed | rejected |
|---|---|---|---|
| blocker | 2 (36 B1, 38 B1) | 2 | 0 |
| major | 1 (37 M1) | 1 | 0 |
| minor | 6 (35 m1, 37 m1, 37 m2, 38b m1, 38b m2, 38b m3) | 6 | 0 |
| `not closed` round-1 lines | 1 (36 m2) | 1 (by 36 B1) | 0 |

Decision-changes rows, all applied: D09 (30, 32, 33, 34, 38, 38b; consequences also in 35 and 37); D01/D02/D10 (34, prose).
Requests received and applied: engine-harness:3 (38 step 3 stop), engine-harness:2 (34, optional wording), engine-harness:4
(35b, 36, optional wording).

What D09 as amended changed, in one place:
- 32/30: `R` is the half-spread; `V = q·max(0.5, min(|q|, R))/(|q| + 1e-5)` ([R123] p. 4, [R124] §5); weights of [R122]
  slides 62–64 with a required near plane (`chain.nearPlane` in 34); early return at `|v_N|/2 <= 0.5 + 1e-5`
  ([R123] Listing 1); `MOTION_BLUR_DEPTH_SCALE` = 1 per metre declared. Every literal recomputed (commands in the tickets).
- Found while recomputing: the first-draft export scene of 30 had ambiguous tile maxima (the export would have exited 1);
  new scene R = 1.7, distances `1 + 0.3x (+0.5 for x >= 4)` m, near 0.05.
- Found while recomputing: the floor makes static geometry carry a whole vector just below 1 px on the device (float noise of
  `Motion pixels` raised to a 0.5 px half-spread). 37 therefore separates `nonzero` (exact, gate-0 gates) from `moving`
  (length > 1 + 2^-10), counts coverage on B > 1 + 2^-10, and MBL-4 (a) became "occluder pixels outside their 5 × 5 input
  hull" with the occluder 0.55 m in front of every mover: the footprint term `+ 1` of [R122]'s spread comparison changes an
  occluder's edge pixel legitimately, so the bit comparison of the first draft would fail a correct stage.
- 36/37/38 (blockers): pane re-placed between pickets 6 and 8 (centre −1.0625, half width 0.385); declared 1 − 2.99/7.75;
  own model: correct 0.6101 … 0.6148, control 0.8039 … 0.8050.

## 2. Requests to other lanes and to the contracts

1. **Decisions (planner), D09 — from the rule "a constant no source fixes is a declared design choice with the decision that
   declares it" (reviser-r2), applied in ticket 32.** Append to the 2026-12-17 amendment of D09: "`MOTION_BLUR_DEPTH_SCALE` =
   1 per metre (the depth weights move from (0.5, 0.5) to (1, 0) over 0.5 m) is a declared design choice: [R122] prints no
   value for its scale (research M17) and [R134]'s `depthComparisonExtent` default 1.0 (M18) is not mapped to it. The sample
   pattern (one jittered sample per stratum over ±v_N/2, no tap set apart for the centre) is also a declared design choice."
   Tickets 30 and 32 already cite "declared design choice of D09"; without this line the citation has no text in D09.
2. No change needed in 03a, 03b, 04 or 06: their radius wording (half-spread, clamp 2R, tile R) and `GPUPostChainParams::nearPlane`
   (metres, 0.05) already match what tickets 32 and 34 use. Ticket 20 (DoF lane) applied its D09 prose row itself.
3. Optional, tickets 09d and 09e (accumulation lane), from 37-r2 m1: the segment-check tolerance stays 0.5 px; the simulated
   footprint bias is −0.398 … +0.208 px, leaving 0.10 px. If the owner of 09d wants more room, change "tolerance 0.5 pixel at
   720 rows (`0.5 · height/720`)" to "1.0 pixel at 720 rows (`1.0 · height/720`)" in 09d line ~149 and 09e line ~245, and
   ticket 37 follows (`SEGMENT_TOLERANCE_PX`); the wrong references the check exists for are 15 px or more off.

## 3. Still open, and what closes it

- Thresholds of MBL-1 … MBL-4, MBL-7, MBL-8 stay `open:` until ticket 38 step 1 runs the rehearsals (CPU) with the amended
  model; the numbers quoted in 36/37/38 are my planning model, not records.
- Open item M15 (transfer of a layered-scene threshold to the device scene) is unchanged; the new noise term `|s − value|`
  of 37 (static motion 2^-10 px) covers the one device effect the amendment introduced, not the general transfer.
- MBL-4 on the device: count (a) = 0 relies on the RGBA16Float rounding argument of 37 item 3 and the 0.55 m gap; the
  determinism probe of 38 step 3 and the stop of step 4 cover a failure. Not executed (device).
- Spike S7 decides only the tile-pass form and threadgroup shapes (34 `open:`).
- D08 stays `owner` (36 `needs: owner`).
