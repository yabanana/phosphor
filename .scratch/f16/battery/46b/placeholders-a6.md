# 46b: proposed text for the `[[BATTERY: ...]]` placeholders (58 lines, 61 instances) (attempt 6 final; read-only pass 2026-12-05 16:35, row-24 sections updated 19:15+; assembled into docs/F16_HANDOFF.md)

Draft: `.scratch/f16/battery/46b/handoff-draft.md` (`grep -c '\[\[BATTERY'` = 58 lines, `grep -o ... | wc -l` = 61 instances). Nothing in the draft, git or the battery was changed.
Final binary = attempt 6: `build/f16-final-a6`, head a2eb62878d874562392d9b25de6cd3898623c64f (`build/f16-final-a6/head.txt:1`).
Rows 7-17 carry attempt 5's verdicts (`build/f16-final-a5`, head 475d73935ecefd3ef5f5160ebdb3e9514e222cfa).

## Citation keys and shared evidence

- A6S / A5S = `build/f16-final-a6/steps.txt` / `build/f16-final-a5/steps.txt` (one line per step: `row R step ID rN exit E VERDICT`).
- A6T / A5T = `build/f16-final-a6/table.md` / `build/f16-final-a5/table.md`: row N's verdict is at line 7+N. Row verdicts are also in `summary.json` rows[].verdict.
- T3 = `.scratch/f16/battery/triage-2026-12-03.md` (attempt 5 starts at :152, attempt 6 at :274). DEC = `.scratch/f16/decisions/2026-12-02-delegated-owner-decisions.md`.
  RES = `.scratch/f16/residues.md`. R6/ = `build/f16-final-a6/rows/`, R5/ = `build/f16-final-a5/rows/`. R18.x = `R6/18/18.x.r1.log`, J18.x = `R6/18/18.x/r1/results.json`.
- **E1, per-gate table on the final binary** (J18.1 + J18.2 + J18.3 + J18.4; all four carry binary_sha256 6861463b...). Reproduce:
  `python3 -I -c "import json;t={}` / `for s in '1234':` / ` for e in json.load(open(f'build/f16-final-a6/rows/18/18.{s}/r1/results.json'))['entries']:` /
  `  g=e['gate']` / `  if g: x=t.setdefault(g,[0,0,0,0]);c=list((e.get('controls') or {}).values());x[0]+=1;x[1]+=e['expectation']['met'];x[2]+=len(c);x[3]+=sum(bool(v.get('fails_gate')) for v in c)` / `print(t)"`
  Columns: keys judged / expectation met / controls / controls failing the gate.
  OIT-1 12/12/14/14, OIT-2 2/2/2/2, OIT-3 4/4/4/4, OIT-4 6/6/6/6, OIT-5 6/5/2/2 (unmet `oit-quads`, R18.2:82), PR-1 1/1/1/1, OVF-1 12/12/12/12 (18.2: 9, 18.4: 3),
  LIT-1 3/3/5/5, LIT-2 1/1/1/1, LIT-3 2/2/2/2, SHD-1 1/1/1/1, SHD-2 2/2/2/2, SHD-3 3/3/3/3, FOG-1 2/2/2/2, FOG-2 1/1/1/1, PYR-1 8/8/1/1,
  RAS-1 15/15/16/16, RAS-2 2/2/2/2, RAS-3 1/1/1/1, RAS-4 3/3/2/2, RAS-5 1/1/1/1, RAS-6 4/4/4/4, PAR-1 6/6/3/3, PAR-2 1/1/1/1, PAR-3 8/8/2/2,
  PAR-4 2/2/2/2, PAR-4b 2/2/2/2, **PAR-5 4/0/0/0** (R18.1:525-528), PAR-6 3/3/1/1, PAR-7 3/3/1/1, DEC-1 17/17/10/10, DEC-2 6/6/3/3, DEC-3 13/13/2/2,
  DEC-4 4/4/1/1, DEC-5 3/3/1/1, DEC-6 9/9/9/9 (18.3), DEC-7 4/4/1/1, DEC-8 1/1/1/1, DEC-9 1/1/1/1, temporal (clips) 6/6/11/11.
  Completeness 18.C (`R6/18/18.C.r1.log:2-7`): unmet only `oit-quads` and the four PAR-5 keys, "PAR-5: no passing gated active entry"; exclusions :8-18
  (lit-shadow@csm, reactive-pane-denoised, route-background@overflow, ras-budget-pane/bg=1@absence, five late / async-compile keys, particles-lit-sun / -gi).
- **E2, step identity attempt 5 -> 6** (compare (exit, verdict) by id over the two `summary.json` steps[]): all 681 attempt-6 step ids exist in attempt 5;
  23 changed, every one FAIL -> PASS: 2.2, 5.1, 18.09a.d1, 18.09a.d2, 18.10.d11, 18.14a.e8, 18.26a1.26A1-RAS-GREEN, 18.26a1.26A1-OVERFLOW-M1, 18.35b.e1,
  18.35b.e2, 18.39.d, 18.39.d-cmp, 20.20a.c4, 20.20a.c5, 20.20a.c6, 20.20b1.20B1-F7F8, 21.20b1.d2, 22.1.api, 22.25b.b.api, 22.26a1.c2.api, 22.27a1.d4, 23.2, 24.1.
  (T3:299's "501 / 507, 6 changes" counts lines only up to 18.26.i2 and includes 2.2 and 5.1: it is not a row-18-only count.)
- **E3, raw identity**: 49 979 of 49 980 attempt-6 raw files sha256-equal to attempt 5's; the one difference is `rows/18/18.09a.d1/r1/oit-planes-4/engine.pfm`
  (the step the held-twin fix c064b50a turned PASS); 264 attempt-5 entries have no attempt-6 twin (rows 12 / 14, 18.35b.e1, 18.39.d keys) (T3:306; recomputed from
  `build/f16-final-a5/raw-sha256-2026-12-05.txt` against `build/f16-final-a6/raw-sha256-vs-a5-2026-12-05.txt` (26 403 lines) + `raw-sha256-18.1-2026-12-05.txt` (23 577)).
- **ROW 24, three windows (UPDATED 19:15)**: window 1 (14:37-16:11) VOID (Chrome), its folder plus window 2's runs are in `build/f16-final-a6/costs-window1-void`
  (so earlier citations of `costs/row1`, `costs/row2-3`, `costs/row4` for window 1 now live there); window 2 (16:28-16:43) refused to resume; window 3 (16:44-19:15,
  fresh `costs/`, A6S:851-902) is authoritative: `build/f16-final-a6/costs/summary.md`. Window-3 logs: 24.1-24.5 `.r3.log`, 24.6-24.22.a8 `.r2.log`.
  Source conflict: T3:318 assigns WindowServer 50-57 to 24.7 and Siri AI / corespotlightd / duetexpertd / tailspind to 24.22.a8; the logs show the reverse
  (`R6/24/24.7.r2.log:22`, `R6/24/24.22.a8.r2.log:11`).

---

### P01, line 21
Placeholder: `[[BATTERY: final verdict]]`
Proposed (UPDATED 2026-12-05 19:15, row 24 window 3): "Status: final battery complete on the final binary; the phase is NOT accepted as a whole. Row verdicts:
PASS 0-5, 19-22, 25 (attempt 6) and 7-16 (attempt 5, carried; attempt 6 identity); MANUAL 6, 26; FAIL 17 (D13; 17.26c.c4 control void), 18 (PAR-5 unverified;
`oit-quads` declared; R18, D14; 16.c2 R13 partial; pre-F3 marker runs; 20A1-DENOISED / 25B-RED), 23 (tool scope), 24. The Sponza D2 band is MET on the final binary
(+0.008 ms against 0.10 ms, absolute 14.963 ms, 0 allocations, known cost detected). Costs: rows 1-4 and 9-11 met; row 7 MISSED 1.874 ms against 1.6 ms; row 8
VOID; rows 5 / 6 inside budget but unjudged (xcheck windows not run before the 7200 s step timeout)."
Evidence: A6T:7-33; A5T:14-24; T3:289-318; E1; DEC:165-198; `build/f16-final-a6/costs/summary.md`:7-17; `R6/24/24.4.r3.log:51-58`; `R6/24/24.5.r3.log:503`.

### P02, line 24
Placeholder: `[[BATTERY: tick or leave per F16.1, F16.2, F16.3, F16.4 after the residue audit]]`
Proposed (UPDATED; labelled PROPOSAL, the owner decides): F16.4 tick once the residue audit's F16.4 lines close (DEC-1..9 met, K2 A, cost row 9 met);
F16.1 leave unticked unless the owner accepts 43-RUN's unattributed C1-BLEND pixels (blended corpus models, G1 not frozen) and ticket 16's R13 (partial) as
declared follow-ups, both F16.1 scope (otherwise OIT-1..4, PR-1, OVF-1, LIT/SHD/FOG met, OIT-5 except declared `oit-quads`, cost rows 2-4 met); F16.2 leave
unticked (cost row 7 missed, rows 5 / 6 unjudged; Thinwall 299 px attributed, D13); F16.3 leave unticked (PAR-5 unverified, cost row 8 VOID).
Evidence: E1; `build/f16-final-a6/costs/summary.md`:7-17; DEC:165-186; T3:263 (R13 is ticket 16's GI-off identity, F16.1 lit transparency); T3:318.
Note: the coordinator's brief put 43-RUN and R13 under F16.2; by their tickets (43 C1-BLEND = blended models; 16 = GI on transparent fragments) they are F16.1 scope.

### P03, line 55
Placeholder: `[[BATTERY: clip-decal outcome A or B, rows 20 and 42b.b3-b4]]`
Proposed: "outcome A (attempt 6: 18.42b.b1-b3 PASS, 18.42b.b4 'CLIPS_PASS = A met'; key `clip-decal` met: 'decal-custom meets every F13.6 check on R_path,
R_far and R_wall; the product needs no history key', controls stale-clip and decal-stale fail). The per-pixel decal-revision fallback was not taken. The decal
clip runs among row 18's pre steps, not in row 20."
Evidence: A6S:249, 251, 253, 254; R18.1:661; J18.1 entry `clip-decal` result.outcome = "A".

### P04, line 131 (F16.1)
Placeholder: `[[BATTERY: row 18 OIT-1..5, PR-1, OVF-1, LIT-1..3, SHD-1..3, FOG-1..2 verdicts with controls; rows 4, 7, 16, 19, 20 (blend, blend-fog), 21, 22, 23]]`
Proposed: "Final binary (attempt 6), row 18: OIT-1 12 / 12 keys met, controls 14 / 14 fail; OIT-2 2 / 2 (2 / 2); OIT-3 4 / 4 (4 / 4); OIT-4 6 / 6 (6 / 6);
OIT-5 5 / 6 (2 / 2), the miss is `oit-quads` on the indexed overflow path, unsorted by declaration (ticket 11); PR-1 1 / 1 (1 / 1); OVF-1 12 / 12 (12 / 12);
LIT-1 3 / 3 (5 / 5); LIT-2 1 / 1 (1 / 1; `lit-shadow@csm` is excluded from row 18 and was verified on the fix branch); LIT-3 2 / 2 (2 / 2); SHD-1 1 / 1, SHD-2
2 / 2, SHD-3 3 / 3 (each control fails); FOG-1 2 / 2 (2 / 2); FOG-2 1 / 1 (1 / 1). Row 4: visual_check x4, benches 1-8, 0 px against build/reference-f16-base.
Row 7 (attempt 5, carried; attempt 6 identity): 5 / 5 PFMs byte-identical against 01b. Row 16 (attempt 5, carried): F15 overflow scripts and 44c-FIXTURE pass.
Blend and blend-fog clips: row-18 pre steps 18.20b1.c1-c5 / f1-f5 PASS, keys clip-blend-orbit, clip-blend-orbit/lag=1 and blend-fog met with failing controls.
Row 19: 19.1 / 19.2 GREEN under forced Apple9 (234 + 5 keys met, controls 40 / 40 + 2 / 2). Row 21: 44A-FIXTURE, 03-REPORT, 124-byte scan PASS. Row 22: 59 / 59
steps PASS (22.1 GREEN, 192 keys; 22.1.api GREEN, 49 keys). Row 23: 23.2 102 / 102 warmed-up re-runs gpu_allocations 0, fallbackDraws 0; leaks 0 (23.3,
23.38b1.h6); 23.1 FAIL by tool scope (row 23 below)."
Evidence: E1; T3:233 (lit-shadow@csm fix-branch run); R6/04/4.1-4.4.r1.log (`visual check: all benches pass`), `tools/f16_battery.py:3474`; R5/07/7.2.r1.log:1-2;
A5S:255-261; A6S:200-218; R18.1:154, 314 and J18.1 `blend-fog`; J19.1 / J19.2 (status GREEN, 234 / 5 entries met); A6S:555-561, 562-620, 621-624;
R6/23/23.2.r1.log (102 lines `: met`); R6/23/23.3.r1.log:139, 23.38b1.h6.r1.log:158.

### P05, line 148 (F16.2)
Placeholder: `[[BATTERY: row 18 PYR-1, RAS-1..6 verdicts with controls; row 20 clip-glass-orbit; row 17 transport matrix and C0..C3 columns; row 19; row 24 rows 5-6]]`
Proposed: "Final binary, row 18: PYR-1 8 / 8 keys met (box control fails); RAS-1 15 / 15 (16 / 16); RAS-2 2 / 2 (2 / 2); RAS-3 1 / 1 (1 / 1); RAS-4 3 / 3 (2 / 2);
RAS-5 1 / 1 (1 / 1); RAS-6 4 / 4 (4 / 4). Glass clip: 18.26b.c1-c5 PASS (glass-fog d3-d7 reported, PASS); `clip-glass-orbit` met, controls stale-clip and lag
fail. Row 17 (attempt 5, carried; corpus captures use `--pipeline-sync`): C0-IDENTITY PASS 24, C1-UNCHANGED PASS 20, C1-REPEAT PASS 4, C1-GRAPH-FLAGS PASS 4,
C2-C4-TRANSPORT PASS 9, PATH-CHECKS PASS 24; C1-BLEND FAIL (outside 8910 / 11702 / 27436 px, unattributed after the diag column 566 / 19 / 612); C3-IDENTITY FAIL
TransmissionThinwallTestGrid 299 px (attributed to 44a's codegen, D13); four controls FAIL as required; 43-APPLE9 FAIL (565 / 19 / 612 after the diag column);
43-VALIDATE PASS; transmission rows 8.24.d1-d4 PASS. Row 19: RAS-1 12, RAS-2 2, RAS-3 1, RAS-4 3, RAS-5 1, RAS-6 1 keys met under forced Apple9. Cost rows 5
(pyramid, 0.075 ms, 21.093 MiB) and 6 (depth copy, 0.015 ms, 7.910 MiB) inside budget but not measured (xcheck-5 / -6 not run, window 3); cost row 7 (raster glass
fixture) MISSED, 1.874 ms against 1.6 ms (UPDATED 19:15)."
Evidence: E1; A6S:223-241; R18.1:404; R5/17/17.1.r1.log:211-237; R5/17/17.2.r1.log:15-20; R5/17/17.3.r1.log:35-38; DEC:166-180; A5S:201-204; J19.1 gates;
`build/f16-final-a6/costs/summary.md:11-13` (window 3); `tools/f16_costs.py:181`; T3:318.

### P06, line 161 (F16.3)
Placeholder: `[[BATTERY: row 18 PAR-1..7 incl. PAR-4b with controls; row 20 particles; row 21 --debug-particles 8 and the three corruptions; row 19; row 6 emitter activation 6.7]]`
Proposed: "Final binary, row 18: PAR-1 6 / 6 keys met (controls order, seed, drop fail); PAR-2 1 / 1 (1 / 1); PAR-3 8 / 8 (2 / 2; particles-bounce-late@async-compile
excluded); PAR-4 2 / 2 (2 / 2); PAR-4b 2 / 2 (2 / 2); **PAR-5 not verified**: its four judged keys (particles-lit-sun@apple9, -gi@apple9, -sun@rt-off,
-sun@atmosphere) fail the void-ROI (b) precondition and the base keys particles-lit-sun / -gi are excluded as the owner's calibration item; PAR-6 3 / 3 (1 / 1);
PAR-7 3 / 3 (1 / 1). Particles clip: 18.35b1.c1-c3 PASS, `clip-particles-light` met (controls stale-clip, reseed fail). Readback self-check: `particles-pool`
(PAR-1) runs `--debug-particles 600` (check at frame 599) and each corruption control order / seed / drop fails; ticket 46's row-21 text says
`--debug-particles 8`. Row 19: 8 particle keys met under forced Apple9; 18.1's @apple9 particle keys 6 / 8 met (the two misses are PAR-5). Row 6: 6.7 emitter
activation SWITCH n=1, hitches 0. Cost row 8 VOID 3 / 3 in window 3 (UPDATED 19:15; `R6/24/24.5.r3.log:359, 376, 393`)."
Evidence: E1; R18.1:525-528; R6/18/18.C.r1.log:7, 15-17; A6S:243-247; R18.1:544; J18.1 `particles-pool` controls; `tools/f16_particle_check.py:38-49`;
`.scratch/f16/issues/46-phase-closure.md:62`; J19.1 keys `particles-*`; R6/06/6.7.r1.log:1, A6S:172.

### P07, line 173 (F16.4)
Placeholder: `[[BATTERY: row 18 DEC-1..9 with controls; row 16 DEC-6 keys; row 20 decal clip and K2 outcome; row 21 --debug-decals 1 and corruption mask; row 19]]`
Proposed: "Final binary, row 18: DEC-1 17 / 17 keys met (10 / 10 controls fail); DEC-2 6 / 6 (3 / 3); DEC-3 13 / 13 (2 / 2); DEC-4 4 / 4 (1 / 1); DEC-5 3 / 3
(1 / 1); DEC-6 9 / 9 (9 / 9), judged in 18.3 (row 16's 16.6 only maps them); DEC-7 4 / 4 (1 / 1); DEC-8 1 / 1 (1 / 1); DEC-9 1 / 1 (1 / 1). Decal clip
18.42b.b1-b4 PASS, outcome A (P03). Self-check `decal-mask-64` (`--debug-decals 1`) met, its `mask` control fails (exit 1); 7 path variants met. Row 19 has no
decal key; forced-Apple9 decal coverage is 10 `@apple9` / `-apple9` decal keys of 18.1, all met. Cost row 9 met: resolve 0.049 ms, mask 0.014 ms, 0.190 MiB
(UPDATED 19:15; `build/f16-final-a6/costs/summary.md:15`)."
Evidence: E1; R6/18/18.3.r1.log:1, 7-15, 61; R5/16/16.6.r1.log (`reported only: judged in 18.C`); A6S:249-254; J18.1 `decal-mask-64*`;
`tools/f16_decal_mask_check.py:38`; J19.1 (no `dec*` key).

### P08, line 184 (01a)
Placeholder: `[[BATTERY: row 24 01a-QUIET, A/A, known cost, absolute]]`
Proposed (UPDATED): "Window 3 on the final binary: 01a-QUIET green (24.1 r3); band met +0.008 ms; known cost N = 386 detected (+0.298 ms, outside the 0.100 ms band,
'detected, as it must be'); absolute met (final median of p95 14.963 ms per summary.md; the band log's own line reads base median 14.951 ms). A/A (G1, base vs
base2): no battery step."
Evidence: A6S:891-894 (24.1-24.4 r3); `R6/24/24.4.r3.log:51-58`; `build/f16-final-a6/costs/summary.md`:7, 47; `tools/f16_costs.py:453` (1.abs = median of final p95); item5-tickets.md:26.

### P09, line 185 (01b)
Placeholder: `[[BATTERY: rows 4, 7, 8, 9, 11, 17 against the 01b baselines]]`
Proposed: "Row 4 (attempt 6): 0 px x4 against build/reference-f16-base. Rows 7-17 attempt 5 (carried; attempt 6 identity): row 7 5 / 5 PFMs byte-identical;
row 8 f15_check states equal 01b plus the two F16-added keys `coverage-shadow-panes-sun@rt / @csm` (green, discriminating control); row 9 F13/F14 states equal;
row 11 six F15 scenarios native vs forced Apple9 0 px, exactness and visual_check PASS; row 17 C0-IDENTITY 24 / 24."
Evidence: A6S:161-164; A5S:196, 200, 209, 223-225; R5/07/7.2.r1.log:1-2; R5/08/8.2.r1.log:1-3; R5/11/11.1.r1.log (`0 px differ` lines); R5/17/17.1.r1.log:211.

### P10, line 186 (02)
Placeholder: `[[BATTERY: row 24 D2 band with 44c; rows 4, 6, 7]]`
Proposed (UPDATED): "D2 band of the final tip against 06750122 met (+0.008 ms). Row 24 compares final vs base only (arms base / final / cost); the per-tip
t02 / t44c band of W3-R10 has no step (OPEN). Row 4 0 px x4, row 6 PASS (attempt 6, 6.2 in the quiet window), row 7 5 / 5 byte-identical (attempt 5, carried)."
Evidence: `R6/24/24.4.r3.log:51-58`; `tools/f16_costs.py:131`; RES:47; A6S:161-164, 167-188, 668; R5/07/7.2.r1.log:2.

### P11, line 187 (03)
Placeholder: `[[BATTERY: rows 4, 18 report checks]]`
Proposed: "Gate 03-REPORT green (21.03.03-REPORT, attempt 6); the schema-13 `transparency` / `particles` / `decals` fields are judged by row-18 keys and
by row-6 jq steps (e.g. 6.22c.d2 `transparency.deferred_draws == 0`). Row 4 is image identity only (0 px x4)."
Evidence: A6S:560; R6/21/21.03.03-REPORT.r1.log:1; A6S:180; `tools/f16_battery.py:3473-3475`.

### P12, line 188 (04)
Placeholder: `[[BATTERY: rows 18-20 runner verdicts, red-mode runs]]`
Proposed: "Attempt 6: 18.1 RED exit 1 (543 keys; unmet only the four PAR-5 keys), 18.2 RED as expected (68 keys; unmet only `oit-quads`), 18.3 GREEN (DEC-6),
18.4 GREEN (overflow), 18.R determinism re-capture PASS, 18.C completeness FAIL as expected; 19.1 / 19.2 GREEN; row 20 8 / 8 PASS. Red mode: 18.05.b exits 3
as designed; the red-mode runs of 04 G13, 05, 10 and 33a G5 have no separate red step (weak carriers)."
Evidence: R18.1:706-707; R18.2:82, 131-132; R6/18/18.3.r1.log:61; R6/18/18.4.r1.log:64; A6S:255-261; R6/19/19.1.r1.log:385, 19.2.r1.log:57; A6S:547-554;
`.scratch/f16/battery/46b/item5-tickets.md:13`.

### P13, line 189 (05)
Placeholder: `[[BATTERY: row 18 oit-blend / oit-count kinds on real captures]]`
Proposed: "18.1 on the final binary: 11 `oit-blend` keys and 1 `oit-count` key, all met; 18.05.c1-c6 (blend reference with its five controls, validity against
the `--transparency off` captures) and 18.05.d1-d8 PASS; 18.05.b exits 3 as designed."
Evidence: J18.1 entries[].kind (count by kind); A6S:261-275.

### P14, line 190 (06)
Placeholder: `[[BATTERY: rows 4, 17, 18 presence counts]]`
Proposed: "Row 17 (attempt 5, carried): 17.06.b1-b8 PASS (the four blended corpus models on the pre-09b build, 0 px against the corpus baseline). Rows 4 / 18:
no battery step reads the presence counts; the 18.1 reports on the final binary hold ticket 06's rig values: `transparency.blended_instances_last` 1 / 2 / 3 /
4 / 6 / 8 on oit-planes-1..8, 64 oit-quads, 32 oit-absorbers, 4 oit-occluded, 0 oit-backdrop and oit-occluded/bg=1, 5 on the control oit-planes-4/dup=1;
`held_blend_materials_last` 0 (read by hand, not a gate)."
Evidence: A5S:269-276; `build/f16-final-a6/f16-check/a1/<key>/report.json` (written 08:55 by 18.1); `.scratch/f16/issues/06-blend-mode-end-to-end.md:157-159`.
AMBIGUOUS: the row-4 / row-18 half is a hand reading, no step.

### P15, line 191 (07)
Placeholder: `[[BATTERY: 07.a1-a3 probe lines, 09b.a1 sample length 56]]`
Proposed: "Attempt 6: 4.07.a1 `IMAGEBLOCK probe | PASS | N=48 declared=56`, 921 600 px, 0 mismatches; 4.07.a2 (N=52, declared 60, the cache refuses) and
4.07.a3 (N=60, the graph refuses) exit 1 = the designed refusals; 18.09b.a1 PASS: oit-planes-4 logs `imageblock sample length declared 56, reported 56`."
Evidence: R6/04/4.07.a1.r1.log:82, 4.07.a2.r1.log:84, 4.07.a3.r1.log:51; A6S:158-160, 314; `build/f16-final-a6/f16-check/a1/oit-planes-4/engine.log:75`.

### P16, line 192 (22)
Placeholder: `[[BATTERY: row 6 activation / absence / hitch, 6.22c.c1 d1 d2 on the final binary]]`
Proposed: "Attempt 6: 6.6 activation-toggle SWITCH n=30 hitches 0; 6.24.e n=30 hitches 0; 6.38c.d1 n=4 hitches 0 (its control 6.38c.d2: hitches 1, exit 1 as
designed); 6.2 hitch_check (quiet window) n=15 hitches 0; 6.22c.c1 PASS (last line `TRANSPARENCY-GATE held-frames 2 | applies 1`), 6.22c.c2 n=5 hitches 0,
6.22c.d1 PASS (no TRANSPARENCY-GATE line), 6.22c.d2 deferred_draws 0; manual 6.22c.c3 / d3 met by hand, identical to attempt 5; the 20 absence / activation
keys of 18.1 met."
Evidence: R6/06/6.6.r1.log:1, 6.24.e.r1.log:1, 6.38c.d1.r1.log:1, 6.38c.d2.r1.log:1-3, 6.2.r1.log:1, 6.22c.c1.r1.log:252, 6.22c.c2.r1.log:1, 6.22c.d2.r1.log:1;
A6S:171, 176-182, 186-187, 668; T3:290-291; J18.1 keys `absence*`, `activation*`.

### P17, line 193 (23, 23b)
Placeholder: `[[BATTERY: row 18 PYR-1 keys with box control; --debug-opaque-depth self-check row 21]]`
Proposed: "Final binary: PYR-1 8 / 8 keys met, `pyr-checker@levels`' box control fails; depth-copy self-check (8 keys, DEPTHCOPY lines) all met,
`depth-copy@overflow`'s meshlet-depth control fails (18.1; row 21's 21.4 maps them to row 18)."
Evidence: E1; J18.1 keys `pyr-checker*`, `depth-copy*`; R6/21/21.4.r1.log:4; `tools/f16_keys/23b.py:1-6`.

### P18, line 194 (43)
Placeholder: `[[BATTERY: row 17 43-RUN, 43-APPLE9, 43-VALIDATE; G1 freeze]]`
Proposed: "Attempt 5 (carried; the corpus captures use `--pipeline-sync`, attempt 6 identity): 17.1 43-RUN FAIL, kept by the gate rule (C1-BLEND unattributed
566 / 19 / 612 px after the diag column; C3-IDENTITY Thinwall 299 px attributed to 44a's codegen; D13); 17.2 43-APPLE9 FAIL (565 / 19 / 612 after the diag
column); 17.3 43-VALIDATE PASS (VALIDATE-C1 4, -C2 9, -C4 9). G1: not frozen (D4's condition unmet); FREEZE_CANDIDATE hashes in
`build/f16-final-a5/root/build/f16-gate-43/run-475d73935ece-64278/freeze-candidates.json`."
Evidence: A5S:264, 266, 268; R5/17/17.1.r1.log:211-237 (final evaluation; earlier segments of the log are its pre-runs); R5/17/17.2.r1.log:15-20; R5/17/17.3.r1.log:35-38; DEC:165-186; T3:272.

### P19, line 195 (44a, 44b, 44c)
Placeholder: `[[BATTERY: 44A-FIXTURE row 21 before/after; 44c overflow procedure row 16]]`
Proposed: "44A-FIXTURE PASS on the final binary (21.2): after, right pane `right@csm` transmittance 0.8973 / 0.4987 / 0.2990 against 0.9 / 0.5 / 0.3 (every
rt / csm / csm-cache / mirrored / apple9 / legacy arm passes); before, the control binary reads -4.35e-10 on the same pane (`control_binary_fails_gate`
true). 44b: no `124-byte` in shaders or src (21.1 PASS). 44c-FIXTURE green (16.5, attempt 5, carried)."
Evidence: R6/21/21.2.r1.log:365-370 (after), :892-895 (before), :957; A6S:556-557; R5/16/16.5.r1.log:1; A5S:259.

### P20, line 196 (45)
Placeholder: `[[BATTERY: row 24 cost table and quiet-window state]]`
Proposed (UPDATED): "Window 3 on the final binary: rows 1-4 and 9-11 met, row 7 missed (1.874 ms against 1.6 ms), row 8 VOID 3 / 3, rows 5 / 6 inside budget but
not measured (xcheck-5 / -6 not run before 24.5's 7200 s timeout); 45-SMOKE-A / -B PASS; control a-arm-clean PASS (24.6 r2), no-difference VOID in window 3
(24.7 r2; PASS in window 2). Windows 1 (VOID, Chrome) and 2 (resume refused) are kept in `build/f16-final-a6/costs-window1-void`. Pending (supplementary run on
AC): row 8, xcheck-5 / -6, rep windows."
Evidence: `build/f16-final-a6/costs/summary.md`:7-36; A6S:895-902; `R6/24/24.5.r3.log:342, 359, 376, 393, 478, 500, 503`; `R6/24/24.7.r2.log:22`; T3:317-318.

### P21, line 296
Placeholder: `[[BATTERY: attempt 5 verdicts per row]]`
Proposed: "Row verdicts: PASS 0, 1, 3, 4, 7-16, 19, 25; MANUAL 6 (6.22c.c3 / d3 met by hand; 6.14a.d12 had no command); FAIL 2 (2.2: the D7 test was not
registered, 3ac58287), 5 (5.1: Sponza bench 4 debug modes, the open OPT-2.0 defect; 61e05e5c runs bench 4 procedural), 17 (43-RUN / 43-APPLE9, D13;
17.26c.c4 control void), 18 (PAR-5 void, `oit-quads` by declaration, R18 stop rule, 09a.d1 held-twin defect of the binary (c064b50a, D15), 16.c2 R13, pre-F3
marker class, manifest and archive items), 20 (F7/F8 history-1, pre-existing in F15; 20B1-F7F8 archive miss), 21 (21.20b1.d2 dependant), 22 (three `.api`
steps: archive coverage), 23 (23.2: `--volume-oracle` stripped, f5a4e01e; 23.1 dependant). Quiet window: 6.2 PASS; 24 FAIL (24.1 control defect, fixed
bbefadb2; 24.4 / 24.5 VOID: Finder and daemons); 26 MANUAL (26.1 / 26.2 PASS, growth 6.1 %; 44 manual items)."
Suggested addition (the draft has no attempt-6 paragraph): "Attempt 6 (`build/f16-final-a6`, head a2eb6287, 2026-12-05 05:06, targeted: rows 1-6, 18-23,
25; quiet window 6.2, 24, 26): 23 step verdicts changed, all FAIL -> PASS (E2); 49 979 / 49 980 raw files sha256-equal to attempt 5 (E3); the O7 twin
diagnosis of 23.1 found no per-frame allocation (231 / 231 reports)."
Evidence: A5T:7-33; T3:204, 216-227, 254-259, 268; E2; E3; T3:309.

### P22, line 309
Placeholder: `[[BATTERY: 27b1 verdict; a failure is a defect, not an approximation]]`
Proposed: "`ras-foreground@emitter` (RAS-1) met on the final binary: roi 41 178 px, p99 0.00256 against floor 0.0738, control no-foreground-test fails;
18.27b1.c5 / c8 PASS. The capture assumption held on the device."
Evidence: R18.1:439; J18.1 entry `ras-foreground@emitter` (roi_pixels 41178, p99 0.0025644, floor 0.0737882); A6S:517-518.

### P23, line 367
Placeholder: `[[BATTERY: row 24 verdict, window state, D2 median delta and absolute p95, 01a D2 band]]`
Proposed (UPDATED): "FAIL (row verdict). Window 3 (16:44-19:15, AC 100 %, Chrome quit, Ghostty hidden): D2 band MET, median per-replica GPU p95 delta +0.008 ms
(per replica -0.036 / +0.046 / +0.008 / +0.008 / +0.053, spread 0.090) against 0.100 ms; absolute 14.963 ms (final median; base 14.951) against 16.67 ms;
allocations 0; known cost +0.298 ms detected; quiet_gate not disturbed (load max 1.565, second attempt after one VOID on corespotlightd 165). Row 24 fails on
24.5 (exit 124, step timeout), 24.7 VOID, 24.10 (summary exit 1), 24.22.a8 VOID."
Evidence: `R6/24/24.4.r3.log:1, 17, 34, 51-58`; `build/f16-final-a6/costs/summary.md`:7, 21; A6S:890-902; T3:318.
Superseded: the earlier text "no valid F16 band exists" is wrong since window 3.

### P24, line 368
Placeholder: `[[BATTERY: descriptors and last-slice offset of the built archive; build time vs the 06750122 script]]`
Proposed: "At a2eb6287: committed script 2830 descriptors (1737 compute, 271 mesh, 726 render, 96 tile) against 2663 at 06750122: +167, +6.27 %, limit 2876;
native archive 529 855 936 B; floor archive 8 slices, last offset 3 729 954 160 B < 3.8e9 B (06750122 floor: 3 481 610 432 B). Build time, median of 3
runs: final script 57.182 s, 06750122 script 53.445 s, growth 7.0 % (attempt 5: 57.234 / 53.932 s, 6.1 %); reported, not gated."
Evidence: R6/25/25.1.r1.log:1-6; R6/25/25.3.r1.log:10, 12; R6/26/26.1.r1.log, 26.2.r1.log (runs_s, median_s); R6/26/26.2/r1/growth.txt:1;
R5/26/26.1.r1.log, 26.2.r1.log; RES:30 (2663), :31 (floor 3 481 610 432 B).

### P25, line 381
Placeholder: `[[BATTERY: c4 verdict]]`
Proposed: "NOT MET as written (control void). 26c.c1 on attempt 5's binary: covered_pixels_last 21 285, deferred_draws 0; 26c.c3 on the pre-26c marker:
covered 0, deferred_draws 96, `Transparency lit rt indexed failed` (attempts 2, 3, 5). No counterfactual control was built: orchestrator decision 2026-12-05,
no ported F3 (a hand port changes the compiled lit fragment and cannot certify the original tree); the first clause is a declared gap of the pre-F3 marker
class. The `--transmission auto` comparison for the second clause was not run."
Evidence: T3:227, 263 (DECISION: "the same declared gap covers ... 17.26c.c4's control"); A5S:277-280.
NO EVIDENCE: no record of the `--transmission auto` run in T3, DEC or the battery folders.

### P26, line 382
Placeholder: `[[BATTERY: --switch-every run, validation on, hitches 0]]`
Proposed: "MET in substance (R23), two declared deviations (final binary, 2026-12-05 16:18-16:30): start `--bench 2` (declared oit-planes-4, list bits 1) with
`--switch-every 20` cycling to bench 4 (TransmissionTest routed under `--transmission auto`, bits 3); hitch_check 600 frames SWITCH n=30 hitches 0, exit 0;
`MTL_DEBUG_LAYER=1` run, 600 frames: EXIT 0, 0 validation messages, no flag-32 trace row, no TRANSPARENCY-GATE line, deferred_draws 0, deferred_frames_total
0. Deviations: (1) the literal one-step switch 1 -> 3 is unreachable (only bench 2 takes a material scenario: 0 -> 1 -> 0 -> 3 -> 0 per cycle); (2) the text's
'fallbackDraws == 0, GPU allocations 0' holds for no switch run: the same cycle gives fallbackDraws 7 / 11 on the F15 base and 7 / 11 on the final binary with
`--transparency off` and on (10 with this run's arguments, served fallbacks 0), and every load allocates its scene (1313 on both binaries)."
Evidence: T3:316; `build/f16-o7-a6/evidence/d12/`.

### P27, line 384
Placeholder: `[[BATTERY: which risks occurred on the final binary]]`
Proposed: "None on the final binary. One occurred earlier: in attempt 3 the device refused the burst pipeline (mesh output 36 864 B > 32 768 B); fix 4e0b570d
(64 / 124, 19 152 B), ticket-12 keys green since. Final binary: 56 B imageblock admitted (4.07.a1, 18.09b.a1 56 / 56); the collision kernel ran (PAR-3 8 / 8;
the risk was an abort at the first colliding frame); ordering, prefix and pool kernels ran (OIT-5 meshlet keys, PR-1, PAR-1 met); argument-table capture
(`ras-foreground@emitter` met); ICB with imageblock (OVF-1 12 / 12, 6.22c.d1 deferred_draws 0). No direct `maxTotalThreadsPerThreadgroup` readout exists:
the 1024-thread and collision items are inferred from the passing keys."
Evidence: T3:62; E1; P15, P22 evidence; RES:135 (W8-R11 risk text); A6S:179-180.

### P28, line 385
Placeholder: `[[BATTERY: row 20 / 21 / 18 results]]`
Proposed: "Decal clip outcome A (P03), so `attached_decal_local_transform_change_not_a_history_revision` stays out of the support table (it joins only on B);
44A-FIXTURE PASS with the control binary failing (P19); `ras-thin-smooth/grazing=1@report` (report-only) met: 4 routed panes at 79.96 degrees incidence, roi
14 416 px, 0 non-finite, 0 negative, fallback_draws 0, engine vs declared model per-pane mean error at most 0.000510 and p99 at most 0.000983 (the pooled
declared-model ROI keeps 0.817 and is flagged void: published only)."
Evidence: draft:320; R18.1:58, 420; J18.1 entry `ras-thin-smooth/grazing=1@report` (per_pane[].error, declared_model.pooled.void true).

### P29, line 389 (head)
Placeholder: `[[BATTERY: head commit of the final tip (build/f16-final-a3/head.txt)]]`
Proposed (retargeted sentence for lines 389-390): "Final binary: attempt 6, `build/f16-final-a6`, head a2eb62878d874562392d9b25de6cd3898623c64f; sha256 phosphor
6861463bb0f5d52bd76d5342aea5987f6227adb6c8b1f6e5ac2cab506b6a9660, metallib eaeeec4a9d136aea9a3e736a7a9269251cf353e8af7fde9a41b2a3717e9c7407 (identical to attempt
5's), archive 62a02ce03f3c47c5805b7543ac3e776c310bfb18dc4d41b87c9f9546962a3807, Debug phosphor c4ce4c5553c61e5f9a881e23b65f17998c2038aa17100844a388400d99a7951a.
Rows 7-17: attempt 5, `build/f16-final-a5`, head 475d73935ecefd3ef5f5160ebdb3e9514e222cfa, phosphor 33c9b485a0c59802fe2a210f7280d81ea53f3dd3e704861e58915b690029b76f,
archive d36f4b6830cbd65c04c4f296d61035c5e21052ef16b037a8ad29f1f54d1bdedf."
Evidence: `build/f16-final-a6/head.txt:1`, `binary.sha256:1-4`; `build/f16-final-a5/head.txt:1`, `binary.sha256:1-3`.

### P30, line 389 (sha256 phosphor)
Placeholder: `[[BATTERY: sha256]]` (first)
Proposed: "6861463bb0f5d52bd76d5342aea5987f6227adb6c8b1f6e5ac2cab506b6a9660" (attempt 6, `build/f16-final-a6/root/build/f16-reference/phosphor`).
Evidence: `build/f16-final-a6/binary.sha256:1`; also J18.1 binary_sha256 and `build/f16-final-a6/costs/results.json` meta.binary_sha256.

### P31, line 389 (sha256 metallib)
Placeholder: `[[BATTERY: sha256]]` (second)
Proposed: "eaeeec4a9d136aea9a3e736a7a9269251cf353e8af7fde9a41b2a3717e9c7407 (byte-identical to attempt 5's metallib)".
Evidence: `build/f16-final-a6/binary.sha256:2`; `build/f16-final-a5/binary.sha256:2`.

### P32, line 389 (sha256 archive)
Placeholder: `[[BATTERY: sha256]]` (third)
Proposed: "62a02ce03f3c47c5805b7543ac3e776c310bfb18dc4d41b87c9f9546962a3807 (attempt 5: d36f4b68...; the script gained 7 descriptors, 2823 -> 2830)".
Evidence: `build/f16-final-a6/binary.sha256:3`; `build/f16-final-a5/binary.sha256:3`; R5/25/25.1.r1.log:5, R6/25/25.1.r1.log:5; T3:315.

### P33, line 390
Placeholder: `[[BATTERY: quietgate verdict]]`
Proposed (UPDATED): "window 3 quiet for rows 1-7 and 9 (load max 1.27-1.63, no busy process); row 8 VOID 3 / 3 and rep3-linearity VOID 2 / 2 on macOS daemons;
windows 1 (Chrome) and 2 (resume refused) produced no cost row."
Evidence: `build/f16-final-a6/costs/summary.md`:21-36; `R6/24/24.5.r3.log:32, 359, 376, 393, 478, 500`; T3:313-318.

### P34, line 392
Placeholder: `[[BATTERY: for each row that passed in attempt 2, rerun on the final binary or carried with the reason]]`
Proposed (retargeted; replaces lines 391-392): "The binary differs from attempt 5's: the held-twin fix c064b50a changed src (D15) and the archive script gained 7
descriptors (172c9fde); the metallib is byte-identical. Rerun on the final binary (attempt 6): rows 0-6, 18-23, 25, and 6.2, 24, 26 in the quiet window.
Carried from attempt 5, not rerun: rows 7-17: no fix after 475d7393 touched them; the held twin acts only without `--pipeline-sync`, and the f16_check keys
and the corpus capture use it. Identity across every rerun row: 23 step verdicts changed, all FAIL -> PASS (E2); 49 979 / 49 980 raw files sha256-equal, the one
difference is 18.09a.d1, the fixed step (E3)."
Evidence: T3:276-281, 306, 315; E2; E3; `build/f16-final-a{5,6}/binary.sha256:2`.
AMBIGUOUS: that c064b50a and 172c9fde are the only src / shaders / archive changes between 475d7393 and a2eb6287 is the triage's statement; git was not read
here (check `git log --oneline 475d7393..a2eb6287 -- src shaders`).

### P35, line 398 (row 1)
Placeholder: `[[BATTERY: row 1]]`
Proposed: "PASS (attempt 6): 115 / 115 steps: root, configure, build, binary hashes (1.6), marker builds (1.8.*; summary.json markers[]: 20), Debug build and
hash (1.9-1.11); sha256 in the paragraph above."
Evidence: A6S:40-154; A6T:8; `build/f16-final-a6/summary.json` markers.

### P36, line 399 (row 2)
Placeholder: `[[BATTERY: row 2]]`
Proposed: "PASS (attempt 6): 2.1 ctest 182 / 182 (terrain_materials_verify skipped: no CC0 set), 2.2 registration clean (the D7 test now registered,
3ac58287; attempt 5 FAIL)."
Evidence: A6S:155-156; R6/02/2.1.r1.log:367; R6/02/2.2.r1.log; T3:216, 289.

### P37, line 400 (row 3)
Placeholder: `[[BATTERY: row 3]]`
Proposed: "PASS (attempt 6): macOS emulation 69 files, 1 failed (the known `metalfx_lifetime.cpp`), 5 warnings (F15: 48 / 49; the file set grew)."
Evidence: A6S:157; R6/03/3.1.r1.log:5, 15.

### P38, line 401 (row 4)
Placeholder: `[[BATTERY: row 4]]`
Proposed: "PASS (attempt 6): visual_check default, `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`: benches 1-8, 0 of 5 760 000 px,
max delta 0, against build/reference-f16-base; 07 probes N = 48 / 52 / 60 as designed."
Evidence: A6S:158-164; R6/04/4.1-4.4.r1.log (`bench N: 0 of 5760000 pixels differ`); P15.

### P39, line 402 (row 5)
Placeholder: `[[BATTERY: row 5]]`
Proposed: "PASS (attempt 6, `--scene procedural`): indexed and mesh each 284 compatible (worst 26 px), 52 incompatible differ (= F15). Attempt 5's 5.1 on
Sponza bench 4 reproduced the open OPT-2.0 defect (48 081 / 69 903 px, debug modes 1 / 2)."
Evidence: A6S:165-166; R6/05/5.1.r1.log, 5.2.r1.log (`variants: 284 compatible (worst 26 pixels ...)`); T3:217; `tools/f16_battery.py:3480-3485`.

### P40, line 403 (row 6)
Placeholder: `[[BATTERY: row 6]]`
Proposed: "MANUAL (attempt 6): 20 steps PASS (archive_check, JIT, XPC N=2 / N=4 (N=4 exit 1 as designed), activation rigs hitches 0, 6.14a.e9 hot reload,
6.35b.g reload exit 1 as designed), 6.2 hitch_check PASS in the quiet window (n=15, hitches 0); manual 6.22c.c3 / d3 met by hand; 6.14a.d12 met with two
declared deviations (P26)."
Evidence: A6S:167-188, 668; R6/06/6.2.r1.log:1; T3:290-292, 311, 316.

### P41, line 404 (row 7)
Placeholder: `[[BATTERY: row 7]]`
Proposed: "PASS, attempt 5 (carried; attempt 6 identity): 5 / 5 PFMs byte-identical against 01b; 7.27.g6 / 7.27b.h6 byte fields of Sponza D2 PASS."
Evidence: A5S:195-198; R5/07/7.2.r1.log:1-2.

### P42, line 405 (row 8)
Placeholder: `[[BATTERY: row 8]]`
Proposed: "PASS, attempt 5 (carried; attempt 6 identity): f15_check expectations unmet only for `aniso-narrow-sun` and `combo-all-lobes-env`; states equal 01b
plus the F16-added `coverage-shadow-panes-sun@rt / @csm` (green, discriminating control); 8.24.d1-d4, 8.26b.f, 8.27.h PASS."
Evidence: A5S:199-206; R5/08/8.1.r1.log:310, 369; R5/08/8.2.r1.log:1-3.

### P43, line 406 (row 9)
Placeholder: `[[BATTERY: row 9]]`
Proposed: "PASS, attempt 5 (carried; attempt 6 identity): 9.1 corpus 89 cases, 9.2 states equal 01b, 9.22b.c3 exit 1 as declared, 9.22b.c4 absence PASS."
Evidence: A5S:208-211; T3:169, 223.

### P44, line 407 (row 10)
Placeholder: `[[BATTERY: row 10]]`
Proposed: "PASS, attempt 5 (carried; attempt 6 identity): GPU-scene and meshlet self-checks PASS, the 7 corruptions (delta, plane, command, touch, id, depth,
count) each exit 1 as required, f6_check --quick PASS."
Evidence: A5S:213-222.

### P45, line 408 (row 11)
Placeholder: `[[BATTERY: row 11]]`
Proposed: "PASS, attempt 5 (carried; attempt 6 identity): six F15 scenarios native vs forced Apple9 with `--pipeline-sync` 0 px, forced-Apple9 exactness and
visual_check PASS."
Evidence: A5S:223-225; R5/11/11.1.r1.log (`native vs apple9 (pipeline-sync 1):0 px differ`), 11.3.r1.log (`visual check: all benches pass`).

### P46, line 409 (row 12)
Placeholder: `[[BATTERY: row 12]]`
Proposed: "PASS, attempt 5 (carried; attempt 6 identity): 22 / 22 steps (transport, glass receiver, texture transforms, COLOR_0, glass shadow rays, unlit GI /
lights, residues, shadowed hits, GI environment, walk clip, aniso lobe, 20a.c3 reactive)."
Evidence: A5S:226-247.

### P47, line 410 (row 13)
Placeholder: `[[BATTERY: row 13]]`
Proposed: "PASS, attempt 5 (carried; attempt 6 identity): chess rigs GREEN, king / queen bound RED as declared, chess O7 and validation PASS."
Evidence: A5S:248-251.

### P48, line 411 (row 14)
Placeholder: `[[BATTERY: row 14]]`
Proposed: "PASS, attempt 5 (carried; attempt 6 identity): DI paths PASS; secondary arms RED as declared (exit 1)."
Evidence: A5S:252-253.

### P49, line 412 (row 15)
Placeholder: `[[BATTERY: row 15]]`
Proposed: "PASS, attempt 5 (carried; attempt 6 identity): 238 cases / 168 scenes, every case bitwise 0 ULP (8-bit 0 px), 0 failures; 216 controls, 151 leave
the envelope."
Evidence: A5S:254; R5/15/15.1.r1.log last line (`"cases": 238, "scenes": 168, "failures": [], "cls_max_ulp": 0, "controls": 216, "controls_leave_envelope": 151`).

### P50, line 413 (row 16)
Placeholder: `[[BATTERY: row 16]]`
Proposed: "PASS, attempt 5 (carried; attempt 6 identity): F15 overflow scripts 16.1-16.4, 44c-FIXTURE (D07) green, 16.38a.g2 sizes; OVF-1 and DEC-6 keys are judged
in row 18 on the final binary (OVF-1 12 / 12, DEC-6 9 / 9)."
Evidence: A5S:255-261; R5/16/16.5.r1.log:1, 16.6.r1.log; E1.

### P51, line 414 (row 17)
Placeholder: `[[BATTERY: row 17]]`
Proposed: "FAIL, attempt 5 (carried): corpus 24 / 24 (C0-IDENTITY, PATH-CHECKS); 43-RUN and 43-APPLE9 FAIL by the gate rule (D13; P18); 43-VALIDATE PASS; 17.06.b1-b8
and 17.26c.c1-c3 PASS; manual 17.26c.c4 NOT MET (control void, P25)."
Evidence: A5S:262-283; A5T:24; T3:224-227.

### P52, line 415 (row 18)
Placeholder: `[[BATTERY: row 18]]`
Proposed: "FAIL (attempt 6): 354 steps, 326 PASS, 28 FAIL. Gates (E1): 37 of 39 ids met with every control failing; PAR-5 has no passing entry; OIT-5 misses
`oit-quads` on the overflow path (declared). The 28 FAIL: 18.1 (PAR-5), 18.2 (`oit-quads`), 18.C (both), 18.14a.c3 (R18 stop rule, measured on F15 too: D14),
18.16.c2 (R13: 34 / 921 600 px one half-float step, cause in the pre-16..F3 range, partial), 20A1-DENOISED and 25B-RED (non-discriminating, known), and 21
pre-F3 marker identity steps (18.17.d1-d4, 18.19.c3 / c4 (+cmp), 18.26.i2, 18.27.g3 / g4, 18.27b.h3 / h4, 18.27c.g1 / g2 / h1 / h2, 18.28.i3 / i4, 18.29.g3 /
g4). 18.3, 18.4, 18.R PASS; every attempt-5 failure fixed since now passes (E2)."
Evidence: `build/f16-final-a6/summary.json` steps (row 18: 326 PASS, 28 FAIL); A6S:189-542 (FAIL lines 192, 255, 256, 260, 474, 481-484, 491-494, 500, 505, 507,
510-511, 514-515, 519-522, 524-525, 528-529); T3:297-304; DEC:188-192.

### P53, line 416 (row 19)
Placeholder: `[[BATTERY: row 19]]`
Proposed: "PASS (attempt 6): 19.1 GREEN under forced Apple9 (234 keys met, controls 40 / 40 fail; OIT-1/3/4/5, RAS-1..6), 19.2 GREEN (overflow, 5 keys,
controls 2 / 2), 19.20b1.e PASS."
Evidence: A6S:543-546; R6/19/19.1.r1.log:385, 19.2.r1.log:57; J19.1 / J19.2 (family apple9).

### P54, line 417 (row 20)
Placeholder: `[[BATTERY: row 20]]`
Proposed: "PASS (attempt 6): F15 transmission clip 20.1 exit 5 as expected ('CONTROL NOT CONVERGED: NOT JUDGED'), 20.2 control group, 20.3 'ALL EXPECTATIONS MET';
F7/F8 suite 20a.c4 (final) and 20a.c5 (F15 base with ee95ed08's MetalFX hunk) both 36 PASS / 6 FAIL with the same six FAILs (history-1/2/3, apple9,
tile-guides, exposure: pre-existing in F15), 20a.c6 states equal; 20B1-F7F8 PASS. The F16 clips (blend, blend-fog, glass, particles, decal) run as row-18 pre
steps and are judged by 18.1 (temporal 6 / 6, controls 11 / 11)."
Evidence: A6S:547-554; R6/20/20.1.r1.log, 20.3.r1.log (last lines); R6/20/20.20a.c4.r1.log:18-25, 20.20a.c5.r1.log:18-25; T3:264, 305; E1.

### P55, line 418 (row 21)
Placeholder: `[[BATTERY: row 21]]`
Proposed: "PASS (attempt 6): 21.20b1.d2, no 124-byte, 44A-FIXTURE (control binary fails), glass receiver cache, coverage of the particle / decal / depth-copy /
partial-render / guide self-checks by row-18 keys, 03-REPORT, B0-SL-1."
Evidence: A6S:555-561; R6/21/21.4.r1.log:1-7; P19.

### P56, line 419 (row 22)
Placeholder: `[[BATTERY: row 22]]`
Proposed: "PASS (attempt 6): 59 / 59 steps; 22.1 GREEN (192 keys), 22.1.api GREEN (49 keys), 22.25b.b.api and 22.26a1.c2.api PASS (attempt 5: archive misses,
harvested), 22.10.e2 exit 1 as designed."
Evidence: A6S:562-620 (563, 566, 586, 588); J22.1 / J22.1.api (`R6/22/22.1/r1/results.json`, `R6/22/22.1.api/r1/results.json`); T3:249, 265.

### P57, line 420 (row 23)
Placeholder: `[[BATTERY: row 23]]`
Proposed: "FAIL by tool scope (attempt 6): 23.2 102 / 102 warmed-up re-runs met (exit 0, gpu_allocations 0, fallbackDraws 0); 23.3 and 23.38b1.h6 leaks 0;
23.1 classes CLIP 74, NO-FIELD 174, NO-TWIN-F15 564, O7-MISSING 231, O7-ZERO 725, PASS 41 (no TWIN-HIGHER, no O7-NONZERO). The 231 O7-MISSING are script and
ras1-variant reports 23.2's selection never re-runs; the device twin diagnosis judged all 231: 211 twins 0, 8 particles-fog twins 0 after a fresh oracle folder,
10 run-time activation reports list exactly ticket 22's first-activation set, decal-mask-64-resize 10 = its one resize; activation-sequence@declared 1 = a
one-time transient-heap growth (pre-F16 mechanism). No per-frame allocation. Fix for the next battery: 23.2 selection covers script keys."
Evidence: A6S:621-624; R6/23/23.2.r1.log; R6/23/23.1.r1.log:2042; R6/23/23.3.r1.log:139; T3:307-310; `build/f16-o7-a6/evidence/`.

### P58, line 421 (row 24)
Placeholder: `[[BATTERY: row 24]]`
Proposed (UPDATED): "FAIL (attempt 6, window 3): 24.1-24.4 PASS (D2 band met, known cost detected); 24.5 exit 124 (step timeout; row 7 missed, row 8 VOID,
rep / xcheck windows not run); 24.6 PASS; 24.7 VOID; 24.8 / 24.9 PASS (rows 10 / 11); 24.10 FAIL (summary); 24.12.d PASS; 24.22.a8 VOID."
Evidence: A6S:890-902; A6T:31; `R6/24/24.10.r2.log`.

### P59, line 422 (row 25)
Placeholder: `[[BATTERY: row 25]]`
Proposed: "PASS (attempt 6): 2830 descriptors <= 2876; floor archive last slice offset 3 729 954 160 B < 3.8e9 B (P24)."
Evidence: A6S:625-628; R6/25/25.1.r1.log:5; R6/25/25.3.r1.log:10, 12.

### P60, line 423 (row 26)
Placeholder: `[[BATTERY: row 26]]`
Proposed: "MANUAL (attempt 6, quiet window): 26.1 / 26.2 PASS, median 57.182 s vs 53.445 s, growth 7.0 % (reported; F15 status 'not demonstrably met'
unchanged); the 44 manual items (patched controls, conditional fallbacks) go to the residue audit."
Evidence: A6S:753-798; R6/26/26.2/r1/growth.txt:1; T3:315.

### P61, line 425
Placeholder: `[[BATTERY: cost table with window state]]`
Proposed (UPDATED): the 11-row table of `build/f16-final-a6/costs/summary.md` (window 3): 1 met (band 0.008 ms, abs 14.963 ms, alloc 0); 2 met (0.134 ms, 0.166 MiB); 3 met (0.810 ms per
pane); 4 met (1.870 ms); 5 not measured (0.075 ms, 21.093 MiB, xcheck-5 not run); 6 not measured (0.015 ms, 7.910 MiB, xcheck-6 not run); 7 missed (1.874 ms
against 1.6); 8 VOID; 9 met (0.049 / 0.014 ms, 0.190 MiB); 10 met (2830); 11 met (27 / 27). Pending (supplementary run on AC): row 8, xcheck-5 / -6, rep windows.
Evidence: `build/f16-final-a6/costs/summary.md`:7-17, 29-36; `build/f16-final-a6/costs/results.json` rows / windows; `tools/f16_costs.py:181` (rows 5 / 6 need their xcheck window).

---

Numbering: `grep -n '\[\[BATTERY'` lists 58 LINES; line 389 holds 4 placeholders, so there are 61 placeholder instances and 61 sections:
P01-P07 (lines 21-173), P08-P20 (table lines 184-196), P21-P28 (lines 296-385), P29-P32 (line 389 x4), P33 (390), P34 (392), P35-P60 (table lines 398-423),
P61 (425). Every section names its draft line.

## Placeholders I could not resolve (or only partly)

1. P02 (line 24, tick decision): a decision, not evidence; recommendation given (leave all four unticked), the orchestrator decides after the residue audit.
2. P20, P23, P58, P61 (UPDATED): the D2 band and cost rows 1-4, 7, 9-11 are measured in window 3; still open: row 8 (VOID), rows 5 / 6 (xcheck not run), the
   rep windows, 24.7 and 24.22.a8 (VOID): pending (supplementary run on AC) except 24.22.a8 / 24.7, which are not in the planned run.
3. P25 (line 381, 17.26c.c4): first clause void by decision (no counterfactual F3 port); the `--transmission auto` comparison for the second clause: NO EVIDENCE.
4. P14 (line 190): rows 4 / 18 presence counts have no battery step; the values given are a hand reading of the 18.1 reports.
5. P06 (line 161): ticket 46's row-21 text names `--debug-particles 8`; the delivered PAR-1 key runs `--debug-particles 600` (pool rig), 1 (pause rig), 4
   (no-emitter rig). Either the handoff states the delivered intervals or the deviation is declared.
6. P34 (line 392): the claim that c064b50a and 172c9fde are the only engine / archive changes after 475d7393 comes from the triage; git was not read.
7. P27 (line 384): the 1024-thread and collision-kernel risks are judged by passing keys, not by a direct `maxTotalThreadsPerThreadgroup` readout.

## Draft text found wrong or stale (outside the placeholders)

- :7 cites only `triage-2026-12-02.md`; attempts 3-6 are in `triage-2026-12-03.md`.
- :16 "1109 commits at 75e912d0" and :18-19 "attempt 3 is build/f16-final-a3": stale (final tip a2eb6287, attempt 6); the commit count was not rechecked (no git).
- :131 "rows ... 20 (blend, blend-fog)" and :161 / :173 "row 20": the F16 clips run as row-18 pre steps (A6S:200-254) and are judged by 18.1.
- :161 "row 21 --debug-particles 8": the PAR-1 key runs `--debug-particles 600` (`tools/f16_particle_check.py:38`); 8 is the text of `46-phase-closure.md:62`.
- :173 "row 16 DEC-6 keys": DEC-6 is judged in 18.3 (R6/18/18.3.r1.log:7-15); 16.6 only maps it.
- :186 "row 24 D2 band with 44c": row 24's band window is base / final / cost (`tools/f16_costs.py:131`); no 02 / 44c arm exists in the final battery.
- :197 "38 manual steps": `summary.json` lists 48 manual steps in attempt 5 and 47 in attempt 6 (row 6: 3, row 17: 1 (a5), row 26: 44). CHECK whether 38 was the
  planned count at 46's merge.
- :363 "2811 descriptors (1728 / 270 / 717 / 96) ... +148, +5.56 %": at a2eb6287 the committed script holds 2830 (1737 / 271 / 726 / 96), +167, +6.27 %
  (R6/25/25.1.r1.log:1-5; attempt 5: 2823).
- :381 "final build 21 285 px": that is attempt 5's binary (row 17 was not rerun in attempt 6).
- :389-392 "Attempt 3 ..., attempt-2 rows": retarget to attempt 6 / attempt 5 (P29-P34).
- :400 "48 / 49 as F15": the final run checks 69 files, 1 known failure (R6/03/3.1.r1.log:15).
- Brief to this pass: "501 / 507 row-18 step verdicts identical" is T3:299's partial count (lines up to 18.26.i2, including 2.2 and 5.1); the full comparison is E2.
