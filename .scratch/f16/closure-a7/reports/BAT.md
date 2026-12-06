# WP BAT report (closure round, attempt 7)

**bat1** (`closure/a7-bat`, merged c291d24b): contract `.scratch/f16/closure-a7/patch-run-schema.md`; D1 (validated runs carry
`--no-pipeline-archive --pipeline-sync`, row 22 = 22.1 / .api / .sv, twins, backends pyramid / depth-copy); `patch-run`; 23.1 scope
(O7 shim, 119/119 a6 folders); speed directive (prebuild + marker reuse, patch slots s0/s1, binary-identity root move + step 0.8,
row-24 quiet gate 24.pre0). Device: SV batch 0 messages, twins 21/21 PASS, slot smoke EXIT 0. Wall-time table: commit c50df6e8.

**bat2** (`closure/a7-bat2` from phase/f16 c291d24b): 9a70c4d4 merge tool, 9aabd010 integration, + this report.
**Merge command** (from the repo root; re-runnable, writes nothing when everything is applied):

    python3 -I tools/f16_closure_merge.py            # all fragments of .scratch/f16/closure-a7/steps/ -> 46c.md + 46c.json,
                                                      # applies every `supersedes`, runs check-manifest: exit 0 only with 0 problems
    python3 -I tools/f16_closure_merge.py --check     # exit 1 when 46c is stale or a supersession is pending

A later WP drops `<WP>.json` + `<WP>.md` into `steps/` (generators / notes go to `steps-notes/`).  Ids `<WP>.x`, `<ticket>.x` or
`<stem>.x` become `46c.<WP>-<prefix>-x`.  An entry that replaces an old one says so: `"supersedes": ["22.a8"]` (entry),
`["gate:43:43-RUN"]` (gates map; row 17 skips a superseded 43 gate), `["selector:18:<key>"]` (f16-run of row 18 naming the key:
rows.json exclusion, one judging entry).  `by` lists every claimer; layout and old `why` kept; `--check` = the RealTree test.

**Done**: (1) STEPS' non-fragment files -> `steps-notes/` (paths fixed; merge_parts.py still writes `steps/STEPS.*`).
(2) 46c = 169 steps from BAT, G43, PAR5, STEPS, TINY. (3) Supersession: 22.a8 -> 46c.TINY-22-a8r; 14a.d12 -> four
46c.STEPS-a7s-14a-d12-*; G43 in 46c (brief 43 untouched): gates 43-RUN / 43-APPLE9 (17.1 / 17.2) + 43.c1, 43.d, 43.g1-g3 ->
46c.G43-*; `plan --row 17` = 17.pre1, 17.pre2, 17.3, post hook (G43's nine), 17.pause. PAR5: 46c.PAR5-35a-p5k1 judges its six keys
(both base keys and @apple9 / @rt-off / @atmosphere); 18.1 excludes them (checked: one judging entry each).
**Found while merging** (fixed, flag if you disagree):
- BAT's twins of 35a.d1 / 35a.d2 duplicated PAR5's 35a.p5v1 / p5v2 (same arguments): BAT's dropped.
- STEPS' a7s.23-169-run, 23b-136-run, 23b-136-check: shader validation without `--pipeline-sync` (by ticket design) broke D1 as
  merged; now API layer only, like ticket 31a's held frames (shader validation of these fixtures: BAT-sv-pyramid / -sv-depth-copy).
  Alternative: narrow D1's sync rule to RT runs (D1's literal scope).  STEPS' dry run passed them with shader validation.
- STEPS names markers at-13b / pre-09b-fix that were not in markers.json: added (599bcffd; branch f16-battery/pre-09b-fix 67d649d4 =
  pre-09b + patch-identical ee95ed08, 948abeb1). MARK owns markers.json: expect a trivial conflict.
- f16_particles_reference.py (PAR5) had no lock class: `none` (CPU numpy, particle_resim_cli links phosphor_core only).

**Verification** (CPU only, no build, no GPU): test_f16_battery 158 (imports the merge / closure / backend cases), reader 65,
manifest 21 / b 24 / c 9 (uv + mitsuba) / d 8, closure 18, backend 12, merge 16, band 61, quiet_gate 19, activation_allocations 21,
f16_check 74, corpus 112, particle_light_check 47, absence 27, costs 27, activation_gate 50: OK.  particles_reference 143/144: its
`Exported` class needs the ctest binary (F16_33A_TESTS_BINARY, not built here).  check-manifest: 112 briefs, 1393 steps
(superseded 55), 22 markers, 0 problems; merge --check up to date; a second merge run changes no file.  Failing-first: the 10 new
tests fail on c291d24b.  Outside BAT's files: STEPS' / G43's / PAR5's / TINY's fragments and STEPS' parts, 14a / 22 / 43.json,
rows.json, markers.json, test_f16_battery_manifest_c.py.
