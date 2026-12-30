# Coverage review r2 — phase F17 (closure lane)

Sources: `docs/ROADMAP.md:729-737`, `docs/plans/F17.md`, the JSON blocks of the 96 tickets (read with `python3 -I`), and
the tools and source files named below. Linter: `python3 -I tools/phase_plan.py lint --anchors` → `96 tickets, 20
decisions: 0 problems`. This file re-checks the four sections of `coverage-r1.md` against today's tickets. Per-ticket
findings are in `90-r2.md` … `96-r2.md`, cited as `90b/B1` and so on.

## 1. Roadmap coverage (coordinator question 4)

| Clause (literal) | Gate today | Status r2 |
|---|---|---|
| F17.1 "Bloom fisico basato sull'energia" / "kernel normalizzati", "Energia di impulse" | BLM-1, BLM-7 | runnable; threshold open (rehearsal) |
| "bordi immagine" | BLM-2 | runnable; open threshold |
| "nessun flicker su subpixel" | BLM-3, BLM-8 | runnable; open thresholds |
| "gestione highlight HDR" | BLM-1/3/7/8 on the impulse fixture | an isolated highlight only; no gate over lit content (D04), listed by 96 step 1 item 6 |
| "costo mip chain" | BLM-4 (16b, quiet window) | runnable; 16b is an ancestor of 95 and 96 |
| F17.1 "lens dirt" | BLM-S3, BLM-5 | runnable; `@apple9` variant now exists (15: thirteen keys incl. the two dirt keys) — **r1 gap closed** |
| F17.2 "Depth of field" / "CoC signed" | DOF-1 | runnable |
| F17.2 "bokeh fisico" | DOF-9 (29: `--lens-blades 5`, accumulation reference, option controls `blades-rotated`, `blades-off`) | **r1 gap closed** (runnable, threshold open); no `@apple9` key and no reason in 91's table (91/m1) |
| "Occlusioni sottili", "focus pull", "bordi near/far senza halo" | DOF-2, DOF-3, DOF-4 | runnable |
| "gather/scatter bounded" | CPU bounds tests; DOF-8 (29b) | 29b is now an ancestor of 95/96 — **r1 gap closed** |
| F17.3 "Motion blur per oggetto e camera" | MBL-2 (object and camera measured separately) | runnable; "no gate moves both at once" is in 96 step 1 item 6 |
| "spin", "disocclusioni", "velocity dilatata", "nessuna scia", "camera cut", "shutter time dichiarato" | MBL-3, MBL-4, MBL-5, MBL-6, MBL-1/2 | runnable |
| F17.4 "Color grading con LUT 3D" / "LUT identity" | GRD-1, GRD-2 | runnable; size 65 CPU only (95, 96) |
| "colori fuori gamut" | GRD-3 | "out of the shaper range", stated in 96 item 6 |
| "output SDR/EDR coerenti" | GRD-4, GRD-5 | partial by construction (display state), stated in 96 item 6 |
| "film grain", "grain seed" | LNS-3, LNS-5 | runnable |
| "aberrazione cromatica", "vignetta", "parametrici" | LNS-1, LNS-2, LNS-4 | proven at 0 and 0.5, stated in 96 |
| F17.5 "Pass fusi … dove possibile (O1)" | FUS-S1, FUS-1, FUS-2 | runnable; 96 now has the rule: a measured rejection by FUS-2 closes the task — **r1 gap closed** |
| "Equivalenza tollerata definita prima" | FUS-1 | threshold still open on P03's ulp numbers; 54's `blocked_by` (52, 53, 00b, 08b) does not hold P03 (outside this lane, not re-reviewed) |
| "frame completo e post+MetalFX sul preset" | FUS-0, FUS-2; CST-1 | frame: runnable. post+MetalFX: CST-1, see the exit row |
| **Exit** "post completo entro 2 ms su T0 incluso MetalFX" | CST-1 (93, tool 93b) | runnable in form, **not provable as written**: the control adds the known cost outside the judged sum (93/B1, 93b/B1), and every budget key's `bloom-off` control is refused by 03a refusal row 8, so `measure` can never print `GREEN` (93/B2, 93b/B2). T0 `EXTERNAL_VALIDATION_PENDING` (D16) |
| plan exit "modalità nativa e fallback pertinenti" | CHN-6a, CHN-6b (91) | runnable — **r1 gap closed**; table gap DOF-9 (91/m1) |
| plan exit "budget/preset espliciti" | `tools/f17_presets.py` (03c) | present |
| plan exit "warmup/steady-state e almeno tre repliche" | `cost.MEASURE` imported by 93b, three repetitions for CST-1 | **r1 gap closed** |
| D14 "everything off: 0 px, 0 passes, 0 ms" | CHN-1, CHN-2; CHN-4a … 4f; CHN-5; CST-2 | 0 px (visual/exact) and 0 passes: runnable. **F13/F14 corpus on both families: never green** (CHN-4b, CHN-4c: 90/B1, 90b/B1, B2). f15 leg lock (90b/M1). "0 ms": CST-2 runnable |
| plan "grain ed effetti artistici disattivabili nei test numerici" | D14 defaults; LNS-4; CHN-5 (`chain-alone-grain`) | covered |
| plan "Fuse solo pass equivalenti senza perdere qualità o overlap utile" | FUS-1, FUS-2 | covered (FUS-1 threshold open) |
| plan risk "conservare intermediate debug views" | BLM-S4, DOF-S3, MBL-S4 (L2 smokes with `--debug-post-view`) | covered at merge and in the battery (L2 rows rerun) |
| plan delivery "Log prestazioni in perf-log, esperimenti in opt-log" | ticket 96 (sole writer, R10) | covered, but P09's `spikes.md` is not an ancestor of 96 (96/M1) |

Every clause has a gate or is stated as a declared approximation in 96 step 1. Two are not provable as written: the exit
(CST-1) and the D14 claim for the F13/F14 corpus.

## 2. Gate coverage

Counts today: 112 gates in 96 tickets — 72 L3, 34 L2, 6 L1. Every gate has `argv`, `control_argv` and `timeout`. In r1,
9 gates had no argv and 27 had no timeout. 32 gates have an `open:` threshold:
- all of BLM except the smokes, BLM-4 included;
- DOF-1 … 9;
- MBL-1/2/3/7/8/9;
- GRD-1/2/3/5/6, LNS-1/2/3;
- FUS-1.
A clause proven by one of them is proven only once the number exists.

Closure-lane gates: 31. Usable today: CHN-4a, 4e, 4f, CHN-5, CHN-6a/6b, CHN-7b/7c/7d, CHN-8a … 8i, CST-2/3/5, CHN-9.
Not usable as written:
- CHN-4b and CHN-4c never pass, and their controls have no file (90b/B1, B2).
- CHN-4d: raw-flock child, no workable lock (90b/M1).
- CHN-7a: the audit counts `post_common_probe` and cannot reach 0 problems (92/B1, 92b/B1).
- CST-1: control outside the sum; `bloom-off` refused (93/B1, B2).
- CST-4: `bloom-off` refused (93/B2).
- CHN-8d0 … 8d3: the reference is not a row (94/M1).

**Reachability by the battery.**
- Both passes of 95b together start every row. The timing tickets 16b, 29b, 38b, 49c, 50b, 54b and 93 all list
  `quiet-window` and run in pass 2.
- CHN-9 is L1 and CPU only.
- New risks: the driver reads `gates.json` instead of `result.json` (95b/M1); 94's references are not retaken at a
  new commit (94/M1).
- Quiet-window rule R7: only timing tickets hold quiet-window gates, plus 93's CST-4, which R11 does not list (93/m1).
  The r1 mixing in 16, 38 and 54 is gone: their timing gates moved to 16b, 38b and 54b.

**`@apple9` variant, or a reason.** Ticket 91's table now gives the variant or a reason for every effect gate except
DOF-9. It omits the non-effect gates (CHN-0, CHN-4b/4d/4e, CHN-7a/7b/7d, CHN-8*, CHN-9, CST-3, CST-5), which "Done when"
also requires (91/m1).

## 3. Dependency sanity

- Same-file owners: 19 files have more than one owner; every pair is ordered by `blocked_by` (0 unordered pairs,
  recomputed).
- Tracked documents: only 96 owns and edits `docs/ROADMAP.md`, `docs/plans/HARDWARE_VALIDATION.md`, `docs/perf-log.md`,
  `docs/opt-log.md` (searched across all tickets) — **r1 gap closed**. `tests/test_pipeline_script.cpp` and
  `tools/visual_check.sh` are not edited; the F17 pipeline case lives in `tests/f17/test_pipeline_script_f17.cpp` (92).
- Symbols or files of another ticket without a `blocked_by` path, in this lane:

| Ticket | Uses | Owner not reached | Finding |
|---|---|---|---|
| 90b | report keys `post.*`, `schema_version == 14` | 03b | 90b/M2 |
| 92b | row `display` harvested at 45's merge with `tools/testdata/f17_fused_square17.cube` | 50 (45 and 50 unordered) | 92b/M1 |
| 96 | `.scratch/f17/spikes.md` (and `spec.md`, `metrics.md`) | P09 (P06, P10) | 96/M1 |
| 90b, 93b | device-only data (`f17_identity33.cube`, `f17_look33.cube`, `f17_dirt128.png`) | 47b, 15 | none: reached through the gate tickets 90 and 93; the unit tests do not open the files |

- Longest chain (recomputed): 19 tickets —
  `02 → 04 → 03a → 06 → 07 → 07a → 07b → 08c → 09e → 35b → 36 → 37 → 38 → 50b → 54b → 90 → 91 → 95 → 96` (r1: 17).
  The tail lengthened because 91 now waits for 90, and 90 waits for 54b.

## 4. Pre-existing F16 checks that F17 breaks, and who repairs them

| Check | r1 | r2 |
|---|---|---|
| Schema pins in `tests/test_f16_options.cpp`, `test_f16_report.cpp`, `test_bench_report.cpp` | 03b | covered (unchanged) |
| F16 gate `03-REPORT` (schema 13 in a jq line) | not repaired | superseded by CHN-8g (keys of 90b; every jq condition with schema 14; control `schema-13`) — **closed** |
| `GPUPostParams` size and `--debug-post-curves`; hot-reload probe in `post_fs` | 46 | covered (LNS-R1, LNS-R2) |
| `tests/test_pipeline_script.cpp` existing cases vs the merge-time harvest | nobody | **closed**: 09b calls 92b `add`, which only adds (merge keeps every left item; CHN-7b `lost` proves it); the existing cases pin sets and named non-F17 kernels only |
| F17 coverage of the pipeline script | nobody | `tests/f17/test_pipeline_script_f17.cpp` (92, 24 kernels, "exactly one descriptor") — closed; CHN-7a broken by the probe kernel (92/B1) |
| Descriptor count, fat-archive budget, archive build time | nobody | CHN-7d (fat budget, control `--budget-bytes 1`); count and build time recorded in `.scratch/f17/pipelines.md`, not gated — closed |
| `tools/archive_check.sh` | not broken | regression row CHN-8i on the committed script; its reference `build/reference-f17-base` is valid for the tip because CHN-4a precedes it |
| `tools/visual_check.sh` log filter | unverified | still unverified. Step 2 of 94 is the first run of the eight benches with `--post` implied under shader validation. A line outside the allowlist would fail every visual row, and no ticket may edit the script |
| `tools/hot_reload_check.sh` watcher window with more sources | unverified | still unverified; first shown by CHN-8h |
| `--resize-every` self-check | nobody | CHN-8f (offscreen resize applied after `resizeFrames_ >= resizeEvery`, `engine.cpp:1325-1327`) — closed |
| **new:** `tools/f16_corpus_freeze.sh` deletes every `.pfm` (line 68), retries exit 4 forever (lines 59-64), and must not run under `tools/gpu_lock.py` (ticket 01) | — | broken method in 90b's `f13` leg (90b/B1). The F13/F14 corpus needs a comparison on the files the script keeps |
| **new:** `tools/f16_apple9.sh` writes `.png`/`.json` only and exits 0 always (ticket 01 reads `steps.txt`) | — | broken method in 90b's `f13-apple9` leg (90b/B2) |

## Re-check of the r1 resolution list
- Exit clause not runnable — not closed: CST-1 is runnable but cannot pass, and its control does not move the sum
  (93/B1, B2).
- CHN-6 not runnable — confirmed (91).
- D14 corpora and "0 ms" — not closed for the F13/F14 corpus (90/B1); "0 ms" confirmed (CST-2).
- Nine gates without argv — confirmed: 0 without argv plan-wide (112 gates).
- 29b and 49c not ancestors — confirmed.
- CHN-9 and no command for the rows — confirmed (95, 95b), with 95b/M1 on how the status is read.
- Smoke gates at the tip — confirmed.
- Gates without timeout — better than stated: 0 gates without `timeout` today.
- `@apple9` variant or a reason — confirmed except DOF-9 and the non-effect gates (91/m1).
- Polygonal bokeh — confirmed (DOF-9 with argv and option controls).
- Tracked files without an owner — confirmed.
- Section 4 items — confirmed as in the table above; log filter and watcher stay open as unverified.
- 15 and 48 cite D16 without `needs: owner` — confirmed for 48 (`needs` = `owner`). 15 no longer cites D16 (decisions
  D04, D05).

## Unverified
- Whether the F15/F16 corpora are bit-stable run to run (only the A/A step after a red leg decides).
- Whether visual_check with the F17 option set runs clean under shader validation (94 step 2).
- Whether the archive keys find the F17 pipelines under forced Apple9 capabilities (91).
