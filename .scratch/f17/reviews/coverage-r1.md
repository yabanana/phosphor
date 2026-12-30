# Coverage review r1 — phase F17 (closure lane)

Sources: `docs/ROADMAP.md:729-737`, `docs/plans/F17.md`, the JSON blocks of the 89 tickets (read with `python3 -I`), the
tools and tests named below. Linter: `python3 -I tools/phase_plan.py lint --anchors` → `89 tickets, 20 decisions: 0 problems`.
Per-ticket findings are in `90-r1.md` … `96-r1.md`; this file refers to them as `90/B1` and so on.

## 1. Roadmap coverage

"Proven by" names the device gate whose metric measures the clause. "Runnable" = the gate has `argv` and `control_argv`
today. 37 of the 88 gates still have an `open:` threshold (all of BLM, DOF, GRD, LNS except the smokes; MBL-1–4, 7–9; FUS-1;
CHN-0; CST-2): a clause "proven by" such a gate is proven only once the number exists.

| Clause (literal) | Tickets | Gate | Status |
|---|---|---|---|
| F17.1 "Bloom fisico basato sull'energia" / plan "kernel normalizzati", "Energia di impulse" | 10–13, 15, 16 | BLM-1 (energy ratio of the impulse), BLM-7 (pixel by pixel against the numpy model) | proven, runnable |
| plan "bordi immagine" | 16 | BLM-2 (bound of D05 on the edge fixture) | proven, runnable |
| plan "nessun flicker su subpixel" | 16, (17) | BLM-3 (energy over 64 sub-pixel offsets), BLM-8 (peak) | proven, runnable; BLM-8's bound waits for a source (bloom note 3a), spike 17 only if red |
| plan "gestione highlight HDR" | 08a, 16 | the impulse fixture has radiance (1024, 512, 256) (ticket 08a line 279) in BLM-1/3/7/8 | proven for an isolated highlight; no gate on a highlight over lit content (D04 keeps no firefly weighting) |
| plan "costo mip chain" | 16 | BLM-4 (sum of the twelve `Post bloom` units, 3840x2160) | runnable; threshold = owner share (P08), open |
| F17.1 "lens dirt" / plan "lens dirt separata" | 14, 16 | BLM-S3 (smoke), BLM-5 (energy rises by the linear value of the dirt byte; control `dirt-off`) | proven, runnable; **no `@apple9` key** (`bloom-dirt` is not among "the first eleven keys" of ticket 15) |
| F17.2 "Depth of field" / plan "CoC signed" | 20–24, 27, 29 | DOF-1 (radius of the far point against the thin-lens value; key `dof-chart-coc` against the model) | proven, runnable |
| F17.2 "bokeh fisico" | 21, 22, 20 | CPU only: tests "F17 21: hexagon samples…", "F17 22: sample table of the circle, the hexagon and the triangle" | **not proven on the device**: `--lens-blades` appears in no key and no gate (`rg -l -- "--lens-blades" .scratch/f17/tickets` → 03a, 03b only); DOF-1…8 run "the fixture lens" with the circular aperture. The polygonal aperture reaches the GPU through `dofBuildSampleTable(…, bladeCount, bladeRotation)` (ticket 24 line 546) and is never looked at |
| plan "Occlusioni sottili" | 28, 29 | DOF-2 (regions near-over-focus, near-over-far, focus-over-far against the accumulation reference) | proven, runnable |
| plan "focus pull contro reference" | 29 | DOF-3 (`--lens-focus-script 2:4:9`, nine steps) | proven, runnable |
| plan "bordi near/far senza halo", "separazione foreground/background" | 29 | DOF-4 (rows far and near) | proven, runnable |
| plan "gather/scatter bounded" | 22, 29b | CPU tests of the loop bounds; DOF-8 (cost at 1080 and 2160) | proven as cost; ticket 29b is **not an ancestor of 95 or 96** (95/M5) |
| (D08) transparency under DoF | 26, 29 | DOF-6 (declared error, two-sided) | declared approximation, measured for a pane; particles declared only |
| F17.3 "Motion blur per oggetto e camera" / plan "Oggetti contro camera" | 35b, 37, 38 | MBL-2 (keys `motion-blur-object`, `motion-blur-camera`) | proven separately: object with a static camera, camera with a static world (D10 as amended). **No gate has both moving at once**; say so in the handoff |
| plan "spin" | 38 | MBL-3 | proven, runnable |
| plan "disocclusioni", "velocity dilatata con rejection depth" | 38 | MBL-4 (a: static pixels untouched bit for bit; b: band error) | proven, runnable |
| plan "nessuna scia da history stale", "camera cut disabilita blur" | 38 | MBL-5 (cut frame and its neighbours), MBL-6 (paused clip) | proven, runnable, thresholds fixed |
| plan "shutter time dichiarato" | 37, 38 | MBL-2 reference = 64 sub-frames at shutter 0.5; MBL-1 exact box filter | proven for one shutter value |
| (sky, transparency) | 36, 38 | MBL-7, MBL-8 | proven / declared (D08) |
| F17.4 "Color grading con LUT 3D" / plan "LUT identity" | 40–45, 48, 49 | GRD-1 (identity tables of 33 and 17), GRD-2 (look table of 33 against the numpy grade) | proven, runnable; size 65 CPU only (grading note 8) |
| plan "colori fuori gamut" | 49 | GRD-3 (components outside the −4…4 stop range, negatives included, against the clip) | proven as "out of the shaper range"; the word gamut is covered by the fixture `gamut-chart`, not by a gamut-mapping metric — state it |
| plan "output SDR/EDR coerenti" | 49 | GRD-4 (linear captures sdr vs edr, `rendering.edr` true), GRD-5 (8-bit codes) | runnable; depends on the state of the physical display (grading note, item 3) → partial by construction |
| F17.4 "film grain" / plan "grain seed" | 46, 48, 49b | LNS-3 (against the numpy grain, seeds 1 and 2), LNS-5 (repeatability, grain 0) | proven, runnable |
| F17.4 "aberrazione cromatica" | 45, 49b | LNS-1 (strength 0.5 on the edge fixture) | proven for one strength |
| F17.4 "vignetta" | 45, 49b | LNS-2 (cos^4, strength 0.5) | proven for one strength |
| plan "vignetta e aberrazione parametrici" | 49b | LNS-4 (zero strength = no pass, identical image) | proven at 0 and 0.5 |
| F17.5 "Pass fusi in un unico compute dove possibile (O1)" | 50–54 | FUS-S1 (smoke), FUS-1 (fused vs explicit, 12 pairs), FUS-2 (measured benefit decides the default) | runnable. Only the three display operators are fused (`Post fused display`, D13); "dove possibile" for bloom, DoF and motion blur is decided by D13, not measured. If FUS-2 rejects fusion the box needs a rule (96/M2) |
| plan F17.5 "Equivalenza tollerata definita prima" | 54, P03 | FUS-1 bound `bound(G, n) + float32_term(…)` | defined before the run only if P03 delivers the ulp bounds (bloom note 3c: "Without (c) ticket 54 stops at step 1") |
| plan F17.5 "frame completo e post+MetalFX sul preset" | 50, 50b, 54, 93 | FUS-0 (`post_ms`, `frame_ms` on three presets), FUS-2 (sum of every unit of the frame) | frame complete: proven. "post+MetalFX": only CST-1 |
| **Exit** "post completo entro 2 ms su T0 incluso MetalFX" | 93 | CST-1 | **not proven and not runnable as written**: no tool, key or owner computes the metric, the tools named cannot (93/B2), the control cannot move it (93/B1), window and unit list are undefined (93/M1, M2). T0 cannot be proven on this device (D16: `EXTERNAL_VALIDATION_PENDING`); the exit line has no box (96/M2) |
| plan exit "modalità nativa e fallback pertinenti" | 91 | CHN-6 | not runnable: no argv, control has nothing to run (91/B1), threshold reads a missing report key (91/M1) |
| plan exit "budget/preset espliciti" | 03c | — (`tools/f17_presets.py`) | present |
| plan exit "warmup/steady-state e almeno tre repliche" | 50, 50b, 54 | `MEASURE` (384 warm-up, 256 frames), FUS-0 ×3, FUS-2 three runs | present for the fused rows; ticket 93 uses another window (93/M1) |
| D14 (owner) "everything off: 0 px, 0 passes, 0 ms" | 07b, 09f, 90 | CHN-1 (0 px, both families), CHN-2 (0 `Post ` passes, dump identical to the baseline) — runnable. CHN-4 (rest of the corpora), CHN-5, CST-2 | 0 px and 0 passes: proven by CHN-1/2. The corpora beyond visual_check/exact and "0 ms": not runnable (90/B1, B2, M1, M2) |

## 2. Gate coverage

Counts (`python3 -I` over the JSON blocks): 88 gates in 32 tickets — 55 L3, 33 L2. All 88 have a `control` text. 79 have
`argv` and `control_argv` (every one with `control_expect_exit` 1); 9 have neither: CHN-4, CHN-5, CST-2 (90), CHN-6 (91),
CHN-7 (92), CST-1, CST-3 (93), CHN-8 (94), CHN-9 (95).

Gate ids by ticket (L2 = smoke at merge, tool of ticket 09b; L3 = battery):

| Ticket | Gates | Command kind | `timeout` |
|---|---|---|---|
| 01 | CHN-0 | `tools/f17_baseline.py verify` | none |
| 07b | CHN-S1, S2, S3 (L2); CHN-1; CHN-2, CHN-3 | app; `tools/f17_chain_check.py identity`; runner | none |
| 08b | CHN-S4, S5 (L2); CHN-10 | app; runner | none |
| 08c / 09e | CHN-S8 / CHN-S6, S7 (L2) | app | none |
| 13 / 14 | BLM-S1, S2, S4 / BLM-S3 (L2) | app | 300 |
| 16 | BLM-1 … BLM-8 | runner | 1800 (BLM-7 3600) |
| 24 / 26 / 28 | DOF-S1–S3 / S7, S8 / S4–S6 (L2) | app | 300 |
| 29 / 29b | DOF-1 … DOF-7 / DOF-8 | runner | 1800–3600 |
| 34 / 35b / 36 | MBL-S1–S4 / S5–S7 / S8 (L2) | app | none |
| 38 | MBL-1 … MBL-9 | runner | 1800 (MBL-2 3600) |
| 45 / 47 | GRD-S1, S2 / GRD-S3 (L2) | app | none |
| 46 | LNS-S1 (L2); LNS-R1, LNS-R2 (L3) | app (`{APP}`, `{APP_DEBUG}`) | none |
| 49 / 49b / 49c | GRD-1–5 / LNS-1–5 / GRD-6 | runner | 1800 |
| 50b / 52 / 54 | FUS-0 / FUS-S1 (L2) / FUS-1, FUS-2 | runner / app / runner | 1800 / 300 / 1800, 3600 |
| 90–95 | CHN-4, CHN-5, CST-2, CHN-6, CHN-7, CST-1, CST-3, CHN-8, CHN-9 | none | none |

**Reachable by the battery of ticket 95.** A row exists for a gate object with `argv` (ticket 00b); `check-manifest` prints
`uncovered:` for the rest. Today: 79 rows, 9 uncovered — the nine closure gates, which are also the only gates that prove
the D14 corpora, the Apple9 floor, the archive, the budget and the regressions. Further limits of reachability:
- Ticket 95 does not reach tickets 29b and 49c through `blocked_by`: DOF-8 and GRD-6 have rows only if those tickets happen
  to be merged (95/M5).
- CHN-9 is itself a gate, so the manifest that "covers every gate" must hold the row that runs the manifest (95/B1).
- No command runs the rows (95/B2); each row needs the rendered brief of its ticket on `phase/f17`.
- 27 gates have no `timeout` (tickets 01, 07b, 08b, 08c, 09e, 34, 35b, 36, 45, 46, 47): the default of `tools/f16_gates.py`
  is 600 s (`gate.get('timeout', 600)`); CHN-1 alone is two visual_check passes and ten exact cases (the F16 rows gave one
  visual_check pass `"timeout": 900`).
- L2 gates are run by the smoke tool at merge; nothing says whether the final battery reruns them at the tip (rule M9:
  "every gate runs at the final tip"). The manifest of 00b holds L2 rows too, so they would rerun: say so in 95.

**Control.** Present as an argv for 79 gates. For the nine closure gates the control text is unusable in four cases: CHN-4
(passes because the option switches the render path, 90/B1), CHN-6 (empty key list, 91/B1), CHN-7 (the script it names runs
bench 1 only, 92/B2), CST-1 (the known-cost unit is outside the sum, 93/B1); CHN-9's has no command (95/M2); CST-3's reads a
per-frame quantity the report does not have (93/M3).

**`@apple9` variant, or a reason.** No gate object outside ticket 91 mentions `apple9`; no row passes `--variant apple9`.
The variants are keys, run only by CHN-6:

| Gates | `@apple9` key | Reason when absent |
|---|---|---|
| CHN-1 | both families inside `identity` (visual_check and exact with `--force-family apple9`) | — |
| BLM-1, 2, 3, 7, 8 | yes (ticket 15, "the first eleven keys") | — |
| BLM-5 (lens dirt), BLM-6 (`@temporal`) | **no** | **none stated** |
| DOF-1, 2, 4, 5, 6 | yes (ticket 27, six keys) | — |
| DOF-3 (focus pull), DOF-7 (temporal scaler) | **no** | **none stated** (27 gives a reason only for the cost keys) |
| MBL-1 … MBL-8 | yes (ticket 37, every key but the two cost keys) | — |
| GRD-1, 2, 3; LNS-1, 2, 3 | yes (ticket 48, nine keys) | — |
| GRD-4, GRD-5 (SDR/EDR), LNS-4, LNS-5 | **no** | **none stated** |
| FUS-1 | one pair (`gamut-chart`, ticket 53) of twelve | not stated for the other eleven |
| BLM-4, DOF-8, MBL-9, GRD-6, FUS-0, FUS-2 | no | stated in 27 and 37: a forced-Apple9 time on this device is not an Apple9 measurement. Ticket 93 measures forced Apple9 all the same (93/M6): one rule is needed |
| CHN-2, CHN-3, CHN-10 (chain keys of 09f) | **no** | **none stated** |
| LNS-R1, LNS-R2, all 33 L2 smokes | no | none stated; the smokes are per-merge checks |
| CHN-4, CHN-7, CST-1 | "native and forced Apple9" in the text | no argv; `f15_check` has no Apple9 baseline (90/M1) |

Ticket 91 lists none of this (91/m1) and waits for neither 49b nor 54, whose keys it runs (91/M3).

**Other lanes, seen while listing (not re-reviewed):** tickets 16, 38 and 54 list `quiet-window` and hold correctness gates
(BLM-1–3, 5–8; MBL-1–8; FUS-1) beside their timing gate (BLM-4, MBL-9, FUS-2). Conventions R7: "A ticket with a
`quiet-window` gate holds only such gates: timing gates live in their own ticket (29b, 49c, 50b)". By ticket 00a every gate of
those three tickets gets weight 2 and sorts among the timing rows. Tickets 15 and 48 list D16 (owner) without `needs: owner`
(R6), as ticket 90 does for D14.

## 3. Dependency sanity

**Files or symbols of another ticket without a `blocked_by` path** (closure of `blocked_by`, python3 -I):

| Ticket | Uses | Not reached | Finding |
|---|---|---|---|
| 90 | `--grain`, `--chromatic-aberration`, `--vignette` runs; default chain mode | 46, 49b; 54 | 90/M4 |
| 91 | `lens-*@apple9` keys and gates LNS-1–3; `fused-*@apple9` and FUS-1 | 49b (46); 54 (52, 53) | 91/M3 |
| 94 | references "with every effect on" at the final tip | 49b, 54 | 94/M6 |
| 95 | rows of DOF-8, GRD-6 | 29b, 49c | 95/M5 |
| 96 | every gate ticket verified | 29b, 49c | 96/M3 |
| 92 ↔ 09b | 09b's harvest rewrites `shaders/pipelines.mtl4-json`, owned by 92; 09b has no `shares` on it and runs the full harvest 92 forbids | — | 92/B1 |
| 90, 93, 94, 95 | runner keys, evaluators, a battery driver | no ticket owns them (`owns: []` in all four) | 90/M3, 93/B2, 94/M3, 95/B2 |

Ticket 92's own list is right: the tickets that call `PipelineCache::request` are 07a, 08b, 13, 24, 34, 45, 52, all reached.

**Pairs that edit the same existing file.** Computed over `owns`: every file with more than one owner has `shares` on the
later tickets and the owners are totally ordered by `blocked_by` (0 unordered pairs):

| File | Owners (in order) |
|---|---|
| `src/app/engine.cpp` | 07b → 08c → 09e → 46 (08c, 09e, 46 carry `shares`) |
| `src/platform/metal/post_processor.cpp`, `.h` | 07b → 46 |
| `src/core/launch_options.cpp`, `.h` | 03a only (every option frozen once, rule M4) |
| `shaders/post.metal` | 46 only (40, 45, 47b only anchor it) |
| `tests/CMakeLists.txt`, `cmake/App.cmake` | 02 only |
| `src/app/engine.h` | 07b only (09e states "`engine.h` is not edited") |
| stub files `post_f17_*.cpp`, `post_scenes/*.h` | 07/08c/45 then the replacing ticket, with `shares` |

Tracked files edited with **no** owner (rule M4 broken, all in the closure lane or shared with it):
`docs/plans/HARDWARE_VALIDATION.md` (91, 96), `docs/perf-log.md` (16, 29b, 38, 49c, 50b, 54, 93, 96), `docs/opt-log.md` (17,
53, 54, 96), `docs/ROADMAP.md` (96), `docs/perf-history*.csv` (through `tools/perf_record.sh`, 93),
`tests/test_pipeline_script.cpp` (nobody — and it should have an F17 case, 92/M2), `tools/visual_check.sh` (nobody; 94 relies
on its hard-coded log filter).

**Longest chain.** 17 tickets must merge in sequence:
`02 → 04 → 03a → 06 → 07 → 07a → 07b → 08c → 09e → 28 → 26 → 29 → 50b → 54 → 93 → 95 → 96`.
The first nine are code merges on the chain spine (three of them serialised on `src/app/engine.cpp`); the last six are device
or owner stages (29, 50b, 54, 93 each need a GPU or quiet window). Depth histogram of the 79 implementation tickets
(depth: count): 1:1, 2:9, 3:7, 4:3, 5:7, 6:10, 7:6, 8:5, 9:6, 10:6, 11:7, 12:3, 13:4, 14:2, 15:1, 16:1, 17:1. Ticket 02 is the
single root. The edge `29 → 50b` (the chain-cost baseline waits for the DoF gates) is the one that puts the DoF gate ticket,
with its accumulation references, in front of the whole fusion and budget tail.

## 4. Pre-existing F16 checks that F17 breaks, and who repairs them

| Check (where) | Why F17 moves it | Repaired by |
|---|---|---|
| Report schema pins in unit tests: `tests/test_f16_options.cpp` (1), `tests/test_f16_report.cpp` (2), `tests/test_bench_report.cpp` (2) | schema 13 → 14 | ticket 03b (owns the three files) — covered |
| F16 device gate `03-REPORT` (`.scratch/f16/briefs/03.md:208`, `tools/f16_battery/03.json`): `jq -e '.schema_version == 13 and …'`, weight 2, control pins 13 too | schema 14 | ticket 94 claims it but calls it a CPU gate, owns no file and gives no replacement row — **not repaired** (94/M1). `.scratch/f16/briefs/03-report.md` holds one more `schema_version == 13` |
| Report readers in tools | schema 14 | not broken: `tools/f9_check.py`, `f10_f12_check.py`, `f13_f14_check.py`, `f10_quality.py`, `f13_ao_temporal_check.py`, `perf_table.py`, `xctrace_passes.py` test `>=`; `f15_check.py` and `f16_check.py` do not test the number |
| `PHOSPHOR_STATIC_ASSERT(sizeof(GPUPostParams) == 64, …)` (`src/renderer/post_layout.h:10`) and the curve self-check `--debug-post-curves` | grain fields | ticket 46 (64 → 80, gate LNS-R1) — covered |
| Hot-reload probe inside `post_fs` (`shaders/post.metal:151`) | grain code enters `post_fs` | ticket 46, gate LNS-R2 — covered. `tools/hot_reload_check.sh` does not test it (94/M5) |
| Pass-name table `f16::kPassNames`, 15 entries (`tests/test_blend_clip.cpp:566`, `tests/test_transparency_fog.cpp:615`, parsed by `tools/f16_costs.py`) | — | not broken: F17 names go to a new `f17_names.h` (ticket 03a) |
| Graph with defaults (pass order, graph plans in `shaders/graph-plans.json`, which name passes) | a new pass would invalidate plans | not broken if CHN-2 holds (dump byte-identical to the baseline dump); covered by 07b |
| `tests/test_pipeline_script.cpp`, cases "retains F10-F14 lighting, depth-only and physical HDR pipelines" and "covers the F16 transparency, particle and decal pipelines (targeted harvest prep)" | the merge-time harvest of 09b replaces the merged script with one run's output | **nobody**: 92 forbids the full harvest, 09b performs it (92/B1) |
| Same file, F17 coverage | new pipelines | **nobody** adds a case; the test cannot notice a missing F17 pipeline although 13, 34, 45 say it turns red (92/M2) |
| Descriptor count of the script: F16 gate `01a-ARCHIVE` `--expect-descriptors 2663` (`.scratch/f16/briefs/01a.md`); today the script has 2522 (`tools/f16_archive_metrics.py --script shaders/pipelines.mtl4-json`) | F17 adds descriptors | **nobody** (92/M5); the pinned number already differs from the file in this worktree |
| Fat-archive budget (`tools/f16_archive_metrics.py --budget-bytes`, default 3 800 000 000; F16 battery row 25 `^fat: within budget`) and archive build time (row 26) | more pipelines | **nobody** (92/M5) |
| `tools/archive_check.sh` scenario c/d expectations (bench 1, fixed miss counts) | unchanged by F17 (bench 1 requests no F17 pipeline) | not broken; it is also why it cannot be CHN-7 (92/B2) |
| `tools/visual_check.sh` log filter (only `[INFO]` and listed summary lines pass) | a new non-INFO line of F17 would fail every row that uses the script (CHN-1, CHN-4, CHN-8) | no integration ticket declares such a line; the per-ticket allowlists of 09b are not read by this script — unverified at run time |
| `tools/hot_reload_check.sh` watcher window (4800 frames; "70 sources: 17.6 s measured") | the reloader rebuilds every source of `App.cmake`; F17 adds sources (ticket 02 registers them by glob) | nobody measures it; unverified |
| `--resize-every` self-check | new intermediates must survive a resize | nobody: the leg of 94 never resizes (94/M2) |

## Unverified
- Whether the corpora beyond visual_check and exact (F13/F14 corpus, `f15_check`, `f16_check`) are bit-stable run to run;
  ticket 01's A/A rerun does not cover them.
- Whether visual_check with `--post` implied (visibility + mesh path on benches 1–8, shader validation on) runs clean.
- Counts of descriptors and archive bytes after F17.
- The number of `@apple9` keys of ticket 37 (derived by rule in the ticket, not counted here).

## Resolution
(lane `closure`, 2026-12-13, for the items of this review that belong to the closure lane; details in `round1/closure.md`)

- Exit clause not runnable (CST-1) — fixed: tickets 93b and 93.
- "modalità nativa e fallback" not runnable (CHN-6) — fixed: ticket 91 (CHN-6a, CHN-6b).
- D14 corpora and "0 ms" not runnable — fixed: tickets 90, 90b (CHN-4a to CHN-4f, CHN-5), 93 (CST-2).
- Nine gates without argv — fixed: the lane now has 31 gates, each with argv and control argv; plan-wide 112 gates, 0 without argv.
- Tickets 29b and 49c not ancestors of 95 and 96 — fixed: ticket 95 is blocked by 16b, 29b, 38b, 49c, 50b, 54b and 93.
- CHN-9 a row of its own manifest; no command runs the rows — fixed: tickets 95 and 95b.
- Smoke gates at the tip — fixed: stated in ticket 95 (the manifest holds the L2 rows; the driver runs them).
- Gates without `timeout` (tickets 01, 07b, 08b, 08c, 09e, 34, 35b, 36, 45, 46, 47) — open: other lanes; request 7 of the note. The preflight of 95b counts 600 s for them.
- `@apple9` variant or a reason — fixed: the table of ticket 91; the reason "repeats the native run" holds only if its step 1 finds no family-dependent construct.
- Polygonal bokeh never looked at on the device — fixed by the dof lane (gate DOF-9, ticket 29); the note names where it belongs.
- Tracked files without an owner — fixed: ticket 96 owns the four documents; `tests/test_pipeline_script.cpp` and `tools/visual_check.sh` are not edited (a new test file in ticket 92); the history CSV files are not written.
- Section 4, `03-REPORT` — fixed: gate CHN-8g. Pipeline-script cases and F17 coverage — fixed: tickets 92b, 92 (CHN-7a, CHN-7b, the new test). Descriptor count, fat budget, build time — fixed: CHN-7d and the record of ticket 92. Resize self-check — fixed: CHN-8f.
- Section 4, log filter of `tools/visual_check.sh` and the watcher window of `tools/hot_reload_check.sh` — open as unverified: first shown by step 2 and gate CHN-8h of ticket 94.
- Tickets 15 and 48 cite D16 without `needs: owner` — ticket 48 still does (request 9 of the note).
