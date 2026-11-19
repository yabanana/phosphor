# 46: Phase closure: residue audit, final battery, handoff
Roadmap: F16.1–F16.4   Blocked by: all (01–45; the owner-conditional tickets 21, 29, 44 either resolved or removed by a recorded owner answer)   Blocks: the phase PR; F17 is not authorised
Status: ready when every other ticket has a final status line — nothing run. Model: `.scratch/f15/issues/24-phase-closure.md` and the
"Closure verification" table of `docs/F15_HANDOFF.md:274-319`, with its two declared limits removed (the forced-Apple9 step without
`--pipeline-sync`, `:307-319`; the disturbed timing window, `:168-177`).

Objective: one complete battery on ONE binary, metallib and archive (sha256 recorded), every row with its command, result and artefact
folder; the severe residue audit of CLAUDE.md rule 1 written line by line; the handoff of rule 4 in `docs/F16_HANDOFF.md`, in the PR
description and in the final chat message (Italian); roadmap boxes F16.1–F16.4 ticked only where every line of the audit has evidence.

Contracts touched (documents and the battery script only; a code change found necessary here reopens its ticket):
- New `tools/f16_battery.sh` (the F15 `closure_battery.sh` was never versioned: ticket 01, finding 4): sequential steps, every GPU step
  through `tools/gpu_lock.py` or a tool that takes the lock itself, `steps.txt` with time, step and exit code.
- New `docs/F16_HANDOFF.md`; `docs/ROADMAP.md:718-721` (boxes and one status line per ID) and `:458` (F8.7: the motion-quality suite
  extended with transparencies, audit R05); `docs/plans/F16.md` (rewritten from the spec: its task sections `:43-81` are audited
  literally first); `docs/plans/SEQUENCING.md` (F16 and its dependencies F8, F12, F15, audit D05; today only
  `docs/plans/dependencies.json:200-207`); `docs/RENDERING_F7_F8.md:47` (reactive-mask contract, R06) and `:52` ("Future translucent
  rendering (F16) follows both phases", R04); `docs/RENDERER.md` (pass table and status); `docs/perf-log.md`, `docs/opt-log.md`
  (including the missing "F16 — Spike" record of S2, S3, S5: ticket 02, finding 4); `docs/plans/HARDWARE_VALIDATION.md` (ledger row
  F16); `CLAUDE.md` (owner-direction lines and the F16 commands, as each phase added its own); `GLOSSARY.md` (D06: terms already added
  with the spec; re-read against the code names).
- Support table (`src/renderer/material_support.cpp`, ticket 03): read-only comparison with the list below.
- Consumers: the owner (PR review), the next phase's audit.

Final battery (all on the same hashes; the base is `build/f16-base` and the artefacts of ticket 01b; `B` = `build/release`):

| # | step | command | expected |
|---|---|---|---|
| 1 | build and hashes | `cmake --build B -j 8`; `shasum -a 256 B/phosphor B/shaders/phosphor.metallib B/shaders/phosphor-archive.metallib` | recorded; every later row quotes them |
| 2 | unit tests | `ctest --test-dir B --output-on-failure` | all pass (C++ and Python) |
| 3 | Metal host syntax | `cmake --build build/linux --target metal_syntax_check` on CI (non-Apple host) | pass; on macOS only the emulation exists (F15: 48 / 49, `docs/F15_HANDOFF.md:287`): stated as such |
| 4 | `visual_check`, 8 benches, API + shader validation | `BENCH8_ARGS="--instances 100000" tools/visual_check.sh B build/reference-f16-base`, then with `EXTRA_ARGS=--debug-async-compute` and `EXTRA_ARGS=--debug-graph-transients` | 0 px, three times |
| 5 | variants | `tools/variant_check.sh B`; `EXTRA_ARGS="--geometry-path mesh --meshlet-cull off" tools/variant_check.sh B` | the F15 result (284 compatible, 52 incompatible differ, `docs/F15_HANDOFF.md:289`) |
| 6 | archive and hitches | `tools/archive_check.sh B build/reference-f16-base`; `tools/hitch_check.sh B`; the feature-toggle hitch test of ticket 22 | pass; 0 hitches; every F16 fixture 0 archive misses |
| 7 | exactness | `zsh tools/f16_exact.sh B build/f16-final/exact`; `cmp` with `build/f16-baseline/exact` | 5 / 5 byte-identical |
| 8 | `f15_check` | `… python -I tools/f15_check.py --run --expect green --binary B/phosphor --out build/f16-final/f15-check --reference-cache …` | per-key states equal to the 01b table (RED only by `aniso-narrow-sun`, `combo-all-lobes-env`); every `engine.pfm` byte-identical to 01b |
| 9 | F13/F14 corpus | `python3 tools/f13_f14_check.py --run --binary B/phosphor --out build/f16-final/f13-f14 …` | every case's state and verdict equal to 01b |
| 10 | F5 / F6 self-checks | `tools/f6_check.sh build B --quick`; bench 8 with `--debug-gpu-scene 8`; bench 7 with `--debug-meshlets 8` | pass; the corruption switches fail |
| 11 | Khronos corpus | `python3 -I tools/f16_corpus.py --run …`, `--validate`, `--apple9` (ticket 43) | its gates; 0 validation failures |
| 12 | `f16_check` | `… python -I tools/f16_check.py --run --expect green --binary B/phosphor --out build/f16-final/f16-check` | exit 0: every gate of decision 12 green, every negative control fails, no `pending` key |
| 13 | forced Apple9, WITH `--pipeline-sync` | one key per feature through `tools/f16_check.py --family apple9` (`oit-quads`, `lit-pane-shadow`, `fog-pane`, `ras-model`, `ras-liquid`, `par-image`, `dec-equal`, `dec-normal`) against native | 0 px, `fallbackDraws == 0`, effective capabilities apple9, 0 validation lines |
| 14 | forced indexed overflow | the overflow checks of tickets 13 and 38, and the F15 ones (`tools/f13_overflow_emission_check.sh`, `tools/f15_lobe_guide_overflow_check.sh`, `tools/f15_subsurface_overflow_check.sh`, `tools/f15_transport_overflow_check.sh`) | OIT forced-overflow image equals the meshlet image; DEC-6 <= 2e-3; F15 checks pass |
| 15 | temporal clips | the clip tool of ticket 20 (blend orbit, particles under a moving light, decal) and `tools/f15_clip_check.py` (transmission) | F13.6 thresholds; controls fail |
| 16 | particle self-check | `--debug-particles 8` on `par-pool`; `--debug-particles-corrupt order`, `seed`, `drop` | exit 0; each corruption exits 1 |
| 17 | validation layers | every F16 rig once with `MTL_DEBUG_LAYER=1` (and `MTL_SHADER_VALIDATION=1` where no RT kernel runs, as F15 `a9_sync` did) | 0 messages beyond the known notices |
| 18 | allocations and leaks | `gpu_allocations == 0` in every report of rows 8–16; `leaks --atExit -- B/phosphor <oit-quads command>` | 0; no leak |
| 19 | costs | ticket 45 (`tools/f16_band.py`, `tools/f16_costs.py`) in quiet-gated windows | every row within its budget, window not disturbed (a disturbed window is void and re-run) |
| 20 | archive | `tools/f16_archive_metrics.py` on the script, the native archive and the floor archive | <= 2876 descriptors; last slice offset < 3.8e9 B |

Battery rules: one GPU process at a time under `/tmp/phosphor-gpu-verification.lock`; every capture with `--pipeline-sync`; timing
rows never share a window with a build, an archive translation or a reference render; `python3 tools/battery_pause.py --rest 300 --low
40 --high 60` between rows 8, 9, 11, 12 and 19; a row that fails intermittently is reproduced and explained before it counts (rule 1).
Anything that changes the binary after the battery gets the F15 treatment (`docs/F15_HANDOFF.md:321-352`): the new hash is named and a
targeted re-verification table states what was and was not re-run.

Residue audit (rule 1), each line with its evidence or reported partial and left unticked:
1. `docs/ROADMAP.md:718-721` read literally: F16.1 "OIT on-tile con imageblock + raster order group"; F16.2 "vetro e liquidi con
   rifrazione approssimata e assorbimento"; F16.3 "simulazione in compute, rendering con mesh shader, collisione con la depth, luce dalla
   radiance cache" (owner item E7: read as the DDGI irradiance field: quoted in the handoff); F16.4 "decal deferred sul visibility buffer".
2. `docs/plans/F16.md:43-81`, every implementation and acceptance word: interpenetrating and reversed order, tile memory, partial render, overflow quality;
   flat and thick glass, missing background, grazing angle, no illegal feedback; full pool, kill / reuse, pause, seed, no hidden
   overflow, sim + raster cost, "collisioni depth/capsule" (capsule collision is in neither the spec nor its exclusions: finding 2);
   decal overlaps, edges, alpha and normal blend.
3. The spec: 40 user stories (each mapped to a gate, a test or a declared exclusion), the composition-order contract, every "owner"
   placeholder resolved, "Out of Scope" unchanged.
4. `audit.md` R01–R37 and D01–D06: the disposition of each ("ticket", "owner", "off-topic") matched to a ticket status line, an owner
   answer or an unchanged state; `decisions/00-owner-batch.md` items A–K with the recorded answers.
5. Every ticket 01–45: status line, every gate box, every "Timebox and fallback" that fired (K1–K4), every "Proposed addition" either
   adopted, rejected or open.
6. `rg -n "TODO|FIXME|later|arrives with|until F1[67]" src shaders tools docs/plans/F16.md` and `rg -n "F16" src shaders docs`: each hit
   explained.
7. Thresholds: `THRESHOLDS` of `tools/f16_check.py` equals decision 12 byte for byte; any gate fixed or changed after a measurement is
   listed with its date and owner decision (F15 lesson, audit R34).
8. Declared approximations: the 33 ids of ticket 03 (plus those of tickets 21 and 29 if they exist) are in the support table, in the
   report of a scene that uses the feature, and in the handoff, word for word. The spec's nine: (1) blending array exact to 4 fragments,
   merge beyond, overflow counted; (2) reduced light set, one unfiltered shadow ray, lite rays see glass as opaque; (3) no aerial
   perspective, none inside or above the clouds; (4) raster-transport model; (5) liquids by one scene-depth lookup; (6) particle collision
   against the visible depth only, no shadows, not in reflections or GI; (7) decals on opaque receivers only, absent at secondary hits;
   (8) blended surfaces invisible to reflection, GI, AO and fog rays, coverage shadows only; (9) legacy forward path: blended opaque,
   no decals, no particles.
9. Hardware (`docs/plans/HARDWARE_VALIDATION.md`): `DEVELOPMENT_ACCEPTED` on the M5 Max for the delivered scope, the forced-Apple9 path
   exercised (row 13), physical Apple9 / T0 `EXTERNAL_VALIDATION_PENDING`; never "M3 verified".

Handoff (rule 4; `docs/F16_HANDOFF.md`, PR body, final chat message): per task ID what was done (tickets and commits); how it was
verified (the battery table with numbers and hashes); bugs found, in F16 code and outside it; deviations from the spec and from
`docs/plans/F16.md`; what is open and why; risks; exact next steps; the cost table of ticket 45; the limits of the verification itself.

F16 path matrix (the battery row that exercises each column): meshlet — 8, 11, 12; indexed overflow — 14; forced Apple9 — 13;
`--rt on/off` — 11 (columns C1–C4), 12 (keys of both kinds); reconstruction and reactive mask — 15 and the keys of ticket 20, the MetalFX
denoised route by ticket 21 or its declared fallback; fog/atmosphere/clouds — 12 (FOG keys), 19 (D2 has all three on); mirrored
instances — 12 (keys of ticket 19); runtime activation — 6; partial render — the check of ticket 12 (run with row 12); async-compute and
graph-transients — 4 and the F16 keys re-run with each flag; split encoding — N/A, it acts only on the indexed Forward pass
(`src/app/engine.cpp:2470-2476`); scenes without the feature — 4, 7, 8, 9, 19 (0 px, states unchanged, D2 inside the band, no F16 pass in the report).

Reference: the frozen base of ticket 01b and the references of the feature tickets; this ticket adds none.

Gates:
- [ ] Rows 1–20 as "expected", on one set of hashes — negative control `battery-self-test` (first step of the script): each comparator
      is shown to detect a difference before it is trusted: `image_diff` on the references of bench 1 against bench 2 must report
      differing pixels, `cmp` on two different exactness PFMs must fail, the state comparison of row 8 with one key's state flipped in a
      copy must report that key, `f16_check.py --expect green` on the red folder of ticket 04 must exit 1.
- [ ] Identity (spec): rows 4, 7, 8, 9 and the C0 column of row 11 at 0 px / 0 ULP / state unchanged; the only changed images are the
      owner-decided corpus baselines (four models, ticket 43) and the declared CSM image of ticket 44.
- [ ] Row 19: Sponza D2 median of three GPU p95 deltas <= 0.10 ms against 06750122, absolute <= 16.67 ms, 0 allocations, window not
      disturbed — negative control: the known-cost arm in the same window.
- [ ] Residue audit items 1–9 written in the handoff with evidence per line; no roadmap box ticked for an ID that has a partial line —
      negative control: a second reader (a read-only review agent) is given the audit and one randomly chosen ticket and must find its
      status line consistent with the audit; a mismatch reopens the audit.

Feasibility: every row is an existing tool or a tool delivered by a ticket; the battery length is known from F15 (about 6 h of GPU:
08:14–14:17, `docs/F15_HANDOFF.md:279-281`) plus the F16 rows (about 1.5 h).
Identity: as the gate above; exact resolve module for scenes with material features, fast otherwise (F15 rule, audit R30).
Determinism: every image row is bit-reproducible (the battery re-captures three keys twice: `oit-quads`, `par-image`, `dec-equal`);
timing rows are declared statistical.
Cost: about 8 h of GPU with battery rests; no engine change. Row 19 is the D2 band of record for the phase.
Commands: `zsh tools/f16_battery.sh build/f16-final` (resumable per row; prints the table above with exit codes); rows 19 and 20 are
launched separately inside a quiet gate (`python3 -I tools/f16_band.py run …`, `python3 -I tools/f16_costs.py run …`,
`python3 -I tools/f16_archive_metrics.py …`); document checks: `git diff --check`, links and ticket IDs (METHOD.md, "Soli piani/documenti").
Timebox and fallback: two working days for one battery and its record. A failing row is not waived: it is fixed in its ticket and the
battery is re-run on the new hashes (one complete battery of record), or the row is reported open with the owner's decision. No fallback
for the audit.
Out of this ticket: merging (owner's word only; no auto-merge), F16.5, F17, the F15 follow-ups (`docs/F15_HANDOFF.md:354-359`), physical
Apple9 / T0 certification.

## Findings recorded while writing

1. The F15 battery and its helpers (`closure_battery.sh`, `f15_exact.sh`, `a9_sync.sh`, the syntax-check emulation) exist only in a
   session scratchpad; without ticket 01 the F16 battery could not be repeated by another agent.
2. `docs/plans/F16.md:69` asks for "collisioni depth/capsule"; the spec has depth collision only and does not list capsule collision
   among its exclusions or under "Out of Scope".
3. `docs/plans/F16.md:60` asks for a grazing-angle glass case; decision 12 has no grazing fixture or gate for the raster transport.
4. The spike record that decisions 02, 05, 06, 08, 12 and 13 cite ("docs/opt-log.md, F16 — Spike") does not exist; decisions 05, 08 and
   12 end with empty "Measured" sections; decisions 01 and 03 and spikes S1 and S4 do not exist although the spec cites them.

## Proposed additions (for the planner)

- The list of keys of row 13 (one per feature) and the three keys captured twice for reproducibility are chosen here.
- A rule for the review of the audit by a second reader (the negative control of the last gate) is new; F15 did it informally
  ("three read-only audits", `.scratch/f15/issues/24-phase-closure.md:53`).
- Capsule collision and the grazing-angle case: put in scope, or declared out with the owner's word.
