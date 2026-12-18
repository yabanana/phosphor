# F16 closure round (attempt 7) — plan

Owner decision 2026-12-06: close F16 with "method 1": every open item is fixed, measured or given a battery step; no item is left
"declared open" when it can be fixed or measured. Then one new final battery (attempt 7) on one binary, triage, docs, roadmap ticks.

Inputs: `docs/F16_HANDOFF.md` (sections "Declared limitations", "Open and partial", "Closure verification"),
`.scratch/f16/closure-a7/handoff-open.md` (copy of "Open and partial"), `.scratch/f16/closure-a7/open-boxes.txt` (the 90 open ticket
boxes, `ticket:line: reason`), `.scratch/f16/issues/*.md` (tickets), `.scratch/f16/briefs/*.md` (briefs), battery driver
`tools/f16_battery.py` + manifests `tools/f16_battery/*.json` + `markers.json`, attempt-6 evidence `build/f16-final-a6/` (steps.txt,
rows/, f16-check/, costs*/), triage `.scratch/f16/battery/triage-2026-12-03.md`.

Base: branch `phase/f16` at b659dfeb (binary of attempt 6 = a2eb6287).

## Decisions taken under the owner's delegation (2026-12-06)

- D1. The RT shader-validation ban (`tools/f16_battery.py:1938`, ticket 46 row 22 "shader validation only where no RT kernel runs") is
  a rule inherited from F15 a9_sync, not a Metal limit: F15 corpus / chess / reactive checks and F9-K1 run RT under
  `MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1`. Lift it: every RT rig gets an API + shader validation run with
  `--no-pipeline-archive --pipeline-sync` (archive lookups are rejected under shader validation).
  Refined (bat3): `--no-pipeline-archive` is always required under shader validation; `--pipeline-sync` is required
  unless the step declares `"async": true` with a one-line `"async_why"` (boxes that literally demand asynchronous
  compilation, e.g. 23:169, 23b:136). check-manifest rejects any image comparison of an async step's output.
- D2. Gate 43 C3 Thinwall 299 px (1 LSB, backend code generation of the `// 44A-BRANCH` line): the gate gets a hash-pinned attributed
  exception (model, exact pixel count, max delta, attribution evidence); the gate passes only on that exact signature.
- D3. Ticket 45's A/A noise rule and every "proposed addition, owner-unconfirmed" listed in the handoff are confirmed as implemented.
- D4. Pre-F3 marker gaps (16 R13, 17.d2, 17.26c.c4, the 21 pre-F3 identity steps of row 18) are closed by marker builds with F3
  (`ed4654e8`) hand-ported, not declared.
- D6. 16 R13 (GI-off `lit-grid-alpha1` 0 ULP): the pre-16-f3 marker differs from row 18 on 34 px (max abs 2^-9); at-16-f3 is
  identical to row 18, so ticket 16's runtime `useGI` select changed the code generation. The owner's "no new pipeline descriptor"
  stands; following D2, the step becomes a hash-pinned attributed exception only if a local compile-time-false variant reproduces
  pre-16 bytes (mechanism proven). If it does not, it is a defect and gets fixed.
- D7. OIT5 order-ICB guard = detection only. Frame commands = min(B, slotCount) with B >= pairs proven on every route (exhaustive
  test + brute-force verify) and pairs <= slotCount, so no product frame can fall short. The F5-ICB fallback draw is removed (F5 buckets
  are keyed by cull class + mesh, so there are no transparent-only ranges, and the fallback cost the whole visible scene on every
  overflow frame); a shortfall is reported (counter, WARN, self-check failure) and every overflow key requires 0.
- D8. CSM (D11) changes CSM shadow output by design, so C3-IDENTITY keeps byte-exact F15 identity for every non-CSM capture
  (shadows off/rt, RT chains, C0/C1; the shadow_filter clamp is CSM-scoped) and judges CSM captures by attribution between the pre-csm
  and at-csm markers, CSM-to-RT distance <= F15 on every corpus model, and the D11 gates with a failing control; their v2 outputs are
  hash-pinned as a named exception list (any other difference fails).
- D9. G43 footprint: the transparency footprint follows the lighting configuration (legacy: implicit derivatives + bias like
  visibility_alpha_fs, preserving the F7/F8 forward-reference contract; lit: explicit, as gate 43 needs), one shared helper for all
  entry points, and a gate-43 legacy variant with a failing control so the legacy case is measured.
- D13. MetalFX denoised scaler under shader validation: 22 invalid loads in MetalFX's own `Conv3x3Stride1U8` (buffer allocated by its
  UBFNet createBuffers) and 66 redundant setComputePipelineState calls from its encoder are a framework defect; they are allowlisted
  for the `EXCL.denoised-validate` step only, matched by their MetalFX identifiers (allocation stack for the loads, engine-emitted
  METALFX-ENCODE brackets on the same thread for the redundant-state warnings, exact text for MetalFX's own two informational
  "[MetalFX] UBFNet/dBFNet fused-MXU path ACTIVE" lines), with counts (11 + 33 per process) and the framework version (41.1)
  recorded; any other message fails.
- D14. O7 classes: a negative control declares `o7_expect: late` (passes only when LATE); resize frames get an O7-RESIZE listing
  (labelled allocations only on frames whose drawable/backing size changed); an activation's consequent graph rebuild must fall in
  its listing (or be sized in the activation frame); lazily allocated check resources are moved to load (depth-copy check).
- D15. Gate 43 legacy: two 1-px bounds at ClearCoatTest (741,240), blend-kept / opaque-cut (overflow column and the single-layer
  twin of legacy-layers), accepted. Cause measured: the implicit dfdy at a primitive edge depends on which draw shades the 2x2 quad
  (helper lane from the neighbour triangle 1093), LOD 0.6914 vs 0.6797, alpha 0 vs 1/4080. This is the OPT-2.0 analytic-derivative
  item (post-F8 review), not authorised in F16; each bound is pinned to pixel, direction and twin, and anything else fails.
- D16. Archive budget (row 10, 2026-12-10): the targeted harvest does NOT add the 49 f16_corpus legacy-column descriptors (G43b
  legacy lighting folders lg-, a9-lg-, lg-vc-, lg-tt-, lg-sl-tt-, lg-ovf-; +9.54 MB native, floor last offset 3,837,297,392 > 3.8e9)
  nor the MATERIAL_FEATURES 288 stack-folder pipelines (lg-st-, st-; outside material_class_plan.json, f15_material_class_archive
  fails with them). Those columns are diagnostic (archive misses not judged), so they cost a load-time compile only; the remaining
  ~4.3 MB native headroom is kept for round 2 (R7/EXCL edit-path specialisations). No stale descriptor with proof was found to free
  bytes. Premise check (misses not judged in those folders, file:line) and per-group costs: reports/HARV.md.
  Extended in round 2 (2026-12-11): the hold=sheen (MATERIAL_FEATURES 100, outside the class plan) and hold=tt descriptors stay out
  too: unjudged (R7 hold rigs run under shader validation with --no-pipeline-archive; the archive-on o7 rigs judge allocations and
  the apply frame, their 930-frame warm-up covers the cold compile; o7-tt MET without the entries). Final script 2522 descriptors,
  floor last offset 3,771,770,672 (margin 28.2 MB). `git revert 0530af66` restores hold=tt if ever needed.
- D5. 6.14a.d12: O7 / fallback criteria are judged on measured frames (load frames of each switch excluded, as O7 defines them),
  with `--pipeline-sync`; the literal 1 -> 3 switch is made reachable.

## Work packages (one agent each; own branch `closure/a7-<wp>` from phase/f16)

| WP | Scope | Owns (other WPs do not edit) |
|---|---|---|
| R7 | cost row 7: visibility-path feature union without raster-routed materials (lobe guide, material resolve, reflection composite / denoise lobe config); image identity on every transmission scene; RT hit shading keeps the full union | `src/renderer/scene_store.*`, `src/platform/metal/{direct_lighting,reflection,visibility_renderer,gi}_passes*` / `visibility_renderer.*`, new doctest |
| PAR5 | PAR-5 void ROI on `particles-lit-sun@apple9`, `-gi@apple9`, `-sun@rt-off`, `-sun@atmosphere`; base keys' calibration item; ticket 35a boxes | particle rigs / keys (`src/testbench/*particle*`, `tools/f16_keys/35*.py`), particle lighting code if a defect |
| G43 | gate 43: ClearCoatTest 14 px without a cause (coverage-mask holes over alpha-0 texels on the opaque path), per-pixel attribution for mixed components, D2 exception, G1 freeze procedure, 43.g3 | gate-43 tool / corpus tools, the alpha-cutoff code path if a defect |
| O7DEC | ticket 42 clip allocations (149-159 under `--warmup 0`), O7 0 on the decal capture rigs (warmed twins), boxes 38b1/38b2/39/40/41/42 O7 parts | `src/platform/metal/decal*`, `src/renderer/decal*` |
| OIT5 | ticket 11 OIT-5 on the overflow path (`oit-quads`, box 11:80), 11:92 | OIT overflow shaders / transparency passes |
| TINY | 24.22.a8 tiny-quad budget (VOID x3, box 22:179) with a method that compositor noise cannot void; 22:213 | `tools/f16_band.py`, tiny-quad testdata, row-24 rig |
| BAT | driver: lift D1 and add RT validation steps; new step type `patch-run` (apply a recorded patch to a copy of the root, build, run, expect red); 23.1 tool scope (23.2 warmed-up selection must cover script and ras1-variant keys); merge closure step fragments into one closure manifest | `tools/f16_battery.py`, `tools/test_f16_battery*.py`, closure manifest + brief |
| MARK | markers: D4 (pre-F3 + F3 hand-port), red-first markers (25b:107, 27:116, 27b:129, 33a:113, 44b:41), earlier-capture markers (10:81, 11:94, 29:95/99, 35a:146) | `tools/f16_battery/markers.json`, marker branches `f16-battery/*` |
| CTRL | manual-26 patched controls: 8 frozen-control-only engine red proofs, 11 CPU-pin-only device effects, 3 NOT RUN (09b1.d3, 29.g5, 31c.e), 22.15a2.c3 UNCLEAR, 28:141, 45:145 layout-canary, cost A/Bs 28.k2 / 29.h1 / 29.h2 | `tools/f16_battery/patches/*` |
| STEPS | every other open box of `open-boxes.txt` without a WP above: a battery step (argv, expected verdict) or the citation of existing evidence | step fragments only (+ new keys in the ticket's `tools/f16_keys/<t>.py`) |
| TESTS | LOW review findings (weak assertions), 20b lag-reset hazards, `maxTotalThreadsPerThreadgroup` readout, coverage gaps D9 / D10 / D12, 28.j3 legacy forward key, 27c case (iv) | `tests/*` named in the handoff, the readout |
| F78 | F7/F8 suite history-1/2/3, apple9, tile-guides, exposure FAIL on F16 and on the F15 base: bisect and fix | wherever the regression is |
| EXCL | every `exclusions` entry of `tools/f16_battery/rows.json` (rows 18/19/22): `run_script` drops `--family`/`--extra` (script keys never ran under forced Apple9), the late/async-compile rule (5 particle keys), the probe-capture keys, the ras-dispersion@apple9 folder collision, `lit-shadow@csm` (F15 CSM fully lit = 1 - 2^-11, D11) | `tools/f16_check.py`, `rows.json` exclusions |
| LINUX | 30:141, 36:100/103: Linux build + ctest + `metal_syntax_check` + `phosphor_core` free of Metal headers (colima container) | none |

Step fragments: each WP that needs battery steps writes `.scratch/f16/closure-a7/steps/<WP>.json` (a JSON list of steps in the existing
manifest step schema: classes `step` / `marker`, types `command`, `f16-run`, `compare-files`, `log-check`, `report-check`, `clip`, or
`patch-run` once BAT lands it) plus `.scratch/f16/closure-a7/steps/<WP>.md` (the procedure text each step's `anchor` quotes, with the
ticket box each step closes). BAT merges them into the closure manifest.

## Rules for every agent

- Work only in your own worktree/branch; first `git reset --hard phase/f16` (fresh worktree) and check `git log -1`. Never push, never touch
  branch `phase/f16`, never open a PR. Commit on `closure/a7-<wp>` with a message prefixed `F16.<ticket>:` or `F16.46:` and the trailer
  lines `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` and
  `Claude-Session: https://claude.ai/code/session_013g6s6zTX1wqHayAfUa6LGb`.
- Builds: `python3 -I tools/f16_user_presets.py --worktree <W>`, `cmake -S <W> --preset f16-reference -B <W>/build/release`, then
  `python3 -I tools/heavy_lock.py run --weight 1 --holder build:<wp> -- cmake --build <W>/build/release --target phosphor -j 4`
  (unit tests: the same with the test targets, `ctest --test-dir ...`).
- GPU correctness runs only through `python3 -I tools/gpu_lock.py <cmd>` (one GPU process at a time; changed 2026-12-06 16:10: weight 2
  has strict priority over builds and starved every weight-1 build for over an hour; weight 2 is reserved for the orchestrator's timing windows).
  Correctness runs only: NO timing / cost measurement (the orchestrator measures on a quiet machine). `tools/f16_gates.py` only with
  `--only` CPU gates.
- Never sudo, never change macOS settings, never edit CLAUDE.md / permission settings / config, never kill processes you did not start.
- Code, comments, commits in English. Absolute paths; `ls` is eza (use `/bin/ls`); the shell is zsh.
- A fix needs a failing-first check (the check fails before, passes after) and image identity where the brief demands it.
- If something cannot be fixed or measured, stop and report exactly why with evidence; never declare a limitation yourself.
- Final report (<= 40 lines) into `.scratch/f16/closure-a7/reports/<WP>.md` in YOUR worktree, committed: what changed (commits), evidence
  (commands, numbers, paths), boxes closed, what remains and why, files touched outside your ownership.

## Speed and quality strategy (2026-12-06, owner: "fallo bene e velocemente")

Attempt 5 (full battery) = 19.0 h, GPU-serial: row 18 5.2 h, row 8 (F15 checks) 4.0 h, row 9 (F13/F14 corpus) 2.9 h, row 24 1.8 h.
- Quality: every engine diff (R7, O7DEC, OIT5, G43, PAR5, F78) gets an independent review (a reviewer given the diff and the requirement,
  not the writer's conclusion) before integration; every new battery step is dry-run before the battery, so the battery confirms and
  does not discover.
- Engine freeze first: the engine WPs are the critical path; tool-only WPs (BAT, STEPS, CTRL, MARK, TESTS keys) may land after the freeze.
- Invocations by binary identity: (A) correctness rows on the frozen binary start as soon as it is built; (B) the closure manifest on the
  SAME binary sha256 (tree delta tools/ only, recorded); (C) timing rows last, on a quiet machine, no build or agent active.
- No compile inside the GPU lane: `prebuild` builds every patched / marker binary beforehand (APFS clones + incremental builds, two
  slots), reusing attempt-6 markers whose commit is unchanged.
- Device runs of non-critical WPs are batched into one weight-2 session each.

## Engine-freeze checklist (before attempt 7)

Status 2026-12-11 (phase/f16 0238112a): items 1 and 2 DONE -- R7 (final d3ea08b9 + HARV-regression fix be12efe1), EXCL (26a434b5),
WP D1 (e3e325d1, shader-validation rule enforced inside scripts), HARV rounds 1+2 (ea5ca6cb) merged; manifest 1644 steps 0 problems,
plan 1328 steps rc 0, doctests 2098. Item 6b: every listed miss harvested and proven archive-on, except the legacy lighting folders
(D16 supersedes the G43b note). New items:
0. After ANY reboot re-run `cmake -S . -B <builddir>` for every build dir before building: the MetalToolchain cryptex mount suffix in
   build.ninja changes (metal-tt exits 127; 2026-12-10 QLDA3C -> YnzMSl). Check build.ninja's metal-tt equals `xcrun -f metal-tt`.
0b. Every phosphor launch sets SDL_MAC_BACKGROUND_APP=1 SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0 (owner: test windows never in front).
0c. Disk for attempt 7: row 9.1 alone needs ~60 GiB of PFM; attempt 6 wrote 128 GB in total; ~104 GB free on 2026-12-11. Plan the
   space before starting (item 6) -- decide which a6 outputs attempt 7 still reads.
Decisions 2026-12-13 (owner: "a e poi continuiamo per il punto 3": fix the union-change gap in F16 = WP UNION, branch
closure/a7-union, then the freeze):
- Item 3 CPU gates: the 465 weight-1 brief gates are merge-time gates (319 diff a writer slot against its base commit, the rest name
  writer-slot paths such as build/f16-writer or expected counts of that time, e.g. 01a-ARCHIVE 2663 descriptors); their verdicts were
  recorded at each merge and re-running them on the final tree would only produce false reds. At the freeze run the tree-invariant ones:
  the *-KEYS-PLANNED / *-PLANNED gates (f16_check plan of their keys, `--repo` = the frozen tree); doctests, ctest, the tool suites,
  check-manifest and `f16_battery.py plan` cover the rest. The battery plan itself holds only the 10 weight-2 gate steps.
- Attempt-7 OUT = build/f16-final-a7.noindex. Markers (43 required, fixed historical commits) prebuilt NOW while UNION runs, with
  ONE heavy_lock slot (wrapper: markers only, workers=1; 17 cloned from a6, 26 built); the root-based patch trees are built after the
  freeze by the normal `prebuild` (it finds the markers verified).
- Disk: keep a6 root/ (item 7 timing uses the a6 phase binary) and a6 markers/ until the prebuild ends. Before row 9 of attempt 7,
  record sha256 of a6 f16-check/ (68 GB: pfm 29 GB + json dumps 42 GB) and delete it (as a5 -> a6: deleted-raw-data list); a6 rows/
  (35 GB) go once a7 rows 18/20/22 exist.
- WP UNION status (2026-12-13): writer report dcdbeb67 + follow-ups da88872f (A: `--debug-pipeline-delay-scope union` and the
  owner-delay rigs U9-U12, which prove on device that the owner term holds the apply, waited 12, 0 fallback, controls fail; B: r7-o7-hold.sh
  primes every case expected met, R7 step 69 no longer depends on the Metal compiler cache). Independent review round 1 (CPU) on
  dcdbeb67: 2 bugs with failing doctests (1: a route-held material losing its last use releases a union move uncovered,
  releaseHeld/N2; 2: a run-time rebuild during a held union-moving BLEND add applies the new lobe bits, keepForm excludes building_),
  test gaps (the fuzz never reaches them; judge MOVE unused; owner masks only textually tested), SceneRenderer forward waited on the
  visibility path where it is never encoded (decision: neither served nor waited where not encoded, identity proof), control comment.
  Sent back to the writer; a second review pass follows on dcdbeb67..<new>. Declared out of scope: a union that grows WITHOUT a held
  delta (opaque lobe added at run time) serves the all-lobes reference or the counted union-0 base, as on ba7c1ccc (pre-existing, F15
  feature unions; not a regression).
- WP UNION merged 2026-12-15 (44cb4f15, closure/a7-union fb53d191, after four independent review rounds; 46c regenerated de710e12,
  1663 steps, check-manifest 0). Linux container check on de710e12: VERDICT=PASS (configure, build, ctest, metal_syntax_check,
  decal doctests + mutation, core headers).
- TOOLCHAIN (2026-12-15 11:00): Xcode updated itself to 27.3 (27C47) while the Metal Toolchain component stayed 27.2.47
  (metal 32023.922); `xcrun metal` now fails ("missing Metal Toolchain"). Decision: attempt 7 keeps the toolchain every piece of
  evidence so far (markers 2026-12-13, WP batches, a6) was compiled with: a read-only copy of the mounted cryptex at
  build/metal-toolchain-27.2.47.0/Metal.xctoolchain (2.9 GB; the mount may be purged now that Xcode wants 27.3), passed as
  PHOSPHOR_METAL_TOOLCHAIN_DIR (build/release reconfigured) and, for every tree the battery configures, through
  `PHOSPHOR_F16_METAL_TOOLCHAIN_DIR=<that dir>` in the environment of `prebuild` and of the attempt-7 run (b699ba21,
  tools/f16_user_presets.py). No component download, no change to Xcode or macOS. Declared: the host C++ compiler is now Xcode 27.3's
  clang for the root and the patch trees, 27.2's for the markers (unavoidable: the old clang is gone).
- FREEZE (item 3) on 04f19a6d, 2026-12-15: build/release (pinned toolchain) build rc 0; doctests 2127/2127; ctest 193/193 (after
  04f19a6d: the driver tests no longer inherit an outer heavy_lock holder; 45 other first-run failures were all `xcrun metal` before
  the 27C47 component was present); Linux container check PASS (de710e12); PLANNED gates 27/30 green, the 3 merge-time ones show the
  equivalent lines (25B: `ras-thin-rough@model: active (ticket 26, gate RAS-1)`; 28A1: gate green; 42B: `planned 24 cases of 3 clip
  groups`) and their controls still fail; check-manifest 0; `f16_battery.py plan build/f16-final-a7.noindex` rc 0, 1086 steps.
  Note: `xcodebuild -downloadComponent metaltoolchain -exportPath` also INSTALLED the 27C47 component (metal 32023.928, toolchain
  com.apple.dt.toolchain.Metal.32023.925.10): `xcrun metal` works again and the static shader tests use it; every battery binary stays
  on the pinned 32023.922 copy (PHOSPHOR_F16_METAL_TOOLCHAIN_DIR). Removable with `xcodebuild -deleteComponent metaltoolchain`.
- PLANNED gates dry run on c99aad25 (before the UNION merge): 27/30 green. 3 are merge-time expectations superseded by later tickets,
  not defects: 25B-KEYS-PLANNED expects `pending (ticket 26, gate RAS-1)` (26 activated the key) and its control `unknown key` (26 now
  lists it); 28A1-KEYS-PLANNED gate green, control expects `unknown key` but 29 activates `ras-liquid-flat-bed/dispersion=20`;
  42B-CLIP-GROUP-PLANNED expects 23 cases, 41b (1cb9668c) added `decal-attached` (24). Their merge-time verdicts stand; at the freeze
  re-run all 30 and record these 3 with the equivalent plan line (key active / 24 cases).
1. All engine WPs merged after independent review (R7, O7DEC, OIT5, G43, F78, EXCL engine parts, STEPS `--switch-sequence` (reviewed by the orchestrator), PAR5 fixture).
2. TARGETED harvest on the frozen tree (WP HARV, 2026-12-07): never `tools/harvest_pipelines.sh` (a full re-harvest overwrites the script
   and drops every F15/F16 targeted entry, `.scratch/f16/harvest-2026-12-02/harvest-plan.md`); the F15 template instead: normalise,
   `tools/filter_pipeline_harvest.py --constant N [--function F]... --skip-present`, `tools/merge_pipeline_harvests.py`, `jq -S`
   (as 6f628209 / ef9d7a6f / 172c9fde). Covers 38b2:128 (`decal-features-unlit` misses `phx_exact::visibility_resolve`) and item 6b;
   descriptor count against the row-10 limit 2876 and archive last offset below 3.8e9; the `pipelines script` unit test green.
   Two rounds: round 1 on phase/f16 after G43b + OIT5 (95089536); round 2 after the R7 and EXCL merges (R7 changes visibility-path
   specialisations).
3. macOS ctest, `tools/linux_container_check.sh` (Linux ctest + metal_syntax_check), `tools/f16_gates.py --only <CPU gates>`.
4. Closure manifest merged (`tools/f16_closure_merge.py`), `check-manifest` 0 problems, driver tests green; superseded steps marked
   (22.a8 -> 22.a8r, 6.14a.d12 -> a7s.14a-d12-*); duplicate 18.1 / 35a.p5k1 resolved.
4b. `particles-pool@counts` needs the particle resim CLI built (`f16_particle_resim` or the target the key names); every WP saw it red only
   because the CLI was not compiled locally. The prebuild must build it and attempt 7 must show the key green.
5. `prebuild`: markers (reused from a6 where the commit is unchanged), -f3 markers, patch-run binaries, the denoised-factory variant.
6. Disk: free attempt-6 PFM captures once attempt 7's matching rows exist (attempt 6 = 128 GB, free 108 GiB at 15:00).
6b. Archive misses to clear with the harvest (item 2) and prove with `tools/archive_check.sh`: 38b2:128 `decal-features-unlit`
   (`phx_exact::visibility_resolve`), and `transparency_lit_csm_fs` on fog-pane@csm-fog / @fog-opaque-depth (EXCL, release-preset
   clones, archive on). Run both keys with the archive ON after the harvest.
   Also (TESTS): the lit-textured scenes miss 6 scene-specific pipelines in the archive (Forward v6, `visibility_alpha_tt_fs`,
   4x `visibility_resolve`); after the harvest, run lit-textured-tt / lit-textured-xf with the archive ON as well.
   Also (G43b): `transparency_lit_fs_vc` misses on vc-unlit-blend/alpha=0.5 with an archive; after the harvest run that key with the
   archive ON too.  Freeze rule: after the harvest, archive_check plus every key above with the archive ON, 0 misses.
   Also (G43b): the legacy-lighting configuration of the gate-43 scenes is not harvested (5-8 misses per legacy capture); include
   every product-reachable lighting configuration in the harvest, and add the gate's legacy folders to the archive-ON run.
   Also (R7): ras-blended-pane's 11 keys miss the BLEND lit pair ("Transparency lit" 5b5788565a379167, "Transparency lit indexed"
   0a9684a4e8d76112); harvest them and run those keys with the archive ON.
7. Invocations: (A) correctness rows, (B) closure manifest on the same binary sha256, (C) timing rows + the orchestrator's cost windows
   (row 7, tiny-quad R27, 01a A/A, 09a/12/13b costs, 28.k2 / 29.h1 / 29.h2) on a quiet machine, AC power, `.noindex` output folders.
   Added: OIT5 order-ICB per-frame cost (before/after the reduction) -- `tools/f16_costs.py run --only rep-overflow` on the
   a6 phase binary vs the final binary (64 forced-overflow frames, p50/p95 GPU); bdae24f5 (never merged) is not rebuilt; R7 caveat — GI back-irradiance on a routed thin-subsurface scene
   with the lobe guide removed ("every receiver" vs "lobe guide" variant), base vs R7; fix if it regresses.
   Also MARK a7m.29cost0 / a7m.29cost1 (box 29:99, written, timing only).
   Also R7 load cost (launch to first frame, base vs final): `python3 -I tools/heavy_lock.py run --weight 2 --holder gpu:timing --
   zsh .scratch/f16/closure-a7/r7-load-timing.sh <final>/phosphor <a6>/phosphor <out> "transmission-test-rt cost-glass-pane
   ras-blended-pane"`, once with a cold Metal compiler cache is NOT possible without system changes: report warm-cache only.
   Also OIT5 steady dynamic traffic (1M, `--dynamic-cpu 100`, churn 64): base a6 vs final, CPU/GPU p50, 300 frames / warmup 60
   (command in reports/OIT5.md); a regression means the one-off/steady classification is wrong.
   Also G43b costs: `zsh .scratch/f16/closure-a7/g43b-costs.sh PRE C FINAL OUT` (no-archive bundles; G43B_MODE=load for load cost).
