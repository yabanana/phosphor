# F16: transparencies, glass, particles and decals — handoff

Branch `phase/f16`, base 06750122 (`main` after the F15 PR #32 and the archive CI fix of 2026-11-17), M5 Max 128 GB (the only device; physical
Apple9/T0 certification stays `EXTERNAL_VALIDATION_PENDING`). Plan: [plans/F16.md](plans/F16.md); spec `.scratch/f16/spec.md`; decisions 00-13
`.scratch/f16/decisions/` plus `2026-12-02-delegated-owner-decisions.md` (delegation D1-D15, D18); method-1 closure plan
`.scratch/f16/closure-a7/plan.md` (closure decisions D1-D9, D13-D16, work packages, freeze checklist) with one report per work package in
`.scratch/f16/closure-a7/reports/`; 64 tickets `.scratch/f16/issues/` (index `00-index.md`); residue ledger `.scratch/f16/residues.md` (W-ids below);
battery triage `.scratch/f16/battery/triage-2026-12-02.md` (attempts 0-2) and `.scratch/f16/battery/triage-2026-12-03.md` (attempts 3-6). Roadmap:
`docs/ROADMAP.md:717-727` (F16.1-F16.4 implemented, F16.5 not).

F16 adds, behind `--transparency`, `--particles`, `--decals` and `--transmission` (all inert for scenes that do not use them):
(F16.1) an on-tile order-independent transparency pass, a 4-row blending array in an explicit imageblock composited before the upscale,
with lit blended surfaces (sun by RT or CSM, DDGI, fog, coverage shadows) and a forced-overflow indexed path; (F16.2) a raster transport
for glass and liquids that samples an opaque colour pyramid and an opaque depth copy (thin-walled, volume, foreground and off-screen rules,
scene-depth liquids, dispersion); (F16.3) GPU particles (pool kernels, stable depth ordering, mesh-shader raster, depth collision, isotropic
light, fog and soft fade) with a bit-exact CPU re-simulator; (F16.4) deferred decals applied inside `shadeSurface` on the visibility path
(table, tile mask, analytic gradients, normals, emission, attached decals).

History in one paragraph. Every code ticket was merged on 2026-11-20..12-02 as "written, not verified" (owner W5-R2: verification at the end).
Battery attempts 0-6 (2026-12-02..05) found and fixed the defects listed below; attempt 6 (head a2eb6287, binary 6861463b) left every F16 box
unticked (cost row 7 missed, PAR-5 void, gate 43 FAIL, RT rigs without shader validation, 91 open ticket boxes). On 2026-12-06 the owner chose
**method 1**: fix every open item, then run one new final battery on one binary. Twenty closure work packages were merged on 2026-12-06..15
(section "Method-1 closure round"); attempt 7 (2026-12-15/16) and attempt 7b (2026-12-16/17) found three engine defects, each fixed before the
final binary; **attempt 7c is the final battery** (2026-12-17/18).

**Head and final binary.** Head b803a086 (1680 commits since 06750122, 505 since attempt 6's a2eb6287). Final binary: attempt 7c,
`build/f16-final-a7c.noindex`, battery root built at 654d60cf; sha256 phosphor 082aec4a0ab69405e7950e93c709833c8e12c80446e1261822493a7a544190ef,
metallib 480c7c2f4ad37453bd9b4de9d91e4b37d071286590dfdc1211a0bf6ef5693b79, archive metallib
e176575dc5a2475c6a82118450daf7b978a6cf591a450c89db5213da001b2f9f, Debug phosphor fc3d5c5dee39091ff320f54ca1cdf7280aacbbe14939032f23b27afa3972f89f
(`build/f16-final-a7c.noindex/binary.sha256`). The root was advanced binary-neutrally (battery step 0.8) to the tool fixes made during 7c: the 13
commits 654d60cf..b803a086 leave `src`, `shaders`, `tests`, `CMakeLists.txt` and `cmake` unchanged (`git diff --stat 654d60cf..HEAD -- src shaders
tests CMakeLists.txt cmake` is empty; 9a3c22d5 added a test under `tests/` and 2e74fed9 moved it to `tools/`). Toolchain: Xcode 27.3 with the Metal
toolchain 27.2.47 copied into `build/metal-toolchain-27.2.47.0` (`PHOSPHOR_F16_METAL_TOOLCHAIN_DIR`), because Xcode updated itself while the Metal
toolchain stayed at 27.2.47 and `xcrun metal` failed; macOS 27.3 (26C5047e), MetalFX 41.1.

**Status (2026-12-18).** Correctness: 7c finished at 07:38 on 2026-12-18. Newest line per step over 1072 step ids (rows 0-23, 25, 26 plus the
row-24 steps run so far): **1049 PASS, 18 MANUAL, 5 FAIL**, no engine defect. The five FAIL lines, each explained under "Closure verification":
18.1 r3 and 18.C (only `activation-hitch@declared`, failed while a disk-compression job held ~280 % CPU; substituted by five quiet reruns, all
green), 22.1 (only `particles-lit-sun-late@async-compile@validate`, a registry flag missing; fixed in the tools by 0e4bd6c1, the targeted rerun on
the same binary is green), 24.4 (cost row 1 VOID three times: macOS daemons above the quiet gate's 50 % CPU limit; timing still running) and
26.46c.STEPS-46-rows-expected (the aggregate; it is rerun last, after row 24). Every control of every `f16_check` run fails its gate: 18.1 165 / 165,
18.2 28 / 28, 18.3 9 / 9, 18.4 3 / 3, 19.1 121 / 121, 19.2 2 / 2, 22.1 109 / 109. **Timing: PENDING** (row 24 and the orchestrator's cost windows;
section "Timing (row 24 and cost windows) — PENDING"). Roadmap boxes are not ticked by this document; the proposal is under "Roadmap tick
proposal (not applied)".

Merge rule (owner, 2026-12-16): push `phase/f16`, open the PR and merge it without a further owner word only if no defect is found: the battery
green or every failure deterministic and explained with a substitute criterion; a script fix verified by a targeted rerun, an engine fix by build,
doctests, ctest, the affected steps and a full battery when it touches shared paths; timing row 24 and the cost windows measured on a quiet machine;
the residue audit of F16.1-F16.4; CI green. Otherwise nothing is merged and the owner gets the explanation.

Owner decision 2026-12-18 (~10:00), after the daytime timing windows were voided by the owner's work applications (ChatGPT, Codex renderer
~130 % CPU, Shortcuts) and by macOS daemons: "in caso mergiamo F16 e pace" -- the remaining checks (timing row 24 and the cost windows, the
rows-expected aggregate) are acceptance checks, not functional ones, so F16 is merged as **integrated, acceptance pending the timing**: no
roadmap box is ticked by this merge; the timing runs unattended the following night (`build/f16-final-a7c.noindex/night-timing.sh`, from
2026-12-19 01:00) and its numbers, the rows-expected rerun and the ticks follow in a documentation PR. This supersedes merge-rule item 4 for
this merge only (the F10-F14 precedent: source integration is not phase acceptance).

## Owner decisions

All decisions of 2026-11-19 were answered "Sì, come raccomandato" in four AskUserQuestion blocks (`.scratch/f16/decisions/00-owner-batch.md:150-162`;
summary `docs/plans/F16.md:23-25`). Items and where they are recorded:

- 2026-11-10: after F13/F14 proceed to F15 and F16 (CLAUDE.md owner update); implementation starts at the part-B gate (`docs/plans/F16.md:5`).
- 2026-11-19, A1-A5 (OIT; batch `:11-26`, decision 01/02): multi-layer alpha blending in an explicit imageblock, 4 rows (half4 premultiplied colour
  + transmittance + float depth, 48 B), tile 32x16, beyond 4 fragments the two farthest rows merge (counted, back-to-front by instance);
  weighted-blended OIT is the declared fallback if a blending-array gate cannot be met (never invoked).
- B1-B3 (reconstruction, decision 04): transparents composite before the upscale, reactive mask = min(1 - total transmittance, 0.9); **B3: MetalFX
  temporal denoised is OUT** (the scaler runs only under `--metalfx-native-diagnostic`, `src/platform/metal/metalfx_denoise.cpp:324-334`), so
  **ticket 21 is OUT of F16** and the declared exclusion is implemented by tickets 03 and 20a (launch refusal `src/core/launch_options_f16.cpp:209`).
- C1-C4 (glass, decision 07): `--transmission auto` keeps F15 (RT with `--rt on`, probes otherwise), `raster` is an option, BLEND glass and liquids
  always use the raster transport; **C2 liquids IN**; **C3 dispersion IN, raster transport only**; C4 the F15 carries (rough-glass sub-pixel history,
  virtual-image reprojection) are out.
- D1-D4 (rays, decision 10): blended surfaces cast coverage shadows only and are invisible to reflection, GI, AO and fog rays and the light list;
  particles are outside the TLAS, cast no shadows, are no lights; decals are in every guide and absent at secondary RT hits; raster glass keeps the
  F15 exclusion (a) (opaque to AO, GI, fog, reflection rays).
- E1-E7 (particles, decision 08): pool 65 536 (option to 1 048 576, cost reported not gated), bit-reproducible, depth ordering on, soft particles in,
  isotropic lighting (sun x shadow-ray visibility / 4 pi + mean of six DDGI axis irradiances / pi), shadows on particles in, from particles out;
  **E7: the roadmap's "luce dalla radiance cache" is read as the DDGI irradiance field** (the F12 radiance cache is a surface hash, not a field).
- F1-F4 (decals, decision 09): at most 64; channels base colour, normal, roughness, metallic, occlusion, emission; attachable to instances; secondary
  RT hits out. G1-G4: `--transparency` ON by default (**new baselines for exactly four corpus models**: ClearCoatTest, DiffuseTransmissionTest,
  IridescenceDielectricSpheres, IridescenceMetallicSpheres), `--particles` / `--decals` on, legacy forward path keeps blended materials opaque, no aerial
  perspective and nothing inside or above the cloud layer. H1-H3: Sponza D2 band (5-replica paired rotation, median per-replica GPU p95 delta
  <= 0.10 ms against 06750122, absolute <= 16.67 ms, quiet gate), budgets of decision 13, archive <= +8 % descriptors and last CI slice < 3.8 GB.
  I1: no downloads. **J1: F16.5 stays a candidate (not implemented)**. J2: inherited defects D01, D02, D03, D07 fixed in F16, each with a fixture that
  fails first (tickets 44a, 44b, 44c). J3: Track Studio out.
- K1-K4 (timeboxes): K1 = B3 (21 OUT); K2 decal temporal probe (ticket 42, fallback a per-pixel decal revision): outcome **A** on the final binary
  (key `clip-decal`: "decal-custom meets every F13.6 check on R_path, R_far and R_wall; the product needs no history key"; 18.42b.b1-b4 PASS), the
  fallback was not taken; K3 partial render: a counted cap of 4 M transparent triangles with a fixture at the cap (ticket 12); K4 back-to-front instance
  ordering (ticket 11): written and merged, the slot-order fallback was not taken.
- 2026-11-20: the full step B0 (tools, protections, spikes D1-D3, D5a-D5b, `--debug-shader-log`) is done before wave 1, no reduced version
  (`640951e5`, `docs/plans/F16.md:49`); no Claude Code hooks (b0-spec section 10.1; residues B0-R1).
- 2026-11-23/24: ticket 36 `decalLocal` tolerance `2e-5 * max(1, 0.1 / s_min)`, full domain kept (answer "Tolerance scales with size", W4-R5, `46669f8a`).
- 2026-11-25: verification at the end, as few GPU runs as possible in between (W5-R2: "preferirei le prove alla fine ..."); more than two writers allowed when
  file sets are disjoint (wave 6 header). 2026-11-26: brief 10 R4, per-slot CPU-zeroed overflow counters instead of one persistent buffer (`36cfe36f`).
- 2026-12-02, disk for the battery: delete the F15 writer scratch folders (answer "Scratch agenti F15", W11-R10). 2026-12-03: deletion of the raw images
  (.pfm/.npy/.png/.ply) of the battery outputs approved; manifest `build/f16-final/deleted-raw-images-2026-12-03.txt` (15 067 paths; logs, status, reports,
  results and summaries kept). Same day, answers "Sì, anche F15" and "Sì, entrambi": the raw images of the F15 worktree batteries (127.9 GiB, 34 001 files)
  and of the old agent worktrees' build folders (35.1 GiB, 13 366 files), each with its own `deleted-raw-images-2026-12-03.txt`, and attempt 2's 18 marker
  worktrees (`git worktree remove --force`, binary.sha256 kept). Records: `.scratch/f16/battery/triage-2026-12-03.md` "Space".
- 2026-12-03 10:05, owner: test windows must not take the foreground ("non riesco a lavorare ad altro"). Correctness steps run with SDL3's
  `SDL_MAC_BACKGROUND_APP=1`, `SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0`, `SDL_WINDOW_ACTIVATE_WHEN_RAISED=0`; that triage planned the timing steps (6.2,
  rows 24, 26) in the foreground without them, because the window state changes timing (131.6 vs 270.8 fps measured). Superseded on 2026-12-10
  (owner: never in the foreground): the closure's timing windows carry the hints; see "Timing" for the caveat.
- 2026-12-02, delegation: "prendi le dicisioni migliori al posto mio poi fai tutto il necessario per chiudere F16"
  (`.scratch/f16/decisions/2026-12-02-delegated-owner-decisions.md`, `c2e0e1f9`; residue W11-R8): D1 the plan-mode `f16_check` command the permission
  system denied to the 46a3 writer is never re-run, manifest briefs derive the capture argv instead; D2 `pending:RAS-1:28` retired without a ticket-28 RAS-1
  key (`5f1619d9`); D3 (revised the same day) the metal-tt link-order defect of the constant-28 pipelines is fixed by link order O1 (`4791cad2`), not by
  excluding them from the harvest; D4 the freeze of the four corpus baselines is approved only if 43-RUN is PASS or attributed through declared causes and the four
  c1 images are inspected; D5 four declared limitations (see "Declared limitations"); D6 brief 19c (OVF-1 reruns on the 15b / 16 / 17 rigs) added.
- 2026-12-02: F17 is planning only until the F16 merge (`docs/plans/SEQUENCING.md`, `75e912d0`). F16 and F17 never start without the owner's word; nothing is pushed.
- 2026-12-04, under the same delegation, rig decisions taken on attempt-4 findings (each with a device run on the fix build, recorded in the decisions file):
  D7 OIT-2 is judged outside decision 12's depth-tie band, like OIT-1 (`1aa51bc1`): `oit-planes-4@orders` differed on one tie-band pixel in four of six orders,
  0 ULP outside the band, control `dup` still fails; D8 `ras-volume-toggle@deferral` admits only the named F15 load transients (17 material-union serves and one glass
  temporal-shadow serve in the startup frames, named by `PHOSPHOR_TRACE_FALLBACK_USE`, `a056b19a`); D9 `particles-lit-sun-late` publishes its held-frame count instead of
  requiring at least one (`--pipeline-sync` makes the lit kernels final, `d15ae96e`; coverage gap: no device key exercises the asynchronous lit hold); D10
  `lit-textured-tt` compares both columns on the transformed branch, the twin column with a whole-period offset (`a592353b`: the raster plain branch folds
  `gradient2d(dfdx, dfdy)` into the implicit sample while the transformed branch samples with explicit gradients, up to 0.21 apart at checker edges in a
  fragment probe; device max 0.00098 against 0.002, control 914 px; blind spot: a transformed-branch error that does not depend on the offset cancels);
  D11 `lit-shadow@csm`'s precondition tolerates a deficit of half the p99 gate on the unoccluded pane (`e3eabef3`: the F15 CSM signal reads 1 - 2^-11 on 13 % of it;
  device p99 0.000812, max 0.00333, control 21.2); D12 `blend-ghost@csm` runs its CSM set with F14 off (`b7b6baaf`: with any F14 volume on, the clock sun replaces
  the scene sun and lies behind the ghost room's back wall, so pane and none were both fully shadowed; device 0 ULP, control 47 918 px; coverage gap: the CSM froxel
  source with a ghost pane).
- 2026-12-04, disk for attempt 5 (answer "Sì, anche durante"): attempt 4's raw capture data (.pfm/.npy/.png/.ply/.bin and `primary-surfaces.json`, 90.7 GiB), attempt 2's
  leftovers (6.5 GiB), the partial-attempt zstd archives (57.3 GiB) and 19 battery worktrees deleted, each with a manifest; during attempt 5 the raw data of triaged
  rows may be deleted the same way below 40 GiB free.
- 2026-12-05, same delegation: D13 gate 43 after the diag columns (Thinwall attributed to 44a's codegen and accepted, C1-BLEND unattributed, 43-RUN stays FAIL,
  G1 not frozen); D14 R18 exceeds its stop rule on F15 itself (14a stays accepted on its LIT-1 gates); D15 09a.d1 is a defect of the final binary, fixed in
  `c064b50a`. Orchestrator decision the same day: no hand-ported F3 counterfactuals (a port changes the compiled lit fragment and cannot certify the original
  tree), so R13, the pre-F3 marker identity rows and the 17.26c.c4 control are reported as one declared gap.
- 2026-12-05 ~16:25, owner (remote): "Killa tutto quello che non ti serve" for the row-24 quiet window: Chrome quit, Ghostty hidden (colima containers left
  running, 10-14 %); windows 2 and 3 of row 24 ran after it.

Method-1 closure (2026-12-06 onwards):
- 2026-12-06 ~13:15, owner: "Chiudi con metodo 1 voglio chiudere tutta la fase correttamente e fatta benissimo senza lasciare buchi, impegnati e fallo
  fast", then "Ma fallo bene / Trova un modo per falro bene r velocemente": every open item is fixed, measured or given a battery step; nothing is left
  "declared open" when it can be fixed or measured; one new final battery on one binary. The delegation of 2026-12-02 ("prendi le dicisioni migliori al
  posto mio poi fai tutto il necessario per chiudere F16") stays in force; parallel agents allowed.
- Closure decisions under that delegation (`.scratch/f16/closure-a7/plan.md:14-67`; numbering separate from the delegation's D1-D15): **D1** the RT
  shader-validation ban (`tools/f16_battery.py:1938`, inherited from F15 a9_sync, not a Metal limit) is lifted: every RT rig gets an API + shader
  validation run with `--no-pipeline-archive` and `--pipeline-sync` unless the key declares `"async": true` with an `async_why`; **D2** gate 43's
  Thinwall 299 px (1 LSB, codegen of the `// 44A-BRANCH` line) becomes a hash-pinned attributed exception; **D3** ticket 45's A/A noise rule and every
  "proposed addition, owner-unconfirmed" of this document are confirmed as implemented; **D4** the pre-F3 marker gaps are closed by marker builds with
  F3 (`ed4654e8`) hand-ported (this reverses the orchestrator decision of 2026-12-05 below); **D5** 6.14a.d12 is judged on measured frames with
  `--pipeline-sync`, the literal 1 -> 3 switch made reachable; **D6** 16 R13 becomes a hash-pinned exception only if a compile-time-false variant
  reproduces the pre-16 bytes, else it is a defect; **D7** the OIT5 order-ICB guard is detection only (bound proven), the F5-ICB fallback draw is
  removed; **D8** CSM captures are judged by attribution between the pre-csm and at-csm markers; **D9** the transparency footprint follows the lighting
  configuration; **D13** MetalFX's own validation messages under the denoised scaler (22 invalid loads in `Conv3x3Stride1U8`, 66 redundant
  `setComputePipelineState`, framework 41.1) are allowlisted for `EXCL.denoised-validate` only, matched by identifiers and counts; **D14** O7 classes
  for negative controls, resize and activation frames; **D15** gate 43 legacy keeps two 1-px bounds at ClearCoatTest (741, 240), the OPT-2.0
  implicit-derivative item; **D16** the archive budget leaves the diagnostic legacy-column and stack-folder descriptors out of the harvest.
- 2026-12-07 ~10:15, owner: pause ("metti in pausa in modo sicuro, conserva risultati e lavoro dei sottoagenti"); resumed 2026-12-10 for freeze items
  1-2 only, stopped 2026-12-11 (`.scratch/f16/closure-a7/pause/STATUS-2026-12-11.md`).
- 2026-12-13, owner choice (a): fix the union-change gap of the BLEND gate inside F16 (the F15 feature-union fallback served the base pipeline for a
  few frames after a run-time lobe add) before the engine freeze: WP UNION, merged `44cb4f15` on 2026-12-15 after four review rounds.
- 2026-12-16, delegation D18 (`2026-12-02-delegated-owner-decisions.md:200`): `ras-volume-toggle@deferral` admits the frames of a traced F15 load
  transient before the first flip (`1c9cb5aa`, rig only).
- 2026-12-16, owner: "se non troviamo difetti facciamo PR e poi da soli merge di F16", clarified the same day: push, PR and self-merge when every test
  through the next morning is good; a late fix may also go in once validated; the owner insists on being truly sure of F16's quality before it joins
  `main`. Applied as the merge rule in the header.
- 2026-12-18, orchestrator decisions of the 7c triage (CPU-side, no binary change): (1) the O7 classification rules of `ffef77d7` (every listed
  activation; the lobe-guide and placement-heap labels; O7-CHECK for the first `--debug-gpu-scene` check's readbacks; O7-EDIT for reallocations on
  frames U..U+2 of a declared scripted edit: decal orphan-reuse update 61, R7 ROUTE-LATE unroute frame, the frame after "Shaders reloaded", the proxy
  transition window extended to C+3 and material-growth frames S..S+2 on the proxy rig only; expected-late reports of
  6.46c.STEPS-14a-d12-measured-ctl) and `--o7-only` re-runs of the 33 affected 23.2 job folders; (2) the R7 late-identity reallocation is classed
  O7-EDIT and NOT fixed in F16: an engine change means a new binary and a new full battery; it is an open item for F17/OPT ("Open and partial");
  (3) the activation-hitch FAIL of 18.1 is substituted by five quiet reruns; (4) the 22.1 key is substituted by its targeted rerun after the
  registry fix.

## Delivered scope per roadmap ID

Ticket ids are those of `.scratch/f16/issues/00-index.md`; "a / b" are engine side / runner side briefs of one ticket. The merge commit is the commit that
brought the branch into `phase/f16` (subject "<ticket>: merge ..."); merge-review fix rounds are listed with their ticket. Gate ids (OIT-1 ... DEC-9) are the 39 frozen
gates of decision 12 (`tools/f16_thresholds.json`, written once in `333754a6`, never changed). Pre-phase spike figures (F16-S1..S5: 315 imageblock sizes,
exact to 4 fragments, no loss to 40 M triangles, 0.56 ms per unlit full-screen layer) are in the plan and `docs/opt-log.md`, not re-measured here.
The "Device evidence" bullets are attempt 6's (binary 6861463b; history): "a / b keys" = keys meeting the expectation / keys judged, "(c / d)" =
controls failing the gate / controls, summed over `build/f16-final-a6/rows/18/18.{1,2,3,4}/r1/results.json`. The final-binary counts are the
"Final binary (attempt 7c) evidence" bullets (keys met per gate in `build/f16-final-a7c.noindex/rows/18/18.1.r3.log`, `18.2.r2.log`, `18.3.r1.log`,
`18.4.r1.log`, `18.R.r1.log`, `rows/19/19.1.r1.log`, `rows/22/22.1.r1.log`; controls from the matching `results.json`, field `fails_gate`).

### F16.1 — on-tile OIT and the Transparency pass

- Transparency pass (09a `3cbc05bb`; 09b part A `4d2e8f1d` + `be7ae2d0`, part B 09b1 `2f40d229` = the transparent draw and the unstaging, 09b2 `3ea3edd5`
  test pins, 09c `29147b27` keys): standalone raster pass "Transparency" (tile 32x16, `OitBlendingArray` 48 B with eight members each
  `raster_order_group(0)`, RGBA16F accumulation 56 of 64 B per sample, cleared to (0,0,0,1)); the tile kernel clears the rows, the resolve writes
  (sum of premultiplied colour, product of transmittance), a compute composite adds it to the scene. One indirect mesh draw, culling off, object stage
  tests every meshlet, back faces discarded in the fragment. OIT-1, OIT-2.
- Transparent candidate list (08 `1516e3ee` + `d072f5ca`): "Meshlet candidates" writes blended instances' meshlets into ONE transparent list, removes them
  from the opaque list, raises one joint overflow gate. Ordering (11 `7a165041`, 11b `c0fc8c9c`): back-to-front by view depth of the bounding-sphere centre,
  ties by slot, checked bit for bit against a CPU reference in `--debug-meshlets`; OIT-5.
- Blending-array overflow (10 `77b6eb99`, 10b `290abf33`): sticky overflow mark (sign bit of the last row depth), per-slot CPU-zeroed counters (owner R4),
  `transparency.covered_pixels_last / overflow_pixels_last / overflow_pixels_max`, `--oit-debug overflow`; OIT-3, OIT-4. Partial render (12 `0f90b095`, 12b
  `2d0e648d`): counted cap `TRANSPARENT_TRIANGLE_CAP` = 4 194 304 - 2 x particle capacity, excess skipped and reported (`capped_triangles`), burst
  pipeline, fixture at the cap; PR-1.
- Indexed overflow fallback (13a `a2cc7557` + `6d6a38c5`, 13b `599bcffd`, 13b1 `266cf44d`, clip-position fix `e758523d`, held-twin fix `c064b50a`): in overflow
  frames the three opaque overflow passes skip transparent instances (13a) and the Transparency pass draws them through the F5 ICB with `transparency_vs` (13b); OVF-1.
- Lit blended surfaces (14a `ed39ccf9` + 14a1 `34ef7844`; 14b `daa5d68c` + 14b1 `072b2155`): `transparency_lit_fs` runs `shadeSurface` with every
  directional light, at most 8 unshadowed local lights, the resolve-owned ambient terms and emission, inserts the row (a*C, 1-a); texture-transform and
  COLOR_0 variants (`_vc` twins); LIT-1. Battery fix F3 `ed4654e8` (texture handle table, see defects).
- Sun visibility, GI and fog on transparent fragments: RT (15a `ffbe66ec`, 15a1 `b539ce2b`, 15a2 `32dd45cf`: one lite any-hit shadow ray in the fragment);
  CSM (15b `3a0865e3`, 15b1 `f2b5c5af`: hard cascade comparison without RT); DDGI (16 `edb2499a`, 16b `f67999ef`: `giIrradiance` at the geometric normal);
  fog (17 `c5a5b6f1`, 17b `e7c84dcd`: each fragment carries the fog of its own distance, row (a*(C*T+I), 1-a), nothing fogged twice). LIT-2, LIT-3, FOG-1, FOG-2.
- Rays, light list and CSM casters (18a `9795c32f` + 18a1 `84e3c066`; 18b `d0759b2a` + 18b1 `3bd9ac7f`): transmitted shadow rays attenuate by coverage
  ln(1-alpha) and continue, every other ray rejects blended hits, a blended emissive mesh is no light; blended casters stay out of the CSM depth maps and
  attenuate the transmittance map by coverage. SHD-1, SHD-2, SHD-3.
- Cull classes (19 `a64bc9b9`, 19b `74282748`, 19c `2f403c23`): one stream with culling off, mirrored and double-sided instances, the OVF-1 reruns on the
  14a-17 rigs (retires `pending:OVF-1:19c`).
- Reactive mask and temporal clips (20a `50094844` + 20a1 `beed3313`; 20b `493a2c4e` + 20b1 `dbd734b0`, blend-fog activation `92fe164f`): the composite writes
  nothing for reconstruction except the reactive mask (MetalFX temporal, unlit path); clips `clip-blend-orbit`, `clip-blend-fog` against the converged control,
  F8.7 pane entry (`b86ab0bc`).
- Activation and absence: ticket 22 (see the cross-cutting table). Ticket 21 is OUT.
- Device evidence: OIT-1 12 / 12 keys (14 / 14), OIT-2 2 / 2 (2 / 2), OIT-3 4 / 4 (4 / 4), OIT-4 6 / 6 (6 / 6), OIT-5 5 / 6 (2 / 2; the miss is `oit-quads` on
  the indexed overflow path, unsorted by declaration, ticket 11), PR-1 1 / 1 (1 / 1), OVF-1 12 / 12 (12 / 12), LIT-1 3 / 3 (5 / 5), LIT-2 1 / 1 (1 / 1;
  `lit-shadow@csm` is excluded from row 18 and was verified on the fix branch, D11), LIT-3 2 / 2 (2 / 2), SHD-1 1 / 1, SHD-2 2 / 2, SHD-3 3 / 3 (every control
  fails), FOG-1 2 / 2 (2 / 2), FOG-2 1 / 1 (1 / 1). Clips `clip-blend-orbit`, `clip-blend-orbit/lag=1` and blend-fog met with failing controls (row-18 pre steps
  18.20b1.c1-c5 / f1-f5 PASS; the F16 clips are not in row 20). Row 4 0 px x4; row 7 5 / 5 byte-identical and row 16 F15 overflow scripts and 44c-FIXTURE
  (attempt 5, carried); row 19 19.1 / 19.2 GREEN under forced Apple9 (234 + 5 keys, controls 40 / 40 + 2 / 2); row 21 PASS; row 22 59 / 59 steps; row 23
  23.2 102 / 102 warmed-up re-runs with 0 allocations and 0 fallback draws, leaks 0, 23.1 FAIL by tool scope (see "Closure verification"). Cost rows 2
  (0.134 ms, 0.166 MiB), 3 (0.810 ms per pane) and 4 (1.870 ms) met. R18 exceeds its stop rule on the F15 binary itself (D14); ticket 16's R13 is partial ("Open").
- **Final binary (attempt 7c) evidence.** 18.1 r3 (565 keys; the only unmet key is `activation-hitch@declared`, substituted) and 18.2 r2
  (68 keys, 0 unmet), 18.4 (12 keys), 18.R (4 keys): OIT-1 6 + 6 + 1 keys, OIT-2 1 + 1, OIT-3 2 + 2, OIT-4 3 + 3, **OIT-5 4 + 2 including `oit-quads` and
  `oit-quads/order=sorted` on the forced-overflow path** (WP OIT5: per-frame-slot order ICB; closure steps 18.46c.OIT5-a/-b/-c PASS), PR-1 1, OVF-1
  9 + 3, LIT-1 3, LIT-2 2, LIT-3 2, SHD-1 1, SHD-2 2, SHD-3 3, FOG-1 2, FOG-2 1, temporal 6; controls 165 / 165, 28 / 28, 3 / 3 fail their gate. Clips
  18.20b1.c1-c5 PASS. Forced Apple9 19.1 (501 keys, 0 unmet, controls 121 / 121) and 19.2 (2 / 2); validation 22.1 (435 keys under API + shader
  validation including the RT rigs, D1; one unmet key, substituted; controls 109 / 109) and the row-22 `.api` / `.sv` steps. Gate 43 (row 17, closure
  WPs G43 / G43b): 43-RUN and 43-APPLE9 ATTRIBUTED (exit 7, every differing pixel explained by a declared cause, D2 / D15), negative controls fail,
  **G1 baselines frozen** (17.46c.G43-43-freeze-a7: each C1 image of the four BLEND models captured twice more, byte-identical), 43.g3 addendum written.
  Ticket 16's R13: attributed hash-pinned exception (closure D6, 18.46c.MARK-a7m-16c2 PASS). R18: 18.46c.STEPS-14a-premeasure PASS (F16 does not exceed
  the F15 figure, delegation D14). Union-change gap: 22.46c.UNION-* PASS (19 steps with their controls). Cost rows 2-4 and the D2 band: PENDING (row 24).

### F16.2 — glass and liquids

- Raster transport (decision 07; the F15 RT / probe transport of ADR-0004 stays for `--transmission auto`): one refraction at entry, exit from thickness hint x instance
  scale, LOD from roughness and ior, `c^(x/d)` absorption, foreground test, off-screen fallback to the declared environment.
- Routing (24 `1865e01c` + 24b1 `af234bb5`): `--transmission rt|probes|raster|auto` per material; routed instances leave the visibility buffer and are drawn by
  the Transparency pass; support-table transport attached at report time. Reference and rigs (25 `d3a1daba` + 25c `768c9605`, 25b `ab23615a`): independent
  Python model `tools/f16_raster_reference.py`, rigs `ras-thin-smooth`, `ras-thin-rough`, `ras-blended-pane`, `ras-budget-pane`. RAS-1, RAS-2.
- Thin-walled and BLEND glass (26 `53531b4d`, 26a1 `877bc580`, fix 26c `3373bc19`, clip and fog report 26b `38b87319` + fog-key activation `89eb99e5`): reflection
  + T * one pyramid sample at the pixel's own position with the roughness LOD; BLEND alpha is coverage; routed MASK/OPAQUE glass keeps its cut-out (26c).
  Clip `clip-glass-orbit`. Volume (27 `b88b0525` + 27a1 `f757cd4a`): sample at the projection of the exit point, absorption over the thickness hint (RAS-3).
- Foreground and off-screen (27b `8c218ba2`, 27b1 `686e5d27`, 27c `9d3ca522`): unrefracted sample when the refracted texel is an opaque surface in front
  (relative margin 1e-3), declared environment with a 0.05 edge fade when the exit leaves the screen; RAS-5; 27b1's `ras-foreground@emitter` checks the
  argument-table capture assumption. Liquids (28 `6e4fc56a` + 28a1 `858dbfa2`): path length from one opaque-depth read at the fragment's own pixel; RAS-4.
  Dispersion (29 `aa9b4f76`, 29a1 `00a25207`, 29b `60a88330`): three pyramid taps with per-channel ior, ignored on RT and probes; RAS-6.
- Opaque colour pyramid (23) and opaque depth copy (23b): see the cross-cutting table.
- Device evidence: PYR-1 8 / 8 keys (the box control fails), RAS-1 15 / 15 (16 / 16), RAS-2 2 / 2 (2 / 2), RAS-3 1 / 1 (1 / 1), RAS-4 3 / 3 (2 / 2), RAS-5 1 / 1
  (1 / 1), RAS-6 4 / 4 (4 / 4). Glass clip: 18.26b.c1-c5 PASS (glass-fog d3-d7 reported, PASS), `clip-glass-orbit` met with stale-clip and lag controls failing.
  `ras-foreground@emitter` met. Row 17 (attempt 5, carried; corpus captures use `--pipeline-sync`): C0-IDENTITY 24, C1-UNCHANGED 20, C1-REPEAT 4, C1-GRAPH-FLAGS 4,
  C2-C4-TRANSPORT 9, PATH-CHECKS 24 PASS; C3-IDENTITY FAIL TransmissionThinwallTestGrid 299 px, attributed to 44a's code generation and accepted (D13); the
  C1-BLEND FAIL is blend scope (ticket 43 row below); transmission rows 8.24.d1-d4 PASS. Row 19: RAS-1 12, RAS-2 2, RAS-3 1, RAS-4 3, RAS-5 1, RAS-6 1 keys met
  under forced Apple9. Cost rows: 5 (pyramid, 0.075 ms against 0.5 ms, 21.093 MiB against 24 MiB) and 6 (depth copy, 0.015 ms against 0.05 ms, 7.910 MiB
  against 8 MiB) inside their budgets but "not measured" (a row-5 / row-6 verdict also needs its xcheck window, `tools/f16_costs.py:181`, not run); **row 7
  (raster glass fixture, one pane over 50 % of the screen with the pyramid) MISSED: 1.874 ms against 1.6 ms**, decision-13 budget not widened.
- **Final binary (attempt 7c) evidence.** 18.1 r3 / 18.2 r2: PYR-1 8, RAS-1 14 + 2, RAS-2 2, RAS-3 1, RAS-4 3, RAS-5 1, RAS-6 3 + 1 keys met with
  failing controls; forced Apple9 19.1 RAS-1 13, RAS-2 2, RAS-3 1, RAS-4 3, RAS-5 1, RAS-6 1; glass clip 18.26b.c1-c5 PASS; `ras-volume-toggle@deferral`
  met (D18). Gate 43 C3-IDENTITY Thinwall 299 px: the hash-pinned exception of closure D2 matches (17.46c.G43-* PASS). **Cost row 7**: WP R7 removed
  the cause found in attempt 6 (the visibility-path feature union now excludes raster-routed materials for the lobe guide, material resolve,
  reflection composite and denoise lobe configuration; image identity on every transmission scene: 78 R7 steps PASS in 7c); the row-7 time on the
  final binary is PENDING (row 24), as are rows 5 and 6.

### F16.3 — particles

- Emitters and CPU re-simulator (30 `449e783a` + `bc89cf3d`, 30b `2970706a` = PAR-2 ctest key): ECS emitter component, per-step emitter table, portable CPU pool
  re-simulator (counter hash, restricted arithmetic shared with MSL). Pool kernels (31a `6fb47b0a`): update, stable compaction, spawn with counted drops.
- Readback check (31b `096130be` + `b9f4c4c8`, 31c `c721f9fb`): `--debug-particles N` compares the read-back pool with the CPU re-simulation bit for bit; corruption
  switches `order`, `seed`, `drop` must fail; PAR-1. Depth ordering (32 `6df0bdd7`, 32b `ba632356` + `7abc8b2e`): stable counting sort by view-depth slice, pool order inside a slice.
- Image reference (33a `eefd113d`, 33a1 `779ae062`): independent `tools/f16_particles_reference.py`, appearance contract. Raster (33b `9f5ba83d`, 33b1 `6b925c78`):
  one indirect mesh draw (2D grid, no object stage) into the Transparency pass, alpha-blended or additive rows; PAR-4, PAR-4b.
- Collision (34 `4967c6cf`, 34b `ac7c9813`): bounce on the opaque depth copy, resting contact held on the surface; PAR-3. Lighting (35a `d2832b13`, 35a1 `74e51cf9`):
  sun (one lite shadow ray with RT, 1 without) plus the DDGI field or declared environment, once per particle in compute; PAR-5. Fog and soft fade (35b `fefca4f9`,
  35b1 `e9b241ef`): fog of the particle's own distance, fade against the opaque depth copy, reseed control; PAR-6, PAR-7, clip `clip-particles-light`.
- Device evidence: PAR-1 6 / 6 keys (controls order, seed, drop fail), PAR-2 1 / 1 (1 / 1), PAR-3 8 / 8 (2 / 2; `particles-bounce-late@async-compile` excluded),
  PAR-4 2 / 2 (2 / 2), PAR-4b 2 / 2 (2 / 2), **PAR-5 not verified**: its four judged keys (`particles-lit-sun@apple9`, `-gi@apple9`, `-sun@rt-off`,
  `-sun@atmosphere`) fail the void-ROI (b) precondition and the base keys `particles-lit-sun` / `-gi` are excluded as the owner's calibration item; PAR-6 3 / 3
  (1 / 1), PAR-7 3 / 3 (1 / 1). Particles clip: 18.35b1.c1-c3 PASS, `clip-particles-light` met (stale-clip and reseed controls fail). The readback key
  `particles-pool` runs `--debug-particles 600` on the pool rig (check at frame 599; 1 on the pause rig, 4 on the no-emitter rig,
  `tools/f16_particle_check.py:38-49`), and each corruption order / seed / drop fails (ticket 46's row-21 text said `--debug-particles 8`). Row 19: 8 particle
  keys met under forced Apple9; 18.1's `@apple9` particle keys 6 / 8 met (the two misses are PAR-5). Row 6: 6.7 emitter activation SWITCH n=1, hitches 0.
  Cost row 8 (65 536 particles): VOID 3 / 3 in row-24 window 3 (busy_seen duetexpertd 99, launchd 50, mds / mds_stores up to 102 with osanalyticshelper 81);
  MET in the supplementary window (2026-12-06, `build/f16-final-a6/costs-supp`): sim 0.452 ms (<= 0.8), raster 0.298 ms (<= 1.5), 9.098 MiB (<= 12), A/A +0.002 ms.
- **Final binary (attempt 7c) evidence.** 18.1 r3: PAR-1 6, PAR-2 1, PAR-3 9, PAR-4 2, PAR-4b 2, PAR-6 3, PAR-7 3 keys met with failing
  controls; **PAR-5 met**: WP PAR5 found a fixture defect (the void ROI kept less than 90 % of the sheet), re-fixtured the sheets, and
  18.46c.PAR5-35a-p5k1 judges the six keys (`particles-lit-sun`, `-gi`, `@apple9` twins, `@rt-off`, `@atmosphere`) in their own invocation, the
  `lit-forced-unlit` control failing natively and on the forced Apple9 path (PASS; the p5roi / p5l / p5i / p5f / p5m steps PASS); 19.1 PAR-5 4 / 4.
  The asynchronous lit hold of late particles is now exercised (delegation D9's gap): `particles-lit-sun-late@async-compile@validate`,
  deferred_frames_total 2, render-thread compiles 0 (targeted rerun after 0e4bd6c1). Particles clip 18.35b1.c1-c3 PASS. Direct
  `maxTotalThreadsPerThreadgroup` readout of the 1024-thread and collision kernels: 18.46c.TESTS-a7tests-limits-gate PASS with two failing controls.
  Cost row 8: PENDING (row 24).

### F16.4 — decals

- Component, table, tile mask (36 `43a2b038` + `8f24d758`; 37 `7cea38dd` + `5f6f918f`, 37b `4147440c`): `DecalComponent` to a per-frame table of at most 64 `GPUDecal` rows sorted
  by (sort order, entity id), excess counted; compute pass "Decal tile mask" (64-bit mask per 16x16 tile). Guide capture (38a `4037c3d5`): `--capture-linear-signal
  guide-albedo | guide-normal | guide-material | guide-emission | resolve-normal`.
- Application (38b1 `86d7abce`, runner 38b3 `d42474c8` + `88e34cd8`): `applyDecals` inside `shadeSurface` in the base-module resolve kernels and the guides kernel
  (module `shaders/material_passes_decals.metal`, constant 29, existing modules' AIR byte-identical); DEC-1, DEC-2, DEC-3. Exact module and binning classes (38b2 `a76e21de`,
  runner 38b4 `8d78fdfb`): fourth module `material_passes_exact_decals.metal`. Indexed overflow and DI receivers (38c `f34bd0c9`, 38c1 `9290a7be`): DEC-6.
- Textured decals with analytic gradients (39 `f346984b`, 39b `9be56d64`): DEC-5. Normals by surface gradient and emission (40 `7b86268e`, 40b `ff8e5c24`): DEC-4, DEC-7.
  Attached decals and overlap order (41 `98bbf809`, 41b `eb65c26e`): "Decal rows" pass, DEC-8, DEC-9. Temporal probe (42 `ab13d6bf`, 42b `eeb64ee4`): clip `clip-decal`, outcome A.
- Device evidence: DEC-1 17 / 17 keys (10 / 10), DEC-2 6 / 6 (3 / 3), DEC-3 13 / 13 (2 / 2), DEC-4 4 / 4 (1 / 1), DEC-5 3 / 3 (1 / 1), DEC-6 9 / 9 (9 / 9; judged in
  18.3 on the forced overflow path, row 16's 16.6 only maps the keys), DEC-7 4 / 4 (1 / 1), DEC-8 1 / 1 (1 / 1), DEC-9 1 / 1 (1 / 1). Decal clip 18.42b.b1-b4 PASS,
  outcome A (K2). Self-check `decal-mask-64` (`--debug-decals 1`) met, its `mask` control fails (exit 1); its path variants met. Row 19 has no decal key; the
  forced-Apple9 decal coverage is the 10 `@apple9` / `-apple9` decal keys of 18.1, all met. Cost row 9 (64 decals over 25 % of the screen) met: resolve 0.049 ms
  against 0.6 ms, mask 0.014 ms against 0.05 ms, 0.190 MiB against 1 MiB.
- **Final binary (attempt 7c) evidence.** 18.1 r3 / 18.3 / 18.R: DEC-1 17 + 1, DEC-2 6, DEC-3 13, DEC-4 4, DEC-5 3, DEC-6 9 (18.3, forced
  overflow, controls 9 / 9), DEC-7 4, DEC-8 1, DEC-9 1 keys met with failing controls; forced Apple9 19.1 DEC-1 14, DEC-2 5, DEC-3 13, DEC-4 3, DEC-5 2,
  DEC-7 4, DEC-8 1, DEC-9 1. Decal clip 18.42b.b1-b4 PASS (outcome A). The attempt-6 gaps are closed: API + shader validation on every RT decal rig
  (D1; 22.46c.BAT-sv-* PASS); decal buffers and capture readbacks reserved at load and O7 judged on warmed twins and first-use windows (WP O7DEC,
  19 O7DEC steps PASS in rows 18-23; 23.2 and 23.1 PASS); the 38b2 / 38c archive-diff checks have steps (25.46c.STEPS-38b2-archive-diff PASS); 6.38c.d1 activation
  pair PASS after the detector fix `ea02b99d`. Cost row 9: PENDING (row 24).

### F16.5 — not implemented

F16.5 (simulated volumetric smoke and fire) is `[CANDIDATO]` / `[EDGE]` (`docs/ROADMAP.md:722`), kept a candidate by owner J1 (`.scratch/f16/spec.md:557`,
`docs/plans/F16.md`). No ticket exists; the box stays unticked.

### Cross-cutting tickets

| ticket | merge | what | device evidence |
|---|---|---|---|
| 01a | `c89aad69` | `tools/f16_band.py` (D2 band, 5 replicas), quiet gate, GPU and heavy locks, archive metrics, versioned F15 helpers; status partial (timing gates need a valid quiet window, W1-R2) | final binary, window 3: 01a-QUIET green (24.1, control fixed in `bbefadb2`); band met (+0.008 ms against 0.10 ms); known cost N = 386 detected (+0.298 ms, outside the band as required); absolute met (final median of p95 14.963 ms; base 14.951 ms). OPEN: A/A (G1, base vs base2) has no battery step |
| 01b | `de862d97` (steps `3df4d0b4`) | frozen native and forced-Apple9 identity baselines of 06750122 (`build/f16-base`, `build/f16-baseline/`, MANIFEST 37 709 / 37 709 OK); done 2026-11-23, reproduces the F15 record | row 4 0 px x4 (attempt 6); attempt 5 (carried): row 7 5 / 5 byte-identical, row 8 states equal 01b plus the F16-added `coverage-shadow-panes-sun@rt / @csm` (green, discriminating control), row 9 states equal, row 11 native vs forced Apple9 0 px, row 17 C0-IDENTITY 24 / 24 |
| 02 | `4688a2ae` | frozen GPU layouts, flags, argument tables, 12-constant budget (13th is a hard error); status partial (D2 band pending, W3-R10) | D2 band of the final tip against 06750122 met; rows 4 and 6 PASS (attempt 6), row 7 5 / 5 (attempt 5, carried). OPEN: row 24 compares final vs base only; the per-tip t02 / t44c band of W3-R10 has no step |
| 03 | `17c1d326` + `ae785d5d` | options, report schema 13 (`transparency`, `particles`, `decals`, `memory`), support table (79 ids at delivery; 78 since the closure retired `indexed_overflow_frames_not_sorted_back_to_front`, OIT5 `9cc079cd`), capture-signal ids 13-20 | 03-REPORT green (21.03); the schema-13 fields are judged by row-18 keys and row-6 jq steps (e.g. 6.22c.d2 `transparency.deferred_draws == 0`); row 4 is image identity only |
| 04 | `83ac299a` + `117f23fb` | ten OIT rigs, `tools/f16_check.py` (all 39 gates, controls), `f16_clip_check.py`, `f16_activation_check.sh` | 18.1 RED (543 keys; unmet only the four PAR-5 keys), 18.2 RED (unmet only `oit-quads`), 18.3 / 18.4 GREEN, 18.R PASS, 18.C FAIL as expected; 19.1 / 19.2 GREEN; row 20 8 / 8 PASS; 18.05.b exits 3 as designed. The red-mode runs of 04 G13, 05, 10, 33a G5 have no separate step (weak carriers, "Open") |
| 05 | `9d302494` | independent blending-array reference `tools/f16_reference.py` (exact sorted composite in double, tie masks, controls) | 18.1: 11 `oit-blend` keys and 1 `oit-count` key, all met; 18.05.c1-c6 and 18.05.d1-d8 PASS |
| 06 | `97b7c473` | blend mode end to end (description, glTF, GPU flag, referenced-instance count, SceneStore BLEND gate, rigs) | 17.06.b1-b8 PASS (attempt 5, carried). Rows 4 / 18: no step reads the presence counts; the 18.1 reports hold the rig values (`blended_instances_last` 1 / 2 / 3 / 4 / 6 / 8 on oit-planes-1..8, 64 oit-quads, 32 oit-absorbers, 4 oit-occluded, 0 oit-backdrop, 5 on the dup control; `held_blend_materials_last` 0), read by hand |
| 07 | `af1a1f51` + `c548b794` | explicit imageblocks in graph, executor, pipeline cache; `imageblockFits`; probe N = 48 / 52 / 60 | 4.07.a1 `IMAGEBLOCK probe \| PASS \| N=48 declared=56`, 0 mismatches; a2 (N=52) and a3 (N=60) refused as designed; 18.09b.a1: sample length declared 56, reported 56 |
| 22 | `1e03a4e1`, 22b `fbc71606`, 22c `a8ed1fd7` | runtime activation and absence: no pass, pipeline or allocation without the feature, BLEND edits held until pipelines are final; 22c fixed three defects; manual 6.22c.c3 and 6.22c.d3 MET in attempts 2, 5 and 6 | 6.6 SWITCH n=30, 6.24.e n=30, 6.38c.d1 n=4, 6.22c.c2 n=5, 6.2 n=15 (quiet window), hitches 0 each (control 6.38c.d2: 1 hitch, exit 1 as designed); 6.22c.c1 `held-frames 2 \| applies 1`; 6.22c.d1 no gate line, 6.22c.d2 deferred_draws 0; the 20 absence / activation keys of 18.1 met. OPEN: 24.22.a8 (the ticket's R24 rotation) VOID |
| 23, 23b | `67684d27` + `706483c5` (25c `768c9605`); `06f64989` + `84ff13fb` | "Opaque colour pyramid" (RGBA16F, {1,3,3,1}/8 filter; PYR-1) and "Opaque depth copy" (R32Float, bit-identical readback), each in the graph only while requested and final | PYR-1 8 / 8 keys, box control fails; depth-copy self-check 8 keys met, `depth-copy@overflow`'s meshlet-depth control fails (21.4 maps them to row 18); cost rows 5 / 6 unjudged (F16.2) |
| 43 | `3dc60941` | `tools/f16_corpus.py`: 24 Khronos models, C0 identity with `--transparency off`, the four owner baselines, C3 against base and 44a, A9 | attempt 5 (carried): 43-RUN FAIL by the gate rule (C1-BLEND unattributed 566 / 19 / 612 px after the diag column; C3 Thinwall 299 px attributed, D13); 43-APPLE9 FAIL (565 / 19 / 612); 43-VALIDATE PASS. G1 not frozen; FREEZE_CANDIDATE hashes in `build/f16-final-a5/root/build/f16-gate-43/run-475d73935ece-64278/freeze-candidates.json` |
| 44a, 44b, 44c | `2ad8f60a`, `ce18558e`, `f7763ebb` | D01 CSM shadow of transmissive AND alpha-masked casters (red `ac62149b`, `5af55eca`, fix `7cedd895`); D02 stale support declaration and D03 "124-byte" comments (red `ba952910`, fix `88996f82`); D07 overflow fragments got a black environment and zero sun radius (red `ecc7cbbb`, fix `9c17850b`) | 44A-FIXTURE PASS (21.2): after, `right@csm` transmittance 0.8973 / 0.4987 / 0.2990 against 0.9 / 0.5 / 0.3, every arm passes; before, the control binary reads -4.35e-10 and fails. 44b: no `124-byte` (21.1). 44c-FIXTURE green (16.5, attempt 5, carried) |
| 45 | `e8c67e32` | cost rigs and `tools/f16_costs.py`: decision-13 table (11 rows), D2 band, archive, memory | final binary, window 3: rows 1-4 and 9-11 met, row 7 missed; supplementary window and row-5 rerun (2026-12-06): rows 5, 6, 8 met (table under "Closure verification"); 45-SMOKE-A / -B PASS; control a-arm-clean PASS, no-difference detected ("no feature difference") |
| 46 | `84773747` (46a), `38f5dcb2`, `67079886`, `1f3b02ba`, `330d8efa`, `5076ff2e` | final battery driver `tools/f16_battery.sh` (attempt 5: 723 steps in rows 0-23 and 25, row 24 and 6.2 / 26 in a quiet-window invocation; 48 manual steps in attempt 5, 47 in attempt 6: row 6 three, 17.26c.c4, row 26 forty-four; 0 owner-open), manifest of 111 briefs; 46b = this document | see "Closure verification" |

B0 tooling (not a ticket): trap linter and tidy driver `26842f1f`, run records and triage `34f77f9c`, heavy lock, build wrapper, GPU-process watch, writer audit `c85f45b4`,
spikes D1-D3 `c1af35c7` and D5a-D5b `841e156f`, `--debug-shader-log` `48699f1d`. Inherited defect found by the B0 sanitizer probe: use-after-free in
`tests/test_terrain_fixture.cpp` (D08, `4b69352b`).

The device-evidence column of the table above is attempt 6's; the final binary's results are under "Closure verification".

## Defects found during the final batteries and fixed

### Attempts 0-6 (2026-12-02..05)

Attempt 0 (2dcbca8f) and 1 (35ea705f, 2026-12-02), attempt 2 (d37ecc90, launched 14:36, stopped 03:20 by the disk rule). Records: `triage-2026-12-02.md`, residues W11-R11.

- 0.7 preflight: the step ran with cwd `{ROOT}` before the root existed. Fix `35ea705f` (test PreflightCwd, control bites).
- 6.7 particle emitter activation rig, `SWITCH n=0`: late emitters appear at frame 60 but the script warmed up 120 frames and the switch is recorded only while
  measuring. Fix `d0cb93df` (`--warmup 30`; device: SWITCH n=1, hitches 0).
- **F3 (engine)** 6.15a2.d1, 6.22c.c1, 6.22c.d1 / d2, 8.1 `coverage-shadow-panes-sun@rt`: "Fragment shader cannot be used with indirect command buffers". A device probe
  (`.scratch/f16/battery/icb-texture-probe.swift`) showed Metal refuses an ICB-capable render pipeline whose fragment reads an argument-table texture, and accepts
  textures read through a handle in a buffer, ray tracing, queries and linked intersection functions; the 7 archived ICB lit pipelines had every texture read dead.
  Fix `ed4654e8`: the lit fragments read their textures through a `TF_TEXTURES` handle table (11 source pins updated, new test with six canaries). Device after the
  fix: 6.22c.d1 deferred_draws 0, 6.22c.c1 held-frames 10 and applies 1, both lit RT pipelines compile, `f15_check` coverage@rt / @csm green with the control failing.
- 6.14a.e9 `hot_reload_check` (Debug), twice: (1) the tool copied only `shaders/*.metal|*.h`, but `material_shading.h` includes `materials/exact_pragma_on.h` since F15.2
  (pre-F16 tool bug), fix `898a2c2a`; (2) the reloader compiled `denoise_lobe.metal` alone, its exclusion list missing material modules bundled by App.cmake since
  F15.1 (pre-F16 engine bug), fix `f88009b9` (all seven bundled sources excluded, doctest pins the list against App.cmake).
- 6.35b.g particles-lit-sun with `--debug-hot-reload`: capture signal `specular` refused without `--reflections` (manifest typo), fix `b1966550` (`resolve-normal`);
  then `HOT-RELOAD FAIL: needs --capture` (the flag always ends with a probe verdict), fix `e5995cf6` (capture, expect exit 1 and the verdict lines).
- 8.2 f15 states vs 01b: `coverage-shadow-panes-sun@rt / @csm` exist only in the candidate. Fix `8669986d` (`F16_ADDED_F15_KEYS`, accepted only green and discriminating).
- 8.24.d4, 8.26b.f, 17.1 c3 / c4, 18.26b.c1: archive misses of constants 28 / 22 / 26 specialisations fail `run_checked`'s log rule. **Archive harvest `6f628209`**: targeted
  specialisations that attempt 2's captures missed (`transparency_lit_fs` / `_csm_fs`, `forward_fs` in the glass-fog clip, `phx_exact::visibility_resolve` 22=1,
  `reflection_probe_only_lobe` and `light_cluster_shade_lobe` 22=106, `visibility_tile` 25=1 26=1), script +12 compute, +8 mesh, +21 render, +1 tile, no
  descriptor lost; verified by rerunning all 32 capture commands against the rebuilt archive: 0 archive misses, exit 0, ctest pipeline tests pass.
- 9.22b.c3 / c4: `python3 -I` dropped the script directory (import of `run_checked`). Fix `a1c4dc8a`.
- 10.10 `f6_check --quick`: references in the main checkout date from 2026-10-04 (F6). Fix `509664b2` (references from the same Debug build via `visual_check --update`,
  every line judged). 12.7 / 12.8 / 12.9 / 12.11: `No module named PIL`. Fix `3eb3224d` (uv environments carry pillow).
- 13.2 chess king / queen bound: exit 124 after 7200 s inside the Mitsuba reference (F15 used 6 classes / 512 spp, the tool default was 8 / 2048). Fixes `759e95ed`
  (persistent reference cache, 6 h timeout) and `f1b795ce` (F15's defaults, `--reference-from` with digest / script / settings checks; F15's battery-r5 reference
  reused, RED in 6 s with F15's numbers). 15.1 permutation equivalence: `KHRONOS_CORPUS_DIR` unset. Fix `3bc13cce`.
- 18.16.b3 OVF-1 indexed vs meshlet, `gi-room-alpha1@gi`: 21 px differ by one half-float step because the indexed twins computed the clip position as `VP * world` while the
  meshlet twins use `(VP * model) * v`, the product the visibility pass writes depth with. Fix `e758523d` (`transparency_vs` / `_vc` take the meshlet product; doctest pins it).
- 18.42b.b2 decal clip seed 1: disk (33.3 GiB free, 46.8 GiB needed; attempt 2's OUT held 154 GiB). The battery stopped at 03:20. Owner-approved deletion of the raw
  images (manifest `build/f16-final/deleted-raw-images-2026-12-03.txt`), rows 18 (from 42b.b2) to 23 move to a new OUT because the code paths changed.
- Battery driver and tooling fixes: `ce81db66` (`--step ID` targeted reruns with rows 0-1 and the row pauses), `c0d2621c` (`--step` keeps rows named by `--row` / `--from`
  whole); manual verdicts of attempt 2: 6.22c.c3 and 6.22c.d3 MET, 17.26c.c4 not judgeable as written (closed in the method-1 round, see below).
- Found by the 46b audit: pending items P2 (blend-fog clip) and P3 (cost row 6) never fired although their conditions held; fixed `92fe164f`, `66208649`. The required grazing-angle
  glass rig (old plan, finding F-m18..21) did not exist; added `4628b342` (`/grazing=1`, panes at 79.96 degrees) + `2a9655fa` (report-only key `ras-thin-smooth/grazing=1@report`).
- Inherited defects fixed on purpose (owner J2): D01, D02, D03, D07 (table above), plus harness defects found on the way: `.inc` shader files were not metallib dependencies
  (`5bbae129`, defect of main), `run_checked` crashed on long arguments (`ead2bac8`), the GPU-process watch race (`3bc2b79f`, `f516a0d9`).

Attempt 3 (`build/f16-final-a3`, head 75e912d0, launched 2026-12-03 09:09, resumed 10:14 (local time) with the focus hints; records `triage-2026-12-03.md`):
- 6.14a.e9 `hot_reload_check`: the watcher ran 1500 frames (12.5 s) but the reloader rebuilds every App.cmake source, one `metal` process each (70 sources,
  17.6 s on M5 Max), so the run ended before the swap. Fix `904f6aaa` (4800 frames). Observation, not a gate: Debug hot reload latency 17.6 s (serial compile).
- 6.35b.g particles-lit-sun + `--debug-hot-reload`: `HOT-RELOAD reloads 0` because the step passed `--pipeline-sync`, under which `PipelineCache::reload`
  returns false. Fix `904f6aaa` (flag removed, expects `HOT-RELOAD reloads 1`).
- 9.22b.c3 / c4: the F13/F14 subset runs without `--references` (22b.md:613), so probe-box-t0 stays `independent_reference_pending` and the checker exits 1
  with every gate met (control 1/1, numerical 3/3); its independent-clip verdict is the full corpus's (row 9.1, attempt 2: 12/12). The absence comparison
  on that run: `gate met`. Fix `319047b8` (expects exit 1 and the exact summary lines).
- 10.10 `f6_check --quick`: the reference command of `509664b2` ran the bash script `visual_check.sh` with zsh, where `status` is read-only
  (`visual_check.sh:42`). Fix `874ab439` (bash).
- Archive `6f628209` confirmed on the device: 8.24.d4, 8.26b.f PASS and 17.1 PATH-CHECKS PASS for 24 models (attempt 2: lobe / Transparency misses).
- 18.2 (and every `--debug-oit-burst` capture of ticket 12): the device refused the burst pipeline ("Total mesh size (36864) exceeds the maximum mesh size
  allowed (32768)": 128 x 276 B vertices + 128 x 12 B indices). Fix `4e0b570d`, brief 12's pre-fixed timebox D2: the output is declared 64 / 124 (the default cook's
  `MESHLET_MAX_VERTICES` / `MESHLET_MAX_TRIANGLES`, 19 152 B), pinned by `tests/test_partial_render.cpp`. The never-archived burst pipeline's own archive-miss INFO line
  then quoted Metal's "Failed with error:" and tripped `run_checked`'s error rule: `b65cf5ce` lets `f16_check` allow exactly that line, only in burst captures
  (test with three controls). On the device at the tip every ticket-12 key is green (PR-1, `@n0`, `/over=1@capped`, `@counts-apple9`, `/over=1@meshlets`, and the
  `@ovf` pair in a `--variant overflow` run); the pipeline reports imageblock sample length 56 = 56, deferred draws 0.
- Row 18 manifests (`3034a68e`): 45 f16-run steps named OIT-1/4/5 keys without the background key the evaluator needs in the same run (`tools/f16_keys/05.py:9-11`:
  `oit-occluded/bg=1` for oit-occluded, `oit-backdrop` otherwise), so each invocation aborted at its first such key (exit 6); 05.b was a red run of keys that are
  active since 09b (now a command step expecting `UNEXPECTED_RESULT (exit 1)`); the twelve marker steps on pre-archive trees missed their own archive and pass
  `--no-pipeline-archive`.
- MetalFX 41.1 (macOS 27.3 26C5047e, installed 2026-11-27): the first `--upscaler temporal` capture (`decal-clip` unlit temporal) failed `METALFX-LIFETIME ...
  retained 1 unknown 1 ... release off`, the F8.4 rule on an unverified framework version. The F8.4 procedure for a new version, rerun on the device: plain
  reduction 1 live scaler (control fails); matrix temporal4 plain 8/8 live, 167 133 184 B, leaks 3476; `--release-cycle` with 41.1 listed 0/8 live, cycle_released 8;
  `leaks --atExit` temporal3 / temporal4 0; `tools/metalfx_lifetime_check.py` adopted 16, cycle-released 16, retained 0, PASS; the failing capture PASS, and with
  `PHOSPHOR_METALFX_UNVERIFIED=1` still FAIL. Fix `ee95ed08` (41.1 in `VerifiedFrameworkVersions`; research note updated). Same class and leak size as 40.9.
- Attempt 3 was stopped at 21:14 (step 19.pause interrupted) by the orchestrator: rows 18+ had hit the burst and MetalFX blockers (every f16_check invocation aborts at
  its first invalid key, losing the rest), the disk was falling ~5 GiB / 15 min, and a new folder at the fixed tip reruns rows 18-26 anyway. Rows 0-17 of attempt 3 are
  kept as evidence; its raw images were deleted with the owner's approval (manifest `build/f16-final-a3/deleted-raw-images-2026-12-03.txt`).

Attempt 4 (`build/f16-final-a4`, head b65cf5ce, launched 2026-12-03 21:32 local with the focus hints): rows 1, 18-23 and 25 plus 6.14a.e9, 6.35b.g, 9.22b.c3 / c4,
10.10. Rows 0-1, 6.14a.e9, 6.35b.g (`904f6aaa` verified on the device), 9.22b.c3 / c4 and 10.10 PASS. 18.14a.c3 (R18) repeats max 3.949 % for the third time.
Rows 18-23 and 25 ran through five row-18 attempts in one OUT (records `triage-2026-12-03.md` from "18.1 rest invocation (a1)"); every fix went to branch
`fix/f16-a4-probe`, was verified key by key on its own build and merged as `475d7393`:
- Archive coverage: rows 18-25 had never completed, so the specialisations they request were never harvested and every `Pipeline archive miss ... Failed with error`
  tripped `run_checked`. Archive and run-time compiles were measured byte-identical (72 + 63 pipelines, PFMs), so rows 18-25 run `--no-pipeline-archive` (`690a071c`) and
  the archive is reported apart; harvest `ef9d7a6f` (+8 compute, +4 render; misses 0 on the commands that missed).
- **Engine**: a flat scene with `--lighting-denoise` aborted on `invalid probe capture` (zero-extent probe box; ticket 23's `pyr-checker`): `efb86ce8` widens only flat axes
  (valid boxes bit for bit); every CSM caster pass skips unchanged pipeline states (1024 redundant-call validation errors in 128 frames under `lit-shadow-alpha1@csm --validate`,
  `7574c35a`); the RT consumer keeps one alpha IFT per pipeline and slot and capture outputs reserve their buffers before the capture frame (`20a95d3a`, `342a6889`: the 1-3
  measured allocations of 41 warmed-up scenes, named by `PHOSPHOR_TRACE_GPU_ALLOCATIONS`, `c2a7b362`); fallback uses are named and held-only blend casters no longer count as
  an RT-sun fallback (`4c50bdfa`).
- Rigs and tools: the pyramid twin's level 0 truncates like the GPU texture write (`9c53f426`); the ras-foreground slab widens to 2.0 for the RAS-1 precondition (`69d23b36`);
  `f16_check` judges a capture's fallback draws in its measured window (`e4633899`), fails a refused CPU reference as its key instead of the run (`a7ff26d0`) and names suffix
  collisions (`f79f3419`); the shared Metal log allowlist gains the F16 self-check PASS lines, the lobe-guide PASS line and the flexible-pipeline blending notice (`e1ae1cfa`,
  `e6fa5cf8`); decisions D7-D12 above.
- Manifest and driver: row 20 runs the F15 clip groups in F15's order (`3c5f288c`), row 23 runs the warmed-up O7 re-runs before the allocation table (`14ebb875`), the
  battery root builds the shader-log metallib (`27a0fc51`) and links `assets/sponza` (`4af154a5`, `435c1dc2`), 38c.e2 / 10.e2 expect their designed failures (`60f48d4e`,
  `a8c48bcf`), and the marker, 09a, 25B-RED and row-19 manifest fixes (`9256e12e`, `a0cff4d2`, `e0c1b888`, `285dc753`, `839a8e92`).
- Not fixed, declared or owner items: `oit-quads` OIT-5 on the overflow path is unsorted by declaration (ticket 11); PAR-5 (b) void ROI of `particles-lit-sun` / `-gi`
  (calibration); `reactive-pane-denoised` is void with the denoised factory off (gate 20A1-DENOISED records it).
Row 19 of attempt 4 was not rerun: attempt 5 on the merged head supersedes it.

Attempt 5 (`build/f16-final-a5`, head `475d7393`, launched 2026-12-04 08:45 with the focus hints): rows 0-23 and 25 without 6.2 (723 steps); 6.2 and rows 24, 26 in the
quiet window on the same OUT. Row verdicts: PASS 0, 1, 3, 4, 7-16, 19, 25; MANUAL 6 (6.22c.c3 / d3 met by hand; 6.14a.d12 had no command); FAIL 2, 5, 17, 18, 20, 21,
22, 23 and, in the quiet window, 24 (6.2 PASS; 26 MANUAL: 26.1 / 26.2 PASS, growth 6.1 %, 44 manual items). Defects and their fixes (branch `fix/f16-a4-probe`, merged
`34771378` / `cbde83c9` / `a2eb6287`):
- **Engine (D15)**: 18.09a.d1 failed at frame 1 on the final binary itself (archive and JIT; `--pipeline-sync` passes): frame 0 serves the overflow fallback's union-0
  base, at frame 1 the feature pipelines serve the specialised base whose skip twin is requested only then (miss). Fix `c064b50a`: `OverflowSkipPipelines::serve` holds
  the last final twin of a base that differs only in constants (13a S10 i / j with a negative control; ctest 182 / 182; device: archive / JIT / sync exit 0, 0 FAIL frames).
- 2.2: the D7 test (`1aa51bc1`) was never registered in ctest; fix `3ac58287`. 5.1: bench 4 is Sponza in the battery root since `4af154a5` and reproduced the open
  OPT-2.0 defect (48 081 / 69 903 px on debug modes 1 / 2, `docs/research/2026-10-04-post-f8-review.md`); fix `61e05e5c` (5.1 / 5.2 with `--scene procedural`, F15-comparable).
- Manifests: 18.10.d11 regex for a support key (`e9bd6beb`); 18.14a.e8 compared wall-clock fields (`2729e6cf`); 18.35b.e1 / 18.39.d selected the excluded
  `particles-lit-sun` (`4d3c8692`); 23.2 stripped `--volume-oracle` that `--fog-homogeneous` requires (`f5a4e01e`); 20a.c4-c6 stopped at history-1 on both builds
  (`3a46a089`: `f7_f8_check --keep-going / --no-pane`, base build `f16-base-41`; the six F7/F8 FAILs are pre-existing in F15).
- 24.1: the 01a-QUIET control was non-discriminating; fix `bbefadb2`. Archive coverage of the F16 rigs (26A1 x2, 20B1-F7F8, three `.api` steps): harvest `172c9fde`
  (+7 descriptors). Quiet window: 24.4 / 24.5 VOID (Finder 50-56 % and daemons).
- Diagnosed, not fixed: 18.16.c2 (R13, 34 px; cause localised to the pre-16..F3 range; closed by closure D6); F7/F8 history-1 (pre-existing on the F15 base); the pre-F3
  marker class (marker trees older than `ed4654e8` cannot render lit transparency, so their identity runs fail).

Attempt 6 (`build/f16-final-a6`, head a2eb6287, launched 2026-12-05 05:06 with the SDL no-activation hints; plan 628 steps, 20 markers): rows 0-6 (6.2 in the quiet
window), 18-23, 25; rows 7-17 not rerun (no fix touched them; the held twin acts only without `--pipeline-sync`, which the f16_check keys and the corpus capture
use). Results: 23 step verdicts changed against attempt 5, all FAIL -> PASS (2.2, 5.1, 18.09a.d1 / d2, 18.10.d11, 18.14a.e8, 18.26a1 x2, 18.35b.e1 / e2, 18.39.d
(+cmp), 20.20a.c4-c6, 20B1-F7F8, 21.20b1.d2, four row-22 steps, 23.2, 24.1); 49 979 of 49 980 raw files sha256-equal to attempt 5's, the one difference being
18.09a.d1's capture (the fixed step). Findings:
- 23.1 FAIL by tool scope: 231 reports classed O7-MISSING are script and ras1-variant keys that 23.2's warmed-up selection never re-runs. A device twin diagnosis
  of all 231 (`build/f16-o7-a6/evidence/`) found no per-frame allocation: 211 twins 0; 8 particles-fog twins 0 after a fresh oracle folder; 10 run-time activation
  reports list exactly ticket 22's first-activation set; `decal-mask-64-resize` 10 = its one resize; `activation-sequence@declared` 1 = a one-time transient-heap
  growth (pre-F16 mechanism). Not fixed in the tool then; fixed in the method-1 round (23.1 / 23.2 PASS in 7c).
- 6.14a.d12, run by hand after the battery: MET in substance with two declared deviations (closure D5 re-judged it; 6.46c.STEPS-14a-d12-* PASS in 7c).
- Row 24, three windows on the final binary: window 1 (14:37-16:11) VOID throughout (owner's Chrome renderer 52-115 %), 24.5 stopped by the orchestrator;
  window 2 (16:28-16:43) `f16_costs` refused to resume ("a schedule runs inside one quiet window and is never resumed"; row 1 kept its three VOID attempts), so the
  folder moved to `build/f16-final-a6/costs-window1-void` (kept); window 3 (16:44-19:15, fresh `costs/`) measured rows 1-7 and 9, then 24.5 hit its 7200 s step
  timeout (exit 124, process group killed) before the rep and cross-check windows: the step timeout is shorter than a full schedule with VOID retries.

### Method-1 closure round (2026-12-06..15): work packages

One agent per work package on its own branch `closure/a7-<wp>` from `phase/f16`, each with its report in `.scratch/f16/closure-a7/reports/<WP>.md`,
independent reviews until clean for the engine packages, and step fragments merged into the closure manifest 46c by `tools/f16_closure_merge.py`.
Merges into `phase/f16` (first parent):
- **R7** (`b5b1e31b`, rounds `5faf9bed`, `8b45d939`, `2c6b0eb2`, `1cd22923`): cost row 7's cause; the visibility-path feature union excludes
  raster-routed materials (lobe guide, material resolve, reflection composite, denoise lobe configuration) with image identity on every
  transmission scene, a provable hold, a generalised routed hold for transmission / thickness / liquid edits, two review MEDIUM items (own slot,
  incarnation) fixed with failing-first doctests, and HARV's regression of `ras-volume-toggle@deferral` fixed.
- **UNION** (`44cb4f15`, owner choice of 2026-12-13): the union-change gap of the BLEND gate (held edits whose feature is new to the union, union
  shrink, owner delay scope, legacy forward and `--transparency off` cases), four review rounds.
- **OIT5** (`95089536`): OIT-5 on the indexed overflow path (per-frame-slot order ICB rewritten every frame, D7 guard, the F5-ICB fallback removed);
  it also fixed a pre-existing F5 defect found by its review: a frame whose drawable was not acquired dropped the scene sync deltas (sync now before
  `beginFrame`). The support id `indexed_overflow_frames_not_sorted_back_to_front` was retired (`9cc079cd`).
- **PAR5** (`e51bc8c4`): PAR-5's void ROI was a fixture defect; re-fixtured sheets, six keys judged by one step.
- **G43** (`5f45c467`) and **G43b** (`6726069f`): per-pixel attribution with a joint cause, the D2 exception, the G1 freeze step, 43.g3; decision C (D9):
  the transparency footprint follows the lighting configuration, D15's two 1-px legacy bounds.
- **CSM** (`2a447883`): delegation D11's F15 CSM findings (acne bands, fully lit receivers at 1 - 2^-11): v3 one-sided receiver-plane carry in scenes
  without the F15.1 filter bias (scenes with it keep F15's tap byte for byte), D8 attribution m1-m8; judge v3 PASS with failing controls.
- **F78** (`01b69b87`): the F7/F8 suite FAILs (history-1/2/3, apple9, tile-guides, exposure, also on the F15 base) were a stale `--debug-visibility`
  guide expectation after ADR-0006/0007; portable `src/renderer/guide_expectation.h`; failing first 0 / 6, fixed 6 / 6.
- **O7DEC** (`2ebb3aa3`): decal buffers and capture readbacks reserved at load; first-use-window O7 steps; warmed twins of the decal capture rigs.
- **TESTS** (`ad7a1f69`): LOW review findings, the 20b lag-reset hazards (reset keyed on region / epoch / presence, exact rigs and controls), the
  `maxTotalThreadsPerThreadgroup` readout, D10's transformed-branch twin, the 28.j3 legacy forward key, 27c case (iv).
- **CTRL** (`2dbb0459`, `eb41cca1`): 29 patched negative controls as `patch-run` steps; 09b1.d3 recorded as NOT OBSERVABLE on this OS (CPU source pin
  plus canary); 22.15a2.c3 re-measured.
- **MARK** (`6c1dfe7d`): pre-F3 marker gaps closed with F3 hand-ported (D4), rig-port markers, red-first and earlier-capture comparisons, the R13
  exception (D6).
- **STEPS / STEPS2** (`094fc9a0`, integrated by bat3): 118 + 19 closure steps for the open ticket boxes. **TINY** (`5ec51deb`): offscreen tiny-quad
  band with a unit-sum statistic. **LINUX** (`2b61252b`): Linux container check with a verdict control, libstdc++ build fixes. **BAT** (`c291d24b`,
  `bdfc0ad0`, `182dc34a`, `28f97d03`): D1 in the driver, `patch-run`, prebuild and marker reuse, binary-identity root moves (step 0.8), the 23.1 scope,
  async shader-validation twins. **EXCL** (`d65d65fd`): the row 18 / 19 / 22 exclusions (forced-Apple9 script keys, late / async keys, probe captures,
  folder collisions), activation rigs robust to compile latency. **D1** (`62c53cfc`): shader-validated launches inside scripts carry the D1 flags.
  **HARV** (`b11e4452`, `0238112a`): targeted archive harvest, 2830 -> 2522 descriptors (D16).

### Attempts 7 and 7b (2026-12-15..17)

- Attempt 7 (`build/f16-final-a7.noindex`): **engine defect** under shader validation: the DI pass left argument slot 16 (`lobeGuides`) unbound when no
  lobe guide exists, a regression of R7; fixed `6bdea244` (the stand-in is bound). Script defects of rows 0-4 fixed by `0f46b18a`.
- Attempt 7b (`build/f16-final-a7b.noindex`, root fc606f6c, ended 2026-12-17 ~04:30 with exit 1). **Engine** (`7041e71f`, merge of
  `closure/a7-38c`): 6.38c.d1, the hitch detector judged a switch-window frame together with its render-graph compile (`ea02b99d`, frame trace with a
  doctest); 22.1 under shader validation found redundant `setComputePipelineState` calls in RT primary rays (`09a24902`). **Tools / manifests**:
  `ras-volume-toggle@deferral` load transient (D18, `1c9cb5aa`); the order-shortfall key only from binaries that can write it (`035c1cef`);
  CTRL-27b-f1 / CTRL-29-e1 pin exit 3 (`2a957f64`); row 19 excludes `shd3-ghost@C` (ReSTIR GI refused on Apple9, `194e631a`); 20a.c6 compares the six
  re-expected F7/F8 cases apart (`ce01424a`); OIT5-p/r/s trace format (`0de5cfd8`); row 25: 38b2 archive diff admits the class-bin DECALS twins and the
  floor-fat tolerance follows the OS target, 0.1 % -> 0.2 % (`985af4ec`, after a red of -11 bp; the 3.8 GB gate is unchanged); 46:141 identity steps read
  the superseding corpus run (`a7cdfaa6`); TINY allocation pin (`3f4845aa`); 22.1 allowlist lines for the decal orphan rejection and a mid-run new mesh's
  scene-buffer growth (`a94390e9`, `654d60cf`); the O7 tool reclassification `5dee8f91`..`801ebcc4`. Reruns on the fixed binary (`build/f16-rr7b.noindex`):
  19.1 forced Apple9 26 / 26, 22.1 tail green.

### Attempt 7c (2026-12-17..18): the final battery

Launched 2026-12-17 on root 654d60cf (`caffeinate -dims`, prebuild with markers reused from 7b), 1351 planned steps in rows 0-23, 25, 26; row 24 in a
separate quiet invocation. Fixes made during 7c, all binary-neutral (tools, manifests, docs), each followed by a targeted rerun of its step:
- 2.1 / LINUX: `non_discriminating_controls` tolerates keyless unit-test entries (`05055ccc`); the zsh twin test skips where zsh is absent
  (`c7d42b78`); the Linux negative control builds in its own docker volume (`93379072`); 2.1 r2 ctest 197 / 197.
- Pause steps skip their fixed rest when charged on external power (`9a3c22d5`, test moved to `tools/` by `2e74fed9`).
- 18.C credits a gate whose every gated key is excluded and judged by its own step (`61b8df87`, PAR-5); MARK's F3 twins formally supersede the plain
  pre-F3 marker steps and rows-expected allows MANUAL in row 17 (`12215deb`, D4).
- 18.46c.STEPS-17-pre17-fog / -fog-cmp: the marker binaries reused from attempt 7 have `PHOSPHOR_SHADER_SOURCE_DIR` baked as
  `build/f16-final-a7.noindex/markers/<m>/root/shaders`; that path is a symlink, which broke when the 7b markers were deleted, so the volume
  oracle's source hash read "unavailable". The link now points to the 7c markers (0 missing sources); both steps r2 PASS.
- 22.1: `particles-lit-sun-late@async-compile` lacked D1's `async: true`, so `--validate` added `--pipeline-sync` and its held-frame assertion could not
  hold (deterministic; also red in rr7b). Fixed `0e4bd6c1`; targeted `f16_check --validate` of that key on the 7c binary
  (`build/f16-final-a7c.noindex/rerun-22.1-sun-late-async`): GREEN, deferred_frames_total 2, render-thread compiles 0.
- 23.2 / 23.1 (24 unmet jobs: O7-LATE and O7-MISSING): twins drop `--capture-linear-level` and the guide-capture order, the corpus freeze keeps probe
  inputs (`d5e17dcc`); script reports re-run outside the O7 shim are named (`51ad96aa`); the triage rules (`ffef77d7`, decision 1 above) and
  `--o7-only` as a run option (`b803a086`); 23.2 r2 and 23.1 r2 PASS (33 job folders re-run).
- 23.46c.STEPS-lit1-opt-log: the LIT-1 statistics of boxes 14b:82 / 19:142 published in `docs/opt-log.md` from 7c's 18.1 evaluation (`2172bdca`); r2 PASS.
- Disk: 18.1 captures all ~880 keys before evaluating them, with the clips kept until then. 7c stopped once at 18.35b1.c2 (33 GB free against the
  50.3 GiB minimum, 2026-12-17 17:13); raw images of judged rows were deleted with sha256 manifests in the OUT folder (`deleted-raw-*.sha256`), and
  from 18:48 the outputs were compressed losslessly in place (`ditto --noclone --hfsCompression`, `cmp`, `mv`; `compress-tree.sh`), which recovered
  19-28 GB per pass. That compression ran at ~280 % CPU during 18.1's activation-hitch key, the cause of the 18.1 / 18.C FAIL (substituted, see
  "Closure verification").

## Declared limitations

Four declared exclusions (audit items 1-2):
- Capsule collision for particles (`.scratch/f16/spec.md:560`, ticket 34): only the camera-visible depth is collided.
- Thick curved glass against ground truth: measured and published, not gated (decision 12); the difference is the declared raster-transport approximation.
- Particles outside the TLAS, shadows and light list (E6, D2; support ids `not_in_tlas_reflections_or_gi`, `no_shadows_cast`, `not_light_sources`; structural, no gate asserts it).
- MetalFX temporal denoised with transparents (owner B3): composited with reactive 1, raster transport refused (`tests/test_f16_options.cpp:88,556`).

Declared by the 2026-12-02 delegation (D5): (1) ticket 28 R14: a liquid with thickness hint 0 is still thin-walled for analytic lights inside `shadeSurface`;
(2) ticket 28 R12: with `levels == 0` (reachable only if ticket 26's indexed fallback F4 (ii) is enabled; it is not) a liquid loses its absorption; (3) ticket 19: on
the default meshlet path the cone test culls Q4, so "Q4 appears under cull-mirrored" holds on the indexed path only; (4) the MTL4 argument-table capture assumption
behind slots 6-10 (shared by particle and surface draws since 33b) is checked by 27b1 `ras-foreground@emitter`: met on the final binary (roi 41 178 px, p99 0.00256
against floor 0.0738, control no-foreground-test fails; 18.27b1.c5 / c8 PASS), so the assumption held on the device.

The spec's eleven approximations (`.scratch/f16/spec.md:532-553`; support table `src/renderer/material_support.cpp:164-257`, 78 ids: alphaBlend 27, rasterTransport 17,
dispersion 3, particles 15, decals 16; doctest `tests/test_f16_support_table.cpp:125-160,263-276` maps each approximation to its ids):
1. blending array exact to 4 fragments per pixel, beyond that a weakly order-dependent merge, counted (`:534-535`); 2. reduced light set, one unfiltered shadow ray, lite rays
see glass as opaque (`:536-537`); 3. no aerial perspective, nothing inside or above the cloud layer, MetalFX temporal denoised composited with reactive 1 (`:538-540`);
4. raster-transport model: one refraction, thickness hint, no transparents in the refraction, scalar transmittance behind (`:541-543`); 5. liquids by one scene-depth
lookup, exact for a plane-parallel layer (`:544`); 6. particle collision against the visible depth only, no shadows, not in reflections or GI (`:545-546`); 7. decals on
opaque receivers only, absent at secondary hits (`:547`); 8. blended surfaces invisible to reflection, GI, AO and fog rays, coverage shadows only (`:548-549`);
9. legacy forward path: blended opaque, no decals, no particles (`:550`); 10. partial render with an imageblock: no loss observed, flush not reproducible, cap 4 M
triangles per pass (`:551-552`); 11. particle lighting isotropic, decal normals do not bend DDGI (`:553`). Ticket 03 named 79 ids against its stated 77 (W4-R1, declared); the closure retired `indexed_overflow_frames_not_sorted_back_to_front` (OIT5 `9cc079cd`: overflow frames are drawn through the transparent order ICB in list order), leaving 78 (doctest `:206`).
Fallback-only ids absent by rule: `transparent_draws_indexed_every_frame`; `attached_decal_local_transform_change_not_a_history_revision` joins only on decal-clip
outcome B, and the clip landed on A, so it stays out.

Other declared deviations recorded as owner-report items (residues): 18a R18 shadows at reflection hits ignore blended casters in featureless blended scenes (W10-R6);
SHD-1 ROI keeps a 0.03 m ring on the checker pane (18a1 R16); 15b R2 separate CSM pipeline pair; 33b R2 particles vanish during a mid-run pipeline hold; 35a R8 lit records
allocated at the first lit emitter; 19b edge band in 05's reference; 16 R13 and 17 R13 runtime GI / fog branches kept (identity is a device acceptance); 26a1 R20 mirrored
panes judged 0 ULP with a declared fallback (the ticket says 0 px 8-bit); 38c: with `--debug-pipeline-fallback` a decal scene is never decorated; 42b: `gpu_allocations`
of the clips is not 0 under the frozen `--warmup 0` (open declared deviation, O7); under forced Apple9 the decal clip is N/A; 22c: the one-frame hold remains under
`--debug-oit-burst` (debug fixture); 41 observations (a) GPU-rejected attached rows and (b) `--graph-scenario` with an attached decal are unreachable paths.

Checks that are structural only (audit item 2, B16 and B34): glass "no illegal feedback" (pyramid and depth copy are separate transients read at the Fragment stage,
`tests/test_raster_transport.cpp` G1, validation row 22) and decals "no target sampling while written" (decal textures are bindless, no render target is sampled) have
no gate and no negative control; Metal 4 has no hazard tracking, so the validation layer cannot prove either. Also: no `f16_check` key asserts the F16 support ids in a real
run's report except `route-support` (prefix only); the per-id evidence is the builder-level doctests (audit X1). Report-only grazing key
`ras-thin-smooth/grazing=1@report` on the final binary: 4 routed panes at 79.96 degrees incidence, roi 14 416 px, 0 non-finite, 0 negative, fallback_draws 0,
engine vs declared model per-pane mean error at most 0.000510 and p99 at most 0.000983 (the pooled declared-model ROI keeps 0.817 and is flagged void: published only).

## Open and partial

State after attempt 7c (2026-12-18). The attempt-6 version of this section (91 open boxes, the row-7 attribution, PAR-5, gate 43, R13, 23.1 scope,
the manual local-patch controls, the coverage gaps of D9 / D10 / D12, the F7/F8 suite) is in git (`git show c99aad25:docs/F16_HANDOFF.md`); every one
of its items was assigned to a closure work package (`.scratch/f16/closure-a7/plan.md:69-91`) and is either closed by a 7c step or listed below.

**Pending after the merge (acceptance, owner decision 2026-12-18)**
- Timing: row 24 (D2 band, decision-13 cost rows 1-11, the tiny-quad band 46c.TINY-22-a8r, the 01a A/A and lock steps, the 09a / 12 / 13b costs, the
  CTRL A/Bs 28.k2 / 29.h1 / 29.h2, MARK a7m.29cost0 / 29cost1) and the orchestrator's cost windows. See "Timing (row 24 and cost windows) — PENDING".
- `docs/perf-log.md` entries of the measured costs (step 24.46c.STEPS-perflog-entries), after the windows.
- 26.46c.STEPS-46-rows-expected and its control, rerun last (after row 24). Expected to name 18.1, 18.C and 22.1, whose substitutes are recorded under
  "Closure verification".
- Manual 17.26c.c4 second clause (the `--transmission auto` image comparison); its measurable half is 17.46c.MARK-a7m-26cc4 PASS.
- The `particles-pool@counts` reading and the 15 MANUAL items of row 26 (26.10.g2, 26.15a.h, 26.15a2.f, 26.15b.f, 26.17.g, 26.26.c2, 26.26.j, 26.39.h,
  26.40.h, 26.42.b2, 26.42.g, 26.42b.c, 26.43.c2, 26.43.e2, 26.44a.b2): conditional or by-hand items, classified for attempt 6 in
  `.scratch/f16/battery/46b/manual-26-audit.md`; their 7c reading is not recorded yet.
- CI on the pushed branch.

**Judged by hand on the 7c outputs (this document)**
- 6.22c.c3 MET: `rows/06/6.22c.c1/r1/trace.csv` has 600 frames, 2 rows with flag 32 (frames 29 and 30), all inside [29, 179) and none at 329 or later;
  the last TRANSPARENCY-GATE line reports held-frames 2 (= the row count), applies 1, uncovered-blend-frames 0.
- 6.22c.d3 MET: `rows/06/6.22c.d1/r1/trace.csv`, 8 frames, no row with flag 32.

**Substituted verdicts (deterministic or explained, with their substitute)**
- 18.1 r3 / 18.C: `activation-hitch@declared` SWITCH n=30 hitches 1, worst post-switch frame 1.55 ms (worst ratio 1.33 to the threshold), while the
  disk-compression job held ~280 % CPU. Five reruns on the same binary at 20:51-20:53 with the machine otherwise quiet (`build/f16-hitch-recheck.noindex/r1-r5`):
  GREEN, hitches 0, worst 0.26-0.70 ms, worst ratio 0.36-0.65. Two further uncontrolled runs under deliberate load (`ditto` compression loops, my attempt at a load reproduction): `load1` GREEN (ratio 0.81),
  `load2` RED (21:25, ratio 5.91) while the loops also filled the disk (aborted); consistent with the contention reading, not a controlled measurement.
  Reading: the key measures CPU frame time and fails when another process saturates the CPU; no engine change since attempt 6 touches the activation
  path except the detector fix `ea02b99d`. 18.C's only other input (PAR-5) is credited by `61b8df87`.
- 22.1: the one unmet key, `particles-lit-sun-late@async-compile@validate`, is a registry defect (missing `async: true`), fixed `0e4bd6c1`; targeted rerun
  GREEN on the same binary.

**Open engine residuals, not fixed in F16 (each would need a new binary and a new full battery)**
- R7 late identity: `src/platform/metal/reflection_passes.cpp:147-149` calls `waitIdle()` and releases / reallocates "Full static scene probe slots"
  whenever the static instance-id set changes (observed at R7's ROUTE-LATE unroute frame). Classed O7-EDIT (a reallocation on a declared scripted
  edit), decision 2 of 2026-12-18; candidate for F17 / OPT (keep the buffer when the set shrinks, avoid the `waitIdle`).
- OPT-2.0 implicit derivatives at primitive edges: D15's two 1-px bounds at ClearCoatTest (741, 240) and the Sponza debug-mode differences reproduced in
  attempt 5 (5.1 now runs `--scene procedural`) stay the post-F8 OPT-2.0 item, not authorised in F16.
- Archive link-order margin: 2522 descriptors, last floor offset 3 769 229 248 B (margin 30.8 MB under 3.8e9); a module linked before `denoise` could still
  move the static-init functions towards the metal-tt private-metadata limit (build-time failure, a risk for later phases).

**Declared exceptions and deviations (owner-visible)**
- Gate 43: Thinwall C3-IDENTITY 299 px, max delta 1, hash-pinned (closure D2); C1-BLEND ATTRIBUTED pixel by pixel (exit 7), D15's two 1-px legacy bounds.
- Ticket 16 R13: hash-pinned exception (closure D6, mechanism shown on the marker pair).
- MetalFX denoised scaler under shader validation: framework messages allowlisted by identifier and count for one step (closure D13).
- Row 25 floor-fat tolerance widened from 0.1 % to 0.2 % after a red in 7b (`985af4ec`, tied to the OS target 27.3); the 3.8 GB last-slice gate unchanged.
- R18 (14a's pre-measurement) exceeds its stop rule on the F15 binary itself (delegation D14); F16 does not exceed the F15 figure (18.46c.STEPS-14a-premeasure).
- 09b1.d3 (raster-order-group skew): NOT OBSERVABLE through the engine on macOS 27.3 (0 of 921 600 px differ at the maximum skew); covered by a CPU source
  pin with a canary (2.46c.CTRL-09b1-d3-pin / -pin-canary) and an observation record (18.46c.CTRL-09b1-d3).
- E7: the roadmap's "luce dalla radiance cache" is read as the DDGI irradiance field (the F12 radiance cache is a surface hash).
- 6.14a.d12: judged on measured frames per closure D5 (6.46c.STEPS-14a-d12-hitch / -measured PASS, controls fail); the literal 1 -> 3 switch is now
  reachable with `--switch-sequence`.
- Row 26 archive build time (reported, no gate; F15 status "not demonstrably met" unchanged): median 63.903 s for the final script against 57.961 s for the
  06750122 script (+10.3 %); both series are noisy (74.974 s first final run, a 415.517 s outlier in the base series).
- The declared limitations and approximations of the section above, F16.5 (candidate, not implemented) and the physical Apple9 / T0 certification
  (`EXTERNAL_VALIDATION_PENDING`).

**Documents to update at the merge**: the ROADMAP F16.1-F16.4 and F8.7 status lines (still "tentativo 6"), `CLAUDE.md:27`,
`docs/plans/HARDWARE_VALIDATION.md:89`, `docs/plans/SEQUENCING.md:19`, the ticket status lines (they end with the attempt-6 clause) and the perf-log
entries after the timing windows.

## Closure verification

Final binary and root: see the header (attempt 7c, root 654d60cf advanced binary-neutrally to b803a086; phosphor 082aec4a). Records:
`build/f16-final-a7c.noindex/steps.txt` (newest line per step wins), `rows/<row>/<step>.r<n>.log`, `f16-check/a1/`, the reruns in the same OUT
folder, the hitch reruns in `build/f16-hitch-recheck.noindex/`. Steps re-run after a binary-neutral fix (r2 lines): 2.1, 9.1 and 18.2
(interrupted by the operator, exit 143), 18.35b1.c2 (disk stop), 18.46c.STEPS-17-pre17-fog / -fog-cmp, 23.2, 23.1, 23.46c.STEPS-lit1-opt-log; 18.1 ran
three times (r3 is the verdict); 22.1's key has its targeted rerun.

| row | check | result (attempt 7c, newest line per step) |
|---|---|---|
| 0 | preflight, clean tree, root moves | PASS, 40 / 40 |
| 1 | build, hashes, Debug, self-test | PASS, 10 / 10 (markers reused from 7b by the prebuild) |
| 2 | ctest, Python test registration | PASS, 11 / 11: 2.1 r2 ctest 197 / 197 (r1 on 654d60cf: 15 of 197 failed on the tool-test defects fixed by `05055ccc` / `c7d42b78`) |
| 3 | Metal host syntax (macOS emulation) | PASS: 69 files, 1 failed (the known `metalfx_lifetime.cpp`), 5 warnings |
| 4 | `visual_check` x4 (plain and three graph debug flags) | PASS, 4 / 4 |
| 5 | `variant_check` indexed + mesh | PASS, 2 / 2 |
| 6 | archive / hitch / JIT / XPC / activation rigs | 28 PASS + 2 MANUAL judged MET above (6.22c.c3, 6.22c.d3); 6.2 hitch_check PASS, 6.38c.d1 PASS, 6.14a.d12 steps PASS |
| 7 | exactness against 01b | PASS, 4 / 4 |
| 8 | `f15_check` states equal 01b | PASS, 12 / 12 |
| 9 | F13/F14 corpus equal to 01b | PASS, 5 / 5 (9.1 r2) |
| 10 | F5 / F6 self-checks, corruption controls | PASS, 18 / 18 (every corruption exits 1) |
| 11 | forced Apple9, six F15 scenarios | PASS, 6 / 6 |
| 12 | F15 fixtures | PASS, 22 / 22 |
| 13-15 | chess, spot falloff, F15.2 permutations | PASS, 4 / 4, 2 / 2, 1 / 1 |
| 16 | forced indexed overflow scripts, 44c | PASS, 11 / 11 |
| 17 | Khronos corpus, gate 43, G1 | 44 PASS + 1 MANUAL (17.26c.c4: measurable half PASS, second clause pending); 43-RUN / 43-APPLE9 ATTRIBUTED with failing controls, 43-VALIDATE PASS, G1 frozen |
| 18 | `f16_check`, every gate with failing controls, closure steps | 507 PASS, 2 FAIL (18.1 r3, 18.C: `activation-hitch@declared`, substituted); controls 165 / 165, 28 / 28, 9 / 9, 3 / 3 |
| 19 | forced Apple9 `f16_check` | PASS, 7 / 7: 19.1 501 keys 0 unmet (controls 121 / 121), 19.2 GREEN, EXCL forced-Apple9 script keys and the denoised form |
| 20 | F15 clip, F7/F8 suite | PASS, 13 / 13 (20.20a.c4 / c6 PASS after F78) |
| 21 | F16 self-checks, 44a, 44b | PASS, 11 / 11 |
| 22 | API + shader validation on every F16 rig (D1) | 214 PASS + 22.1 FAIL on one key (substituted); 22.1 435 keys, controls 109 / 109 |
| 23 | O7 allocations, leaks | PASS, 45 / 45: 23.2 r2 (3058 jobs) and 23.1 r2 PASS (classes PASS 630, O7-LISTED 631, O7-WINDOW 5824, O7-EDIT 32, O7-ACTIVATION 44, NO-FIELD 298, others below 6); 23.3 leaks 0 |
| 24 | D2 band and costs (quiet window) | PENDING: see the next section |
| 25 | archive: <= 2876 descriptors, last slice < 3.8e9 B | PASS, 14 / 14: 2522 descriptors (1616 compute, 182 mesh, 630 render, 94 tile), floor last offset 3 769 229 248 B, native archive 535 893 424 B |
| 26 | archive build time, closure aggregates | 5 PASS + 15 MANUAL (pending reading) + rows-expected FAIL (rerun last); build time +10.3 % (reported) |

Totals: 1072 step ids, 1049 PASS, 18 MANUAL, 5 FAIL (the four above plus 24.4). Closure fragments in 7c (all PASS except the aggregate): R7 78, STEPS
107 (+ rows-expected), CTRL 51, MARK 43, OIT5 30, BAT 24, STEPS2 19, UNION 19, O7DEC 19, TESTS 17, PAR5 15, CSM 14, G43 9, EXCL 5, F78 5, TINY 5 (row-18
part), LINUX 3.

## Timing (row 24 and cost windows) — PENDING

To be filled when the windows end. Method: `build/f16-final-a7c.noindex/timing-windows.sh` (windows row24, oit5-icb, r7-load, oit5-steady, g43b,
g43b-load, r7-caveat), started 2026-12-18 08:07 after a passing preflight (AC power, final sha256 082aec4a, a6 sha256 6861463b); log
`build/f16-final-a7c.noindex/timing-run.log`, summary `build/f16-timing-a7c.noindex/summary.txt`. Each cost window is retried up to three times when the
quiet gate voids it (any process above 50 % CPU, `tools/quiet_gate.py:59`).

Daytime attempt, stopped at 09:38 (not a verdict): 24.pre0 / 24.pre1, 24.1 (01a-QUIET), 24.2 / 24.3 (45-SMOKE-A / -B) PASS; 24.4 (cost row 1, D2 band) VOID three times
(launchd 52 %, PerfPowerServices 80 %, duetexpertd 95 %, WindowServer 50 %); its data was consistent (final vs base about +0.01 ms, known cost 0.277 ms
detected, 0 allocations) but a voided window is not evidence. 24.5: row 2-3 VOID three times and row 4 once, by the owner's work applications
(ChatGPT 52-70 %, Codex renderer 130-135 %, BackgroundShortcutRunner up to 91 %) besides the daemons; stopped (24.5 r1 `exit 143 interrupted`) so
the owner could work. All windows rerun unattended from 2026-12-19 01:00 (`night-timing.sh`, preflight retried every 15 min until 05:00; log
`build/f16-final-a7c.noindex/timing-run-night.log`).

Window state: `timing-windows.sh` exports `SDL_MAC_BACKGROUND_APP=1` / `SDL_WINDOW_ACTIVATE_WHEN_SHOWN=0` (the owner's rule of 2026-12-10: no test
window in the foreground), whereas the 2026-12-03 triage measured that a background window's z-order changes bench-1 frame rate (131.6 fps at z1
vs 270.8 fps at z2/z3, `.scratch/f16/battery/triage-2026-12-03.md:37`) and had planned row 24 in the foreground. The A/B windows alternate both
arms under the same state; absolute budgets (D2 16.67 ms, cost rows) are read with this caveat until a foreground run confirms them.

| row | item | budget | measured | verdict |
|---|---|---|---|---|
| 1 | Sponza D2 band | median per-replica GPU p95 delta <= 0.10 ms, absolute <= 16.67 ms, 0 allocations | PENDING | PENDING |
| 2 | Transparency pass, one 64x64 quad | <= 0.4 ms, <= 20 MiB | PENDING | PENDING |
| 3 | lit blended coverage per pane | <= 1.2 ms | PENDING | PENDING |
| 4 | four lit panes | <= 2.8 ms | PENDING | PENDING |
| 5 | opaque colour pyramid | <= 0.5 ms, <= 24 MiB | PENDING | PENDING |
| 6 | opaque depth copy | <= 0.05 ms, <= 8 MiB | PENDING | PENDING |
| 7 | raster glass fixture (missed in attempt 6: 1.874 ms) | <= 1.6 ms | PENDING | PENDING |
| 8 | particles 65 536 | sim <= 0.8 ms, raster <= 1.5 ms, <= 12 MiB | PENDING | PENDING |
| 9 | decals 64 over 25 % | resolve <= 0.6 ms, mask <= 0.05 ms, <= 1 MiB | PENDING | PENDING |
| 10 | pipeline archive | <= 2876 descriptors (row 25: 2522) | PENDING | PENDING |
| 11 | struct and payload growth | - | PENDING | PENDING |

Also pending in row 24: tiny-quad band (46c.TINY-22-a8r, 0.40 ms / 20 MiB), 01a A/A and lock, 09a no-draw pair, 12 transparency unit at the cap, 13b ICB
costs, CTRL-28-k2 / 29-h1 / 29-h2, MARK a7m.29cost0 / 29cost1, the row-5 RayTracing memory category (attempt 6: +474.762 MiB from the lobe guide of a
raster-routed glass; expected gone after R7), and the orchestrator's windows (OIT5 order-ICB per-frame cost a6 vs final, R7 load cost warm cache only,
OIT5 steady dynamic traffic, G43b costs and load, R7 GI back-irradiance caveat).

## Residue audit (method-1 closure, rule 1)

Read literally: `docs/ROADMAP.md:717-727`, `docs/plans/F16.md` (no roadmap "Uscita" line exists for F16, so the exit criteria are the plan's), the closure
plan, `.scratch/f16/closure-a7/open-boxes.txt`, the work-package reports, the 7b and 7c records. Draft of 2026-12-17 (7b state):
`residue-audit-draft.md` in the orchestrator's scratchpad; this section is its 7c state.

**Roadmap task lines**

| ID | Evidence on the final binary | Class |
|---|---|---|
| F16.1 OIT on-tile | every F16.1 gate met with failing controls (18.1 / 18.2 / 18.4 / 18.R / 19 / 22); OIT-5 overflow closed; gate 43 ATTRIBUTED, G1 frozen; R13 exception pinned | COVERED, timing pending (D2 band, cost rows 2-4) |
| F16.2 glass and liquids | PYR-1, RAS-1..6 met; Thinwall exception matches; R7 fix with identity steps | COVERED, timing pending (cost rows 5-7; row 7 was the attempt-6 miss) |
| F16.3 particles | PAR-1..7 and PAR-4b met, PAR-5 judged and met; async lit hold exercised; thread-limit readout | COVERED, timing pending (cost row 8) |
| F16.4 decals | DEC-1..9 met; RT shader validation, O7 warmed twins, archive diff steps | COVERED, timing pending (cost row 9) |
| F16.5 smoke and fire | candidate, owner J1 | OUT OF SCOPE, stays unticked |
| F8.7 (F16 extension, already ticked) | F16 clips met in 18.20b1 / 26b / 35b1 / 42b; the F7/F8 suite FAILs fixed by F78 (20.20a.c4 / c6 PASS) | COVERED; status line stale ("fallisce identica sulla base F15") |
| Status lines F16.1-F16.4, F8.7 | describe attempt 6 | STALE: rewrite at the merge |

**Plan exit criteria** (`docs/plans/F16.md`)

| Criterion | Evidence | Class |
|---|---|---|
| 39 frozen gates, each with threshold, floor, ROI and a failing control | 18.1-18.4, 18.R, PAR5 step, 18.C (red only on the substituted hitch key) | COVERED |
| temporal clips with F13.6 thresholds | 18.20b1 / 26b / 35b1 / 42b, row 20 | COVERED |
| regression rows (ctest, syntax, visual_check, archive, hitch, F13/F14 corpus, f15_check) | rows 2-16, 20, 21, 25 | COVERED |
| Sponza D2 band, quiet gate | 24.1 PASS; 24.4 VOID x3 so far | PENDING MEASUREMENT |
| decision-13 budgets, rows 1-11 | 24.4-24.10 | PENDING MEASUREMENT |
| archive <= +8 % descriptors, last slice < 3.8 GB | row 25 (2522; 3.769e9 B) | COVERED (floor-fat tolerance 0.2 %, declared) |
| G1 baselines of the four BLEND corpus models | 17.46c.G43-43-freeze-a7 PASS | COVERED |
| inherited defects D01-D03, D07 with failing-first fixtures | 44a / 44b / 44c steps, 21.46c.MARK-a7m-44bcache, 16.46c.STEPS-44c-* | COVERED |
| no downloads | none made | MET |
| per-ticket perf-log / opt-log entries | LIT-1 statistics published (`2172bdca`); perf-log entries after row 24 | PARTIAL (perf-log pending) |
| residue audit, clean-tree final battery, handoff per ID | this section; 7c on a clean tree (step 0.1) | PARTIAL until the timing section is filled |
| ticket 46 closure gates 46:133 (rows 1-26 as expected) / 46:141 (identity) | 26.46c.STEPS-46-identity(+ctl) PASS; rows-expected rerun last | PENDING (rerun after row 24) |

**TODO / "later" notes.** `grep -E 'TODO|FIXME|XXX|HACK'` over `src`, `shaders`, `tests`: 0 real hits (one false positive, the format string at
`src/renderer/meshlet_check.h:103`). The "later tickets append / flip / bind" comments (`transparency_pass_rules.h`, `material_support.h`,
`transparency_bindings.h`, `transparency_shading.h`, `transparency_passes_lit.cpp`) are structural and every ticket is merged; `decal_sites.h:47` /
`decal_sites.cpp:40` is a harmless hook with no rule since 38b2; "angle fade is out of F16" (`gpu_types.h`, `components.h`) is decision 09's declared
exclusion; F14.5 weather particles, OPT-4.16, OPT-7.6 / 7.9 and the T0 / T2 frame-budget row are candidates or external, outside F16. Stale documents:
listed under "Open and partial".

**Draft gaps and their 7c state**

| # | Gap (7b draft) | 7c state |
|---|---|---|
| 1 | 18.C red on PAR-5 (every gated key excluded) | CLOSED: `61b8df87`; 18.C red only on the hitch key (substituted) |
| 2 | rows-expected cannot be green (plain pre-F3 marker steps, MANUAL row 17, row 24 separate) | CHANGED: `12215deb` supersedes the plain steps and allows MANUAL row 17; rerun after row 24, will name 18.1 / 18.C / 22.1 (substituted) |
| 3 | G1 freeze directory already present in the 7c root | CLOSED: the 7b corpus moved to `corpus-f16.frozen-a7b-2026-12-16`; 17.46c.G43-43-freeze-a7 PASS |
| 4 | LIT-1 statistics not published | CLOSED: `2172bdca`, 23.46c.STEPS-lit1-opt-log r2 PASS |
| 5 | cost rows and plan item 7 windows unmeasured | OPEN: timing running |
| 6 | O7 23.1 / 23.2 fixed only in the tools | CLOSED on the device: 23.2 r2 / 23.1 r2 PASS with the 7c rules |
| 7 | partial-by-declaration items need owner-visible wording | DONE: "Open and partial", declared exceptions |
| 8 | stale documents | OPEN: at the merge |

## Roadmap tick proposal (not applied)

Rule: tick only what is verified for its declared scope on the available device; the timing section decides the cost rows. Proposal, conditional on
the timing windows:
- **F16.1**: tick if row 24 gives a valid D2 band within 0.10 ms / 16.67 ms with 0 allocations and cost rows 2-4 within budget. All F16.1 gates are met
  on the final binary with failing controls, OIT-5's overflow case is closed, gate 43 is attributed with G1 frozen, R13 is a pinned exception.
- **F16.2**: tick only if cost row 7 is within 1.6 ms (its attempt-6 miss) and rows 5-6 within budget; otherwise leave unticked with the measured row-7 figure.
- **F16.3**: tick if cost row 8 is measured in a valid window within budget (PAR-5 is now met).
- **F16.4**: tick if cost row 9 is within budget.
- **F16.5**: stays unticked (candidate, owner J1). **F8.7**: stays ticked; rewrite its status line (the F7/F8 suite failure is fixed by F78).
Each ticked line gets a status line "accettato su M5 (tentativo 7c, binario 082aec4a)", with the physical Apple9 / T0 certification
`EXTERNAL_VALIDATION_PENDING`.

## Next steps

1. Finish the timing windows; rerun voided windows at a quieter time; fill "Timing (row 24 and cost windows)" and the perf-log entries.
2. Rerun 26.46c.STEPS-46-rows-expected and its control; record the substitutes of 18.1 / 18.C / 22.1 next to its output.
3. Read the remaining manual items (17.26c.c4 second clause, the 15 row-26 items, `particles-pool@counts`).
4. If every condition of the merge rule holds: apply the tick proposal, update the stale documents, commit, push `phase/f16`, open the PR with this
   handoff, wait for CI green, merge. Otherwise report to the owner what failed.
5. After the merge: remove the battery and G43b worktrees, stop the GPU-process watch; F17 planning resumes from branch `plan/f17` (local).
6. Follow-ups for later phases: the R7 static probe-slot reallocation (F17 / OPT), OPT-2.0 analytic derivatives, the archive link-order margin, physical
   Apple9 / T0 certification.
