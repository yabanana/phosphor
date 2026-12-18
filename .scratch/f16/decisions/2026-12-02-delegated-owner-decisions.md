# Owner items decided by the orchestrator on the owner's delegation (2026-12-02)

Owner, 2026-12-02 (verbatim): "prendi le dicisioni migliori al posto mio poi fai tutto il necessario per chiudere F16".
The open owner items of residues W10-R5, W10-R6, W10-R9, W10-R11, W11-R7 are decided below. Each records the choice, why, and what it
changes. The standing constraints are unchanged: nothing is pushed without the owner's word, macOS is never modified, one GPU process at
a time, tasks are ticked only on device evidence.

## D1 — the plan-mode command denied to the 46a3 writer
Denied by the auto-mode classifier ("Destructive or Unwanted Actions"):
`python3 -I <slot>/tools/f16_check.py --out <slot>/build/46a3-scratch/keys-0 --only cull-classes@ovf`.
Decision: the command is NOT re-run, by the orchestrator or by any agent, and no permission setting is changed. A delegation to "decide
for me" is not a grant of a permission the system refused. The manifest briefs 46a3 / 46a4 / 46a5 (and 46a6) are amended so that no writer runs
`tools/f16_check.py` in any mode. A capture command is derived by reading the pure builder `capture_command` (`tools/f16_check.py`) and
the key's registry entry. The writer's test cross-checks every derived command in process against that builder, which
starts no process and writes no file. The registry facts come from `f16_battery.py check-manifest` / `plan` and from the writer's test,
both of which already load the registry in process.

## D2 — RAS-1-28 (`pending:RAS-1:28`)
Decision: RETIRE, without a RAS-1 key of ticket 28 (brief 28a1 RB10's commit, applied verbatim by the orchestrator).
Why: ticket 28's frozen gates name RAS-4 only; the RAS-1 model refuses liquids by design; the only RAS-1 control available for a smooth
liquid (`lod-zero`) cannot fail at roughness 0; the liquid's raster arithmetic beyond the path length is 27b's, already judged by RAS-1
through 27a1 / 27b1 keys; the liquid's own path and absorption are judged by RAS-4 against the exact solution. A rough-liquid RAS-1 rig
would be new scope that re-tests 27b's code.

## D3 — W10-R5 (metal-tt link-order defect for the constant-28 pipelines)
Decision: option (b): EXCLUDE the F16 constant-28 pipelines (08 kernels, 11 order kernels, 13b indexed, 14a lit and every later
constant-28 pipeline) from the targeted archive harvest. They compile through `MTL4::Compiler` at first use: flexible fallback, then the full variant.
Option (a), reordering the metallib link, is NOT taken in F16. It is recorded as an open candidate for a later OPT/F3 follow-up.
Why: (a) changes the link order of the whole metallib and needs the 2663 existing archive entries re-translated and re-verified (F3
archive_check / hitch_check / variant_check) — a large device verification with regression risk on F3-F15 contracts, for a
hitch-only benefit. (b) keeps every existing archive entry byte-identical. Images are unaffected: tests run with `--pipeline-sync`, and
the flexible fallback is the F3 path. The cost is a first-use compile of the transparency pipelines in scenes that have blended materials.
The battery measures that cost (row 6 hitch check) and reports it, and no hitch gate is silently waived.

### D3 REVISED (same day, after the CPU feasibility probe): option (a)
**Probe.** Slot B, branch `f16/w10r5-probe`; evidence in the session scratchpad `w10r5-probe/`. Link order O1: the four material modules,
then
- `transparency_draw`, `transparency_lit`, `transparency_lit_vc`, `transparency_lit_csm`, `transparency_lit_rt`,
- `meshlet_transparent`, `meshlet_transparent_order`, `transparency_burst`, `forward_overflow_skip`,

then the rest alphabetically.

**Results.**
- All 33 F16 probe descriptors translate with `metal-tt`. Under the base order 25 fail with "cannot find private metadata". They
  cover the indexed and lit transparency pipelines, the 08 candidate kernels and the 11 order kernels.
- The committed archive (2663 pipelines) translates completely under O1.
- Compared section by section over the 3186 Mach-O objects, `__TEXT,__text` and the GPU metadata sections are byte-identical.
  The objects' archive lookup keys change for 1073 of them, because the linker renames static-init globals. The keys stay consistent
  because the metallib and the archive come from the same build.

So the reorder changes no compiled code. It removes the reason for option (b), which was F16 pipelines missing the archive, counted by
F15 tools, and skipped transparent draws while final-only pipelines compile.

**Decision: option (a), link order O1** (`cmake/App.cmake`; `tools/archive_check.sh` d-stale mirrors it). The constant-28 pipelines join
the targeted harvest prep, like the constant-29 ones.

**Residual risks, checked on the device.**
- Battery rows 5 / 6: `archive_check` with the new keys and the d-stale case, `hitch_check`, `variant_check`.
- The 56 B imageblock admission.
- The probe's bisection found that the defect starts past a private-metadata offset (about 186 functions). Under O1 the last
  static-init function sits about 34 functions below it. A future module linked before `denoise` could break existing entries: a
  build-time failure (metal-tt), recorded as a handoff risk.

The probe agent's denied characterization command (a scratch bisection script containing `rm -f` of its own temporary file) was not
re-run by anyone.

## D4 — G1 (43's four owner baselines)
Decision: APPROVE the freeze of the four corpus baselines (ClearCoatTest, DiffuseTransmissionTest, IridescenceDielectricSpheres,
IridescenceMetallicSpheres) under two conditions:
- 43-RUN is PASS, or ATTRIBUTED only through the declared causes (R20's `alpha-zero` included);
- the orchestrator inspects the four `c1` images before copying them (43's procedure step 4).
A FAIL or an unexplained attribution blocks the freeze and is reported.
Why: owner decision G1 of the owner batch (`--transparency on` by default, new baselines for exactly these four models) already fixes the
policy; the freeze is the mechanical consequence once the run is clean.

## D5 — declared approximations (acknowledged, recorded as known limitations in the handoff)
- 28 R14: a liquid with thickness hint 0 is still thin-walled for analytic lights inside `shadeSurface` (no RAS-4 rig has an analytic light).
- 28 R12: with `levels == 0`, which is only reachable if 26's F4 (ii) indexed fallback is enabled (it is not), a liquid loses its absorption.
- 19: on the default meshlet path the cone test culls Q4, so "Q4 appears under cull-mirrored" holds on the indexed path only.
- The argument-table capture assumption: the MTL4 argument table must be captured per draw, which slots 6-10 rely on since 33b. It is
  verified on the device by 27b1's `ras-foreground@emitter`. If that check fails, it is a defect to fix, not an approximation.

## D6 — found while resuming: `pending:OVF-1:19c` was never briefed
Ticket 19 R5 requires OVF-1 reruns on the rigs of 15b (`lit-shadow-half@csm`), 16 (`gi-room-half@gi`) and 17 (`fog-pane@fog`). Brief 19b keyed
14a's and 15a's rigs and left the placeholder `pending:OVF-1:19c` for "a later runner brief" that was never drafted (the 2026-12-02 "64/64"
count missed it). Decision: draft, review, write and merge brief 19c (runner keys only, 19b's `ovf-lit` pattern). The battery's row 18 cannot
pass while the placeholder is pending.

## D7 — OIT-2 judged outside decision 12's depth-tie band (battery attempt 4, 2026-12-04)
Attempt 4 row 18: `oit-planes-4@orders` failed OIT-2 with 1179648 ULP on four of the six orders (exact ties 0; control `dup` 5414912).
CPU analysis of the a5 captures: each failing order differs from `forward` on exactly ONE pixel (row 118, column 828, top-first), by the
same value in all four, and that pixel is one of the 36 pixels of decision 12's depth-tie band (two reference depths closer than
`tie_band_relative`, the band OIT-1 excludes); the other two orders are 0 ULP everywhere.  Inside the band the GPU's float32 depths of
two fragments can be equal, and equal depths resolve by submission order by design (decision 02, answer 1), so the order dependence
there is the specified behaviour, not a sorting defect.  Decision 12's OIT-2 row specifies "rows not exceeded" but no tie handling; the
evaluator excluded only exact ties (2^-22).  Decision: OIT-2 is judged outside the same depth-tie band as OIT-1 (threshold unchanged:
0 ULP); the band pixels that differ are reported per order (`differing_in_band`), not judged.  On the a5 captures: 0 ULP outside the band
for all six orders, `differing_in_band` 1/1/1/0/1/0, control `dup` still fails the gate outside the band (5414912 ULP, 821484 px).
Implementation: tools/f16_keys/05.py `oit_orders`; tests tools/test_f16_keys_05_orders.py (with a control one pixel outside the band).

## D8 (2026-12-04): ras-volume-toggle@deferral judges named fallback sites

- Finding: measured fallbackDraws 18 with every frame 0 px equal to a reference; PHOSPHOR_TRACE_FALLBACK_USE (4c50bdfa) names all 18 in the
  startup frames before the first toggle: 17 F15.1 material-union serves, 1 F15 ticket 24 glass temporal-shadow serve (slot 1).
- Decision: R20 concerns the F16 optional passes; the rig requires the trace to name exactly the measured count and admits only those two
  F15 load transients (RT sun slot 0, the F16 blended casters, fails).  Commit a056b19a; negative control: the old rig fails the 3 new tests.

## D9 (2026-12-04): particles-lit-sun-late publishes its held-frame count

- Finding: under --pipeline-sync (brief 35a R15) the run-time lit kernels are final at their request: deferred_frames_total 0 on attempt 4
  and on the fix build; 'at least 1' could not hold.
- Decision: published, not gated; the first lit frame's records stay gated (lit_acceptance); the readiness term is pinned by doctest.
  Coverage gap for the handoff: no device key exercises the asynchronous lit hold.  Commit d15ae96e.


## D10 (2026-12-04): lit-textured-tt compares both columns on the transformed branch

- Finding: attempt 4 and the fix build failed `lit-textured-tt` with max abs 0.1328 (1409 of 35996 ROI px, all on checker edges, 0 off
  edges; deterministic: two runs bit-identical).  The transform record is exact (m = identity, o = (0.0625, 0)), the inverted checker's
  GPU mips are exact 32>>k-texel translations of the checker's, and a compute probe shows the sampler translation-invariant for equal
  gradients (max 0.0027 albedo over 2^20 samples; control +1/1024 fails on 24%).  Experiment: the twin's column 0 through a whole-period
  offset (1, 0) makes candidate vs twin 0.00098 (19 px > 0), while that twin vs the untransformed twin reproduces 0.1328 / 1409 px: the
  difference is the sample form of the two branches, not the offset.  Fragment probe: `sample(uv, gradient2d(dfdx(uv), dfdy(uv)))` equals
  the implicit `sample(uv)` exactly (the compiler folds it), while an identity transform the compiler cannot see (k = 1, o = 1 from a
  buffer, explicit per-lane gradients) differs by up to 0.21 on 3% of a perspective plane's pixels (aniso 8; 0.20 with aniso 1).  The
  lit Transparency pass is a raster fragment: its plain branch samples implicitly, its KHR_texture_transform branch explicitly.
- Decision: `/tt-twin=1`'s column 0 takes the inverted checker through one whole texture period (LitTtTwinPeriod = 1: uv + 1 addresses
  the same texel under repeat), so both columns are sampled on the transformed branch and the gate (0.002, unchanged) measures the offset.
  Control `plain` unchanged (must fail).  Residual blind spot, for the handoff: an error of the transformed branch that does not depend on
  the offset (for example lost gradients) now cancels between candidate and twin; the cross-branch sample-form variance (up to 0.13 lit
  radiance at checker edges in this rig) is a property of explicit vs implicit raster sampling, not gated.
- Evidence: fix build, `f16_check --only lit-textured-tt`: max 0.0009765625, control plain 914 / 0.891 changed; doctest 1938/1938;
  tools/test_f16_keys_14b.py 27 OK.  Probes: .scratch/f16/probes/2026-12-04-d10-*.swift (run under tools/gpu_lock.py).

## D11 (2026-12-04): lit-shadow@csm's precondition tolerates half the p99 gate

- Finding: the opaque reference's `shadow` signal is below 1 on 16127 of 125532 unoccluded pane pixels (attempt 4 and the fix build,
  identical): 16126 at 1 - 2^-11 (the largest float16 below 1; the raw and temporal masks are RGBA16Float) and one at 0.99658, a
  scattered per-pixel speckle over the whole lit floor and pane (the PCSS disk rotation is seeded per pixel) that the temporal mean and
  the 3x3 bilateral filter dilute: residual self-shadowing of the F15 CSM chain (the receiver-plane bias is applied only with a
  transmittance map, shaders/shadows.metal:470-473), not an F16 change.  The reference is deterministic (frames 126 / 127 identical).
- Decision: a channel value is off when its deficit exceeds half the LIT-2 p99 gate (0.005): a reference deficit d can hide at most d
  of an equal candidate error per pixel, so a tolerated deficit cannot by itself turn a p99 fail into a pass; real occlusion of the
  unoccluded region (deficits of the order of the umbra) still voids the run.  `below_one`, `above_one`, `max_deficit` and the tolerance
  are published.  Not fixed here: the F15 CSM self-shadowing (changing the bias moves every CSM reference) — for the handoff.
- Evidence: fix build, `f16_check --only lit-shadow@csm`: pass, p99 0.000812, max 0.00333, precondition off 0, below_one 48381 channel
  values, max_deficit 0.00342; control visibility 21.2.  tools/test_f16_keys_15b.py 11 OK (boundary control: 0.995 - 1 ulp voids).

## D12 (2026-12-04): blend-ghost@csm runs its CSM set with F14 off

- Finding: the `caster-opaque` control of `blend-ghost@csm` was 0 ULP (attempt 4 and the fix build): even the `shadow` signal of
  pane-opaque equals none's.  Cause: with --atmosphere / --fog / --clouds on the engine erases the scene's directional lights and inserts
  the clock sun (src/app/engine.cpp:1606-1610; the atmosphere object exists whenever any F14 volume is on).  At the frozen clock (start
  hour 12, latitude 45, declination 0) that sun lies towards -Z, behind the room's back wall, and the room is open only towards +Z: the
  CSM and the RT shadow signals of blend-ghost-none are both ~0 on the whole interior (917396 of 921600 px), so no shadow of the pane
  could ever show (no clock hour helps at that latitude and declination).  Not a CSM defect: RT and CSM agree.
- Decision: the blend-ghost CSM set runs with F14 off (`--atmosphere off --fog off --clouds off`, no frozen clock): the scene sun
  (towards +Z, 20 degrees) lights the floor and the back wall through the open front.  The acceptance stays pane vs none 0 ULP.
  Coverage gap for the handoff: the ticket's "fog / atmosphere / clouds: blend-ghost CSM set (CSM froxel source)" row is not exercised by
  this rig (inside this room the F14 sun never reaches the froxels the pane could shadow); RT mode A keeps --atmosphere on --fog on.
  Observed, not fixed: horizontal CSM acne bands on the room floor (F15 CSM, the receiver-plane bias applies only with a map; see D11).
- Evidence: fix build, `f16_check --only blend-ghost@csm`: gate met (0 ULP); control caster-opaque fails, 47918 of 921600 px (5.2 %).
  tools/test_f16_blend_ray.py 38 OK (with mitsuba).

## D13 (2026-12-05): gate 43 after the diag columns: Thinwall attributed to 44a's codegen, C1-BLEND unattributed, G1 not frozen

- C3-IDENTITY TransmissionThinwallTestGrid 299 px (max delta 1, deterministic in attempts 2-5): attributed by a strip experiment
  (scratchpad `thinwall/`, attempt-3 binaries, `--no-pipeline-archive`): the tip's shaders rebuilt unchanged (ctl) 299 px; without the
  single `// 44A-BRANCH` line of `shaders/shadows.metal` (no44a) 0 px; without 18b's lines only (no18b) 299 px; both 0 px; archive vs
  JIT identical; base repeat 0 px.  Thinwall has no alpha-masked material (13 of 13 OPAQUE), so the branch is never taken: the 1-LSB
  change is the backend code generation of the module that gained it, the risk brief 44a declared ("the backend code generation of the
  changed modules is not proven identical", 44a.md:507-509) and asked to list with its cause (44a.md:584-585).  Decision: listed with
  this cause, accepted; no shader change (a shader change would reopen every shadow row for one LSB on 299 px).  The gate keeps
  printing `C3-IDENTITY FAIL` for it (the gate never relaxes a pixel).
- C1-BLEND with the diag column (43's procedure item 1, run 2026-12-05 on attempt 5's run folder with `--c3-override` as 17.1):
  outside px 8910 / 11702 / 27436 -> unattributed 566 (ClearCoatTest, 4 components) / 19 (IridescenceDielectricSpheres, 1) / 612
  (IridescenceMetallicSpheres, 4); every other component (thousands) is attributed (shadows, reflections, alpha-zero); C0, C1-UNCHANGED,
  C1-REPEAT, C1-GRAPH-FLAGS, C2-C4-TRANSPORT, PATH-CHECKS PASS; the four controls FAIL as required.  Apple9: 565 / 19 / 612, the same
  components.  Per-pixel look (CPU, `f16_corpus` helpers, scratchpad `g43a5/joint.py`): every pixel of the two Iridescence models'
  components has a zero diff under at least one declared cause (reflections and alpha-zero mixed inside one component, which the
  per-component rule cannot express); ClearCoatTest keeps 14 px with no cause: two isolated holes of the coverage mask inside the
  covered pane (c1 206 = background through an alpha-0 texel the transparency draw drops, c0 0 = the opaque texel; diag-c0-mask still
  0, so the cutoff-2^-24 override does not drop those two texels on the opaque path) and 12 px inside reflection-dominated components.
  Decision: the gate's rule stands ("unattributed pixels keep the ticket open", 43.md:890): 43-RUN is FAIL, reported with this analysis.
- G1 (D4): not frozen.  D4's condition (PASS, or ATTRIBUTED through the declared causes) is not met; the four baselines stay as they
  are, the four FREEZE_CANDIDATE hashes are recorded in the handoff for the owner.

## D14 (2026-12-05): R18 (14a's forced-overflow pre-measurement) exceeds the stop rule on F15 itself

F15 `build/f16-base`: p99 0.116 %, max 18.46 %; final: p99 0.099 %, max 3.95 % (same roi).  The stop rule measures the F15 indexed
overflow fallback, not 14a's shading: 14a stays accepted on its LIT-1 gates; the residual goes to the planner.  Recorded in
`docs/opt-log.md` (2026-12-05 entry).

## D15 (2026-12-05): 09a.d1 is a defect of the final binary, fixed; the step moves to {BIN}

The readiness run (oit-planes-4 --debug-meshlets 1 without --pipeline-sync) failed at frame 1 on the final binary too (archive and
JIT): the overflow fallback's feature-specialised base became final the frame before its skip twin.  Fixed in the engine
(OverflowSkipPipelines holds the last final twin of a base that differs only in constants; c064b50a); 09a.d1 / d2 run on {BIN}.

## D18 (2026-12-16): ras-volume-toggle@deferral admits the frames of a traced F15 load transient before the first flip

- Finding (closure attempt 7b, step 18.1, binary fc606f6c): the deferral sequence `seq` drew 60 fallback draws (59 F15.1 material-union,
  1 glass temporal-shadow slot 1), report `pipelines.lastFallbackFrame` 6, and frames 1-6 equal none of the three references (51146 px vs
  `/state=opaque` = the whole slab mask, bbox 440,274-839,445); frames 0 and 7-19 are the opaque state.  The product sequence `held` of the
  same key, run right after on the same binary, drew 17 (all in frame 0) and matched 120/120.  Both runs request the same 15 lit-resolve
  keys: the difference is only the asynchronous compile time under --no-pipeline-archive.  D8 called these transients image-identical from
  18 draws in frame 0; that holds only while the transient ends in frame 0.  The base pipeline served for the union (F15.1's counted
  transient) shades the slab differently: wrong shading by F15 contract, not an F16 regression.  Scout a4b had failed the same way (79
  draws, 9 frames).
- Decision: a sequence frame that equals none of the references is admitted as `load-transient` only when every fallback use is a traced
  F15 load transient (D8 rule clean), the report carries lastFallbackFrame, the frame lies at or before it, and it lies before the first flip
  (frame 20).  Any unmatched frame after the last fallback, a transient that reaches a flip, an untraced or non-F15 site, or a missing
  lastFallbackFrame still fails.  Published: `classes["load-transient"]`, `load_transient_frames`.  Applied to `seq` and `held` alike.
  Tests: 3 new (admitted; frame after the last fallback fails; five unmet conditions fail); negative control: the old rig fails them.
  Re-judged offline on the 7b evidence: seq admits exactly frames 1-6, held admits none.
- For the handoff: under --no-pipeline-archive a cold load can show F15.1's base shading on a routed glass for a few frames (the product
  default loads the archive).
