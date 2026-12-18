# F16 plan — adversarial review, round 1, lane decals and closure (2026-11-19)
Base: commit 853a46af (branch phase/f16, clean). Read-only review: nothing built, run or committed.
Scope: tickets 36, 37, 38a, 38b, 38c, 39, 40, 41, 42, 43, 44, 45, 46; spec.md; decisions 00, 04, 09, 10, 11, 12, 13; audit.md; 00-index.md;
foundation tickets 01–05 as context. Every claim below was checked against the code at this commit.

## Blockers

### B1. The "legacy" / "unlit" modes of the decal rigs cannot produce the signals their gates read (DEC-1, DEC-2, DEC-3, DEC-4, DEC-5, DEC-6)
Problem. Most decal gates are specified in a mode called `-legacy` = `--rt off --shadows off --lighting legacy --gi off --reflections off
--ao off` (38b fixture; "Mode: legacy" for `decal-footprint`; 39 "legacy lighting"; 40 "DEC-4 on guides with `--rt off`"; 41 "legacy
lighting"; 38c `decal-footprint` "runs legacy"). In that mode:
- No lighting module exists. The lighting flag of `VisibilityRenderer` is the OR of shadows / lighting / gi / reflections / ao / denoise /
  atmosphere / fog / clouds (`src/app/engine.cpp:269-272`), `ShadowPasses` and `DirectLightingPasses` are created only under similar ORs
  (`src/app/engine.cpp:363-366`). With every flag off, the resolve is `visibility_resolve`, the same kernel as `-unlit`
  (`src/platform/metal/visibility_renderer.cpp:61,227`): `-legacy` and `-unlit` are one configuration, and decision 12's "legacy" DEC-1
  mode (a lit legacy resolve) is never exercised.
- There is no `GPUDISurface`, hence no `guide-*` capture: 38a itself refuses ids 13–16 without a lighting producer, and the guides kernel
  lives in `DirectLightingPasses` (`src/platform/metal/direct_lighting_passes.cpp:75-79,256`). DEC-2 ("albedo guide inside the footprint"),
  DEC-3 ("guides ... every mode"), DEC-4 (`guide-normal`), DEC-5 (`guide-albedo`), 40 E2 (`guide-emission`), 41 DEC-2/DEC-3 and 38c DEC-6
  (guides of `decal-footprint`) are unevaluable as written.
- 39's reference input `--capture-linear-signal shadow-position` is refused: "Receiver guide capture requires a lighting producer"
  (`src/core/launch_options.cpp:1408`).
- Worse, the stage of 38b declares "environment 0.5". Ticket 04 keeps the environment rule for the new bench class (04: "apply unchanged"),
  and that rule refuses any `--material-scenario` with `--reflections off --lighting-denoise off` and an environment > 0
  (`src/core/launch_options.cpp:1391`). So `-unlit` and `-legacy` are refused at launch, which also kills DEC-1 unlit, DEC-3's HDR identity,
  40 E1 (`decal-emission-legacy`) and the MetalFX temporal variant (unlit path).
- 38a's own validation rule ("ids 13–16 need a lighting flag") is weaker than the module rule: `--shadows csm` alone is a lighting flag but
  creates no `DirectLightingPasses` (`src/app/engine.cpp:365`), so the capture would bind a null module.
Fix. Define two modes in 38b and use them everywhere in 38b–41: (a) a guide mode that creates `DirectLightingPasses` without spatial
reuse or secondary hits, e.g. the 38a fixture flags `--rt off --shadows off --lighting legacy --gi off --reflections off --ao off
--lighting-denoise custom` (verify that the composite is pixel-local, then re-argue DEC-3's HDR identity in this mode, or keep HDR identity
only for (b)); (b) an image mode for unlit / MetalFX temporal with the rig's environment set to 0 (or `--legacy-environment`). Make 38a's
validation follow `src/app/engine.cpp:365`. Re-derive DEC-1 "legacy" as a lit legacy resolve (`--shadows csm --rt off --lighting legacy`).

### B2. Inherited defect D07 is in the owner's scope (J2) and the index, but no ticket implements it
Problem. Owner item J2 (`decisions/00-owner-batch.md:130-136`) puts D07 in F16 "with a fixture that fails first, in separate commits"; the
audit assigns it to ticket 44 (`audit.md:84`); the index lists "44 Inherited defects D01–D03, D07 (44b D02/D03/D07)" (`00-index.md:84`).
Ticket 44 never mentions D07: its title is "D01–D03", its 44b is "declarations and comments ... an hour", and its status line still says
J2 is unanswered (`44-inherited-defects.md:1-6`). The defect is real: `forward_surface_lit_fs` passes `float3(0), 0.0f` as environment and
sun angular radius (`shaders/forward_surface.inc:190`) where the resolve passes the declared values (`shaders/visibility_resolve.metal:285`,
set at `src/app/engine.cpp:1835`). Consequences inside the lane: 38c's HDR acceptance "mean |overflow − meshlet| <= 2e-3 over the frame"
on the lit rig `decal-equals-material-restir` compares exactly the two diverging paths, so it can fail for a reason unrelated to decals;
13/14 (lit blended overflow) inherit the same divergence.
Fix. Add D07 to 44 as its own sub-ticket (44c: fixture = forced-overflow vs meshlet HDR on a lit rig with a declared environment and a
non-zero sun angular radius, failing first; fix `forward_surface.inc:186-190`; list which existing images change), update 44's status
(J2 answered), and make 38c (and 13/14 for their lit overflow rigs) depend on it or restrict their HDR comparison until it lands.

### B3. The D2 band of record is specified with 3 replicas; the owner fixed 5 (H1)
Problem. Owner H1: "paired rotation of 5 replicas ... median of the per-replica GPU p95 deltas <= 0.10 ms" (`00-owner-batch.md:112-115`);
the spec repeats "5-replica paired rotation" (`spec.md:493-497`). The band tool is built for 3 (`01-...md:45-46,66`: "band value = median of
the three deltas"), ticket 45 measures row 1 as "median of three GPU p95 deltas" with `--replicas 3` (`45-...md:42,48,98`) and uses the
same 3-replica schedule for every feature row although decision 13 says "same rotation" (`13-budgets.md:28-32`); ticket 46's closure gate
is "median of three GPU p95 deltas" (`46-...md:104`); 38b and 44 run "three A/B/A" (`38b:152,169`, `44:85`). Decision 13's own table row
still says "median of three" (`13-budgets.md:38`) against its method section and H1. The owner chose 5 precisely because 3 replicas left a
~0.08 ms run-to-run spread against a 0.10 ms band (`00-owner-batch.md:115-116`); a phase verdict measured with 3 would not be the approved
estimator.
Fix. 01: default and minimum 5 replicas (A/A and known-cost proofs re-stated for 5); 45: `--replicas 5` for row 1 and every feature row;
46 row 19 gate text "median of five"; correct decision 13's table row; 38b/44 bands with the same tool defaults.

## Major

### M1. Decal tile and adaptive resolve: 38b implements and gates what the spec, decision 09 and ticket 03 refuse
Spec: "Decals are refused with `--tile-resolve` and `--adaptive-shading`" (`spec.md:375-376`); decision 09 the same; ticket 03 adds two
refusal rows "(ticket 38b)" (`03-...md:71-72`). Ticket 38b instead edits `visibility_adaptive` (`coarse` false in decal tiles) and gates
"Adaptive and tile unlit runs of `decal-footprint`: 0 px against the generic unlit resolve" (`38b:36-37,122`). In addition, because
`--decals` defaults to on, a launch-time refusal would break existing runners that pass these flags (`tools/f7_f8_check.py:79,99,125-126`,
`tools/f15_clip_check.py:352`, `tools/f15_vertex_color_check.py:189`), the last two being closure-battery inputs.
Fix. Choose one rule. Recommended: scene-time refusal = decals effective off with a reported reason when the scene has decals and either
flag is set (never a launch error), owned by 38b; delete 38b's adaptive edit and its tile/adaptive acceptance line, or change the spec and
03 if support is wanted.

### M2. DEC-1 is not copied verbatim; decision 12's gated part in DDGI / RT-reflection modes is downgraded to "reported"
Decision 12 DEC-1 gates "HDR in unlit, legacy, ReSTIR DI and clustered DI modes; guides and the `direct` signal in DDGI and RT-reflection
modes ... 0 px" (`decisions/12-...md:143`). 38b's gate says "image, every lighting mode" (`38b:110-111`) and runs `-ddgi`, `-rtrefl`,
`-probes` without `--expect green` ("F1: reported", `38b:164`). The guides and `direct` are exactly equal there by 38b's own argument
(DI reads only `GPUDISurface`), so the gate is reachable and must be gated.
Fix. Copy decision 12's row; register `decal-equals-material-ddgi` and `-rtrefl` keys gated on `guide-*` and `direct` (0 px), HDR reported.

### M3. Negative controls that cannot be built: `--debug-decals-corrupt` kinds and report fields missing from ticket 03
03 lists kinds `after-guides, no-overflow, order, attach, quad-derivatives` (`03-...md:49`). Missing: `mask` (37's only control,
`37:47,86`), `normal-lerp` (DEC-4's control, `40:35-36`), `emission-guide` (E2 control, `40:94-95`). The option parser would reject them,
so three gates have no runnable control. 03's `decals` object lacks `dropped_last`, which 37 gates ("Report fields ... `dropped_last`",
`37:91`). 37's own "proposed additions" list `normal-lerp`, `mask` but the amendment of 03 did not take them.
Fix. Add the three kinds and `dropped_last` to 03 (and to its doctest of the option table).

### M4. Missing dependencies in the lane (index and tickets): 01, 04, 05, 22
- 37 declares its rigs in "`TransparencyValidation` of ticket 04" and runs `tools/f16_check.py` keys (`37:67,111-115`) but is blocked by
  36/02/03 only (`00-index.md:70`).
- Every lane ticket uses `tools/gpu_lock.py`, `build/reference-f16-base`, `tools/f16_exact.sh`, `build/f16-baseline/*` or
  `tools/f16_band.py`, all delivered by 01 (`01-...md:15,32,102-120`): 37, 38a, 38b, 38c, 39, 40, 41, 43, 44 do not list 01; the index
  lists 01 only under 45 (indirectly) and not in 45's row.
- 38b uses `tools/f16_reference.py decal` "created by 05" (`38b:102`) and is not blocked by 05.
- 38c's activation check needs a tool that measures feature activation, which is 22's `tools/f16_activation_check.sh` (`22-...md:46`); see M5.
Fix. Add 01 (and 04 for 37) to the "Blocked by" of the lane tickets and to the index; add 05 to 38b; 22 to 38c.

### M5. 38c's hitch gate measures bench switches, not decal activation
38c: "`decal-appear` through `tools/hitch_check.sh` ... 'hitches 0'" with `tools/hitch_check.sh build/release 300 <decal-appear arguments
of the runner plan>` (`38c:53,83,114`). `hitch_check.sh` always adds `--switch-every 20` and reports the `SWITCH` line of bench switches
(`tools/hitch_check.sh:31-33`); with `--bench 2 --material-scenario decal-appear` the scenario is switched away every 20 frames, and the
reported hitches are those of the switches. Ticket 22 already identified this and writes `tools/f16_activation_check.sh`. The command also
contains a placeholder instead of exact arguments.
Fix. Use 22's activation check (dependency 22), with exact arguments and the decision-11 exception (no `--pipeline-sync` in that run).

### M6. Two owners and a dependency cycle for `tools/f16_clip_check.py` (20 vs 42)
Ticket 20 creates `tools/f16_clip_check.py` and "Blocks: ... 35 and 42 (their clips reuse the runner)" (`20-...md:2-3,37`); ticket 42 also
creates it, says "Ticket 20 adds its groups to this file later" and "Blocks: 20" (`42:2-3,11-14`). The two "Blocks" claims form a cycle and
neither edge is in the index (`00-index.md:35,77`). 46 row 15 assumes 20 owns the tool (`46:43`).
Fix. One owner. Because decision 04 item 6 wants the decal probe early, give the runner skeleton to 42 (or to a tiny shared ticket after
04) and make 20 add its groups; record the edge in the index.

### M7. 42 replaces decision 04's negative control
Decision 04 item 5: the decal clip's control is "a stale decal (the previous frame's decal row applied) (ghost fraction must exceed)"
(`decisions/04-...md:65-67`). 42 attributes "decal applied after the guides" to decision 04 and makes it the gate's control, keeping
"stale" as a secondary case judged "against the control delayed by 5 frames" on the recovery gate (`42:66-67,80-82,98-101,145-146`).
The after-guides control is a steady bias, which 42 itself says may not move the ghost metric. A control not frozen in the decision, with a
fallback chosen after seeing it, is the F15 R34 pattern.
Fix. Implement decision 04's stale-row control as an engine switch (`--debug-decals-corrupt stale`: rows of frame n−1 in frame n, add to 03),
gate it on the ghost fraction; keep after-guides as information.

### M8. 41's slot-restriction control cannot fail: the attached box never contains floor pixels
41 claims "at frame 127 the panel passes 0.15 m above the floor patch under it, so the box contains floor pixels" and uses them for DEC-3
and the `attach` control (`41:59-63,81-83`). The panel is a `MotionComponent` root with centre (0, 1.0, 0), height 0: the motion model
keeps y = centre.y (`src/scene/components.h:32-43`: orbit = centre + (r cos, height, r sin), then rotateY). With base rotation R_x(−60°)
and local box half-extents (0.4, 0.4, 0.2), the lowest box point is 1.0 − (0.4 sin 60° + 0.2 cos 60°) = 0.55 m above the floor; the wall
(z = −2) is out of reach too (orbit radius 0.8). No foreign-slot pixel lies inside the box, so `--debug-decals-corrupt attach` changes
nothing: by decision 12's discrimination rule the fixture must be redesigned.
Fix. Put a static receiver of another slot inside the box (e.g. a floor patch raised to y = 0.6 under the panel's path, or panel height
−0.7 with a box depth reaching the floor), and state the computed overlap in the ticket.

### M9. 43's identity gates fail by construction on the final tree (C3 vs 44; forced Apple9)
- C3 requires the nine transmission models under the RT-off rig (`--shadows csm`) to be byte-identical to the frozen base binary
  (`43:52,75-76`). TransmissionTest has six transmissive alpha-masked materials (43's own audit, `43:37`), and 44a changes exactly their
  CSM shadow (`44:9-12,81-82`). Once 44 lands, C3 fails for TransmissionTest; 43 is not ordered after 44, and 46's identity gate allows
  "the declared CSM image of ticket 44" (`46:102-103`) while 43's gate does not. The spec's identity criterion ("every existing image is 0 px
  ... with `--transparency off`", `spec.md:484-485`) and decision 12 "Regression" (only four images may change) do not list this image
  either; 44 itself asks whether it needs an owner acknowledgement (`44:114-115`).
- Forced Apple9 "0 px against native" on the corpus rig (`43:56-57`): `--force-family apple9` changes the custom denoiser
  (`src/platform/metal/denoise_passes.cpp:82`), the ReSTIR candidate / spatial counts (`direct_lighting_passes.cpp:174-177`), the
  shadow-caster draw plan (`shadow_passes.cpp:169`); the corpus rig runs `--lighting restir --lighting-denoise custom --reflections rt`.
  The same defect hits 46 row 13 (M11).
Fix. Order 43 after 44 (or make C3 compare against the 44 tree for TransmissionTest), add the TransmissionTest CSM image to the owner's
baseline list (spec identity criterion, decision 12 "Regression"), and compare forced Apple9 against a native run with matching presets
(`--lighting-preset reduced`, `src/core/launch_options.cpp:616-619`) or gate on the verdict, not on pixels.

### M10. 43 captures the four new owner baselines before the features that change them exist
43 is blocked by 14, 26, 27 only (`43:2`, `00-index.md:83`). The corpus rig is `--rt on --shadows rt --lighting restir --reflections rt`
(`43:41-43`): the four BLEND models' images also depend on 15 (sun visibility on transparent fragments), 18 (coverage shadows of blended
casters under RT shadows, which change pixels OUTSIDE the blended mask — 43's own risk paragraph), 19 (back faces / double-sided /
mirrored), 10/11 (overflow merge and ordering). Baselines frozen after 14 would move again when those land, and a re-baseline needs the
owner.
Fix. Block 43 by 10, 11, 15, 18, 19 (and 27b for the C2/C4 raster columns), or split 43 into an early dry run and a final baseline freeze.

### M11. 46's battery is not the F15 closure battery plus F16, and two of its expectations fail by construction
Missing rows relative to the F15 closure verification (`docs/F15_HANDOFF.md:284-305`, `.scratch/f16/research/f15-battery-scripts/
closure_battery.sh`): the F15 forced-Apple9 six scenarios with `--pipeline-sync` (F16 edits `material_shading.h` and the resolve kernels
they run), the runtime JIT check (`--no-pipeline-archive`) and the XPC N=2 / N=4 row, the round-2/3 F15 fixture scripts (transport, glass
receivers, texture transforms, COLOR_0, glass shadow rays, unlit / punctual, residue, shadowed hits, GI environment, walk clip, aniso
lobe-id), the chess rigs / O7 / validation row, spot falloff, the F15.2 permutation equivalence (238 cases: decals add a constant to the
same exact-module kernels), the chess king / queen bound. F16 self-checks missing: `--debug-decals N` with its corrupt kinds (37, 41),
38a's guide-capture check, 44's masked CSM arm and `cache@csm` glass-receiver check.
Failing expectations: row 13 "0 px against native" for every F16 key under forced Apple9 (`46:41`) is false for any key with fog
(`src/platform/metal/atmosphere_passes.cpp:119`: fog grid 32×18 under forced Apple9), DDGI (`gi_passes.cpp:57`), ReSTIR
(`direct_lighting_passes.cpp:176-177`), the custom denoiser (`denoise_passes.cpp:82`) or RTAO (`reflection_passes.cpp:121`); the fog key
listed there fails by construction. Row 19's gate is the 3-replica band (B3).
Fix. Add the missing rows (the F15 scripts exist in `tools/`), restate row 13 as native-with-`--lighting-preset reduced` vs apple9 (fog keys
compared by verdict), and take the band from B3.

### M12. 46's residue audit does not cover every audit item and declared approximation
Item 4 audits "R01–R37 and D01–D06" (`46:66`): D07 is absent (B2), and D04's disposition is conditional ("off-topic unless confirmed ...
recheck in the code map verification", `audit.md:82`) with the code-map section never filled (`audit.md:87-91`). Item 8 audits "the spec's
nine" approximations (`46:75-80`); the spec has eleven (`spec.md:509-522`: 10 partial-render cap, 11 isotropic particle lighting and decal
normals not bending DDGI). It still expects tickets 21/29/44 to be "owner-conditional" (`46:2,74`) though the answers are recorded.
Fix. Audit R01–R37, D01–D07; close D04 with evidence (`shaders/subsurface_walk.metal:32-41`: the glass walk variant traces a transmitted
exit shadow ray); audit the spec's eleven approximations; record 21 as out (B3) and 29, 44 as in.

### M13. Ticket 45 does not measure decision 13's opaque-depth-copy budget
Decision 13 row "Opaque depth copy at 1080p (R32F) <= 0.05 ms, <= 8 MiB" (`13-budgets.md:43`) has no row in 45's table (`45:44-57`, rows
1–10 skip it) and no rig that forces the copy alone; 45 is not blocked by 23b. Every decision-13 budget must be measured by 45.
Fix. Add the row (B arm: `cost-glass-pane` or a soft-particle rig; measure the pass "Opaque depth copy" p50 and its resource bytes) and
block 45 by 23b.

### M14. DEC-6 is not gated for textured decals (39) nor for normals (40)
Decision 12 DEC-6: "constant decals: max abs ...; textured decals: mean abs (the F15 overflow rule); normals by angle | <= 2e-3; normals
<= 0.2 degrees" (`decisions/12-...md:148`). 39 runs the overflow check on `decal-textured` as "reported; gate applicability is a proposed
addition" (`39:41-42,126`); 40 runs it on `decal-normal-plane` without a gate box (`40:46-47`). Both thresholds exist and are frozen.
Fix. Add DEC-6 gate boxes (textured: mean abs <= 2e-3 on `guide-albedo` / `guide-material`; normals <= 0.2° on `guide-normal`), each with
the `no-overflow` control.

### M15. 38b is several agent-days, not one
38b carries the hook, the `SurfaceInput` change with its codegen-identity risk, the FeaturePipelines marker plumbing at five call sites,
the all-or-nothing readiness rule and its report counter, the adaptive edit, the targeted archive update (<= 24 descriptors), the decal part
of `tools/f16_reference.py`, seven lighting modes × A/B rigs, the features rig, DEC-1/2/3 and a D2 band (`38b:12-63,82-99,156-172`).
Fix. Split: 38b-1 hook + pipelines + readiness + DEC-1 (meshlet); 38b-2 DEC-2/DEC-3 reference and captures; the archive update with
whichever lands the descriptors.

### M16. 36 contradicts the frozen `GPUDecal` layout of 02
02 froze `u32 reserved[2]` at offset 96 ("angle fade removed from F16") and reserved words written 0 (`02-...md:45,52`); the spec puts
angle-faded decals Out of Scope (`spec.md:530`) and decision 09 says "Angle fade is not part of F16". Ticket 36 still lists
`angleFadeStart (96)`, `angleFadeEnd (100)` in the layout, adds `angleFadeStart/End` to `DecalComponent`, and says "This ticket writes every
field" (`36:11-14,30-33`); 39 keeps an open question about applying it (`39:143-145`).
Fix. Remove angle fade from 36 and 39; 36 writes the reserved words 0 and doctest 8 checks it.

## Minor

- m1. 37 and 39 still say the decal frame block is "NOT in 02 as written" / "amendment of 02" (`37:2-3,26-29`, `39:3,18`); 02 already has
  `GPUDecalFrame` (80 B) and `FrameConstants::decalFrame` (`02-...md:55,57`). Stale; also 37 "the index lists 36 only" is stale.
- m2. Ray basis mismatch: 02 stores `ray00` = ray of pixel centre (0, 0) (`02:55`); 39 writes `r(x, y) = ray0 + (x + 0.5) rayDx + (y + 0.5)
  rayDy` (`39:13-14`): applied to `ray00` this adds a second half pixel. Pick one convention in 02 and use it in 39's doctest.
- m3. 38b fixture arithmetic: "lowest box corner at y = 0.247" is wrong for a 1.1 box rotated R_y(30°) R_x(20°) at y = 1.2 (0.43–0.50 m
  depending on the composition order); the conclusion (floor untouched) holds.
- m4. 38b `-clustered` = `--lighting clustered` alone is refused without `--rt on` (`src/core/launch_options.cpp:1371-1373`); state it.
- m5. Two budget fixtures for one decision-13 row: 37's `decal-cost-64` (wall at z = 0, camera (0, 0, 5)) used by 37–41 vs 45's
  `cost-decals` (room camera (0, 1, 5), lit with DDGI and fog). A ticket can pass on one and 45 fail on the other; use one rig.
- m6. 39's ROI_edge ("pixels of D3's footprint that have a 2×2-quad partner on the other surface", `39:84-85`) is narrower than decision 12's
  "pixels within 2 px of a depth discontinuity" (`decisions/12-...md:147`); copy decision 12's ROI (or amend decision 12 by the owner).
- m7. 39 factors a helper out of `resolveVisibilityPixel` (`shaders/visibility_resolve.metal:126-159`) for the control; restructuring that
  function can move the codegen of every featureless pipeline (precedent `shaders/material_shading.h:104-105`), so "D2 band: N/A beyond
  38b" (`39:116`) needs the f16_exact / archive-identity proof at least; better duplicate the statements under the debug bit.
- m8. 40's `Nu = N0 + (Tn tn.x + B tn.y) / max(tn.z, 1e-3)` ignores the texture-transform normal frame used by the material at
  `shaders/material_shading.h:971-974`; a receiver with a transformed normal map gets a different `Nu` than its material path.
- m9. 44b's D03 gate `rg -n "124-byte" shaders` misses `src/platform/metal/feature_pipelines.h:91` ("its 124-byte payload").
- m10. Audit format: R02, R10, R11, R18, R23, R31 carry two dispositions each ("ticket ...; owner ...") against the audit's "exactly one";
  R02 still says "these two models" (four, G1); sections 2 and 3 are placeholders.
- m11. Audit R27's disposition "decal gradients are analytic at all three sites, never raster derivatives" is not what 38c/39 implement:
  the overflow fragments take the plane normal from `cross(dfdx(worldPos), dfdy(worldPos))` (`38c:15-17`, `39:27-30`). Correct (per
  triangle, helper lanes on the same primitive) but it is a deviation from decision 09 that must be recorded there and in the handoff.
- m12. 46 row 4 runs `visual_check` plain, async and transients; decision 12 "Regression" says "with each graph debug flag", and
  `--debug-split-encoding` does act on the indexed benches of `visual_check` (`src/app/engine.cpp:2476`). The N/A reason applies to F16
  features, not to the regression run.
- m13. 37's path matrix has no resize / render-scale case: the mask capacity and `tilesX`, `tilesY` under `--resize-every N` and
  `--render-scale` are not specified (masks are "allocated at scene load").
- m14. 36's near-plane rules overlap: a box entirely behind the eye has every corner at w <= 1e-4 (FULL) and is outside the near plane
  (EMPTY); doctest 7 expects EMPTY, the contract text does not fix the order.
- m15. 41: `attachedTo` is an EntityID and EntityIDs are recycled; a decal whose instance is destroyed can attach to the next entity that
  reuses the ID in a later frame. Declare it or store a generation.
- m16. 41's "Decal rows" is a first dispatch of the always-present "Decal tile mask" pass; the spec's pass table lists a separate "Decal rows"
  pass present only with attached decals (`spec.md:434`). Align the spec.
- m17. Decision 04 item 6: the probe runs "before the decal tickets that depend on its outcome"; outcome B edits `shadeSurface`,
  `ShadingResult` and the overflow pack, the same regions 39/40 edit, yet 39/40/41 are not ordered after 42.
- m18. `SurfaceInput` decal members are claimed by both 02 ("the `SurfaceInput` members", `02:43,102`) and 38b (`38b:23-26`).
- m19. 45 findings 1, 2 and 4 are stale (decision 13 already uses the `/bg` twin, "pane", and is frozen). 45 uses `--particles off` /
  `--decals off` as A arms where decision 13 names the `/bg` twin; acceptable but state it as a deviation.
- m20. Index: the critical path "27 → 27b → 28" uses an edge that does not exist (28 is blocked by 27 and 23b, `00-index.md:51`); a valid
  12-ticket path is ... 27 → 27b → 29 → 45 → 46. The index rows of 39, 40, 41 omit 38c (their overflow columns), 45 omits 01 and 43.
- m21. 46 finding 2 (capsule collision "in neither the spec nor its exclusions") is stale: `spec.md:529` lists capsule collision Out of Scope.
- m22. 43 still routes "the denoised mode" to ticket 21 (`43:59`); 21 is out (B3).

## Precision checklist per ticket

Items: (1) one result / one day / one owner; (2) file:line and consumers; (3) fixture; (4) reference; (5) gate complete; (6) negative
control; (7) feasibility; (8) path matrix; (9) effect on existing checks; (10) cost / band / struct growth; (11) commands; (12) timebox and
fallback; (13) real dependencies.

| ticket | failing items |
|---|---|
| 36 | (2) layout table contradicts 02's reserved words at 96–100 (M16); (13) passes. Others pass. |
| 37 | (6) control kind `mask` not in 03's option table (M3); (8) no resize / render-scale case (m13); (13) missing 04 (rigs, runner) and 01 (lock, base references) (M4). Others pass. |
| 38a | (2) validation rule "a lighting flag" does not match the module rule `src/app/engine.cpp:365` (B1); (13) missing 01. Others pass. |
| 38b | (1) several agent-days (M15); (3) `-unlit` / `-legacy` refused by the environment rule or without guides, `-clustered` lacks `--rt on` (B1, m4); (5) DEC-1 not verbatim (M2); (7) DEC-2 / DEC-3 guide gates unevaluable in legacy (B1); (9) tile / adaptive gated against the spec's refusal (M1); (10) band with 3 replicas (B3); (13) missing 01, 05 (M4). |
| 38c | (3) `decal-footprint` legacy mode (B1); (7) lit HDR acceptance exposed to D07 (B2); (8) runtime activation via `hitch_check.sh` measures bench switches (M5); (11) placeholder in the hitch command; (13) missing 22 and the D07 fix. |
| 39 | (1) risky for one day (reference + emulation + gradients); (4) reference input `shadow-position` refused in legacy (B1); (5) ROI_edge differs from decision 12 (m6); (8) DEC-6 textured not gated (M14); (10) band N/A claimed despite refactoring `resolveVisibilityPixel` (m7); (13) 38c missing in the index. |
| 40 | (2) `Nu` ignores the texture-transform frame (m8); (7) DEC-4 / E2 on guides in legacy (B1); (8) DEC-6 normals not gated (M14). Others pass. |
| 41 | (3) fixture geometry contradicts the text (box never reaches the floor) (M8); (4) instance-matrix source "to be confirmed"; (6) `attach` control cannot fail (M8); (7) slot restriction not discriminated; others pass (B1 also applies to its legacy guide gates). |
| 42 | (2) `tools/f16_clip_check.py` owned by 20 and 42 (M6); (6) control is not decision 04's (M7); (13) "Blocks 20" vs 20 "blocks 42": cycle (M6). Others pass. |
| 43 | (7) C3 fails after 44 and forced-Apple9 0 px fails by construction (M9); (9) TransmissionTest CSM image change not in the owner's list (M9); (13) missing 10, 11, 15, 18, 19, 44, 27b (M10, M9). |
| 44 | (2) D07 absent (B2); (9) TransmissionTest image change not owner-decided, conflicts with 43 C3 (M9); (10) three-replica band (B3); status line stale (J2 answered); forced-Apple9 CSM "0 px against native" exposed to `shadow_passes.cpp:169`. |
| 45 | (5) depth-copy budget row missing (M13); (10) three replicas against H1 (B3); (13) index row lacks 01, 43; 23b missing. |
| 46 | (1) two days (acceptable for closure, but declare it); (5) row 19 three replicas (B3); (7) row 13 0 px fails by construction for fog / DDGI / ReSTIR / denoise keys (M11); battery incomplete vs F15 (M11); residue audit incomplete (M12). |

## Index and audit consistency

- Acyclic as written in the index. With the tickets' own "Blocks" lines it is not: 20 → 42 (`20:2-3`) and 42 → 20 (`42:2-3`) (M6).
- Incomplete: 01 is a de facto dependency of almost every GPU ticket (lock, base references, exactness, band) but appears in no "blocked
  by" column except, implicitly, 45's ticket text; 37 needs 04; 38b needs 05; 38c needs 22 and the D07 fix; 39/40/41 need 38c for their
  overflow columns; 43 needs 10, 11, 15, 18, 19, 44, 27b; 45 needs 01, 23b, 43 (M4, M9, M10, M13, m20).
- Inconsistent with tickets: 44's row promises D07 that the ticket lacks (B2); the critical path cites a non-edge 27b → 28 (m20); 45 lists
  the removed ticket 21 among its blockers (harmless).
- Audit: every item has a disposition, but D07 has none carried out (B2), D04 is conditional and unresolved (M12), six items carry two
  dispositions (m10), R27's disposition is contradicted by the planned implementation (m11). The audit's code-map and fixture sections are
  empty placeholders.
- Decision 13 is internally inconsistent (method: 5 replicas; table: "median of three") and contradicts H1 in its table (B3).

## Counts

Blockers 3, Major 16, Minor 22.
