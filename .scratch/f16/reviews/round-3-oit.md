# F16 plan — adversarial review, round 3, lane OIT core (2026-11-19)

Base: commit 98cab009 (branch `phase/f16`, worktree `phase-f16`), main code at 06750122.
Scope: tickets 01a, 01b, 02, 03, 04, 05, 06, 07, 08, 09a, 09b, 10, 11, 12, 13a, 13b, 14a, 14b, 15a, 15b, 16, 17, 18a, 18b, 19,
20a, 20b, 22; `spec.md`; decisions 00, 01–06, 10–13. Read-only review: nothing built or run. Every item below was checked against the
code at the cited line. Earlier reviews were not read.

Index check: the appendix Blocked-by lines of every ticket of this lane are byte-identical to the tickets' own lines (script diff:
only the multi-line formatting of lane 23–46 differs); the table rows match the lines. No index defect in this lane.

## Blockers

None. Every gate of the lane can be built and evaluated once the Major items below are fixed. None of them blocks implementation of
the whole lane.

## Major

**M1 — PR-1 and DEC-7…9, frozen in decision 12, are in no runner table; ticket 12 does not gate PR-1 as frozen.**
- Evidence: decision 12 lists PR-1 among the gates added before measurement (`decisions/12-references-metrics-thresholds.md:10`)
  and freezes it as "the Transparency pass at the 4 M-triangle cap … vs the CPU result of the two planes | 0 ULP | the store draw
  skipped" (`:84`). DEC-7, DEC-8, DEC-9 are frozen at `:180-186`. Ticket 04 pins "every one of the **35** gate ids"
  (`04:6`, `:124`, `:191-193`): its list stops at DEC-6 and has no PR-1, so `--expect green` can exit 0 with four frozen gates never
  evaluated (the `id-missing` control only proves an id of its own list is required). `grep DEC-[789]` finds no ticket at all.
  Ticket 12 still says "no decision-12 id covers partial render; ticket acceptance only, see Proposed additions" (`12:96`, `:141-144`)
  and gates "at-cap capture == `/bursts=0` capture, 0 ULP" plus "`/bursts=0` meets OIT-1 (p99 <= 0.3 %, max <= 0.5 %)" (`12:97-99`):
  that chain proves at most OIT-1 accuracy against the CPU, not the frozen 0 ULP. 0 ULP is feasible here: every value of the fixture
  is a short dyadic (e.g. red over the 0.75 checker: 0.75·0.375 + 0.8125 = 1.09375), exact in half and float32, so the CPU composite
  of 05 and the engine RGBA16F capture can be byte-identical.
- Fix: 04 lists 39 ids (add PR-1 with key `oit-partial-render` pending 12, DEC-7/8/9 pending their decal tickets with the controls 03
  already owns: `emission-guide`, `attach`, `order`), and its id-count test and `THRESHOLDS` copy follow. 12 gates PR-1 verbatim: the
  at-cap capture against `tools/f16_reference.py blend` of the two planes over the `/bg=1` capture, 0 ULP (`cmp` of the PFM), control
  `/no-far`; keep the `/bursts=0` equality as acceptance; delete the stale proposed addition. The decal-lane owners must add DEC-7…9
  to their tickets (outside this lane; flagged to the planner).

**M2 — 13a's lit check cannot see the DI-receiver skip: the `direct` capture is zero everywhere on a rig without lights, so its
negative control cannot fail.**
- Evidence: every OIT rig has "no lights; environment 0; every material unlit" (`04:75`); unlit surfaces are never sampled emitters
  (`src/renderer/gpu_types.h:68-70`). 13a captures `--capture-linear-signal direct` (signal 2, `directLighting_->direct()`,
  `src/app/engine.cpp:2434`) on `oit-planes-4` and requires the control `overflow-opaque` to make it "differ on every pixel covered by
  a plane" (`13a:60-63`, `:71-73`). With no local light and no emitter the DI result is 0 whether or not the planes become DI
  receivers ("Indexed overflow material receivers", `src/platform/metal/direct_lighting_passes.cpp:258`), so the third of the three
  overflow passes the ticket claims to fix is unverified and the control cannot fail. `shadow-position` covers only the receiver
  prepass.
- Fix: run the lit check on a rig variant with one point light in front of the backdrop (e.g. `oit-planes-4/light=1`, defined in 04's
  class with its literal position), so `direct` is non-zero on the backdrop and changes where a plane becomes a DI receiver; state the
  expected control value.

**M3 — 13a's gates run through `tools/f16_check.py --variant overflow`, which ticket 04 refuses until 13b, and 13b lands after 13a.**
- Evidence: 04: "runner switch `--variant overflow` … refused until 13b" (`04:169-171`); 13b: "the switch `--variant overflow`
  (refused until this ticket) is enabled" (`13b:38-40`); 13a is blocked by 04 for "rigs, runner and `--variant overflow`" (`13a:2`) and
  every gate and command of 13a uses it (`13a:45`, `:54`, `:68`, `:78`, `:91-93`). 13b is blocked by 13a (`13b:2`). As written, 13a's
  verification commands are refused by the runner.
- Fix: the switch is enabled by 13a (it only appends `--debug-meshlets 1 --debug-meshlets-corrupt count` and accepts exit 1 with the
  reason "overflow"); 13b adds only the `ovf-pair` evaluation kind. Update 04's and 13b's text.

**M4 — forced-overflow checks of 20a (and an acceptance line of 18a) need 13a / 13b, which are not in their Blocked-by lines.**
- Evidence: 20a requires `reactive-pane` "with forced overflow … must give the same mask, 0 px" and runs "native and overflow variants"
  through the runner (`20a:45-46`, `:104-105`); 18a requires `blend-ghost` mode A with `--debug-meshlets 1 --debug-meshlets-corrupt
  count` "0 ULP against `blend-ghost-none`" (`18a:57-58`, `:112`). Blocked-by: 20a = 09a, 09b, 02, 03, 04, 01a, 01b (`20a:2`); 18a =
  06, 02, 08, 09b, 04, 03, 01a, 01b (`18a:2`). Before 13a the three opaque overflow passes draw blended instances opaque (08's declared
  interim, `08:81-82`), so both checks fail by construction; before 13b the runner refuses the switch (M3).
- Fix: add 13b (which implies 13a) to 20a's Blocked-by with that reason, and 13a to 18a's (or move both checks to the ticket that lands
  after 13b, as R5 did for the lit OVF-1 gates). Update the index rows.

**M5 — the "indexed draw in every frame" fallback of 15a (and of 09b) relies on a mechanism no ticket delivers unconditionally:
13b's `encodeIcb` executes the overflow ICB, whose commands are reset in every non-overflow frame.**
- Evidence: `scene_draw_build` resets every command unless the overflow gate is set (`shaders/gpu_scene.metal:184-197`); 13b
  confirms "normal frames execute empty commands" (`13b:26-27`). 15a's timebox fallback draws blended instances of RT scenes "by the
  indexed vertex + fragment pipeline … inside the Transparency pass in every frame (13b's `encodeIcb`; …)" and claims the 15a ← 13b
  edge is "a real dependency of the fallback" (`15a:2`, `:137-142`): with 13b as specified that path draws nothing in normal frames.
  The only always-populated ICB in the plan is the second per-slot ICB of 13b's R9 fallback (`13b:118-125`), built only if 13b's
  mesh-order gate fails. 09b's fallback cites the same R9 path while landing before 13b (`09b:148-152`).
- Fix: name the always-enabled transparent ICB (second "Draw build" dispatch into a per-slot ICB with the gate word forced to 1) as an
  owned contract — either 13b delivers it unconditionally (behind a flag, unused unless a fallback fires), or 15a's and 09b's fallback
  texts state that taking the fallback includes implementing it, with its cost — and correct 15a's edge reason.

**M6 — 15b's LIT-2 @csm is likely to fail by construction until 18b removes blended casters from the depth maps: the hard-compare
lookup has no receiver bias against the pane's own depth.**
- Evidence: 15b moves `fogCsm` verbatim (`15b:10-16`): nearest tap, bias `biasWorld / depthRange` only (`shaders/fog.metal:13-20`),
  `depthBiasWorld = 0.0005 m` (`src/renderer/shadow_settings.h:19`); no hardware depth bias is set on the caster passes
  (`rg setDepthBias src/platform/metal/shadow_passes.cpp`: no hit). Until 18b, the BLEND pane is an ordinary caster in the depth maps
  (`shaders/shadows.metal:149-153`), so the transparent fragment compares the pane against its own depth. With the rig's sun
  (cos θ = 0.85, tan θ = 0.62, `15b:44-47` / `15a:79`) and a texel up to 2.2 mm (`15b:64-65`), the depth error inside a texel reaches
  1.1 mm · 0.62 ≈ 0.68 mm > 0.5 mm: acne on part of the pane, each acne pixel with `e` ≈ 100 %, against p99 <= 1 %. The opaque
  reference receiver uses a 2 mm normal offset plus a slope term (`shaders/shadows.metal:398-403`), so it has no acne. 15b's
  feasibility discusses only the 0.25 m caster gaps. 15b is not blocked by 18b (`15b:2`).
- Fix: either add 18b to 15b's Blocked-by (after 18b the blended pane is in no depth map), or give `csmVisibility` the receiver rule of
  the opaque path for surfaces (normal offset `normalBiasWorld` along the geometric normal oriented to the sun, slope-scaled bias),
  keeping `fogCsm` byte-stable for the fog. State the bias choice in Feasibility.

**M7 — the `lag` negative control of 20b's `clip-blend-orbit` is argued from a displacement that the ROI removes; it is unlikely to
exceed the ghost bound.**
- Evidence: 20b's feasibility: the lag "moves the pane image by … about 3 px at 1280×720, which the ghost metric of F13.6 detects"
  (`20b:72-73`). The ROI is "the projections of panes A and B per frame minus a 2-pixel band" (`20b:49`) and the panes are uniform
  (constant base colour, `20b:44-45`). A one-frame-old accumulation target differs from the current one only within about 3 px of
  the pane edges (removed, except about 1 px, by the band) and by the slow view-dependent change of the lit pane. The gated ghost
  statistic is the regression of the error on the reference change normalised by the change energy
  (`tools/temporal_light_metrics.py:146-154`, threshold `support_ghost_fraction_max` 0.25, `tools/f13_f14_check.py:28-29`): inside a
  uniform pane the error is near zero while the background behind it moves, so the ratio stays far below 0.25. The control would pass
  the gate, and the runner then exits 3: the fixture must be redesigned during implementation (decision 12, "a fixture whose control
  passes is redesigned").
- Fix: give pane A a high-frequency procedural pattern (e.g. an alpha or colour checker of 8–16 px cells) so that a one-frame lag
  displaces interior content, or let the control's ROI include the edge band. Compute the expected ghost value of the control on a
  synthetic sequence in `tools/test_f16_clip_check.py` before any GPU run.

**M8 — 22's structural absence check on the eight `visual_check` benches is vacuous, and its negative control is refused by the
launcher.**
- Evidence: `tools/visual_check.sh` runs `--scene procedural --bench N` with no `--render-path` (`tools/visual_check.sh:46-47`); the
  visibility path is opt-in (`src/core/launch_options.h:519`); the Transparency module exists only when `visibility &&
  options_.transparency` (09a, `09a:32`). On those benches no transparency code runs, so "no pass named Transparency,
  `pass_present == false`, `pipelines.requests` equals main's" (`22:164-166`) cannot fail. The fixture says "the 8 `visual_check`
  benches … unmodified" (`22:144`). The control `--debug-transparency-corrupt always-present` on bench 1 (`22:165-166`) is refused
  "without `--render-path visibility`" by 03's row (`03:65`). Sponza D2 is the only absence scene that exercises the visibility path.
- Fix: run the absence key on the eight benches with `--render-path visibility` (stating which benches are accepted on that path) plus
  D2 and `oit-backdrop`, and run the control with `--render-path visibility` on one of them. 09a's "featureless scenes" gate
  (`09a:103-104`, `:115-120`) has the same vacuous part (Minor there, because it also covers D2 and `oit-backdrop`).

## Minor

| id | ticket | problem | evidence | fix |
|---|---|---|---|---|
| m1 | 01b | Gate 2 ("every forced-Apple9 record carries `effective_capabilities` and `fallbackDraws == 0`") cannot be read for two of the four suites: `f15_exact.sh` (the copy of `f16_exact.sh`) and `visual_check.sh` write no report. | `research/f15-battery-scripts/f15_exact.sh:20`; `tools/visual_check.sh:46-47` | 01a adds `--report X.json` to `f16_exact.sh`; for `visual_check` read the `GPU family: physical …, effective …` log line (`src/app/engine.cpp:205`). |
| m2 | 02 | The gate "the three `SurfaceInput` members are never read without `kDecals` (`rg` of the three names in `shaders/`)" cannot be evaluated: `instanceSlot`, `pixel` and `geometricNormal` already appear everywhere (e.g. `shaders/forward_surface.inc:51`). | `02:199-200` | grep for member access on a `SurfaceInput` (or a doctest-free MSL `static_assert`/review rule) instead of bare names. |
| m3 | 02 | The `static_assert`s of `transparency_bindings.h` are to be placed "in `shaders/transparency.metal`", a file 09a creates later. | `02:96-98` | 02 asserts in a new `shaders/transparency_bindings_check.metal`, or the assert lines are 09a's. |
| m4 | 02 | "Every fragment-visible slot is equal in both tables (0, 3, 4, 5, 16–27 …)" includes buffer 16, which the indexed table leaves unbound. | `02:114`, `:131-132`, `:221-222` | Exclude 16 (resolve only) from the equality list and the doctest. |
| m5 | 03 | Internal contradiction on the owner of the `--material-toggle-every` extension: contracts say "ticket 22, directive R15", the option row says 04. | `03:28-29` vs `03:78` | Contracts line: 04. |
| m6 | 05 / 19 | The `submission-order` control is defined as "instance slot order" (05); 19 uses it on the cube's faces, two fragments of ONE instance, for which slot order defines no order. | `05:47`; `19:95-98` | 05 defines the intra-instance tie (authored triangle index), or 19 keeps only `cull-mirrored` as the failing control on the cube. |
| m7 | 06 | "lists the `alphaBlend` entry of ticket 03 (its 21 ids)": the entry has 27 ids. | `06:77-78`; `03:142` | "27 ids" or no number. |
| m8 | 06 / 18a / 18b | 06 says the image half of the `--transparency off` corpus gate "is re-run by 18a and 18b", but neither 18a nor 18b lists it in Gates or Commands. | `06:143-144`; `18a:122`; `18b:75` | Add the four-model `tools/f15_corpus.py --transparency off` comparison against `build/f16-baseline/corpus` to 18a's and 18b's acceptance and commands. |
| m9 | 09b | `transparency_object` takes "the slots of `meshlet_object`" (bFlags 13, counters 14, decisions 15), but 02's table makes 13 / 14 the particle-draw buffers (unbound in surface draws) and 15 unbound; declared-but-unbound object-stage buffers are a validation risk against 09b's own "0 messages" acceptance. | `09b:52-53`; `shaders/meshlet.metal:408-419`; `02:111-113` | `transparency_object` declares only 2, 3, 6, 9, 10–12, texture 0; the template gets dummies for the unused pointers. |
| m10 | 09a | The featureless-scene gate counts the 8 `visual_check` benches, which run the forward path (see M8). | `09a:103-104`, `:115-120` | Restrict the claim to visibility-path scenes or pass `--render-path visibility`. |
| m11 | 10 / 14a / 22 | Allocation contradiction: 10 allocates the counters "with the module" and 14a its dummies "with the module" (constructed on every visibility run with transparency on, featureless ones included), while 22's objective claims "no transparency allocation" in absent scenes and its Allocation paragraph says "at declaration or first activation". | `10:21-22`; `14a:30-32`; `22:9-10`, `:78-81` | Allocate both at declaration / first presence, or drop "no transparency allocation" from 22's objective. |
| m12 | 13b / 09a / 09b | Stale Blocks lines: 13b lists 17 (no longer its dependant, R5) and omits 15a; 09b omits 18a, 18b, 20a; 09a omits 20b. | `13b:2`; `09b:2`; `09a:2` | Regenerate the Blocks lines from the Blocked-by lines. |
| m13 | 14a / 14b / 18a / 22 | `tools/archive_check.sh build/release build/reference-release`: no ticket produces `build/reference-release` (01b produces `build/reference-f16-base`). | `14a:191`; `14b:103-104`; `18a:143`; `22:214` | Use `build/reference-f16-base` (Release, as 01b step 1 states). |
| m14 | 14a, 14b, 15a, 15b, 16, 17, 19, 20a, 20b, 22 | `visual_check` is run plain + two graph flags (or once), while decision 12 "Regression" requires "8 benches, with each graph debug flag" and 02–13b run four passes including `--debug-split-encoding` (which does act on the forward path that `visual_check` uses). | e.g. `14a:189-190`; decision 12 `:196` | One rule for every ticket: four passes. |
| m15 | 19 | The lit OVF-1 rerun of `fog-pane` carries `--debug-lighting 1` (17's flag set); the runner accepts exit 1 under `--variant overflow` only with the reason "overflow", so a lighting self-check line failing in an overflow frame would void the key for another reason. | `17:79-81`; `04:169-170`; `19:111-115` | State that `--debug-lighting` is dropped for the OVF-1 pair (FOG-1 needs only `--export-fog`), or that its check is green in overflow frames. |
| m16 | 20b | The `lag` switch keeps "one persistent RGBA16F target … bound at `TF_COMPOSITE_ACC` in place of the current target" but nothing writes the current frame into it: as written the composite reads a target that is never updated. The bench rigs `clip-blend-orbit` (camera orbit) and `clip-pane` are not in "Contracts touched". | `20b:19-23`, `:43-51`, `:27` | Two persistent targets in ping-pong (the pass renders into one, the composite reads the other), or a copy after the composite; list `src/testbench/transparency_validation.cpp` with the two rigs and the camera script. |
| m17 | 22 | `tiny-quad` is a **lit** blended quad but 22 is not blocked by 14a: landing before 14a measures decision 13's row with 09b's unlit interim fragment. | `22:141-143`; `22:2`; `09b:44-45` | Measure the budget after 14a (acceptance re-run) or make the quad unlit and say so. |
| m18 | 22 | Internal wording: the hook summary says "materials present at `build()` are not held", the next sentence requires the build-time hold with a closed gate (06's planner decision 1). | `22:22-26` | Keep only the second statement. |

## Precision checklist per ticket

Items: 1 one result / ~1 agent-day / one owner; 2 files and consumers with file:line; 3 fixture; 4 reference; 5 gate complete;
6 negative control; 7 feasibility; 8 path matrix; 9 effect on `visual_check`, F13/F14, `f15_check`, featureless scenes; 10 cost and
band; 11 commands; 12 timebox; 13 dependencies. ✓ = satisfied, ✗ = fails (item cited), ~ = minor gap.

| ticket | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 01a | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | tool-only; the late `--pass` mode has its self-test |
| 01b | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | m1 |
| 02 | ~ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | large but single-owner by directive; m2, m3, m4 |
| 03 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | m5 |
| 04 | ~ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | M1 (35 vs 39 ids), M3; four deliverables in one day is tight |
| 05 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | m6 |
| 06 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | m7, m8 |
| 07 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| 08 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| 09a | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | m10, m12 |
| 09b | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | m9; fallback relies on M5 |
| 10 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | m11 |
| 11 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| 12 | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | M1 (PR-1 not gated verbatim) |
| 13a | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | M2, M3 |
| 13b | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | m12; owner of the always-enabled ICB question (M5) |
| 14a | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ~ | ✓ | ✓ | m13, m14 |
| 14b | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ~ | ✓ | ✓ | m13, m14 |
| 15a | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✗ | ~ | M5 (fallback mechanism, edge reason); m14 |
| 15b | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ~ | ✓ | ✓ | ✓ | ✗ | M6 (self-shadow before 18b); m14 |
| 16 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | m14 |
| 17 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | m14 |
| 18a | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✗ | M4 (forced-overflow acceptance without 13a); m8, m13 |
| 18b | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | m8 |
| 19 | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | m6, m14, m15 |
| 20a | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ~ | ✓ | ✗ | ✓ | ✗ | M4; m14 |
| 20b | ✓ | ~ | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ~ | ✓ | ✓ | ✓ | ✓ | M7; m14, m16 |
| 22 | ~ | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ | ✓ | ~ | ✓ | ✗ | ✓ | ~ | M8; m11, m13, m14, m17, m18; the scope (wiring, rig, counting, two rotations, two sequence runs) is at the upper edge of one agent-day |

Checked and found correct (no item raised): every `GPU*` layout of 02 sums to its stated size with the stated offsets
(`GPUTransparencyParams` 144, `GPUEmitter` 208, `GPUParticleParams` 256, `GPUDecal` 128, `GPUDecalFrame` 80, `FrameConstants` 200,
`GPUMeshletCullParams` 288); the debug-kind indices of 02 equal 03's option values (0–14, 0–5); the constant budget (at most 11 with
salt 31, `tools/variant_gen/variant_gen.cpp:139`); 14a's `shadeSurface` call matches the signature argument for argument
(`shaders/material_shading.h:713-720`) and the resolve's `physicalGI` bit (`src/app/engine.cpp:1830-1835`); 14a's 1 KiB dummy holds
`GPUShadowParams` (872 B); 17's `d = 1 / position.w` is the clip w; 11's key `dot(row3(viewProj), (w, 1))` is the view depth; 12's
triangle arithmetic (4 194 304, `/over=1` 1 048 577 / 2, particle budget 4 063 232); the support-table total of 03 (27 + 16 + 3 + 15 +
16 = 77); every launch line of the lane outside M3 / M8 against `src/core/launch_options.cpp:1325-1499`.

## Counts

Blockers 0, Major 8, Minor 18.
