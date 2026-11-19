# F16 plan — adversarial review, round 1, lane OIT core (2026-11-19)

Base: `853a46af`. Lane: tickets 01–22 (09a, 09b; 21 OUT, checked only for where its exclusion lands), spec, decisions 00–06, 10–13.
Read against the code of this tree; other reviews were not read. A defect that touches many tickets (B3) is reported once and not
repeated in the per-ticket table.

## Blockers

**B1. Tickets 08 / 09b / 11 / 13 / 19 build three per-class transparent draws; the spec requires one stream with culling off.**
The spec freezes one transparent draw stream with culling off. Back faces of single-sided materials are discarded in the fragment,
"three per-class draws would force a class-major submission order and break the back-to-front contract beyond 4 fragments per pixel"
(`spec.md:196-200`). The index titles ticket 19 "One transparent draw stream: culling off, back faces discarded" (`00-index.md:34`).
The tickets do the opposite:
- 08 writes three transparent class ranges and nine indirect arguments (`08:26-29`).
- 09b issues "one indirect mesh draw per cull class" with the F5 cull states (`09b:5,30-34`).
- 11 sorts "inside each cull-class range" (`11:5-6,24-25`).
- 13 runs the F5 ICB with per-class states (`13:31-32`; `scene_renderer.cpp:676-697` sets Back/Front/None per class range).
- 19 "implements the spec ('Cull classes follow F5')" and offers the spec's model only as a proposal (`19:17-30,118-121`).

An implementer who follows the tickets delivers class-major order. Decision 02 answer 4 and OIT-5 then hold only inside a class.
**Fix:** rewrite 08/09b/11/19 to the spec:
- One transparent range and one indirect mesh draw with `CullModeNone`.
- The fragment discards `!front_facing` for single-sided materials, `front = frontFacing != mirrored` (`material_shading.h:938`).
  `discard_fragment` leaves the rows unchanged (F16-S2).
- 11 sorts one region.
- 13 draws the overflow ICB with one state. Today `encodeForward` executes per class range (`scene_renderer.cpp:688-697`). Use a
  `CullModeNone` override, or say how the ICB ranges are executed in one state.
- 19 verifies discard-based facing; its `cull-mirrored` control becomes "fragment facing test without the mirrored flip".

**B2. Ticket 12 overrides owner answer K3 and decision 03.** Owner K3 and decision 03 (`03:39-48`, spec `:209-211,261-263`) fix:
- a counted cap of **4 M** transparent triangles per pass, counted by the candidate builder;
- the excess is not drawn, counted per frame (`transparency.capped_triangles`), and the pass stays correct for what it draws;
- an engine fixture at the cap (4 M triangles of 16-varying geometry).

Ticket 12 instead (`12:30-36,41-45,65`):
- computes a load-time upper bound;
- plans a budget of **64 M** (branch A);
- above the budget, turns transparency **effective off** and draws blended materials **opaque**;
- runs N up to 64 M.

The ticket still says decision 03 "is missing" (`12:3,97-98`), but `decisions/03-partial-render.md` exists. Ticket 03 has no
`capped_triangles` field.

**Fix:** rewrite 12 to decision 03:
- Per-frame triangle count in "Meshlet candidates" (spec graph table `:439`: "transparent triangle count").
- Instances beyond 4 M are skipped and counted, in sorted order.
- Fixture `oit-partial-render` at 4 M (S4 sequence), with the decision 03 control (store draw skipped).
- `capped_triangles` added to ticket 03's report.
- The opaque fallback is removed.

**B3. The D2 band of every ticket uses 3 replicas, not the owner's 5.** Owner H1 fixes "paired rotation of **5** replicas (order
reversed every replica), median of the per-replica GPU p95 deltas" (`00-owner-batch.md:112-116`; decision 13 method `:15-20`; spec
`:495-497`). Ticket 01 freezes "Schedule: 3 replicas … band value = median of the three deltas" (`01:45-47`) and still asks the planner
"3 or 5" (`01:148`).

Decision 13's own table row says "median of three A/B/A" (`13:38`). That row contradicts the decision's method paragraph and H1.
Every later ticket repeats it: 02:113, 08:91, 09a:96, 22:80-81, and others.

The tool of 01 is the foundation of every Cost line and of 45/46, so the whole phase would measure a band the owner did not approve.
**Fix:** 01 implements 5 replicas (A B / B A / A B / B A / A B), A/A, known-cost and disturbed controls on that schedule. Correct
decision 13's table row and the "median of three" text in every ticket.

**B4. LIT-2 (ticket 15) fails by construction once ticket 18 lands.** In `lit-shadow-alpha1` the sphere is itself a BLEND alpha-1
receiver (`15:73-74`). Its shadow falls on the BLEND pane: towards the sun L = (0.349, 0.848, 0.399), centre (1.2, 1.1, 0.3) projects
onto y = 0.5 at (0.95, 0.5, 0.02). That is inside the 4×4 m pane, about 0.9 m², roughly 6 % of the pane.
- In the `-opaque` twin both are opaque and the opaque sun mask shadows the pane.
- In `-alpha1` the pane's fragment ray is a lite ray. After 18 the lite ray ignores blended casters (`18:26-28`; decision 06 table:
  "lite rays … ignore blended casters"). The CSM depth maps also exclude blended casters "always" (`18:48`).
- The pane is therefore lit there in both `@rt` and `@csm`: `e` ≈ 100 % on ~6 % of the ROI, so p99 > 1 % for certain.

15 does not depend on 18 (18 is blocked by 06 only), so the gate may pass first and break later.
**Fix:** keep every receiver out of every other blended receiver's shadow. Make the sphere OPAQUE, or move it so its shadow misses the
pane. Add a doctest of the fixture geometry, and rerun LIT-2 after 18.

## Major

**M1. The blending-array struct form contradicts decision 01.** Decision 01 answer 1 freezes "**eight named members** `c0..c3`,
`z0..z3` … (no arrays, no nested structs: the one form both spikes verified without ambiguity)". The spec (`:226-229`) and the opt-log
decision (`docs/opt-log.md:2660`) say the same. Ticket 02 instead freezes arrays, `half4 c [[raster_order_group(0)]] [OIT_ROWS]`
(`02:58`), and makes eight members only the compiler-failure fallback (`02:119-121`). 07 finding 3 and 10 (`z[3]`, `10:11-14`) build on
the arrays. The negative control of decision 01 item 5 (a build with the group on a nested struct must fail ordering) is in no ticket:
09b has only the skew fixture (`09b:63-64,76`).
**Fix:**
- 02 freezes eight named members.
- `oitInsert` and `oitMarked` are written on named members, which unrolls the bounded loops.
- 09b adds the nested-struct control build: recorded, not committed, must fail the skew fixture.

**M2. The B3 exclusion is implemented nowhere.** Ticket 21 says "the declared exclusion (reactive 1, raster transport refused with
`--lighting-denoise metalfx`) is implemented by tickets 03 and 20" (`21:4`). Neither does it:
- 03 accepts `--transmission raster --lighting-denoise metalfx` and only reports it (`03:135-136`). Its refusal table has no metalfx
  row (`03:36-50`).
- 20 writes the reactive mask only for the temporal scaler and defers the denoised route to 21 (`20:23-25,50-51`).
- 24 defers to 21 (`24:33`).
- The support table (`03:63-77`) has no id for spec approximation 3, "MetalFX temporal denoised: transparents with reactive 1, raster
  transport refused" (`spec.md:507-509`).
- The path-matrix column "MetalFX denoised → ticket 21" in 14:72, 15:61, 16:42-43, 20:51 and 22:57 points at an OUT ticket.

The scaler encodes only under `--metalfx-native-diagnostic` (`metalfx_denoise.cpp:324-334`). The declaration is still owner-binding.
**Fix:**
- 03 refuses `--transmission raster` with `--lighting-denoise metalfx` and adds the support id.
- 20a writes reactive = 1 under coverage when `denoised_->ready()` and tests it under the diagnostic, as `reactive-pane-denoised`.
- Every column that says "21" gets a real argument.

**M3. Frozen decision-12 gates are not adopted.**
- Decision 12 freezes SHD-1, SHD-2 and SHD-3 (`12:102-106`). Ticket 18 states "No gate of decision 12 covers this ticket" (`18:4-5,92`)
  and only reports T until "the planner freezes the gate".
- Decision 12 freezes OVF-1 (`12:72-74`: unlit rigs 0 ULP, lit rigs mean abs ≤ 2e-3, control "blended instances left in the opaque
  overflow passes"). Ticket 13 only reports the meshlet-vs-overflow difference (`13:78-80`) and lists OVF-1 as a proposal (`13:120-121`).
- Ticket 14 likewise calls the indexed equality ungated (`14:67-68`). 15:56, 16:38 and 17:40 defer to "ticket 13's judgement", which
  has no threshold.

**Fix:**
- 18 gates SHD-1, SHD-2 and SHD-3 verbatim, with the decision-12 controls ("treated as opaque", "left in the depth maps", "kept opaque
  in the TLAS").
- 13 gates OVF-1 on the unlit rigs. 14, 15, 16 and 17 gate the lit form, mean abs ≤ 2e-3.

**M4. Two negative controls cannot fail, so the runner refuses the gate.**
- **OIT-1:** the control is "reference composited in submission order" (`12:58`). It is keyed on `oit-planes-1` (`04:67`, `09b:71`,
  `13:72`), and with one fragment per pixel submission order equals depth order. The control therefore passes, and the runner exits 3
  when a control passes (`04:100`). As keyed, OIT-1 can never turn green.
- **OIT-5:** after ticket 11 the engine sorts every quad order. The decision-12 control "unsorted submission … reported" then renders
  the same image as the gated capture (`11:69-70` asserts generated == sorted). Ticket 11 proposes `--debug-transparency-corrupt
  unsorted`, but no ticket owns it (M7).

**Fix:**
- The OIT-1 control is evaluated per gate on the rigs where it can fail: `-2`, `-3`, `-4` and `oit-occluded`, where planes
  interpenetrate. `oit-planes-1` stays in the gate without that control, or gains a second control (alpha not premultiplied).
- The OIT-5 unsorted arm is the corrupt switch, owned by 03.

**M5. Presence and activation contradict the spec and each other.**
- (a) Ticket 22 adds a pass "Transparent candidates" (`22:24`, `22:90`). Ticket 08 shows such a pass cannot honour the joint overflow
  gate and builds the list inside "Meshlet candidates" (`08:108-112`).
- (b) The spec says "Presence counts referenced blended materials (instances), not library entries" (`spec.md:194`). `blendCount_`
  counts `materials_`, library included (`06:104-105`; same semantics as `emissiveCount_`, `scene_store.cpp:341-353,880`), and 22 uses
  it as the presence fact (`22:16-18`).
- (c) While the `c28` candidate kernels compile, 08 runs the base kernels (`08:37-39`), so blended instances stay in the opaque list.
  13 likewise keeps base overflow pipelines (`13:22-23`). Blended surfaces are then drawn **opaque** during activation. That
  contradicts decision 11 ("nothing falls back to a wrong image silently") and spec `:201-204`. It makes 22's acceptance "the pane
  never appears opaque … in a 60-frame capture sequence around a toggle" (`22:96-98`) fail by construction.

**Fix:**
- 22 drops the extra pass.
- Presence is a per-instance count of BLEND-material slots maintained by SceneStore, or the spec is corrected by the planner.
- While the `c28` variants are not final, blended instances are excluded by a cheap always-compiled path or the toggle prewarms them.
  Otherwise 22's acceptance must accept "pane opaque" frames by an owner decision.

**M6. The lit indexed-overflow path cannot reach its bindings.** 13 draws through `SceneRenderer::encodeOverlay` → `encodeForward`
(`13:31`). That function binds the scene renderer's own `arguments_` table for Vertex|Fragment (`scene_renderer.cpp:651`) and sets the
viewport to `frame_.width/height` (`:652`). The lit fragment of 14–17 needs bindings that table lacks:
- `GPUTransparencyParams`;
- the selected light list and the second `FrameConstants` (`14:51-52`);
- TLAS and intersection table, DDGI atlases, fog buffers.

Yet 14:66-68, 15:56-57, 16:38-39 and 17:40-41 all claim "same body through 13". **Fix:** 13 encodes the ICB from
`TransparencyPasses` with its own table: a new `SceneRenderer` entry that takes a table and a viewport. Alternatively the Transparency
table is a superset of `arguments_`, with slots frozen (M8). Add one lit OVF-1 fixture.

**M7. Ticket 03 does not own the option, report and support surface the gates need.**
- **Options used by gates or controls but missing from 03's table (`03:36-50`):**
  - `--debug-oit-order` (decision 12 OIT-2, spec `:414`; 04 replaces it by creation order, `04:127-128`);
  - `--debug-imageblock` (07);
  - `--debug-oit-skew` (09b);
  - `--export-fog` (17; spec `:415`);
  - corrupt values `unsorted` (11) and `overflow-opaque` (13);
  - `--material-toggle-every` on the transparency bench (22; today refused outside the specular grids, `launch_options.cpp:1385`).
- **Report:** schema 13 lacks:
  - `memory.categories`, which the spec says 03 lists (`spec.md:417-418`). Without it decision 13's MiB budgets and 22's "≤ 20 MiB"
    gate (`22:82-83`) cannot be evaluated;
  - `capped_triangles` (B2);
  - `unsorted_frames` (11).
- **Support table:** it is said to copy "Declared approximations" literally, yet misses spec approximation 3 (MetalFX denoised),
  approximation 10 (4 M cap), approximation 11 "particle lighting isotropic", "particles absent on the legacy path" (approximation 9),
  and "overflow frames not sorted" (11 finding 3, 13:91). The completeness test (`03:98`) would therefore certify an incomplete table.

**Fix:** 03 owns every option, report field and support id above. Each feature ticket only fills them.

**M8. Four parallel tickets edit the same Transparency contract.**
- 14, 15, 16 and 17 each change the `transparency_lit_fs` signature and the module's argument table. Each "proposes" slots (14:170
  buffers 17–25 / textures 1–6; 15:51; 16:34; 17:34). 10 takes buffer 16 (`10:16-17`).
- 14 repurposes `GPUTransparencyParams::reserved[0..1]` for `physicalGI` and `sunAngularRadius` (`14:61-63`). Ticket 02's rule is that
  a ticket needing a field comes back to 02 (`02:3-4`).
- 17 says "whichever lands second adds the one call to the other's fragment" (`17:3-4`).

**Fix:** freeze in 02, or in 09b before 14–17 start:
- the Transparency argument-table slots per stage (object 10–15 and `MR_TEX_HIZ` = texture 0 are taken by the meshlet object stage,
  `meshlet.metal:36-40`);
- the fragment signature;
- the two `GPUTransparencyParams` fields.

**M9. Ticket 18's dependencies are false.** Its acceptance `blend-ghost` needs the pane out of the visibility buffer and drawn by
nothing opaque ("needs ticket 08 … rerun after 09", `18:93-94`). It runs through `tools/f16_check.py` and the F16 bench (04), and reuses
16's `gi-room`. The header lists only 06 (`18:2`). **Fix:** Blocked by 04, 08, 09b (06 kept). The `gi-room` geometry is defined in 18
or in a shared bench helper.

## Minor

- **m1. The OIT plane rigs do not cover the whole screen.** Ticket 04's "every plane covers the whole screen" (`04:41`) is false: the
  backdrop is at view depth 8 m. For P0 (yaw 25°) the plane depth is `t = 5cos25/(cos25 − sin25·dx)`, which exceeds 8 for NDC
  x > 0.78. About 11 % of the screen therefore holds no P0 fragment; P1, P6 and P7 lose regions the same way. Ticket 10's acceptance
  "`oit-planes-1…4`: `covered_pixels_last` == active-region pixel count" (`10:68`) fails by construction on `oit-planes-1`. State the
  occluded region in 04 and compare `covered_pixels_last` with the reference's covered count.
- **m2. OIT-2 has no tie band.** An exact float depth tie resolves by submission order ("in front", R57), so 0 ULP can fail on isolated
  pixels near the intersection lines (rare; S2 saw none). The reference should report the exact-tie pixel count and the gate should
  require it to be 0.
- **m3. The 09a composite does not declare its read.** It declares only `hdr = b.write(hdr, ShaderWrite, StageDispatch)` (`09a:31-32`).
  An in-place read-modify-write must also declare `b.read(hdr, ShaderRead, StageDispatch)`, the pattern of "Material resolve"
  (`visibility_renderer.cpp:567-570`).
- **m4. Stale text that contradicts the current inputs.**
  - 02 finding 4 and 12 status / finding 1 say decision 01, decision 03 and S1/S4 are absent. They now exist:
    `bench/results/f16-spike/m5max-macos27.2-f16-s{1,4}.json`, `docs/opt-log.md:2610`.
  - 15 "no fallback is fixed" (`15:127`): the fallback is fixed (spec `:276-279`, decision 06 "Linking").
  - 16 proposed addition 1: decision 12 now names `--lighting clustered`.
  - 20 "decision 04 names none": decision 04 names the lag control (`04:71-74`).
  - 03 status "defaults wait for the owner".
- **m5. The index still lists ticket 09.** `00-index.md:24` names ticket 09 (blocked by 05, 07, 08). 14:2, 17:2, 19:2 and 22:2 say
  "Blocked by: 09"; the real dependencies are 09b (and 09a for 22).
- **m6. Ticket 06 depends on 03 without saying so.** It reads 03's `--transparency`, effective state and `alphaBlend` entry
  (`06:22-26,38-39,80-81`) but is blocked by 02 only.
- **m7. Tickets 07 and 02 drift from decision 01 and the spec.**
  - 07 finding 2 drops decision 01 answer 3 ("colour formats outside the measured set are refused until measured").
  - 02's `imageblockFits(…, colourBytes)` takes a pre-rounded sum (`02:62-63`). The spec puts `roundUp8(Σ colourBytes[])` inside the
    predicate (`spec.md:244-246`).

  One definition should be chosen.
- **m8. Ticket 14 gives the wrong `FrameConstants` size.** It uploads "a second `FrameConstants` (192 B)" (`14:52`); after 02 the struct
  is 200 B.
- **m9. Ticket 13 is larger than one agent-day.** It covers three opaque overflow pipelines with `c28`, one transparent indexed
  pipeline, the runner switch, four gates on the indexed path and three F15 overflow scripts. Split it into the opaque skip and the
  transparent indexed draw.
- **m10. OIT-4 is tested in one order only.** Decision 12 says "any order"; 10 tests only the generated order of `oit-absorbers`. Add
  `/order=sorted` and `/order=front`.
- **m11. OIT-2's creation order may not be the submission order.** SceneStore allocates slots per (class, mesh) bucket at `slotEnd()`
  (`scene_store.cpp:584-597`), so creation order equals submission order only if the bench builds the planes as one mesh per
  instance or one shared mesh, in that order. State it in 04, or use `--debug-oit-order` (M7).
- **m12. The OIT rigs run lighting passes they do not need.** They run with `--lighting-denoise custom` (`04:57-61`), which creates
  ShadowPasses, DirectLighting and ReflectionPasses (`engine.cpp:363-369`). The unlit image survives only because the composite adds
  nothing to lowered unlit materials. Say so, or use `--lighting-denoise off`, which is allowed with environment 0
  (`launch_options.cpp:1391`).

## Precision checklist per ticket

Global B3 (band estimator) is not repeated per row.

| ticket | failing items with reason | verdict |
|---|---|---|
| 01 | Gate complete: replicas 3 vs owner H1 5 (B3). Dependencies: fine. | fail |
| 02 | One contract owner: struct form contradicts decision 01 (M1); `imageblockFits` signature differs from spec (m7). Stale finding 4 (m4). | fail |
| 03 | Files/consumers: option, report and support surface incomplete (M7, M2, B2's `capped_triangles`). Stale status (m4). | fail |
| 04 | Fixture: plane coverage claim false (m1), creation-order assumption (m11). Negative control: OIT-1 control cannot fail on `oit-planes-1` (M4). Gate: OIT-2 uses creation order, not decision 12's `--debug-oit-order`. | fail |
| 05 | Gate complete: the validity metric "must equal" is still open (proposal only). Negative control: `submission-order` cannot fail on single-fragment rigs (M4). | fail |
| 06 | Dependencies: 03 missing (m6). Contract: presence by library count contradicts spec (M5b). | fail |
| 07 | Contract: drops decision 01's format refusal (m7). Files: the `--debug-imageblock` option has no owner (M7). | fail |
| 08 | Contract: per-class transparent ranges contradict the single stream (B1). Base kernels while compiling draw blended opaque (M5c). | fail |
| 09a | none in this lane beyond m3 (missing HDR read declaration) | pass |
| 09b | One result: per-class draws (B1). Negative control: OIT-1 on `oit-planes-1` (M4); nested-struct control of decision 01 missing (M1). Gate: OIT-2 without a tie count (m2). | fail |
| 10 | Feasibility: `covered_pixels_last` acceptance on `oit-planes-1` fails by construction (m1). Fixture: OIT-4 tested in one order (m10). | fail |
| 11 | Contract: class-major regions (B1). Negative control: `unsorted` switch has no owner (M4, M7). | fail |
| 12 | Gate and contract: violates owner K3 and decision 03 (B2). Dependencies and status stale (m4). | fail |
| 13 | Gate: OVF-1 not adopted (M3). Files: lit fragment bindings unreachable through `encodeOverlay` (M6). Base pipelines while compiling (M5c). Size above one day (m9). Per-class ICB states (B1). | fail |
| 14 | One contract owner: repurposes `GPUTransparencyParams` reserved words, proposes slots (M8). Gate: indexed equality called ungated (M3). Path matrix: MetalFX denoised → OUT ticket 21 (M2). Size stale (m8). Blocked by "09" (m5). | fail |
| 15 | Feasibility: LIT-2 fixture fails after 18 (B4). Timebox: says no fallback fixed although spec fixes one (m4). Path matrix: → 21 (M2). Shared contract (M8). | fail |
| 16 | Path matrix: MetalFX denoised → OUT ticket 21 (M2). Shared slots (M8). | fail |
| 17 | Files: `--export-fog` option has no owner (M7). Shared fragment and slots (M8). Blocked by "09" (m5). | fail |
| 18 | Gate: SHD-1..3 frozen but not adopted (M3). Dependencies: 04, 08, 09b and the `gi-room` fixture missing (M9). | fail |
| 19 | One result and contract: three per-class draws, spec's single stream only proposed (B1). Blocked by "09" (m5). | fail |
| 20 | Contract: B3 exclusion not implemented, defers to OUT 21 (M2). Stale control remark (m4). | fail |
| 21 | OUT: the claimed implementation of its exclusion by 03 and 20 does not exist (M2). | fail (exclusion) |
| 22 | Contract: extra "Transparent candidates" pass (M5a); presence semantics (M5b). Gate: MiB budget unevaluable without `memory.categories` (M7). Feasibility: "never opaque" acceptance contradicted by 08 and 13 (M5c). Path matrix: → 21 (M2). | fail |

## Counts

- Blockers: 4 (B1–B4).
- Major: 9 (M1–M9).
- Minor: 12 (m1–m12).
- Tickets of the lane: 22 active plus 21 OUT. Passing: 1 (09a). Failing: 21. Ticket 21's exclusion check fails (M2).
