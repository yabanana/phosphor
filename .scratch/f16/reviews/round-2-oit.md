# F16 plan — adversarial review, round 2, lane OIT core (2026-11-19)
Base: commit 910ce2d8 (`git rev-parse --short HEAD`, branch phase/f16).
Scope: tickets 01–20b and 22 (21 is OUT: checked that no Blocked-by line names it — none does; the only hit is slot 21 in 16), the
spec, decisions 00–03 and 10–13, checked against the code. Read-only; nothing built or run.

## Blockers

**B1. Run-time BLEND activation: directive N20's deferral is promised by 08, 13a and 03 but implemented by nobody; 22 specifies the
opposite, and presence can flip before the pass's own pipelines exist.**
- Evidence: 08 "A run-time edit that makes a material BLEND takes effect only once these kernels (and the Transparency pipelines) are
  final: until then the material keeps its previous opaque state … that deferral is implemented by ticket 22 (N20)"; 13a "22 includes
  them in the readiness it checks before applying the edit, N20"; 03 `transparency.deferred_draws` "plus frames of a run-time BLEND edit
  deferred until its pipelines are final (directive N20)". Ticket 22 instead: "until 08's `TRANSPARENCY` candidate kernels are final,
  'Meshlet candidates' runs its base kernels … they are drawn **opaque** in those frames … the window is measured here … Proposed
  additions 1 asks the owner" with option (c) = the N20 deferral as one alternative; its image-sequence acceptance treats exactly the
  N20 behaviour (BLEND-requested frames equal to `state=opaque`) as *violating frames* and makes that the control that must fail.
- No ticket designs the mechanism. The BLEND bit reaches the GPU the frame it is written (`SceneStore::setMaterial`,
  `src/renderer/scene_store.cpp:340-353` → `markMat`), and in that same frame it is read by the presence count (06), the TLAS option
  (18a, `shaders/rt_scene.metal:74-76`), the CSM caster scan (18b, `shadow_passes.cpp:256-263`), the light-list skip (18a,
  `local_light_scene.cpp:15-18`) and the candidate kernels (08). "Keeps its previous opaque state" therefore needs a pending-bit gate
  in SceneStore (or in `applyMaterial`), which no Contracts line names.
- Second defect in the same ticket: 22 flips `present` from the instance count alone ("present = transparency effective &&
  blendedInstances > 0") and says "While deferred, the pass still runs its clear and resolve". In the run-time case the tile clear,
  resolve and composite pipelines of 09a are themselves not final on that frame (09a requests them final-only), so the pass is in the
  graph but records nothing: Metal drops the empty encoder and the next timed unit loses its timestamp (CLAUDE.md mesh-path rule;
  decision 11 "A pass that exists always records something").
- Fix: give 22 (or a split 22a, one agent-day) the N20 mechanism: SceneStore keeps a requested-BLEND set whose GPU records and counts
  keep bit 4 clear until `TransparencyPasses::ready(kinds)` is true (08/11 kernels, 13a overflow pipelines, 09a/09b/13b/14a pipelines,
  18a's full-payload sun kernel when RT shadows are on); presence flips only on that frame; count the held frames in `deferred_draws`.
  Rewrite 22's image-sequence acceptance to "BLEND-requested frames equal `state=opaque` until the ready frame, then `state=blend`; 0
  frames equal `state=absent` or a mixture", control = the same run with the gate disabled (debug switch, 03) must show frames drawn by
  base kernels. Delete Proposed addition 1 (N20 already decided it).

## Major

**M1. Two owners of the Transparency argument tables, `transparency_bindings.h` and `GPUTransparencyParams` (02 vs 14a, with 09a
caught in between).**
- 02: "Transparency pass argument tables … declared … in a new portable header `src/renderer/transparency_bindings.h` created by THIS
  ticket … later tickets bind and read these slots, they never re-declare them", texture 7 `TF_TEX_PYRAMID`, 8 `TF_TEX_OPAQUE_DEPTH`;
  `GPUTransparencyParams` already holds `PHYSICAL_GI` 128, `sunAngularRadius` (128), `corrupt` (132), `skewIterations` (136),
  `reserved` (140).
- 14a: "Fragment argument table (owned by this ticket). New portable header `src/renderer/transparency_bindings.h`", textures "7–9
  reserved for the raster transport", "09b's tables (created with `MR_BIND_COUNT` = 17 and 1 texture …) are recreated with these counts
  by this ticket", and Proposed addition 1 asks 02 for the three fields "leaving `u32 reserved[2]` at 136" — which collides with 02's
  `skewIterations` at 136. 09a meanwhile creates the tables "with ticket 02's bind counts (28, 10)".
- Fix: 14a references 02's header and tables only; delete its table, the "recreated" sentence, the texture 7–9 line and Proposed
  addition 1; keep only the `TRANSPARENCY_FRAGMENT_ARGS` macro (signature) as 14a's.

**M2. Option values and debug constants used by gates are not in their single owner (03 / 02); one 03 refusal makes a gate's control
unlaunchable.**
- 18a and 18b use `--debug-transparency-corrupt caster-opaque` for SHD-1 and SHD-2; 03's table names `shadow-opaque` (SHD-1) and
  `csm-caster` (SHD-2) and has no `caster-opaque`; 04's runner row uses 03's names. 18a's Proposed addition still asks 03 for it.
- 20b uses `reactive-limit-1` (measured B2 variant); 03 does not list it (20b Proposed addition 1).
- 18a/18b add `RT_CORRUPT_BLEND_OPAQUE = 4`, `RT_TRANSMITTANCE_BLEND_OPAQUE = 1u << 2`, `SHADOW_CORRUPT_BLEND_DEPTH = 3` to
  `gpu_types.h` (`:388-391`, `:401-402`, `:832-834`); 02 claims to be "single owner of every … shared constant" and lists none of them.
- 03 refuses "`reactive-off` without `--upscaler temporal`", but 20a's `reactive-pane-denoised` gate runs `--upscaler native
  --lighting-denoise metalfx` and its negative control is `reactive-off`: the launcher rejects the control, so the gate's control cannot
  fail by measurement.
- Fix: pick one name per control in 03 (e.g. keep `shadow-opaque`/`csm-caster` and rewrite 18a/18b, or replace both by
  `caster-opaque`), add `reactive-limit-1`, change the `reactive-off` refusal to "without `--upscaler temporal` or `--lighting-denoise
  metalfx`"; add the three corruption constants to 02's constant list.

**M3. The runner's gate-id table (04) omits four frozen decision-12 ids.**
- Decision 12 (header: "Gates added before any measurement (round 1): SHD-1..3, OVF-1, PAR-4b, PAR-6, PAR-7, RAS-6, PYR-1") and its
  tables contain RAS-6, PYR-1, PAR-6, PAR-7. 04's gate "every gate id of decision 12 (31 ids: OIT-1…5, OVF-1, LIT-1…3, SHD-1…3, FOG-1…2,
  RAS-1…5, PAR-1…3, PAR-4, PAR-4b, PAR-5, DEC-1…6)" and its runner table (RAS-1…5; PAR-1, 2, 3, 4, 4b, 5) stop at 31. The
  `THRESHOLDS`-equals-second-literal-copy test therefore freezes an incomplete table, and `--expect green` can turn green with the four
  gates missing.
- Fix: 35 ids; rows RAS-6 (29), PYR-1 (23), PAR-6 and PAR-7 (35b), each `pending` until its ticket.

**M4. "Transparent order" pass: 11 says it does not exist, 22 and the spec declare it.**
- 11: "the transparent list written by that pass ['Meshlet candidates'] follows it with no new graph pass". 22: "`if (transparency_ &&
  transparency_->present())` adds 'Transparent order' (11), 'Transparency' and 'Transparency composite'"; absence acceptance "no pass
  named … 'Transparent order'"; Blocked by "11 — the 'Transparent order' pass whose presence follows the same bit". The spec's pass table
  still lists "Transparent order | compute".
- Consequence: 22 declares a pass with no producer, and the 22 → 11 edge is false (11's kernels are prewarmed by 08's rule, as 11 states).
- Fix: remove "Transparent order" from 22 (declaration, absence check, blocker) and from the spec's pass table; the sorted list is an
  output of "Meshlet candidates".

**M5. The index is not a copy of the ticket lines; its critical path and parallel lanes are wrong.**
- `00-index.md` 13a: "01, 02, 03, 04, 08, 11, 12" — ticket 13a: 08, 02, 03, 04, 01. 13b: "02, 08, 09b, 11, 12" — ticket 13b: 13a, 09b,
  10, 05, 02, 03, 04, 01 (13a and 10 missing, 11/12 not in the ticket). The critical path "… 10 → 11 → 12 → 13 → 14a …" names the
  removed ticket 13 and routes 14a through 11 → 12, which no ticket line requires (14a ← 13b ← {13a, 10}). "Parallel lanes once 09b
  lands: {10, 18a, 20a, 22, 24}": 22 also waits for 13b (and, until M4 is fixed, 11). 22 names "13b — the `c28` opaque overflow
  pipelines", which are 13a's.
- Fix: regenerate the index table from the Blocked-by lines, recompute the longest path (topological sort), fix 22's 13b → 13a/13b.

**M6. Raster order of mesh-shader primitives is assumed, never verified, and a failure would be routed to the wrong fallback.**
- Every F16 spike drew with `drawPrimitives` (`bench/f16_spike/s1_capacity.cpp:188-190`, `s2_mlab.cpp:270`, `s3_cost.cpp:104`,
  `s4_partial_render.cpp:256-261`); the project's raster-order precedent is the indexed DI-receiver pipeline
  (`shaders/forward_surface.inc:256-262`). The meshlet path emits primitives from many object/mesh threadgroups
  (`shaders/meshlet.metal:366-373`, prefix compaction per SIMD-group). Within K rows order does not matter (OIT-2), so 09b's gates cannot
  see it; beyond K the back-to-front contract of decision 02 answer 4 and OIT-5 (10, 11, 19) depend on primitives rasterising in
  candidate-list order. The first symptom would be an OIT-5 failure in 10/11, whose declared fallback is A5 (weighted blended OIT) —
  not 09b's ready fallback (draw blended instances through `transparency_vs` + ICB every frame, the spikes' pipeline shape).
- Fix: gate it where both paths exist: in 13b, `oit-quads/order=sorted` meshlet capture == its `--variant overflow` capture, 0 ULP
  (one bucket: ICB order = slot order = back to front; currently only "reported"); state in 10/11 that an OIT-5 failure is first tested
  against that pair, and that a mesh-order failure takes 09b's fallback, not A5.

## Minor

- **m1. Redundant render state prescribed (validation gates fail as written).** 09b sets `setCullMode(CullModeNone)` at encoder start
  and 13b's `encodeIcb` sets "ONE state — winding counter-clockwise, `CullModeNone`"; `CullModeNone` is Metal's default, and the
  validation layer rejects redundant state (CLAUDE.md; tracked state in `scene_renderer.cpp:661-675`, reset at `:721`). Fix: track state as
  `encodeForward` does (set only the winding).
- **m2. 17's `--rt off` matrix column cannot launch.** "rerun with `--rt off --shadows csm --lighting brute`": the launcher refuses any
  non-legacy `--lighting` without RT (`src/core/launch_options.cpp:1371-1372`). Use `--lighting legacy` (fog still creates
  `DirectLightingPasses`, `engine.cpp:365`).
- **m3. Gate-only edges that lengthen the critical path.** 04 ← 06 (the rigs can set `MATERIAL_FLAG_BLEND` from 02 directly on the
  library `GPUMaterial`; 06 then runs beside 04: −1 ticket on the longest path); 11 ← 10 (OIT-5's ROI is the reference's `count.npy`,
  not the engine mark); 14a ← 13b (only the lit OVF-1 gate; move it to an acceptance rerun or into 15a/16/17, which already wait for
  44c).
- **m4. 19 vs 05 on the reference.** 19: "for overflow pixels the reference applies the merge rule of the spec"; 05: "The tool never
  models the row merge". Decision 12 OIT-5 is measured against the exact composite: fix 19's sentence.
- **m5. Unnamed kernel slots/buffers.** 12's `tAdmitted` and triangle-count channel have no `MB_T_*` slot (08 uses 14–17, 11 18–19);
  11's extra "visible transparent slots" channel grows `groupSums` again without saying so (`mesh_renderer.cpp:264`).
- **m6. 22's hitch negative control may not fail.** `--pipeline-sync` with the targeted archive turns the compiles into archive
  lookups (09a/09b/13a/14a descriptors are archived); add `--no-pipeline-archive` to the control so `hitches >= 1` is guaranteed.
- **m7. Declared approximations without a support id in 03.** 14b "transparent-module" declaration; 15b "a blended surface casts no
  shadow on a transparent fragment" (CSM); 18b "COLOR_0 alpha is not available in the transmit stages"; 16 thin-subsurface back lobe on
  blended surfaces; 22's run-time activation behaviour. 03 says a name missing there is added there first.
- **m8. 01 is two agent-days in one file** (01a + 01b, "Two deliverables of about one agent-day each"); split into two files with
  separate status lines. 01b step 6 elides its command (`… with the frozen manifest`): write it out.
- **m9. 13b's OVF-1 feasibility ignores the opaque background.** In an overflow frame the backdrop is drawn by "Visibility overflow
  fallback" (`visibility_renderer.cpp:615-633`, fast-module forward fragment) while the meshlet frame resolves it in the exact module
  (`forward_variants.cpp:102-104`; the unlit rigs are feature scenes). Add the precondition `/bg=1` meshlet == `/bg=1 --variant overflow`
  0 ULP before OVF-1 is evaluated.
- **m10. 09a does not gate its pipeline requests.** 09a constructs `TransparencyPasses` whenever `visibility && transparency`; 22's
  absence check requires `pipelines.requests` equal to main's. 09a must request only on presence or declaration.
- **m11. Stale references to the removed ticket 13** in 14a ("13's indexed draw/table"), 15a, 15b, 16, 17, 19, 22 ("13 for the `c28`
  overflow pipelines"); name 13a or 13b.
- **m12. OIT-1 control substitution not recorded in decision 12.** 04/09b replace decision 12's control ("reference composited in
  submission order") by `not-premultiplied` on `oit-planes-1`; legitimate, but decision 12's common rule says a fixture whose control
  cannot fail is redesigned. Record the per-key control as a decision-12 clarification.
- **m13. 19 gates LIT-1 on a normal-textured rig** (`cull-lit`, constant normal texture) while decision 12 restricts LIT gates to
  "featureless untextured materials"; argued (constant texel) but a deviation: record it or use the untextured form plus a facing
  check.
- **m14. Pass-3 material filter unspecified.** `meshletObject` keeps `materialPass = Pass == 0u || (Pass == 2u ? masked : !masked)`
  (`shaders/meshlet.metal:366-367`); for the new `Pass == 3u` a blended material with `alphaCutoff > 0` (possible through
  `MaterialComponent`, which carries both fields, `components.h:59-79`; 06's rule covers descriptions only) would be dropped. 09b should
  set `materialPass = true` for Pass 3 or 06 should enforce cutoff 0 for blend on the ECS path.
- **m15. Small contract gaps.** 02's `FrameConstants` consumer list misses the copy in `scene_renderer.cpp:232`; 22 adds a graph-key
  member `transparencyResources` that 09a already adds ("the graph key gains `transparency_->version()`").

## Precision checklist per ticket

Items: 1 one result / ≈1 day / one owner; 2 file:line and consumers; 3 fixture; 4 reference; 5 gate complete; 6 negative control;
7 feasibility; 8 path matrix; 9 effect on existing images; 10 cost/band/budget; 11 exact commands; 12 timebox/fallback; 13 real
dependencies.

| ticket | failing items | verdict |
|---|---|---|
| 01 | 1 (two deliverables, m8); 11 (01b step 6 elided) | fails |
| 02 | 1 (single-owner claim contradicted by 14a, M1); 2 (missing `scene_renderer.cpp:232`; corruption constants of 18a/18b absent, M2) | fails |
| 03 | 2 (option values used by 18a/18b/20b missing; `reactive-off` refusal blocks 20a, M2; support ids missing, m7) | fails |
| 04 | 5 (31 instead of 35 gate ids, M3); 13 (04 ← 06 gate-only, m3) | fails |
| 05 | — | passes |
| 06 | — | passes |
| 07 | — | passes |
| 08 | 13 (relies on 22 for N20, which 22 does not deliver, B1) | fails |
| 09a | 2 (pipeline requests not gated on presence, m10); 12 (no rule for the frame where the pass is present but its pipelines are not final, B1) | fails |
| 09b | 12 (fallback does not cover mesh primitive order, M6); 2 (Pass-3 `materialPass`, m14); redundant cull state (m1) | fails |
| 10 | 12 (OIT-5 failure routed to A5 without the order test, M6) | fails |
| 11 | 13 (11 ← 10 gate-only, m3); 2 (`groupSums` growth unstated, m5) | fails |
| 12 | 2 (`tAdmitted` / triangle channel slots unnamed, m5) | fails |
| 13a | 13 (index row differs from the ticket line, M5) | fails |
| 13b | 7 (opaque background path ignored, m9); 13 (index row differs, M5); redundant cull state (m1); 5 (sorted beyond-K pair reported, not gated, M6) | fails |
| 14a | 1 (claims ownership of 02's header/tables/fields, M1); 13 (13b only for one gate, m3); stale "13" (m11) | fails |
| 14b | 2 (support id "transparent-module" not in 03, m7) | fails |
| 15a | — (stale "13", m11) | passes |
| 15b | — (stale "13", m11) | passes |
| 16 | — | passes |
| 17 | 8 (`--rt off --lighting brute` refused by the launcher, m2) | fails |
| 18a | 6 (control `caster-opaque` not in 03; constants not in 02, M2) | fails |
| 18b | 6 (control `caster-opaque` not in 03, M2) | fails |
| 19 | 4 (reference "applies the merge rule", contradicts 05, m4); 5 (LIT-1 on a textured rig, m13) | fails |
| 20a | 6 (denoised control refused by 03's `reactive-off` rule, M2) | fails |
| 20b | 2 (`reactive-limit-1` not in 03, M2) | fails |
| 22 | 1, 5, 12, 13 (N20 not implemented and gated the other way; presence before pipelines final, B1; "Transparent order" pass and 22 ← 11, M4; 13b for 13a's pipelines, M5; hitch control, m6) | fails |

## Counts

Blockers 1, Major 6, Minor 15. Tickets passing the checklist: 05, 06, 07, 15a, 15b, 16 (6 of 27).
