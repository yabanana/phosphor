# 13a: Indexed overflow, part a: the three opaque overflow passes skip transparent instances
Roadmap: F16.1   Blocked by: 08 — the joint overflow gate and the `slotTransparent` predicate; 02 — `MAX_FUNCTION_CONSTANTS` 12 (the lit overflow fragment pipelines carry up to 11 constants with `TRANSPARENCY`) and the bit rule of N6; 03 — `--debug-transparency-corrupt overflow-opaque`; 04 — rigs (incl. the lit variant `/light=1`), runner and its `--variant overflow` switch (implemented by 04, directive S5); 06 — `blendMaterialCount()` / `heldBlendMaterialCount()`, the counts on which the `c28` overflow pipelines are requested (planner decision 2; already reached through 08); 01a — lock, band tool, `tools/f16_exact.sh`; 01b — base references   Blocks: 13b, 18a, 20a, 22, 24, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device (wave 8, 2026-11-25: a2cc7557; residues W5-R2, W8-R6, W8-R7, W8-R8): doctests, MSL syntax and CPU gates green on the merged tree; review running; no box is ticked — the twins compiling and becoming final, the forced-overflow captures against `/bg=1`, the lit checks, validation and the identity battery wait for the final battery. STAGED: the skip runs only with `--debug-meshlets > 0` until 13b. Planning status before writing: ready (round 3 corrected) — split from ticket 13 (review m9: one agent-day each; 13b draws the transparent instances indexed and
gates OVF-1). Nothing written yet. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): 18.13a.a2 / a3 PASS on the pre-13b marker tree (`oit-planes-4` and `oit-quads` `--variant overflow` equal their `/bg=1` twins, 0 ULP; controls a5 / a6 differ), 18.13a.b1-b16 PASS on the final binary (lit `shadow-position` and `direct`, overflow and meshlet mode equal to the `/bg=1` twins; the `overflow-opaque` controls differ on 308 408 of 308 408 plane pixels and log `overflow skip not served` only there), 18.13a.c3-c8 PASS, 22.13b.e1 `--validate` PASS, rows 16.2-16.4 PASS (attempt 5, carried); verified on M5 for its gates

Objective: in a frame where either candidate list overflowed (08's joint gate), the three opaque indexed-overflow passes — "Visibility
overflow fallback", "Indexed overflow receiver prepass", "Indexed overflow material receivers" — skip transparent instances in their vertex
stage, so blended surfaces never become opaque surfaces, shadow receivers or DI receivers in an overflow frame; with 13b not landed yet,
the forced-overflow capture of a blended rig equals its `/bg=1` capture.

Contracts touched:
- Opaque skip, behind `kTransparency & TRANSPARENCY_BLEND` (undefined ⇒ 0 ⇒ code absent, `shaders/variants.def:22-26`; the predicate is 08's
  `slotTransparent`, which 24 extends with the raster-transport bits):
  - `shaders/forward_surface.inc:23-66` `forward_surface_vs` (and its `_vc` twin, same text under `SFV_VC`): new parameter `const device
    GPUMaterial* materials [[buffer(3)]]` (already bound for both stages by `SceneRenderer::encodeForward`,
    `src/platform/metal/scene_renderer.cpp:651`); `if ((kTransparency & TRANSPARENCY_BLEND) != 0u &&
    slotTransparent(materials[gi.materialIndex])) out.position = float4(2, 2, 2, 1);` — every vertex of the instance outside the clip
    volume: the triangles are rejected before rasterisation.
  - `shaders/forward_plain.inc:18-49` `forward_vs` (and `_vc`): the same two lines.
  - Pipelines that run them in overflow frames: "Visibility overflow fallback" (`src/platform/metal/visibility_renderer.cpp:615-633`,
    served by `features_.serve(…)` at `:254`; unlit `forward_vs` / `forward_surface_fs` or lit `forward_surface_vs` /
    `forward_surface_lit_fs`), "Indexed overflow receiver prepass" (`src/platform/metal/shadow_passes.cpp:594-596`, `receiverDesc`
    `:39-44`), "Indexed overflow material receivers" (`src/platform/metal/direct_lighting_passes.cpp:258`, `receiverDesc` `:67-70`). Each
    requests its descriptor with `c28:u=1` (bits 0–2 only: these are NOT Transparency-pass pipelines, so bit 3 `TRANSPARENCY_FRAGMENT` is
    never set on them, directive N6; the raster-transport edit of `shadeSurface` keyed on bit 3 therefore never reaches them) while the
    transparent list is enabled (08's condition), requested **with `loading = true`** at scene load when the scene declares a blended
    material (prewarm; archive hit expected from the targeted update) and non-blocking on the first later frame that meets the same rule:
    transparency effective and DECLARED or HELD blended materials (06's `blendMaterialCount() + heldBlendMaterialCount() > 0`; planner
    decision 2: never on applied instances, which would deadlock the R7 gate). Accessors (directives R7, R20; names as 22 requests them): each owner — `VisibilityRenderer`
    (fallback), `ShadowPasses` (receiver prepass), `DirectLightingPasses` (DI receivers) — exposes `void requestTransparentOverflow(bool
    loading)` and `bool transparentOverflowReady() const` (its `c28` handle `isFinal`; true when the module does not exist); ticket 22
    calls the requests and ANDs the three readiness values into the condition that opens 06's BLEND gate. Since the gate applies a BLEND edit only when they
    are final and declared scenes prewarm them, an overflow frame never runs a base overflow pipeline while an applied blended instance
    exists, and no non-final `c28` pipeline is ever bound.
- Negative control switch (ticket 03): `--debug-transparency-corrupt overflow-opaque` requests the overflow pipelines without `c28` (the
  skip compiled out), so blended instances are drawn by the opaque overflow passes again.
- Pipeline constant count: the lit overflow fragment pipeline carries 3 axes + salt + 22 + 23 + 25 + 26 + 27 + 28 (+ 29 with decals) <= 11,
  within ticket 02's limit of 12.
- Targeted archive update: the `c28` variants of the three overflow pipelines per fixture (4–6 descriptors: unlit and lit fallback,
  receiver prepass, DI receivers; `_vc` twins with 14b).
- No graph pass, barrier or graph-key change (the three passes exist already in every frame that can overflow).

F16 path matrix:
- meshlet: unchanged (the skip runs only in the overflow passes' vertex stage). indexed overflow: this ticket.
- forced Apple9: `oit-planes-4 --variant overflow` with `--force-family apple9 --pipeline-sync` equals its `/bg=1` overflow capture (unlit
  rig: no preset-dependent pass, directive N2).
- `--rt on/off`: unlit rigs at `--rt off`; the lit check below runs `--rt on --shadows rt --lighting clustered` on `oit-planes-4/light=1`.
- reconstruction (native, MetalFX temporal; MetalFX denoised excluded by owner B3): N/A — overflow passes precede reconstruction.
- fog/atmosphere/clouds: N/A (17 reruns FOG-1 with `--variant overflow` after 13b).
- mirrored instances: N/A — the skip is per instance, independent of facing (19 runs its rigs with `--variant overflow`).
- runtime activation: 22 (`activation-toggle` with forced overflow; the `loading` request; the three `transparentOverflowReady()` in the
  gate condition).
- partial render: 12 (admission read by 13b's `transparency_vs`, not by these passes).
- async-compute and graph-transients: `oit-planes-4 --variant overflow` with each flag == plain overflow capture, 0 ULP; split encoding N/A.
- scenes without the feature: the overflow pipelines without `c28` are unchanged (descriptors byte-identical); the three F15 overflow
  scripts still PASS with unchanged numbers.

Fixtures: ticket 04's rigs `oit-planes-4`, `oit-quads` and their `/bg=1` twins with `--variant overflow` (`--debug-meshlets 1
--debug-meshlets-corrupt count`, directive A11: every frame overflows because the capacity is 0, `mesh_renderer.cpp:340-342`; 1280×720, 8
frames, frame 7, seed 1, `--pipeline-sync`); **lit check (directive S5, OIT review M2): ticket 04's lit variant
`oit-planes-4/light=1` and its `/bg=1` twin** — lit materials (backdrop checker, planes at a quarter of their table colour, alphas
unchanged), planes of half extent 2 m covering 308 408 px, one point light at (0, 1, −1.5) of 20 W/sr, range 100 m, environment 0; by
04's computed geometry no plane lies between the light and any backdrop point, so the planes (opaque TLAS instances until 18a) cast no
visible shadow and `direct` is positive on every backdrop pixel; command = 04's capture command with `--rt on --shadows rt --lighting
clustered --gi off --reflections off --ao off --lighting-denoise off` (environment 0: `src/core/launch_options.cpp:1391` does not apply;
`--lighting clustered` with `--rt on`, `:1371-1373`), captured with `--capture-linear-signal shadow-position` (signal 4,
`shadows_->worldPosition()`, `src/app/engine.cpp:2437`; needs a lighting producer, `:1408`) and `direct` (signal 2,
`directLighting_->direct()`, `engine.cpp:2436`; needs `--lighting` not legacy, `:1406`), in meshlet and overflow modes.

Reference: the engine's own `/bg=1` overflow capture (no blended instance at all) and the meshlet captures of the same rig.

Gates (no decision-12 id applies to the skip alone; OVF-1 needs the transparent draw and is 13b's):
- [x] `oit-planes-4 --variant overflow` and `oit-quads --variant overflow` == their `/bg=1 --variant overflow` captures, 0 ULP — negative
      control `overflow-opaque`: the same capture must differ from `/bg=1` on every pixel covered by a plane (the planes are drawn opaque
      and occlude the backdrop). — final battery (attempt 6): evidenced on the pre-13b marker tree (18.13a.a1-a6); the equality cannot hold on the final binary, where the planes are drawn
- [x] Lit check (S5): the overflow `shadow-position` and `direct` captures of `oit-planes-4/light=1` equal those of its `/bg=1` twin in
      overflow mode, 0 ULP, and the meshlet captures equal the meshlet `/bg=1` captures, 0 ULP (the planes are neither shadow receivers
      nor DI receivers; they shadow nothing visible, 04's segment test) — negative control `overflow-opaque` (planes drawn opaque by the
      three overflow passes): on the 308 408 plane pixels minus a 1-pixel silhouette band, `shadow-position` shows the plane's position
      (z in [−0.845, 0.845] m instead of the backdrop's −3 m: every pixel differs) and `direct` shows the plane's DI receiver value,
      expected 0 (the light lies behind every plane's camera-facing side, N·L < 0) where the `/bg=1` value is positive: every pixel must
      differ; a control pixel equal to its `/bg=1` value is reported (the control must fail on 100 % of the ROI). — final battery (attempt 6): 18.13a.b1-b16 PASS; the control captures differ from their `/bg=1` twins on exactly 308 408 pixels (all plane pixels; counted by hand from the attempt-6 raw PFMs, not a step)
- [x] Readiness (R7, R20): host check that `transparentOverflowReady()` is false until the `c28` handle is final and that
      the served overflow pipeline is the `c28` one on every frame with an applied blended instance (debug assertion, exercised by the
      captures above with `--pipeline-sync`) — negative control: a run with `--debug-transparency-corrupt overflow-opaque` (the base
      pipelines served) trips the assertion's log line `overflow skip not served` and differs from `/bg=1` as above.
- [x] `fallbackDraws == 0`, API + shader validation 0 messages on `oit-planes-4 --variant overflow` (shader validation only without
      `--rt on`); `tools/f15_lobe_guide_overflow_check.sh`, `f15_subsurface_overflow_check.sh`, `f15_transport_overflow_check.sh` PASS with
      the base numbers (no blended material: base pipelines).

Feasibility: the ICB already draws every visible instance in overflow frames; a vertex-stage reject is one material load and a compare per
vertex (materials are bound for the vertex stage by `encodeForward`); clipped triangles produce no fragment and no depth.
Identity: scenes without blended materials: 0 px (`visual_check` 8 benches + graph flags, F13/F14 corpus, `f15_check`, the three F15
overflow scripts), descriptors byte-identical, `tools/f16_exact.sh` byte-identical to `build/f16-baseline/exact` and `exact-apple9`.
Determinism: bit-reproducible.
Cost: normal frames: none (the overflow passes record empty ICB executions as today); overflow frames: one load per vertex of every visible
instance (rare, F5 overflow only). D2: the skip is compiled out without `TRANSPARENCY`; band once with `tools/f16_band.py` defaults
(5-replica paired rotation, median of the per-replica GPU p95 deltas <= 0.10 ms, absolute <= 16.67 ms, quiet gate) because
`forward_surface.inc` and `forward_plain.inc` changed (metallib change).
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); `python3 -I tools/f16_check.py
--run --expect red --variant overflow --only oit-planes-4 --only oit-planes-4/bg=1 --only oit-quads --only oit-quads/bg=1 --out
build/f16-check/t13a` (≈1 min GPU; lock and `--pipeline-sync` by the runner) and the control rerun with
`--extra=--debug-transparency-corrupt --extra=overflow-opaque`; the lit check through the runner: `python3 -I tools/f16_check.py --run
--expect red --only oit-planes-4/light=1 --only oit-planes-4/light=1/bg=1 --signal shadow-position --out build/f16-check/t13a-lit`, the
same with `--signal direct`, each with and without `--variant overflow`, and the overflow pair again with
`--extra=--debug-transparency-corrupt --extra=overflow-opaque` (8 + 4 captures, ≈ 2 min; the `/light=1` keys carry `--rt on --shadows rt
--lighting clustered`, 04); the three F15 overflow scripts through `python3 tools/gpu_lock.py zsh tools/f15_<name>_overflow_check.sh
build/release/phosphor build/f15-ovf/t13a-<name>` (≈3 min); harvest + targeted archive update, `archive_check`, `hitch_check`,
`variant_check` (≈15 min); `visual_check` ×4 (plain and `EXTRA_ARGS=` each graph debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈12 min); D2 band (≈25 min, quiet, AC); battery pause between blocks.
Timebox and fallback: one day. If the vertex-stage reject interacts with the receiver passes' depth (`Preserve` depth written by the
prepass), the skip moves to a `discard_fragment()` at the top of the three receiver fragments (declared cost: blended fragments are
rasterised and discarded in overflow frames).
Out of this ticket: the transparent indexed draw and OVF-1 (13b); lit indexed fragments (14a); `_vc` twins of the transparency stages
(14b); decal overflow (38c); facing verification in overflow frames (19); the BLEND gate (06), its driver and activation counting (22).

## Findings recorded while writing

1. There are three opaque overflow passes, not one (visibility fallback, shadow receiver prepass, DI receivers), all on the same ICB; all
   three need the skip or blended surfaces become shadow receivers and DI receivers in overflow frames.

## Round 1 changes

- OIT lane: m9 (ticket 13 split; this part is the opaque skip), M5c / N20 (overflow pipelines prewarmed at load; run-time edits wait for them: no base-pipeline
  overflow frame while an applied blended instance exists), M7 (`overflow-opaque` owned by 03), directive A11 (forced overflow arguments).
- Glass lane M1 / directive N6: the opaque overflow pipelines carry bits 0–2 only.
- Dependencies (N17): blocked by 01, 02, 03, 04, 08.

## Round 2 changes

- OIT review B1 / directives R7, R20: the readiness 22 checks is named (`requestTransparentOverflow`, `transparentOverflowReady()` on the
  three owners), the pipelines are
  requested on a held BLEND edit, and a host assertion with a negative control proves no base overflow pipeline serves an applied
  blended instance.
- OIT review M5: this ticket's Blocked-by line is the one the index copies (08, 02, 03, 04, 01a, 01b; no 11 or 12: the skip reads neither
  the order nor the cap). OIT review m11: the stale "13" names in other tickets are 13a (this skip and its `c28` overflow pipelines) or
  13b (the transparent indexed draw).
- Blocked by split into 01a / 01b (R6). Directive R19: the lit check (`--rt on --shadows rt --lighting clustered --gi off --reflections off
  --ao off --lighting-denoise off`, signals `shadow-position` and `direct`) is accepted: `--lighting clustered` with `--rt on`
  (`src/core/launch_options.cpp:1371-1373`), environment 0 at `:1391`, signal 4 with a lighting producer (`:1408`), signal 2 with
  `--lighting` not legacy (`:1406`).
- Planner decision 2 (round 2): `requestTransparentOverflow(bool loading)` / `transparentOverflowReady()` on the three modules; requests
  on declared or held blended materials (06's counts), never on applied instances.

## Round 3 changes

- Directive S5 / OIT review M2: the lit check runs on 04's `oit-planes-4/light=1` (lit materials, one point light at (0, 1, −1.5), planes
  of half extent 2 m that shadow no visible backdrop pixel), so `direct` is non-zero and the DI-receiver skip is visible; the control's
  expected values are stated (`shadow-position` z of the plane, `direct` 0 where `/bg=1` is positive) and must fail on 100 % of the ROI.
- Directive S5 / OIT review M3: `--variant overflow` is 04's switch, implemented there; this ticket no longer waits for 13b.
- Directive S6 / S13: Blocks line regenerated (18a and 20a added by S6; 38c removed: not in its Blocked-by line; 46 added); Blocked by
  adds 06 (the request counts, already transitive through 08).
- OIT review m12 class (Blocks reverse of Blocked-by) applied to this ticket as well.
