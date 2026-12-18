# 20a: Reconstruction contract (part a): reactive-mask rules of the Transparency composite
Roadmap: F16.1 (and F8.7, `docs/ROADMAP.md:458`)   Blocked by: 09a — the Transparency composite and the accumulation target; 09b — blended draws in the pass; 13a, 13b — the `reactive-pane` forced-overflow check: before 13a the three opaque overflow passes draw the blended panes opaque (08's declared interim), before 13b nothing draws them in overflow frames, so the mask could not equal the meshlet one (directive S6, round-3 OIT review M4); 02 — `GPUTransparencyParams::reactiveLimit` (offset 108), `TRANSPARENCY_PARAM_REACTIVE` (16), `TRANSPARENCY_REACTIVE_LIMIT` = 0.9 and 02's "Transparency composite arguments" (`TF_COUNTERS_READBACK`, `TF_COUNTERS`, `TF_PARAMS`, textures `TF_COMPOSITE_HDR`, `TF_COMPOSITE_ACC`, `TF_COMPOSITE_REACTIVE_IN`, `TF_COMPOSITE_REACTIVE_OUT`; R1); 03 — `--debug-transparency-corrupt reactive-off` with its refusal widened to "without `--upscaler temporal` or `--lighting-denoise metalfx`" (03's round-2 rule: with the round-1 rule the launcher refused the denoised control, R19) and the support ids `lit_blended_surfaces_not_under_metalfx_temporal`, `metalfx_temporal_denoised_composited_with_reactive_1`, `not_validated_under_metalfx_temporal`, `additive_particles_do_not_raise_reactive_mask` (03's names, first verified here); 04 — bench rigs and runner keys; 01a — GPU lock; 01b — baselines (`build/reference-f16-base`, `build/f16-baseline/exact`, forced-Apple9 baselines)   Blocks: 20b, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device before the final battery (merges: 50094844, 20a1 beed3313; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): `reactive-pane` and its six variants plus `particles-image-sparse@temporal` 8/8 keys met (controls fail); 18.20a1.20A1-PANE / 20A1-PARTICLES and 20.20a.c4-c6 PASS (F7/F8 36 PASS / 6 FAIL, the same six FAILs on the F15 base: pre-existing); 18.20a1.20A1-DENOISED FAIL: `reactive-pane-denoised` is void with the MetalFX denoised factory off (owner B3 exclusion, never a pass); PARTIAL: denoised case void (non-discriminating gate). Planning status before writing: ready (round 3 corrected). First of two files split from ticket 20; about half an agent-day.

Objective: decision 04 and owner items B2 / B3 hold for blended surfaces and are documented: the Transparency composite writes nothing
for reconstruction but the reactive mask, and only (1) with the MetalFX temporal scaler (unlit visibility path, N10):
`max(existing, min(1 − ΠT, reactiveLimit))`, `reactiveLimit` = 0.9; (2) with the MetalFX temporal denoised scaler (excluded mode,
owner B3, A6): `max(existing, 1)` wherever `1 − ΠT > 0` ("reactive 1"); (3) natively: no write. Additive rows (transmittance 1) never
raise it (declared, N10). No depth and no motion are written.

Contracts touched:
- Where the modes exist: the MetalFX temporal scaler runs only without any lighting, atmosphere, fog or cloud flag
  (`src/core/launch_options.cpp:1360`, `src/platform/metal/post_processor.cpp:83-84`): RGBA16F HDR, plain resolve. The denoised
  scaler encodes only under `--metalfx-native-diagnostic` (`src/platform/metal/metalfx_denoise.cpp:321-335`), with pre-exposure 1
  (no atmosphere / fog / clouds, `src/app/engine.cpp:1824`); in every product configuration it falls back to the custom denoiser and
  `denoised_->ready()` is false.
- Reactive mask today: "Reactive mask" R8Unorm, output 5 of the resolve (`src/platform/metal/visibility_renderer.h:109`); 1 without
  valid history and on the background, 0.75 for alpha-tested or transmissive materials, 0 otherwise
  (`shaders/visibility_resolve.metal:211-217`); the same rule in the indexed overflow fragments (`shaders/forward_surface.inc:160`,
  `:203`).
- Composite (compute, 09a's kernel, 02's composite table: HDR at `TF_COMPOSITE_HDR`, accumulation at `TF_COMPOSITE_ACC`, the 10's
  counter copy at `TF_COUNTERS_READBACK` untouched here): reads the incoming mask (`TF_COMPOSITE_REACTIVE_IN`, texture 3) and writes a
  new transient "Reactive mask with transparents" (`TF_COMPOSITE_REACTIVE_OUT`, texture 4) (R8Unorm, backing size; the composite's dispatch covers the active region = render size, the rest is copied
  unchanged) when (a) the MetalFX temporal scaler is requested (`options.temporalUpscale`, a launch constant: writing while the scaler
  is not ready yet is harmless, the native fallback does not read the mask) — flag `TRANSPARENCY_PARAM_REACTIVE` (16) with
  `reactiveLimit` = `TRANSPARENCY_REACTIVE_LIMIT` (0.9, ticket 02) — or (b) `denoised_ && denoised_->ready()` — the same flag with
  `reactiveLimit` = 1 and the coverage rule `1 − ΠT > 0 ? 1 : existing`. `--debug-transparency-corrupt reactive-off` (03) clears the
  flag (accepted by 03's round-2 launcher rule in both modes). `VisibilityRenderer` gains `replaceReactive(ref)` beside `replaceColor` (`visibility_renderer.h:103`) and `reactiveMask()`
  (`:109`) returns the replaced version. Consumers of the new version: `PostProcessor::addToGraph` (`reactive_ = scene.reactiveMask()`,
  `post_processor.cpp:514`) -> `setReactiveMaskTexture` (`:442`) and the isolated worker's transfer (`:515-518`);
  `MetalfxDenoise::Inputs::reactiveMask` (`src/app/engine.cpp:2428`); the linear capture `--capture-linear-signal reactive`
  (`engine.cpp:2441`, declared after the Transparency passes). Reads and writes at StageDispatch.
- Graph key: (a) is a launch constant; (b) follows `denoised_->ready()`, on which the declaration already branches
  (`engine.cpp:2424`) and whose changes recompile the graph through `denoised_->version()` (in the key, `engine.cpp:1903`); presence is
  22's bit. Nothing new.
- No depth and no motion write: the pass binds the depth attachment read-only (spec); asserted below.
- Documentation, same commit: `docs/RENDERING_F7_F8.md:47` (Reactive row) becomes "1 invalid history or background; 0.75 alpha-tested
  or transmissive; under blended coverage raised to max(existing, min(1 − ΠT, 0.9)) with the MetalFX temporal scaler and to 1 with the
  MetalFX temporal denoised scaler (excluded mode, B3); additive coverage does not raise it; 0 stable opaque"; the F16 sentence at
  `:49-53` updated.
- No pipeline descriptor (the composite's kernel is 09a's; the extra texture is an optional binding selected by the flag); no archive
  change.

F16 path matrix:
- meshlet: `reactive-pane`. indexed overflow: the rule is in the composite, after either geometry path; `reactive-pane` with 04's
  `--variant overflow` (`--debug-meshlets 1 --debug-meshlets-corrupt count`, A11, directive S5) must give the same mask, 0 px (13a and
  13b are blockers: the panes are then drawn only by 13b's indexed transparent draw in overflow frames).
- forced Apple9: `reactive-pane` with `--force-family apple9 --pipeline-sync` against its own forced `/bg=1` twin (N2).
- `--rt on/off`: the temporal case runs `--rt off` (no lighting flag); the denoised case `--rt on`.
- reconstruction: native — mask not rewritten (acceptance); MetalFX temporal + reactive mask — `reactive-pane`; MetalFX denoised
  (excluded, B3) — `reactive-pane-denoised` under `--metalfx-native-diagnostic`.
- fog / atmosphere / clouds: N/A — none can run with the temporal scaler; the denoised case needs pre-exposure 1 (all three off).
- mirrored instances: N/A. runtime activation: 22 (the extra write appears and disappears with the pass,
  which is present only when its pipelines are final, R7 / R20).
- partial render: N/A — no imageblock change. async-compute and graph-transients: `reactive-pane` with each flag, 0 ULP.
- scenes without the feature (directive S9: on the visibility path): no composite, the mask is the resolve's:
  `tools/f15_reactive_check.py` (visibility path, F15 material scenarios) and `tools/f7_f8_check.py --quality` states unchanged;
  `tools/f16_exact.sh` PFM `cmp`-identical to `build/f16-baseline/exact`. `visual_check` ×4 is the forward regression only.

Fixtures (bench of 04; seed 1, fixed timestep 1/60, 1280×720, 16 frames, `--capture-linear-signal reactive` at frame 15
(`src/core/launch_options.cpp:737-749`), static camera (0, 1.6, 4.5) -> (0, 1.2, 0), fovY 60°, environment 0):
- common rig `pane-room`: floor y = 0, 16×16 m, procedural albedo checker 0.3 / 0.7 with 1 m checks; back wall z = −3, 16×6 m, base 0.5;
  both OPAQUE, roughness 0.8. Pane A: 2×1.5 m centred (0, 1.2, 0) facing +z, BLEND, KHR_materials_unlit, colour (0.2, 0.5, 0.9), alpha
  0.5, single-sided; pane B: 1.5×1.5 m centred (1.2, 1.2, −1.0), yaw −30°, BLEND, KHR_materials_unlit, colour (0.9, 0.4, 0.1), alpha
  0.8, double-sided (unlit panes: lit blended surfaces are not tested under MetalFX temporal, N10). Sun irradiance 3.0, towards the
  sun normalize(0.4, 0.7, 0.6); point light (−2, 2.5, 2), intensity 20, range 12 (lighting of the opaque surfaces by the plain resolve).
  `/bg=1`: without the panes.
- `reactive-pane`: `--post --upscaler temporal`, no lighting flag, `--render-path visibility --geometry-path mesh`.
- `reactive-pane-denoised`: `--rt on --shadows rt --lighting clustered --gi off --reflections off --ao off --lighting-denoise metalfx
  --metalfx-native-diagnostic --post --upscaler native --atmosphere off --fog off --clouds off`.

Reference: analytic. For the static camera `1 − ΠT` per pixel is 0.5 (A only), 0.8 (B only), 0.9 (A over B: 1 − 0.5 · 0.2) and 0
elsewhere. Temporal: expected mask = `max(existing, min(1 − ΠT, 0.9))`; denoised: `1` where `1 − ΠT > 0`, else `existing`; `existing`
= the reactive capture of the same mode's `/bg=1` twin (`--transparency off` is not usable: the panes would become opaque surfaces).
Band: 2 pixels around pane edges.

Gates: no decision-12 id applies to 20a (the temporal gates are 20b's); contract checks:
- [x] `reactive-pane`: |captured − expected| <= 1/255 (one R8Unorm step) on every pixel outside the 2-pixel band — negative control:
      `--debug-transparency-corrupt reactive-off`; expected: pane pixels read `existing` (0) instead of 0.5 / 0.8 / 0.9, must fail.
- [ ] `reactive-pane-denoised` (the report's MetalFX denoised status must be ready, else the case is void and reported, never a pass):
      pane pixels read 1.0, all other pixels equal the `/bg=1` capture, 0 px outside the band — negative control: `reactive-off`,
      pane pixels read `existing`, must fail. — open at the final battery (attempt 6): `reactive-pane-denoised` is void with the MetalFX denoised factory off (owner B3 exclusion; 18.20a1.20A1-DENOISED FAIL, never a pass): the gate is non-discriminating
- [x] No depth and no motion write: in the `--dump-graph` of `reactive-pane` the Transparency pass binds "Depth" as `Usage::DepthRead`
      (`src/rendergraph/render_graph.h:116`) and neither it nor the composite writes "Depth" or "Motion pixels" — control: the same
      dump check run on the frame's raster passes must report the opaque raster pass writing "Depth" (the check can see a write).
- [x] Native path: `reactive-pane` with `--upscaler native` has no "Reactive mask with transparents" texture in the graph and its
      reactive capture equals `/bg=1`'s, 0 px.
- [x] `docs/RENDERING_F7_F8.md` updated in the same commit. — final battery (attempt 6): the 20a commit 58bdd256 changes `docs/RENDERING_F7_F8.md` together with the code (checked 2026-12-06)

Feasibility: T per pane is known: 0.5 is exact in half float, 0.2 rounds by at most 2^-11 relative, and `half(0.5) · half(0.2)`
stays within 1e-4 of 0.1, far below one R8Unorm step (1/255 = 0.0039). What breaks it: the mask written at the wrong size
(backing vs render), raised in the native path (breaks the absence identity), the old mask version given to a consumer, a composite
reading a stale accumulation target.
Identity: scenes without blended materials 0 px and an unchanged reactive mask (`tools/f15_reactive_check.py` green); native path: the
mask is not rewritten. Module: N/A (unlit panes; the opaque resolve is unchanged).
Determinism: bit-reproducible.
Cost: one R8Unorm texture at backing size (2 MiB at 1080p) and one extra read / write in the composite, only in the two MetalFX modes:
estimate below 0.02 ms; inside "Transparency pass present" (<= 0.40 ms, <= 20 MiB, decision 13). D2: not affected (native upscaler, no
blended material); band not required (no code Sponza runs changes).
Commands (runner takes the lock; captures `--pipeline-sync`; command lines checked against `src/core/launch_options.cpp`, R19:
`--upscaler temporal` is accepted only without any F10+ lighting, atmosphere, fog or cloud flag, `:1360`; `--metalfx-native-diagnostic`
requires `--lighting-denoise metalfx` and `--frames`, `:1366-1367`, and excludes `--upscaler temporal`, `:1365`; `--lighting clustered`
requires `--rt on`, `:1371-1372`; `--reflections off` with `--lighting-denoise metalfx` is outside the environment rule, `:1391`;
the `reactive-off` control in the denoised mode is accepted by 03's round-2 refusal):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (5 min CPU)
- `python3 -I tools/f16_check.py --run --expect green --only reactive-pane --only reactive-pane-denoised --out build/f16-check/t20a`
  (rigs, `/bg=1` twins, 2 controls, native and overflow variants: 9 captures of 16 frames, 1 min GPU); `--family apple9 --only
  reactive-pane`
- `python3 tools/gpu_lock.py python3 tools/f15_reactive_check.py --run` (regression of the 0.75 rule, 2 min);
  `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` ×4 (plain and `EXTRA_ARGS=` each graph
  debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈12 min);
  `python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t20a` and `cmp` against `build/f16-baseline/exact`
  (≈2 min).
Timebox and fallback: N/A.
Out of this ticket: the clips and the F8.7 suite (20b); the MetalFX denoised overlay route (out of F16, owner B3; ticket 21 is OUT);
motion vectors for transparents (declared: none); the rough-glass history of F15 (owner C4); the raster transport refusal with
`--lighting-denoise metalfx` (ticket 03, A6).

Round 1 changes: M2/A6 (the B3 exclusion implemented here: reactive 1 under coverage with the denoised scaler, tested as
`reactive-pane-denoised`; no reference to ticket 21 left), N10 (unlit panes; additive rows declared), the extra write keyed on launch
constants and on `denoised_->ready()` (no new graph-key member), split from 20 (part a), N2, A11, N17 (01a/01b, 04).

## Round 2 changes

- M2 / R19: the negative control `reactive-off` of `reactive-pane-denoised` runs with `--lighting-denoise metalfx --upscaler native`,
  which 03's round-1 refusal ("`reactive-off` without `--upscaler temporal`") rejects; 03's round-2 refusal is "without
  `--upscaler temporal` or `--lighting-denoise metalfx`", so the control can fail by measurement.
- R1: the composite's reactive input / output bindings are 02's composite-table slots `TF_COMPOSITE_REACTIVE_IN` /
  `TF_COMPOSITE_REACTIVE_OUT` (with `TF_COMPOSITE_HDR`, `TF_COMPOSITE_ACC`, `TF_COUNTERS_READBACK` of the same table); every other
  field is cited from 02.
- m7 / R27: the reactive support ids are named with their 03 spelling and first verified here (03 to rename "20" to 20a in its table).
- R7 / R20: presence (and with it the extra reactive write) follows 22's final-pipeline rule.
- R19: command lines checked against the launcher.

## Round 3 changes

- OIT review M4 / directive S6: blocked by 13a and 13b, the real dependencies of the `reactive-pane` forced-overflow check (the opaque
  overflow passes must leave the panes out and the indexed transparent draw must draw them); the overflow arguments are 04's
  `--variant overflow` (directive S5).
- OIT review m14: `visual_check` runs four times.
- Directive S9: "scenes without the feature" on the visibility path (`tools/f15_reactive_check.py`, `tools/f16_exact.sh`).
- Directive S13: Blocks line = 20b, 45, 46.
