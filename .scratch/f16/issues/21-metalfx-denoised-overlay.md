# 21: MetalFX denoised overlay route (owner, timebox)
Roadmap: F16.1   Blocked by: 20 — the reactive-mask rule in the composite, the clip `clip-pane-orbit`, its converged control and
runner   Blocks: 26 (whether the raster transport is declared unavailable in this mode), 46
Status: **OUT of F16** (owner B3, 2026-11-19: MetalFX temporal denoised excluded; the scaler runs only under `--metalfx-native-diagnostic`). The declared exclusion (reactive 1, raster transport refused with `--lighting-denoise metalfx`) is implemented by tickets 03 and 20. Text kept as the candidate's record; the remainder of this line is historical: the ticket existed only if the owner kept items B3 / K1 of
`decisions/00-owner-batch.md` (the batch is open; the alternative there excludes the mode from F16); timebox **one day**, fallback
fixed in advance by decision 04 item 4. Not started. See finding F12 before scheduling: the mode is a diagnostic today. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): OUT of F16 (decision B3, owner 2026-11-19): not implemented and not measured; the declared exclusion (reactive 1, raster transport refused with `--lighting-denoise metalfx`) is carried by tickets 03 and 20 (`reactive-pane-denoised` void, 18.20a1.20A1-DENOISED FAIL as a non-discriminating gate); OUT of F16 (decision B3)

Names by role as in ticket 14 / 20 (`TransparencyPasses`, the composite and the accumulation target of ticket 09,
`tools/f16_clip_check.py` of ticket 20, `$SCN`).

Objective: decide by measurement, inside the timebox, how blended surfaces reach the MetalFX temporal denoised scaler: route (a)
the "Transparent accumulation" target passed as `transparencyOverlayTexture` with an opaque-only noisy colour, or the fallback (b)
composite into the input colour with reactive mask 1; implement the chosen one and record the outcome and the declared limits.

Contracts touched:
- Admission (finding F12): `--lighting-denoise metalfx` does **not** run the scaler in the product configuration:
  `MetalfxDenoise::Options::radiometricDomain` defaults to `UnqualifiedSceneLinear` (`src/platform/metal/metalfx_denoise.h:38`),
  `prepareFrame` sets `Status::UnqualifiedRadiometricDomain` and returns (`metalfx_denoise.cpp:324-327`), `ready()` is false
  (`:630`), the engine takes the custom denoiser (`src/app/engine.cpp:1827`) and skips the denoised graph branch (`:2424`): the frame
  is reconstructed natively and blended surfaces behave exactly as in ticket 20's native clip. The scaler encodes only with
  `--metalfx-native-diagnostic` (`src/core/launch_options.cpp:685-686`, `:1366-1367`: benchmark runs, "permits measurements; it is not
  certification", `src/renderer/metalfx_denoise_contract.h:12`) and with unit pre-exposure: with atmosphere, fog or clouds the
  pre-exposure is 1/64 and the status is `UnverifiedExposureMapping` (`engine.cpp:1824`, `metalfx_denoise.cpp:332-334`). Every
  measurement of this ticket therefore runs in the diagnostic domain without atmosphere, fog and clouds, and its result is
  development evidence for that domain only.
- Route (a): `metalfx_denoise.cpp:193` `setTransparencyOverlayTextureEnabled(false)` -> enabled with
  `setTransparencyOverlayTextureFormat(RGBA16Float)` under a new `Options::transparencyOverlay`; `:567`
  `setTransparencyOverlayTexture(nullptr)` -> the packed overlay; a new `Channel::TransparencyOverlay` in the channel tables (format,
  usage query next to `:220`, validity next to `:480`); `MetalfxDenoise::Inputs` (`metalfx_denoise.h:50-53`) gains
  `transparencyOverlay`; the pack kernel ("MetalFX exact active guide pack", `:511-520`, `shaders/denoise_pack.metal`) crops the
  accumulation target to the input extent and writes (rgb × preExposure, opacity = 1 − T_total); the restore pass (`:527`) is
  unchanged. Engine: `in.noisyColor` = the HDR version **before** the Transparency composite, `in.customFallback` = the composited
  version (`engine.cpp:2426`); the composite still runs (the custom fallback and the histogram need it).
  Undocumented semantics (research note B.2, B.4: premultiplication, resolution and jitter of the overlay are not stated): two pack
  variants, P (premultiplied rgb as stored) and S (straight rgb = rgb / opacity).
- Route (b): `in.noisyColor` = the composited HDR; in this mode the composite raises the reactive mask to 1 wherever
  `1 − ΠT > 0` (ticket 20a's write with limit 1); `in.reactiveMask` already feeds the scaler (`engine.cpp:2428`,
  `metalfx_denoise.cpp:565`).
- Graph: one extra read of the accumulation target by the pack pass (StageDispatch) and one packed texture in the External pass
  (`:521-525`); the scaler descriptor changes, so `denoised_->version()` (in the graph key, `src/app/engine.h:311`) changes with the
  option. Scaler re-creation follows the existing request / retire path (`engine.cpp:377-380`); the MetalFX lifetime rule of
  CLAUDE.md applies to the denoised scaler unchanged.
- No render or compute pipeline descriptor beyond the pack kernel's variant (same kernel name, one more texture binding selected
  by a flag); no archive change.
- Support table (ticket 03): the outcome; if (b): "the raster transport is unavailable with the MetalFX denoised scaler" (decision
  04 writes the option as `--metalfx-denoise`, which does not exist: the option is `--lighting-denoise metalfx`, finding F15).

F16 path matrix:
- meshlet: the clip. indexed overflow: N/A — the route is downstream of the composite.
- forced Apple9: N/A — the denoised scaler's device support is queried at run time (`Status::UnsupportedDevice`); the forced family
  changes effective capabilities only; the fallback to custom is the tested behaviour (`clip-pane-orbit` with `--lighting-denoise
  metalfx` **without** the diagnostic flag must equal the custom-denoiser capture, 0 ULP).
- `--rt on/off`: `--rt on` (the clip's configuration).
- reconstruction: this ticket is the MetalFX denoised column; native and MetalFX temporal are ticket 20.
- fog / atmosphere / clouds: N/A — not admitted with them (pre-exposure 1/64, above).
- mirrored instances: N/A. runtime activation: N/A here — the scaler exists from launch; presence of the overlay follows ticket 22's
  presence bit (the overlay input is a 1×1 zero texture while the pass is absent).
- partial render: N/A. async-compute and graph-transients: N/A — the External pass makes the frame segmented already
  (`metal_graph_executor.cpp:308`); `overlay-static` with `--debug-graph-transients`, 0 ULP against plain.
- scenes without the feature: with the overlay enabled and a zero overlay the output must equal today's (`overlay-absent`, 0 ULP
  against the same run with the overlay disabled); `tools/metalfx_denoise_fixture_check.py` unchanged.

Fixtures (1280×720, fixed timestep, seed 1, `--lighting-denoise metalfx --metalfx-native-diagnostic`, no atmosphere / fog / clouds):
- `overlay-static`: the rig `pane-room` of ticket 20 with one pane only (A: 2×1.5 m at (0, 1.2, 0), KHR_materials_unlit colour
  (0.2, 0.5, 0.9), alpha 0.5), static camera (0, 1.6, 4.5) -> (0, 1.2, 0), fovY 60°, 128 frames, capture frame 127; variants P, S, b,
  and `overlay-absent` (no pane).
- `clip-pane-orbit` of ticket 20 (240 frames, camera orbit ±12°, flags of ticket 20 with the two options above), variants P or S
  (whichever `overlay-static` selects) and b.

Reference: `overlay-static`: `(1 − a) · bg + a · C` per pane pixel with `bg` = the capture of `overlay-absent` in the same mode and
`C` the pane's constant colour (analytic; it identifies whether P or S is the scaler's convention). Clip: the converged native
control of ticket 20 (render scale 1: input and output extents are equal, `engine.cpp:1821`); its noise is bounded by ticket 20's
self-test. Band: 2 pixels around the pane edges.

Gates (decision 12 "Temporal", frozen; `tools/f13_f14_check.py:28-29`), on the adopted route:
- [ ] `clip-pane-orbit`, per pane ROI: linear RMSE p95 <= 0.06, max <= 0.15, residual flicker mean <= 0.02, ghost fraction <= 0.25,
      recovery <= 4 frames — negative control (proposed, none in decision 04): overlay enabled with a zero texture and an
      opaque-only colour: the panes vanish, RMSE p95 in the pane ROIs far above 0.06; must fail. — open at the final battery (attempt 6): not applicable (ticket OUT of F16, decision B3): no implementation, no measurement
Ticket acceptance (decision rule, fixed before measuring):
- [ ] `overlay-static`: mean `e` over the pane for P and for S, reported. Route (a) is eligible only if exactly one of the two is
      below 1/3 of the other and the eligible variant then passes the clip gate above. — open at the final battery (attempt 6): not applicable (ticket OUT of F16, decision B3): no implementation, no measurement
- [ ] otherwise, or when the timebox ends: fallback (b) is implemented, passes or fails the clip gate, and the result is recorded;
      a failing (b) leaves the mode declared "blended surfaces not qualified with the MetalFX denoised scaler" by owner decision. — open at the final battery (attempt 6): not applicable (ticket OUT of F16, decision B3): no implementation, no measurement
- [ ] `--lighting-denoise metalfx` without the diagnostic flag: `clip-pane-orbit` frame 120 equals the `--lighting-denoise custom`
      capture, 0 ULP (the product path of this option). — open at the final battery (attempt 6): not applicable (ticket OUT of F16, decision B3): no implementation, no measurement
- [ ] the outcome, the numbers of both routes and the support-table sentence are in `docs/opt-log.md`. — open at the final battery (attempt 6): not applicable (ticket OUT of F16, decision B3): no implementation, no measurement

Feasibility: route (b) cannot fail to produce the right mean image (the scaler sees the composited colour); reactive 1 makes it
ignore history under the panes, which bounds ghosting at the cost of an undenoised opaque image behind a pane: flicker of the
opaque signal seen through a pane of opacity a is scaled by (1 − a), which may or may not meet 0.02: unknown until measured. Route
(a) depends on semantics Apple does not document; WWDC25 session 211 only says the overlay is "used based on the alpha channel to
blend in color that is only upscaled and not denoised" (research note B.4): P and S cover the two readings of that sentence. No
claim is made that either passes.

Identity: scenes without blended materials: 0 ULP with the overlay input enabled and empty; every non-diagnostic run of
`--lighting-denoise metalfx` unchanged; `visual_check`, F13/F14 corpus and `f15_check` untouched (none uses the diagnostic flag
except `tools/metalfx_denoise_fixture_check.py`, which must stay green). Module: base.
Determinism: the SDK scaler is a black box: reproducibility of two identical runs is measured (frame 120 of the clip twice) and
reported, not assumed.
Cost: one packed RGBA16F texture at input extent (16 MiB at 1080p) and one more read in the pack kernel: estimate below 0.05 ms;
the scaler's own cost with the overlay enabled is measured on the clip (GPU p50 against the overlay-disabled run) and reported.
No budget of decision 13 names this mode. D2: not affected (native upscaler). GPU time: about 30 min, AC, one GPU process.
Commands (GPU lock `/tmp/phosphor-gpu-verification.lock`; captures with `--pipeline-sync`):
- `cmake --build build/release && ctest --test-dir build/release --output-on-failure` (about 5 min CPU)
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --run --only overlay-static --out
  build/f16-check --expect green` (4 captures, about 2 min GPU)
- `uv run … python -I tools/f16_clip_check.py --run --group overlay --out build/f16-clip` (P or S, b, negative: 3 × 240 frames,
  about 6 min GPU; the control of ticket 20 is reused), then `… --evaluate --out build/f16-clip`
- one capture: `build/release/phosphor $SCN overlay-static --render-path visibility --geometry-path mesh --rt on --shadows rt
  --lighting restir --gi ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao --lighting-denoise metalfx
  --metalfx-native-diagnostic --post --resolution 1280x720 --frames 128 --warmup 0 --fixed-timestep --no-ui --no-vsync
  --no-gpu-timing --lighting-seed 1 --pipeline-sync --capture-linear build/f16-check/overlay-static-P/engine.pfm
  --capture-linear-frame 127 --capture-linear-signal hdr --report build/f16-check/overlay-static-P/report.json`
- `python3 tools/metalfx_denoise_fixture_check.py --run --out build/metalfx-fixture` (SDK fixture regression); `leaks --atExit -- build/release/phosphor …` on the
  P variant with `--frames 64` (scaler lifetime with the new input).
Timebox and fallback: one day (owner item K1). Fallback fixed in advance (decision 04 item 4, owner item B3): route (b), composite
into the input colour with reactive 1, raster transport declared unavailable in this mode.
Out of this ticket: admitting the denoised scaler for scene-linear HDR (the open F13 item of CLAUDE.md; not F16), the raster
transport in this mode (26, by the outcome here), particles' overlay (33 / 35 reuse the route chosen here), MetalFX temporal (20).

Proposed additions (for the planner):
1. Tell the owner, in item B3, that the mode is the controlled diagnostic only (finding F12): the alternative "exclude the mode
   from F16" costs nothing in the product path, where `--lighting-denoise metalfx` already falls back to custom + native.
2. A negative control for this clip (the zero overlay above) and the eligibility rule for route (a) need the planner's approval:
   decision 04 fixes the fallback but not how (a) is accepted.
