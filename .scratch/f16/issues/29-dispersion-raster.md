# 29: Dispersion on the raster transport (owner C3: in) (RAS-6)
Roadmap: F16.2   Blocked by: 27 — the exit point this ticket evaluates once per colour channel; 27b — the foreground test and edge fade it
reuses (green channel); 02 — `GPUMaterialExt1::dispersion` at offset 68 (replaces `pad[0]`; directive R1, glass review M2); 03 — the
`dispersion` support entry and its three ids; 25 / 25b — the reference (per-channel flag, control `single-ior`), the common engine
arguments, backdrop and variant suffixes; 04 — bench class and runner; 01a — GPU lock, band tool; 01b — baselines
(`build/reference-f16-base`, `build/f16-base/phosphor`)   Blocks: 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device before the final battery (merges: aa9b4f76, 29a1 00a25207, 29b 60a88330; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): RAS-6 4/4 (4/4 controls fail), 21/21 keys; 22.29.d2 / d3 PASS; the pre-29 marker identity runs 18.29.g3 (exit 6) and g4 (exit 2) FAIL (pre-F3 marker class), manual 26.29.g5 (0 ULP against the control binary), 26.29.h1 / h2 (cost A/Bs) and the patched-control items 26.29.e1 / 29a1.b not run; PARTIAL: identity and cost A/Bs not demonstrated. Planning status before writing: ready (round 3 corrected). Owner item C3 answered "in, raster transport only" (2026-11-19). Not on the critical path.

Objective: `KHR_materials_dispersion` is parsed, stored and rendered on the raster transport by three pyramid taps with a per-channel
index of refraction, and RAS-6 of decision 12 holds on `ras-dispersion`; on the RT transport and with probes the parameter is ignored and
declared so; a material with dispersion 0 renders bit-identically to the previous ticket.

Contracts touched:
- Description: `VolumeBlock` (`src/renderer/material_description.h:154-159`) gains `float dispersion = 0.0f` (the extension depends on
  KHR_materials_volume; `20 / Abbe number`, default 0, range [0, +inf), research note A.1); version 2 of ticket 06 (spec: "thickness source
  … and dispersion in the volume block"); I/O key `"dispersion"` in `visitVolume` (`src/renderer/material_description_io.cpp:238-243`),
  omitted when 0; `validate()`: negative values refused. `featureActive` unchanged (dispersion never activates a feature).
- Loader `src/scene/gltf_material_extensions.cpp`: `EXT_DISPERSION` added to `kMaterialExtensions` (`:32-35`); parsed after the volume
  block (`:285-293`): `r.number("dispersion", ...)`; without a volume block the value is dropped with a warning (dependency of the
  extension); `isExtensionRendered` (`:380-396`) answers from a new table entry. `unsupportedRequiredExtensions` (`:398-419`) then accepts
  an asset that requires it.
- Tests that assert today's refusal and are rewritten in the same change: `tests/test_gltf_loader.cpp:534-546` (the refused required
  extension becomes a name the loader does not understand; the message changes to "not understood by this loader"),
  `tests/test_gltf_materials.cpp:428-430` (dispersion is no longer in `unknownExtensions`; the parsed value 0.5 is asserted instead),
  `:646`, `:656-661`, `:669`, `:684` (lists and log lines that name dispersion as unknown).
- GPU record: `GPUMaterialExt1::dispersion` (offset 68, `float`, replacing `pad[0]`; `u32 pad[2]` at 72 stays) as frozen by ticket 02's
  table (R1: this ticket writes the word, it does not define it); the record stays 80 B (`static_assert`, `src/renderer/gpu_types.h:177`);
  packed in `src/renderer/material_extension_pack.cpp:63-90`; the offset is pinned by 02's `offsetof` doctest and checked again in
  `tests/test_material_extension_pack.cpp` (packed value round trip). `GPUMaterial`, `GPULobeGuide` (80 B, no spare field,
  `src/renderer/lobe_guide_pack.h:60-84`) and the RT payloads do not change: the value is read by the Transparency fragment only, straight
  from the record (`frame.materialExtensions + extensionIndex + 1`, as `shaders/material_shading.h:841-842`).
- `src/renderer/raster_transport_math.h`: `rasterTransportDispersionIor(ior, dispersion, channel)`: `halfSpread = (ior - 1) * 0.025 *
  dispersion`; red `max(ior - halfSpread, 1)`, green `ior`, blue `ior + halfSpread` (KHR_materials_dispersion implementation note, research
  note A.1). Doctests: ior 1.5, dispersion 1 → (1.4875, 1.5, 1.5125); dispersion 20 → (1.25, 1.5, 1.75); ior 1.02, dispersion 100 → red
  clamps to 1.
- `shaders/transparency_shading.h`, the raster branch of `transparencyRow`: for a volume fragment with `dispersion > 0`: three exit points
  (ticket 27, with the channel's ior), three levels of detail (ticket 25 step 3 with the channel's ior), three trilinear taps, taking
  `.r`, `.g`, `.b` respectively; the path length, the absorption, the foreground decision and the edge weight are those of the green
  channel (declared: one depth read). Thin-walled fragments ignore the value (no refraction). The branch is a run-time test inside code
  already gated by `TRANSPARENCY_FRAGMENT` (bit 3) and the raster-transport branch; no new function constant unless the cost check below
  fails. Liquid fragments (ticket 28): the per-channel liquid path is written by whichever of 28 and 29 lands second (directive R5,
  decals review: the 29 → 28 edge is removed), with the reported check `ras-liquid-flat-bed/dispersion=20`.
- Support table: 03's `dispersion` entry (Approximated, ids `three_pyramid_taps_per_channel_ior`,
  `green_channel_decides_path_foreground_and_fade`, `ignored_on_rt_transport_and_probes`), attached per material here with the transport of
  ticket 24. The F15 phrase "caustics and dispersion out of scope" (`docs/F15_HANDOFF.md:242`) is superseded in the F16 handoff.
- Pipelines, graph, graph key, report: unchanged.
- Reference tool: `tools/f16_raster_reference.py render --dispersion` (per-channel steps 3, 4, 6 of ticket 25; control `single-ior`);
  self-test: S3 slab solved in closed form per channel (added to `tools/test_f16_raster_reference.py`, already registered in ctest by 25).
- Bench and runner: rig `ras-dispersion` (with `/dispersion=0`) and its keys, red first.
- Consumers: the Khronos corpus run of ticket 43 (assets that carry the extension stop being refused).

Fixture `ras-dispersion` (added to the validation bench here): two slabs (cube scaled (1.0, 1.2, 0.1)), centres (-0.75, 1, 0) and
(0.75, 1, 0), yaw 40 degrees, thicknessFactor 5 (0.5 m world), ior 1.5, roughness 0, white, t 1, metallic 0, alphaMode OPAQUE; slab 0
dispersion 20 (iors 1.25 / 1.5 / 1.75: lateral exit shifts about 0.08 / 0.13 / 0.16 m, 5–8 px between channels, so the control
discriminates), slab 1 dispersion 1 (the realistic range; sub-pixel shifts). `/dispersion=0`: both slabs with dispersion 0. Backdrop: 25b's
2.0 / 1.0 `checker` at z = -3 (36 px cells); declared environment 0.5; no light; camera (0, 1, 4) → (0, 1, 0), fov_y 60 degrees;
1280×720; 8 frames, capture frame 7, seed 1; 25b's common engine arguments (`--rt off --shadows off --lighting legacy --gi off
--reflections off --ao off --lighting-denoise custom --specular-ms on --post --upscaler native --transmission raster --pipeline-sync`,
directive R11).

F16 path matrix:
- meshlet: RAS-6 on `ras-dispersion@model`.
- indexed overflow: `ras-dispersion@overflow` (04's `--variant overflow` switch, directive S5): RAS-6 against that run's `opaque` capture;
  needs 13b's indexed TRANSPARENT draw: `pending: "13b"`, run by whichever of 13b / 29 lands second (R5).
- forced Apple9: `ras-dispersion@apple9` (`--force-family apple9 --pipeline-sync`): RAS-6 against the reference fed with the Apple9 run's
  own capture (custom denoiser preset-dependent, N2: no native identity asserted).
- `--rt on/off`: raster transport as above at `--rt off` and once with `--rt on` (`ras-dispersion@rt`, RAS-6 on that run's capture). RT
  transport (`--transmission rt --rt on --reflections rt`, same seed): the capture with dispersion 20 is byte-identical to the capture with
  dispersion 0 (the parameter is ignored); with probes (`--rt off --transmission probes --reflections probes --lighting-denoise off`,
  accepted: reflections on, so `launch_options.cpp:1391` does not apply) likewise.
- reconstruction: native. MetalFX temporal: N/A — raster glass is not tested under MetalFX temporal (directive N10). MetalFX denoised:
  N/A — `--transmission raster` refused there (A6).
- fog/atmosphere/clouds: N/A — no new interaction (the three taps read the same fogged pyramid; raster glass under fog is published by
  26b / 27 / 28, report-only, directive S12).
- mirrored instances: `/mirror=1` (25b's local mirror `M · S`: slab 0 mirrored in its local X, world position kept; review m16): 0 px
  against the rig.
- runtime activation: N/A — no presence bit, no new pipeline. partial render: N/A.
- async-compute and graph-transients: the rig with each flag (`@async`, `@transients`), 0 ULP.
- scenes without the feature: every `ras-*` rig (dispersion 0): 0 ULP against the previous ticket; on the visibility path (directive S9):
  the Sponza D2 command, `tools/f15_check.py --run --expect green --only transmission-rtoff` and `tools/f13_f14_check.py --run --only
  fog-slicing --only fog-homogeneous-oracle`: no Transparency or pyramid pass, 0 px against 01b.

Reference: ticket 25's tool with `--dispersion` (deterministic; the same declared approximations plus the three listed in the support
entry). Independent validation: its S3 self-test per channel (three closed-form slab solutions) and the doctest table of the ior helper.

Gates (decision 12, verbatim; frozen; directive R3):
- [x] RAS-6 dispersion — reference: ticket 25's tool with per-channel ior; metric: RAS-1 error per colour channel (maximum over RGB) over
      the glass mask minus a 2-pixel band; threshold: mean <= 0.5 %, p99 <= 2 % (RAS-1's) — negative control: `single-ior` (the three taps
      collapse to the green one; expected on slab 0: red and blue samples land 5–8 px from the green one on 36 px cells, so about a fifth
      of the pixels change one channel by a factor of two: per-channel max `e` near 50–100 % there, p99 above 50 %, mean above 5 %). Keys
      `ras-dispersion@model`, `ras-dispersion@overflow` (pending 13b), `ras-dispersion@apple9`, `ras-dispersion@rt`. — final battery (attempt 6): `ras-dispersion@model`, `@rt` and `@apple9` met in 18.1, `@overflow` met in 18.2 (control `single-ior` fails in all four)
Ticket-specific acceptance (identities, no threshold needed):
- [x] loader: an asset with `KHR_materials_dispersion` in `extensionsRequired` loads; the value reaches `VolumeBlock::dispersion`, the
      extension record word at offset 68 and the support report; the rewritten tests pass.
- [ ] dispersion 0: every `ras-*` capture and `ras-dispersion/dispersion=0` 0 ULP against the previous ticket; `tools/f15_check.py`
      transmission keys keep their states and the three captures of ticket 24 stay 0 ULP (the record word was 0 before). — open at the final battery (attempt 6): manual 26.29.g5 (0 ULP of the raster path against the control binary) NOT RUN: it needs the 29.e1 control binary; only the IR side was verified at the merge (W11-R7)
- [x] RT transport and probes ignore the value: 0 ULP between dispersion 0 and 20 (`--lighting-seed 1`). — final battery (attempt 6): `ras-dispersion@rt-transport` and `@probes` equal to their dispersion-0 twins, 0 px (18.1, 19.1)
- [ ] red first: before the shader change `ras-dispersion@model` fails RAS-6 (the image of `single-ior`). — open at the final battery (attempt 6): manual 26.29.e1 / 29a1.b COVERED-JUDGE only: the key control `single-ior` fails RAS-6 on the final binary but the pre-29 engine was never run
- [ ] cost: 25b's `ras-budget-pane/thickness=0.05` with dispersion 0 against the previous ticket's binary: GPU p50 delta inside the A/A
      spread of the band tool's rotation (else the branch moves behind a constant bit, with the planner's approval); with dispersion 1
      (`ras-budget-pane/thickness=0.05/dispersion=1` against `ras-budget-pane/bg=1`, R24): delta reported (two more taps; provisional, 45
      re-measures). — open at the final battery (attempt 6): UNMEASURED: manual 26.29.h1 (dispersion 0 against the control binary) and 26.29.h2 (dispersion 1 delta) not run, no cost entry in `docs/perf-log.md`

Feasibility: the reference and the engine evaluate the same three closed-form exit points; the differences are those of RAS-1 (fixed-point
sampler weights on checker edges, half-float pyramid), taken per channel: a channel's error is bounded like RAS-1's luminance error, and
the maximum over three channels of terms each well inside the RAS-1 margins stays inside them. The control is discriminating by
construction on slab 0 (above).

Identity: 0 px on every existing check; 0 ULP for dispersion 0 as listed. The two loader tests change by design (they asserted the F15
refusal): the change is part of this ticket's review, not a regression. Resolve module: exact (opaque side), fast (transparent fragments).
Determinism: bit-reproducible with `--rt off`.
Cost: + two exit points and two trilinear taps per dispersive volume fragment: estimate + 0.05–0.10 ms per full-screen-equivalent at
1080p, inside the 1.6 ms raster-glass budget of decision 13; 0 for other fragments. D2 band: `tools/f16_band.py` at its default once
(extension-pack and loader code are load-time; the shader edit is behind bit 3). No struct size change (one word of `GPUMaterialExt1` is
named by 02).

Commands (every capture `--pipeline-sync`, `fallbackDraws == 0`; the runners take the GPU lock themselves, every other GPU run under
`python3 tools/gpu_lock.py`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (CPU; includes the rewritten `gltf_loader`,
  `gltf_materials`, `material_extension_pack` tests and `f16_raster_reference_python`); `cmake --build build/linux --target
  metal_syntax_check`.
- red first: `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py --run --expect
  red --only ras-dispersion@model --out build/f16-check/t29-red`; then `--expect green --only ras-dispersion@model --only
  ras-volume-slab@model --only ras-foreground@model --only ras-offscreen@fallback --only ras-liquid-flat-bed --out build/f16-check/t29`
  (under 1 min GPU; `ras-liquid-flat-bed` only if 28 is merged), then `@apple9 @rt @mirrored @async @transients` (and `@overflow` when 13b
  is merged).
- RT / probes identity: the rig twice per transport (`ras-dispersion` and `ras-dispersion/dispersion=0`), `--transmission rt --rt on
  --reflections rt --lighting-seed 1 --frames 128 --capture-linear-accumulate 112` and `--transmission probes --rt off --reflections probes
  --lighting-denoise off`, then `cmp` (about 2 min GPU).
- `uv run ... python -I tools/f15_check.py --run --expect green --only transmission-rtoff --only transmission-factor-tint --only
  transmission-glass-behind-glass --out build/f15-material-f16-29`, `cmp`.
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (three modes); cost: `python3 -I
  tools/f16_band.py run --out build/f16-band/t29-cost --arm a=<previous binary> --arm b=build/release/phosphor` with the
  `ras-budget-pane/thickness=0.05` arguments, and the `/dispersion=1` rotation against `/bg=1`; `python3 -I tools/f16_band.py run --out
  build/f16-band/t29 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor`. Battery pacing between blocks.

Timebox and fallback: 1 day. If the run-time branch costs more than the A/A spread at dispersion 0, the branch moves behind a constant bit
(planner's approval; 30 stays free, decision 11).

Out of this ticket: dispersion on the RT transport (EDGE candidate); spectral sampling with more than three channels; per-channel
absorption path; gemstone-like internal reflections (the extension's own caveat); the dispersive-liquid branch if 28 lands after this
ticket (then 28's).

Effect on existing checks: no existing asset or rig carries the extension except as an unknown or refused one: the Khronos corpus notes are
re-read by ticket 43 (a model that lists the extension as used now reports it as Approximated instead of unknown). `tools/visual_check.sh`,
the F13/F14 corpus, `tools/f15_check.py` and Sponza D2: extension records byte-identical (the word was already written 0), 0 px.

## Round 1 changes
m7 (status: C3 answered "in"), M8-equivalent for this ticket (no frozen gate: RAS-6 stays a proposal, the control's discrimination is
measured), M2 / N10 (no MetalFX-temporal test), A6, N17 (01, 04, 28, 02 in the header), the `GPUMaterialExt1` word now frozen by 02 (no
amendment asked), support entry routed to 03.

## Round 2 changes
- Glass review M1 / directive R3: RAS-6 is GATED verbatim (per-channel max over RGB; mean <= 0.5 %, p99 <= 2 %; control `single-ior`
  with an expected value) on `ras-dispersion@model` and its variants; the proposal is removed.
- Glass review M2 / directive R1: the word is 02's `GPUMaterialExt1::dispersion` (offset 68), now in 02's frozen table; this ticket only
  writes it.
- Decals review gate-only edge 29 → 28 / R5: 28 removed from "Blocked by"; the dispersive-liquid branch and its reported check are written
  by whichever of 28 / 29 lands second; `@overflow` is `pending: "13b"`.
- Glass review B1 / directive R11: 25b's common arguments; forced Apple9 gated on its own capture (N2); the probes identity run uses
  `--reflections probes`, accepted by `:1391`.
- 03 (support ids) and 25 / 25b added to "Blocked by"; "01" split into 01a / 01b. R24: cost through the band tool with the `/bg=1` twin.
  R19: every command checked against `src/core/launch_options.cpp`.

## Round 3 changes
- Review round 3 found no defect in this ticket ("pass"). Consistency edits only: the mirror is 25b's local `M · S` (review m16, as 25b now
  states); directive S5 (`@overflow` from 04's switch, `pending: "13b"` for the indexed transparent draw); directive S12 (fog column
  points to the report-only `@fog` keys); directive S9 (absence on the visibility path).

