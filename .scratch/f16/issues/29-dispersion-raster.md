# 29: Dispersion on the raster transport (owner C3: in)
Roadmap: F16.2   Blocked by: 27 — the exit point this ticket evaluates once per colour channel; 27b — the foreground test and edge fade it
reuses; 28 — the liquid path (a dispersive liquid takes its three exit points from the scene-depth path; the liquid key is in the
regression set); 02 — `GPUMaterialExt1::pad[0]` holds the dispersion (spec, frozen layouts); 01, 04 — GPU lock, baselines, band tool,
runner   Blocks: 43 (corpus transport matrix), 45
Status: ready (round 1 corrected). Owner item C3 answered "in, raster transport only" (2026-11-19). Not on the critical path.

Objective: `KHR_materials_dispersion` is parsed, stored and rendered on the raster transport by three pyramid taps with a per-channel
index of refraction; on the RT transport and with probes the parameter is ignored and declared so; a material with dispersion 0 renders
bit-identically to ticket 28.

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
- GPU record: `GPUMaterialExt1::pad[0]` (`src/renderer/gpu_types.h:159-177`) becomes `float dispersion` as frozen by ticket 02 (spec
  "GPU layouts"); the record stays 80 B (`static_assert` `:177`); packed in `src/renderer/material_extension_pack.cpp:63-90`; offsets pinned
  in `tests/test_material_extension_pack.cpp`. `GPUMaterial`, `GPULobeGuide` (80 B, no spare field, `src/renderer/lobe_guide_pack.h:60-84`)
  and the RT payloads do not change: the value is read by the Transparency fragment only, straight from the record
  (`frame.materialExtensions + extensionIndex + 1`, as `shaders/material_shading.h:841-842`).
- `src/renderer/raster_transport_math.h`: `rasterTransportDispersionIor(ior, dispersion, channel)`: `halfSpread = (ior - 1) * 0.025 *
  dispersion`; red `max(ior - halfSpread, 1)`, green `ior`, blue `ior + halfSpread` (KHR_materials_dispersion implementation note, research
  note A.1). Doctests: ior 1.5, dispersion 1 → (1.4875, 1.5, 1.5125); dispersion 20 → (1.25, 1.5, 1.75); ior 1.02, dispersion 100 → red
  clamps to 1.
- `shaders/transparency_shading.h` `transparencyShade`: for a volume or liquid fragment with `dispersion > 0`: three exit points (ticket 27,
  or ticket 28's path for a liquid, with the channel's ior), three levels of detail (ticket 25 step 3 with the channel's ior), three
  trilinear taps, taking `.r`, `.g`, `.b` respectively; the path length, the absorption, the foreground decision and the edge weight are
  those of the green channel (declared: one depth read). Thin-walled fragments ignore the value (no refraction). The branch is a run-time
  test inside code already gated by `TRANSPARENCY_FRAGMENT` (bit 3) and the raster-transport branch; no new function constant unless the
  cost check below fails.
- Support table: a `dispersion` entry (Approximated, ids `three_pyramid_taps_per_channel_ior`,
  `green_channel_decides_path_foreground_and_fade`, `ignored_on_rt_transport_and_probes`), owned by ticket 03 (N15; Proposed additions) and
  attached per material here with the transport of ticket 24. The F15 phrase "caustics and dispersion out of scope"
  (`docs/F15_HANDOFF.md:242`) is superseded in the F16 handoff.
- Pipelines, graph, graph key, report: unchanged.
- Reference tool: `tools/f16_raster_reference.py render --dispersion` (per-channel steps 3, 4, 6 of ticket 25; control `single-ior`);
  self-test: S3 slab solved in closed form per channel.
- Consumers: the Khronos corpus run of ticket 43 (assets that carry the extension stop being refused).

Fixture `ras-dispersion` (added to the validation bench here): two slabs (cube scaled (1.0, 1.2, 0.1)), centres (-0.75, 1, 0) and
(0.75, 1, 0), yaw 40 degrees, thicknessFactor 5 (0.5 m world), ior 1.5, roughness 0, white, t 1; slab 0 dispersion 20 (iors 1.25 / 1.5 /
1.75: lateral exit shifts about 0.08 / 0.13 / 0.16 m, 5–8 px between channels, so the control discriminates), slab 1 dispersion 1 (the
realistic range; sub-pixel shifts; reported). Backdrop: the 2.0 / 1.0 checker at z = -3 (36 px cells); environment 0.5; no light; camera
(0, 1, 4) → (0, 1, 0), fov_y 60 degrees; 1280×720; 8 frames, capture frame 7, seed 1; engine arguments of 25b.

F16 path matrix:
- meshlet: `ras-dispersion@model` (measured; proposed gate RAS-6 below).
- indexed overflow: `ras-dispersion@overflow`: same metric against that run's `opaque` capture.
- forced Apple9: `--force-family apple9 --pipeline-sync`: 0 ULP against native (no preset-dependent pass, N2).
- `--rt on/off`: raster transport as above at `--rt off` and once with `--rt on`. RT transport (`--transmission rt --rt on --reflections
  rt`, same seed): the capture with dispersion 20 is byte-identical to the capture with dispersion 0 (the parameter is ignored); with
  probes (`--rt off --transmission probes`) likewise.
- reconstruction: native. MetalFX temporal: N/A — raster glass is not tested under MetalFX temporal (directive N10). MetalFX denoised:
  N/A — `--transmission raster` refused there (A6).
- fog/atmosphere/clouds: N/A — no new interaction (the three taps read the same fogged pyramid).
- mirrored instances: slab 0 mirrored in its local X: 0 px against the rig.
- runtime activation: N/A — no presence bit, no new pipeline. partial render: N/A.
- async-compute and graph-transients: the rig with each flag, 0 ULP.
- scenes without the feature: every `ras-*` rig (dispersion 0): 0 ULP against ticket 28.

Reference: ticket 25's tool with `--dispersion` (deterministic; the same declared approximations plus the three listed in the support
entry). Independent validation: its S3 self-test per channel (three closed-form slab solutions) and the doctest table of the ior helper.

Gates: decision 12 defines no gate for dispersion.
- [ ] no decision-12 gate applies — see "Proposed additions" (RAS-6); not invented here.
Ticket-specific acceptance (identities, no threshold needed):
- [ ] loader: an asset with `KHR_materials_dispersion` in `extensionsRequired` loads; the value reaches `VolumeBlock::dispersion`, the
      extension record and the support report; the rewritten tests pass.
- [ ] dispersion 0: every `ras-*` capture 0 ULP against the previous ticket; `tools/f15_check.py` transmission keys keep their states and
      the three captures of ticket 24 stay 0 ULP (the record word was 0 before).
- [ ] RT transport and probes ignore the value: 0 ULP between dispersion 0 and 20 (`--lighting-seed 1`).
- [ ] cost: `ras-budget-pane` variant with thicknessFactor 0.05 and dispersion 0 against ticket 28's binary: GPU p50 delta inside the A/A
      spread of the band tool's rotation (else the branch moves behind a constant bit, with the planner's approval); with dispersion 1:
      delta reported (two more taps).
- [ ] `ras-dispersion@model` measured and reported with the reference control `single-ior` (the control must change the per-channel
      metric of slab 0 by more than the RAS-1 bounds, which shows the rig discriminates before a gate exists).

Feasibility: the reference and the engine evaluate the same three closed-form exit points; the differences are those of RAS-1 (fixed-point
sampler weights on checker edges, half-float pyramid). The control is discriminating by construction on slab 0: red and blue samples land
5–8 px from the green one on 36 px cells, so about a fifth of the pixels change one channel by a factor of two.

Identity: 0 px on every existing check; 0 ULP for dispersion 0 as listed. The two loader tests change by design (they asserted the F15
refusal): the change is part of this ticket's review, not a regression. Resolve module: exact (opaque side), fast (transparent fragments).
Determinism: bit-reproducible with `--rt off`.
Cost: + two exit points and two trilinear taps per dispersive volume fragment: estimate + 0.05–0.10 ms per full-screen-equivalent at
1080p, inside the 1.6 ms raster-glass budget of decision 13; 0 for other fragments. D2 band: `tools/f16_band.py` at its default once
(extension-pack and loader code are load-time; the shader edit is behind bit 3). No struct size change (one word of `GPUMaterialExt1` is
named, frozen by 02).

Commands (GPU lock `python3 tools/gpu_lock.py`; every capture `--pipeline-sync`, `fallbackDraws == 0`):
- `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (CPU; includes the rewritten `gltf_loader`,
  `gltf_materials`, `material_extension_pack` tests); `cmake --build build/linux --target metal_syntax_check`.
- `uv run --offline --no-project --python 3.13 --with mitsuba==3.9.1 --with numpy python -I tools/f16_check.py --run --only
  ras-dispersion@model --only ras-volume-slab@model --only ras-foreground@model --only ras-offscreen@fallback --only ras-liquid-flat-bed
  --out build/f16-check` (under 1 min GPU), then `@overflow @apple9 @rt @mirrored @async @transients`.
- RT / probes identity: the rig twice per transport (dispersion 0 and 20 through the bench variant), `--transmission rt --rt on
  --reflections rt --lighting-seed 1 --frames 128 --capture-linear-accumulate 112`, then `cmp` (about 2 min GPU).
- `uv run ... python -I tools/f15_check.py --run --expect green --only transmission-rtoff --only transmission-factor-tint --only
  transmission-glass-behind-glass --out build/f15-material-f16-29`, `cmp`.
- `python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base` (three modes); `python3 -I tools/f16_band.py run
  --out build/f16-band/t29 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor`. Battery pacing between blocks.

Timebox and fallback: 1 day. If the run-time branch costs more than the A/A spread at dispersion 0, the branch moves behind a constant bit
(planner's approval; 30 stays free, decision 11).

Out of this ticket: dispersion on the RT transport (EDGE candidate); spectral sampling with more than three channels; per-channel
absorption path; gemstone-like internal reflections (the extension's own caveat).

Effect on existing checks: no existing asset or rig carries the extension except as an unknown or refused one: the Khronos corpus notes are
re-read by ticket 43 (a model that lists the extension as used now reports it as Approximated instead of unknown). `tools/visual_check.sh`,
the F13/F14 corpus, `tools/f15_check.py` and Sponza D2: extension records byte-identical (the word was already written 0), 0 px.

## Proposed additions (for the planner)
- RAS-6 dispersion (not in decision 12): reference = ticket 25's tool with per-channel ior; metric = the RAS-1 error taken per colour
  channel (maximum over RGB, since a luminance metric hides fringes) over the glass mask minus a 2-pixel band; proposed thresholds = those
  of RAS-1 (mean <= 0.5 %, p99 <= 2 %); negative control `single-ior` (the three taps collapse to the green one).
- Ticket 03 (N15): the `dispersion` support entry and its three ids.

## Round 1 changes
m7 (status: C3 answered "in"), M8-equivalent for this ticket (no frozen gate: RAS-6 stays a proposal, the control's discrimination is
measured), M2 / N10 (no MetalFX-temporal test), A6, N17 (01, 04, 28, 02 in the header), the `GPUMaterialExt1` word now frozen by 02 (no
amendment asked), support entry routed to 03.
