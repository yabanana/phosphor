# 38a: Linear capture of the lighting guides (albedo, shading normal, material, emission)
Roadmap: F16.4 (verification seam of DEC-2, DEC-3, DEC-4, DEC-6)   Split from index ticket 38 (see the reply to the planner).
Blocked by: 03 — owner of the option table and of the signal names   Blocks: 38b, 38c, 39, 40, 41
Status: ready once 03 reserves the names (no decal code involved: verifiable on F15 scenarios today)

Objective: `--capture-linear-signal guide-albedo | guide-normal | guide-material | guide-emission | resolve-normal` export, as linear
PFM, the per-pixel values the lighting consumed: the `GPUDISurface` record after the indexed-overflow pack, and the resolve's
normal + roughness target. Proven equal to the existing guide readback on a F15 scenario, meshlet and forced overflow.

Why: gates DEC-2, DEC-4 and DEC-6 are defined on "the guides", and no capture exposes them. The option accepts hdr, indirect-diffuse,
direct, shadow, shadow-position, shadow-normal (geometric), specular, ao, three filtered signals, cloud-transmittance, reactive
(`src/core/launch_options.cpp:737-749`). Debug modes 1/2 show the RESOLVE's normal / base colour through the colour target
(`shaders/visibility_resolve.metal:186-188`), not the guide record; `--debug-lobe-guide-dump` exists only while the scene's feature
union is non-zero (`src/platform/metal/direct_lighting_passes.cpp`, `reserveGuide`).

## Contracts touched
- `src/core/launch_options.cpp:737-749` (+ the id comment `launch_options.h:516`): ids 13 guide-albedo, 14 guide-normal,
  15 guide-material, 16 guide-emission, 17 resolve-normal; validation next to `:1355-1381`: ids 13-16 need a lighting flag (the
  DirectLighting module owns the surfaces), id 17 needs the visibility path.
- `shaders/lighting_guides.metal` (after `di_receiver_pack`, `:82-96`): `kernel di_guide_capture(params, const device GPUDISurface*,
  texture2d<float, access::write>)`: 13 -> `albedo`; 14 -> `shadingNormal`; 15 -> (`roughness`, `metallic`, `as_type<float>(pad[0])`
  = occlusion); 16 -> `unpackEmission3(pad[1])` (`src/renderer/emission_pack.h:71-72`); alpha = `valid`; invalid surface -> 0.
- `src/platform/metal/direct_lighting_passes.cpp`: conditional compute pass "Guide capture signal" declared after "Indexed DI
  receiver pack" (`:260`), reads "DI surfaces" (`surfaceRef`) at `StageDispatch`, writes an RGBA32F texture of `frame.width x
  frame.height`; its ref is handed to the engine's linear capture (`src/app/engine.cpp:2435`), the pattern of signal 1
  (`src/platform/metal/gi_passes.cpp:157`). Id 17: the capture source is `visibility_->normalRoughness()` (no new pass).
- Structs: none changed (`GPUDISurface` is read as it is, `src/renderer/gpu_types.h:1011-1023`).
- Function constants: none. Pipeline descriptor: 1 compute (`di_guide_capture`), requested only when a signal 13-16 is selected;
  test-only, not archived (compiled under `--pipeline-sync`). Graph key: the existing direct-lighting / linear-capture versions flip
  with the option (pass present only with the option: no empty encoder).
- Consumers of the new data: `tools/f16_check.py` (04) and the scripts of 38b-41. No renderer consumer.

## F16 path matrix
- meshlet: `specular-grid-sun` (bench 2), captures vs the readback dump (below).
- indexed overflow: the same with `--debug-meshlets 1 --debug-meshlets-corrupt count` (exit 1 by design, as in
  `tools/f15_lobe_guide_overflow_check.sh:15-21`): captures valid on every covered pixel and equal to the overflow run's dump.
- forced Apple9: one run with `--force-family apple9 --pipeline-sync`: same equality, `fallbackDraws == 0`.
- `--rt on/off`: the fixture runs `--rt off` (legacy); one `--rt on --lighting restir` run to show the pass coexists with DI passes.
- reconstruction mode and reactive mask: N/A — captured before reconstruction, at render resolution.
- fog / atmosphere / clouds: N/A — guides are written before them.
- mirrored instances: N/A — a copy of existing records.
- runtime activation / partial render: N/A — a capture option, compute only.
- async-compute and graph-transients: one run each with the capture on: self-checks green.
- scenes without the feature (= runs without the option): pass absent; 0 px on `visual_check`, same pass list on Sponza D2.

## Fixture
`--scene procedural --bench 2 --material-scenario specular-grid-sun --render-path visibility --geometry-path mesh --rt off
--shadows off --lighting legacy --gi off --reflections ssr --ao off --lighting-denoise custom --lighting-seed 1 --post --upscaler
native --resolution 640x360 --frames 64 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync`
(the command of `tools/f15_lobe_guide_overflow_check.sh:16`), camera of `MaterialValidation` ((0, 2, 5.5) -> (0, 2, 0), fovY 60 deg),
5 x 5 spheres; plus `--debug-lobe-guide 1 --debug-lobe-guide-dump FILE` in a second run of the same frame. No decal.

## Reference
The readback dump (`count x sizeof(GPUDISurface)` bytes first: a blit of the same buffer, validated in F15 ticket 06 against its
CPU reconstruction). Deterministic, no noise. Independent of the new kernel (blit vs compute). Additional independent check:
`guide-normal` against `resolve-normal` (a different producer: the resolve kernel, half-float target).

## Gates (frozen before measurement; ids from decisions/12)
None of decision 12 applies (a measurement seam). Ticket acceptance:
- [ ] Captures 13-16 equal the dump field by field, 0 ULP, on every pixel (albedo, shadingNormal, roughness, metallic, occlusion;
      emission compared after `unpackEmission3`) — meshlet run.
- [ ] The same under forced overflow, and the count of valid pixels equals the meshlet run's — negative control: capture pass
      declared BEFORE "Indexed DI receiver pack" (`PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE=pre-pack`), expected: overflow pixels read
      zero and the equality FAILS.
- [ ] `resolve-normal` vs `guide-normal`: max abs <= 2^-10 on valid pixels minus a 1-pixel silhouette band (half-float target).
- [ ] API + shader validation clean; `GPU allocations` 0 in measured frames; without the option the pass list is unchanged.

## Feasibility
A field copy: equality is exact by construction once the pass is after the pack; the control shows the ordering matters.

## Identity
0 ULP between capture and dump; existing images 0 px (option off = no pass). Resolve module: fast (base) module on this fixture.

## Determinism
Bit-reproducible (copies).

## Cost
Only with the option: one compute pass over the render area (< 0.1 ms, 14 MiB at 1280x720 for the RGBA32F target, transient).
D2 band: N/A (pass absent). Budget: none (test tooling). Struct growth: none.

## Commands (shared GPU lock; `pgrep -x phosphor` guard as in the F15 scripts)
```
tools/f16_guide_capture_check.sh build/release/phosphor build/f16-guide-capture      # new script, pattern of
                                                                                     # tools/f15_lobe_guide_overflow_check.sh; ~1 min, 12 short runs
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base   # 0 px, ~3 min
cmake --build build/linux --target metal_syntax_check
```
Every capture uses `--pipeline-sync`.

## Timebox and fallback
Half a day. Fallback if the engine's linear capture cannot take a module-owned texture for new ids in that time: dump the buffer
with the existing readback path extended to scenes without features (a raw file instead of a PFM); the gates of 38b-41 are unchanged.

## Effect on existing checks
None without the option (no pass, no descriptor request). `tools/f15_check.py` and the F13/F14 corpus never pass the new names.

## Out of this ticket
Any decal code. The resolve-side albedo: the resolve stores a diffuse albedo that already includes `(1 - metallic) x envDiffuse`
(`shaders/material_shading.h:1309`), so DEC-2 uses the guide's `albedo` (= `ShadingResult::baseColor`,
`shaders/visibility_resolve.metal:511`); image-level equality of the resolve is DEC-1 (38b).
