# 38a: Linear capture of the lighting guides (albedo, shading normal, material, emission) and of the resolve normal
Roadmap: F16.4 (verification seam of DEC-1 guides, DEC-2, DEC-3, DEC-4, DEC-6)   Split from index ticket 38 (38a capture seam,
38b1 / 38b2 compute sites, 38c indexed-overflow sites).
Blocked by: 03 — owner of the option table and of the capture-signal names, ids and refusals (N12: `guide-albedo`, `guide-normal`,
`guide-material`, `guide-emission`, `resolve-normal`); 01a — `tools/gpu_lock.py`; 01b — the base references `build/reference-f16-base`
and `build/f16-baseline/exact` of the identity proof; 04 — `tools/f16_check.py`, whose capture-command builder passes these signals
for the decal keys of 38b1-41 and in which this ticket registers the key `guide-capture` (verdict of the script below)
Blocks: 38b1, 38c, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device (wave 7, 2026-11-25: 4037c3d5; residues W5-R2, W7-R1, W7-R5): the doctest, MSL-syntax and Python gates are green on the merged tree; no box is ticked — the six guide-capture keys with the pre-pack control, absence on existing runs and the validation layers wait for the final battery. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): 6/6 keys met (`guide-capture` and its `@overflow` / `@apple9` / `@rt` / `@async` / `@transients` variants; control `pre-pack` fails on `@overflow`), `resolve-normal` against `guide-normal` 5.4e-4 (meshlet) and 2.6e-4 (overflow) against the 2^-10 bound, 43 116 valid pixels equal in both paths; 22.38a.d (shader validation) PASS and 16.38a.g2 PASS (attempt 5, carried); the GPU-allocation clause stays open (the capture run reports 66 one-shot readback allocations, no warmed twin); PARTIAL: device gates met; open boxes: GPU allocations 0 not evidenced on the capture rig (one-shot readbacks, no warmed twin). Planning status before writing: ready (round 3 corrected) — half an agent-day, one result (the five capture signals and their readback proof), one owner.

Objective: `--capture-linear-signal guide-albedo | guide-normal | guide-material | guide-emission | resolve-normal` export, as linear
PFM, the per-pixel values the lighting consumed: the `GPUDISurface` record after the indexed-overflow pack, and the resolve's
normal + roughness target. Proven equal to an independent readback of the same buffer on an F15 scenario, meshlet and forced
overflow.

Why: gates DEC-1 (guide part), DEC-2, DEC-3, DEC-4 and DEC-6 are defined on "the guides", and no capture exposes them. The option
accepts hdr, indirect-diffuse, direct, shadow, shadow-position, shadow-normal (geometric), specular, ao, three filtered signals,
cloud-transmittance, reactive (`src/core/launch_options.cpp:737-749`, ids 0-12, comment at `launch_options.h:516`). Debug modes 1/2
show the RESOLVE's normal / base colour through the colour target (`shaders/visibility_resolve.metal:186-188`), not the guide record.

## Contracts touched
- `src/core/launch_options.cpp:737-749` (and the id comment `launch_options.h:516`): the five names with the ids 03 assigns
  (16-20 as 03 assigns them, N12: guide-albedo 16, guide-normal 17, guide-material 18, guide-emission 19, resolve-normal 20; this ticket
  follows 03 if its table changes). Validation in the block at `:1355-1412`, next to the existing receiver-guide rule (`:1408`):
  - ids 16-19 require the module that owns the surfaces, with the SAME condition that creates `DirectLightingPasses`
    (`src/app/engine.cpp:365`): `directLighting != Legacy || gi != Off || reflections != Off || ao != Off || lightingDenoise != Off ||
    fog`; error text "Guide capture requires the direct-lighting module (--lighting clustered|brute|restir, --gi, --reflections, --ao,
    --lighting-denoise or --fog)". The general `lighting` flag (`launch_options.cpp:1332`) is NOT enough: `--shadows csm` alone or
    `--atmosphere on` alone set it but create no `DirectLightingPasses` (`engine.cpp:363-366`), so the pass would bind a null module
    (review B1).
  - id 20 needs only the linear-capture rule (`--render-path visibility` and `--frames`), as 03's table states (row 20; directives R1,
    R27: refusals are 03's, cited here): its source, the resolve's normal + roughness target, is written in every visibility mode
    (`visibility_resolve.metal:191`), the unlit one included.
  - Directive R22: every `guide-*` capture (ids 16-19) of the decal lane runs in a mode that creates `DirectLightingPasses` (R, C, D, X
    of 38b1); the U-mode acceptance items of 38b1, 38c, 39, 40 and 41 read `hdr` only (`resolve-normal` and `reactive`, which the
    launcher accepts in U, may be captured and reported there). The overflow tool of 38c chooses its signal set from the mode.
  - doctest in `tests/test_launch_options.cpp` (pattern of the existing capture-signal cases): every name parses; `guide-albedo` with
    `--shadows csm --lighting legacy` (no module) is refused, `resolve-normal` with the U flags is accepted — negative control of the rule: the same test with the condition replaced
    by the `lighting` flag must accept that combination (written first, it fails).
- `shaders/lighting_guides.metal` (after `di_receiver_pack`, `:82-96`): `kernel di_guide_capture(params, const device GPUDISurface*,
  texture2d<float, access::write>)`: 16 -> (`albedo`, `valid`); 17 -> (`shadingNormal`, `valid`); 18 -> (`roughness`, `metallic`,
  `as_type<float>(pad[0])` = occlusion, `valid`); 19 -> (`unpackEmission3(pad[1])` (`src/renderer/emission_pack.h:71-72`), `valid`);
  an invalid surface writes 0 in every channel. Fields as at `src/renderer/gpu_types.h:1011-1023`.
- `src/platform/metal/direct_lighting_passes.cpp`: conditional compute pass "Guide capture signal" declared after "Indexed DI receiver
  pack" (`:260`), reads "DI surfaces" (`surfaceRef`, imported at `:250`) at `StageDispatch`, writes an RGBA32F texture of
  `frame.width x frame.height`; its ref is handed to the engine's linear capture through the selection chain at
  `src/app/engine.cpp:2435-2441` (one more branch per id). Id 20: the capture source is `visibility_->normalRoughness()`
  (`src/platform/metal/visibility_renderer.h:106`, resolve output 1 written at `visibility_resolve.metal:191`): no new pass.
- Diagnostic of the negative control: environment variable `PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE=pre-pack` declares the capture pass
  BEFORE "Indexed DI receiver pack" (precedent of diagnostic variables: `src/platform/metal/denoise_passes.cpp:62-70`); never set by a
  product run or a tool other than this ticket's script.
- Independent readback for the reference: the `--debug-lobe-guide N` snapshot already copies the DI surfaces followed by the lobe guides
  into the shared buffer `lobeReadback` (read at `direct_lighting_passes.cpp:331-337`), but `--debug-lobe-guide-dump FILE` writes only
  the guide part (`:344-348`). This ticket adds a sibling file `FILE.surfaces` with the `count x sizeof(GPUDISurface)` surface bytes of
  the same snapshot; `FILE` itself is unchanged byte for byte (its readers `tools/f15_lobe_guide_overflow_check.sh` and
  `tools/f15_guide_dump_compare.py` keep working).
- Structs: none changed (`GPUDISurface` is read as it is). Function constants: none. Pipeline descriptor: 1 compute
  (`di_guide_capture`), requested only when a signal 16-19 is selected; test-only, not archived (compiled under `--pipeline-sync`;
  `archive_check` never selects these signals). Graph key: the linear-capture version (`linearCapture_->version()`,
  `engine.cpp:1904`) flips with the option; the pass is present only with the option (no empty encoder).
- Consumers of the new data: `tools/f16_check.py` (04) and the scripts of 38b1-41 (`tools/f16_decal_overflow_check.sh` of 38c).
  No renderer consumer.

## F16 path matrix
- meshlet: `specular-grid-sun` (bench 2), captures vs the readback (below).
- indexed overflow: the same with `--debug-meshlets 1 --debug-meshlets-corrupt count` (exit 1 by design, as in
  `tools/f15_lobe_guide_overflow_check.sh:15-21`): captures valid on every covered pixel and equal to the overflow run's readback.
- forced Apple9 (N2): no preset-dependent pass produces the surfaces (the guides kernel and the receivers run before ReSTIR, the
  denoiser, DDGI and fog), so: one run with `--force-family apple9 --pipeline-sync`: the same capture == readback equality, and the five
  captures 0 ULP against the native captures; `fallbackDraws == 0`, `hardware.effective_capabilities == apple9`.
- `--rt on/off`: the fixture runs `--rt off` (legacy DI, `--reflections ssr --lighting-denoise custom` create the module); one run
  with `--rt on --shadows rt --lighting restir` of the same scenario shows that the pass coexists with the DI passes (capture ==
  readback).
- reconstruction mode and reactive mask: N/A — captured before reconstruction, at render resolution.
- fog / atmosphere / clouds: N/A — guides are written before them (and `--fog on` is one of the module conditions: covered by the doctest).
- mirrored instances: N/A — a copy of existing records.
- runtime activation / partial render: N/A — a capture option, compute only.
- async-compute and graph-transients: one run each with `guide-albedo` on: capture == readback, self-checks green.
- scenes without the feature (= runs without the option): pass absent; 0 px on `visual_check`, same pass list on Sponza D2.

## Fixture
`--scene procedural --bench 2 --material-scenario specular-grid-sun --render-path visibility --geometry-path mesh --rt off
--shadows off --lighting legacy --gi off --reflections ssr --ao off --lighting-denoise custom --lighting-seed 1 --post --upscaler
native --resolution 640x360 --frames 64 --warmup 0 --fixed-timestep --no-ui --no-vsync --no-gpu-timing --pipeline-sync`
(the command of `tools/f15_lobe_guide_overflow_check.sh:16`; a feature scene, so the lobe guide and its readback exist, `reserveGuide`,
`direct_lighting_passes.cpp:101-104`), camera of `MaterialValidation` ((0, 2, 5.5) -> (0, 2, 0), fovY 60 deg), 5 x 5 spheres, no decal;
plus `--capture-linear FILE.pfm --capture-linear-frame 63 --capture-linear-signal S --debug-lobe-guide 1 --debug-lobe-guide-dump
FILE.bin` in the same run (one signal per run: 5 signals x {meshlet, overflow} + Apple9 + `--rt on` + async + transients = 14 runs of
about 5 s). The script uses the snapshot of frame 63 (the last `LOBE-GUIDE check frame 63` line); a run whose last checked frame is
not 63 fails the script.

## Reference
The `FILE.surfaces` readback (a blit of the same buffer into shared memory, validated in F15 ticket 06 against its CPU reconstruction
for the guide part). Deterministic, no noise. Independent of the new kernel (blit vs compute shader). Additional independent check:
`guide-normal` against `resolve-normal` (a different producer: the resolve kernel, half-float target).

## Gates (frozen before measurement; ids from decisions/12)
None of decision 12 applies (a measurement seam). Ticket acceptance:
- [x] Captures 16-19 equal the readback field by field, 0 ULP, on every pixel (albedo, shadingNormal, roughness, metallic, occlusion,
      valid; emission compared after `unpackEmission3`) — meshlet run.
- [x] The same under forced overflow, and the count of valid pixels equals the meshlet run's — negative control:
      `PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE=pre-pack` under forced overflow, expected: overflow pixels read the pre-pack record (invalid,
      zero) and the equality FAILS on >= 1 % of the valid pixels (every pixel of the frame is an overflow pixel in that mode).
- [x] `resolve-normal` vs `guide-normal`: max abs <= 2^-10 on valid pixels minus a 1-pixel silhouette band (half-float target:
      relative 2^-11 on unit components).
- [x] Validation rule doctest (above) with its negative control.
- [ ] API + shader validation clean on the meshlet run (`MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 --no-pipeline-archive`);
      `GPU allocations` 0 in measured frames; without the option the pass list is unchanged. — open at the final battery (attempt 6): GPU allocations 0 not evidenced on the capture rig (the run reports 66 one-shot readback allocations, no warmed twin); shader validation 22.38a.d PASS

## Feasibility
A field copy: equality is exact by construction once the pass is after the pack; the control shows the ordering matters. The readback
and the capture read one buffer version (both after the pack in the same frame).

## Identity
0 ULP between capture and readback; existing images 0 px (option off = no pass). Resolve module: fast (base) module for the guides
kernel (always fast maths, F15 state); the resolve of this feature scene runs the exact module (F15 default), which is why
`resolve-normal` is compared with a bound, not bit for bit.

## Determinism
Bit-reproducible (copies).

## Cost
Only with the option: one compute pass over the render area (< 0.1 ms; RGBA32F target 3.5 MiB at 640x360, 14 MiB at 1280x720,
transient). D2 band: N/A (pass absent; the metallib gains a kernel that no Sponza pipeline uses: `tools/f16_exact.sh` 5 PFM
byte-identical is the proof). Budget: none (test tooling). Struct growth: none.

## Commands (shared GPU lock; `pgrep -x phosphor` guard as in the F15 scripts)
```
cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure                         # ~3 min, no GPU
python3 tools/gpu_lock.py zsh tools/f16_guide_capture_check.sh build/release/phosphor build/f16-guide-capture   # new script, pattern of
                                                                       # tools/f15_lobe_guide_overflow_check.sh; ~2 min, 14 short runs
PHOSPHOR_DIAGNOSTIC_GUIDE_CAPTURE=pre-pack python3 tools/gpu_lock.py zsh tools/f16_guide_capture_check.sh build/release/phosphor \
     build/f16-guide-capture/control --control        # must FAIL (the script exits 0 only if the equality fails), ~20 s
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base   # 0 px, ~3 min
python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact/t38a      # 5 PFM cmp-identical to build/f16-baseline/exact, ~2 min
python3 tools/gpu_lock.py zsh tools/f15_lobe_guide_overflow_check.sh build/release/phosphor build/f16-regress/lobe   # the dump format is unchanged
cmake --build build/linux --target metal_syntax_check     # Linux / CI host
```
Every capture uses `--pipeline-sync`. GPU total about 10 min; battery: one block, no rest needed.

## Timebox and fallback
Half a day. Fallback if the engine's linear capture cannot take a module-owned texture for new ids in that time: the gates of 38b1-41
read the `FILE.surfaces` readback directly (a raw file instead of a PFM, the same fields); their thresholds are unchanged.

## Effect on existing checks
None without the option (no pass, no descriptor request). `tools/f15_check.py` and the F13/F14 corpus never pass the new names; the
`--debug-lobe-guide-dump` file keeps its bytes (proof: `tools/f15_lobe_guide_overflow_check.sh` passes).

## Out of this ticket
Any decal code. The resolve-side albedo: the resolve stores a diffuse albedo that already includes `(1 - metallic) x envDiffuse`
(`shaders/material_shading.h:1309`), so DEC-2 uses the guide's `albedo` (= `ShadingResult::baseColor`,
`shaders/visibility_resolve.metal:511`); image-level equality of the resolve is DEC-1 (38b1). 42 (outcome B) may add a debug
signal for `materialRevision` to this pass.

## Round 1 changes
- B1: the validation of ids 16-19 follows the module rule of `src/app/engine.cpp:365` (not the `lighting` flag of
  `launch_options.cpp:1332`), with a doctest and its negative control.
- M4, N17: blocked by 01 (lock, base references) and 04 (runner key `guide-capture`, capture builder) besides 03.
- N12: the names (and their ids) are 03's.
- Checklist (4): the reference was wrong — `--debug-lobe-guide-dump` writes only the lobe guides (`direct_lighting_passes.cpp:344-348`);
  this ticket adds the `FILE.surfaces` sibling with the surface bytes of the same snapshot (`:331-337`), the existing file unchanged.
- N2: forced Apple9 compared native vs Apple9 on the guide captures (no preset-dependent producer).
- Line citations re-verified: `launch_options.cpp:737-749,1332,1355-1412,1408`, `launch_options.h:516`, `engine.cpp:363-366,1904,
  2435-2441`, `lighting_guides.metal:82-96`, `emission_pack.h:71-72`, `gpu_types.h:1011-1023`, `direct_lighting_passes.cpp:101-104,250,
  260,331-337,344-348`, `visibility_renderer.h:106`, `visibility_resolve.metal:186-188,191,511`, `material_shading.h:1309`,
  `denoise_passes.cpp:62-70`, `tools/f15_lobe_guide_overflow_check.sh:15-21`.

## Round 2 changes
- Review round 2 M3 / directive R22: the guide signals are captured only in modes that create the direct-lighting module; unlit
  acceptance items of 38b1-41 read `hdr` (and `reactive`) only; the 38c overflow script chooses its signal set from the mode.
- Id 20 (`resolve-normal`): accepted on every visibility run with a linear capture, as 03's corrected row 20 states (decals review
  M3); the doctest checks it is accepted with the U flags. Ids 16-19 keep the module rule and the error text, which 03 now quotes
  verbatim.
- Directives R4 / R6: Blocked by names 01a (lock) and 01b (base references) separately.
- Directive R19: the fixture command (`--rt off --shadows off --lighting legacy --gi off --reflections ssr --ao off --lighting-denoise
  custom`) creates the module (`src/app/engine.cpp:365`) and is accepted (no RT feature without `--rt on`, `src/core/launch_options.cpp:
  1371-1372`; SSR needs no RT, `:1364`); the `--rt on --shadows rt --lighting restir` arm satisfies `:1371-1372`.
- Checklist unchanged otherwise (half a day; reference = `FILE.surfaces` blit readback; control `pre-pack`).

## Round 3 changes
- Review round 3 m8 / directive S13: the Blocks line equals the reverse of the Blocked-by lines (38b1, 38c, 45, 46); 39, 40, 41 are
  reached through 38b1 / 38c.
- No other round-3 item concerns this ticket (precision checklist all met in the review). Checklist re-run: (2) citations unchanged
  (`launch_options.cpp:737-749,1332,1355-1412,1408`, `engine.cpp:363-366,1904,2435-2441`, `lighting_guides.metal:82-96`,
  `direct_lighting_passes.cpp:250,260,331-337,344-348`); (11) the fixture command creates the module (`src/app/engine.cpp:365`) and is
  accepted (`src/core/launch_options.cpp:1364,1371-1372`, R19); (13) Blocked by 03, 01a, 01b, 04 with reasons.
