# 39: Textured decals with analytic gradients (DEC-5, DEC-6 textured)
Roadmap: F16.4   Blocked by: 01a — GPU lock, `tools/f16_exact.sh`, `tools/f16_band.py` (D2 band and the budget rotation); 01b — base
references `build/reference-f16-base`, `build/f16-baseline/exact`; 02 — `GPUDecalFrame::ray00 / rayDx / rayDy /
mipScale` (frozen there; this ticket reads them); 03 — `--debug-decals-corrupt quad-derivatives` and the `decals` support id
`decal_textures_isotropic_trilinear`; 04 — bench class (rigs below), the runner key `dec-texture` and the DEC-6 key
`dec-overflow-textured` (defined by 04, directive S3); 37 — `decalRayBasis` and `DecalPasses::prepareFrame`, the one writer of the ray
basis and `mipScale` (directive S13), which this ticket's doctest pins; 38b1 — hook, `decal_apply.h`, decal stage, `tools/f16_reference.py
decal`, guide-capture rigs; 38c — the overflow statements and the DEC-6 backend `tools/f16_decal_overflow_check.sh` (with `tools/f16_decal_overflow.py`; textured form, `/rig=decal-textured`)
Blocks: 40, 45, 46 (reverse of the Blocked-by lines, regenerated in round 4; the reasons are in the blocked tickets' Blocked-by lines)
Status: written and merged, NOT verified on the device before the final battery (merges: f346984b, 39b 9be56d64; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): DEC-5 3/3 (1/1), DEC-1 2/2, DEC-6 1/1 (1/1), 11/11 keys; 18.39.d / d-cmp and 22.39.e1 PASS, the conditional fix brief 26.39.h was not needed; D2 band met (+0.008 ms) and cost row 9 met (resolve 0.049 ms against 0.6 ms); PARTIAL: device gates met; open boxes: shader validation not run on its RT rig (battery rule) and GPU allocations 0 not evidenced on the capture rig. Planning status before writing: ready (round 3 corrected) — one agent-day, risky (timebox and fallback below), one result (textured decals with analytic
gradients at every site), one owner. Nothing built yet.

Orchestrator note (2026-11-25, brief 38b1, reviewed; binding for this ticket's brief): 38b1 applies decals through `#ifdef PHOSPHOR_DECAL_MODULE` blocks compiled only in a NEW shader module (`shaders/material_passes_decals.metal`, functions `phx_decal::…`, plus function constant 29), not through `if (kDecals)` branches in existing functions, so the existing modules' AIR stays byte-identical (gate 38B1-BASE-AIR). The decal arithmetic lives in `src/renderer/decal_apply.h` (C++ / MSL, `PHOSPHOR_FP_STRICT`); `shaders/decal_hook.h` only copies values (a doctest forbids arithmetic there). Where this ticket's text below says otherwise, this note wins: the `shaders/decal_apply.h` this ticket names (sampler, texture alpha) is `src/renderer/decal_apply.h` plus the glue `shaders/decal_hook.h`; texture sampling is not arithmetic but the hook's arithmetic scan (38b1 doctest A11(c)) must still pass or be changed through `allow_test_change` with a reason. Its D2-band item may be replaced by the AIR gate (orchestrator decision at the brief).

Objective: a decal samples its base-colour + alpha and occlusion-roughness-metallic textures at uv = decal.xy + 0.5 with explicit
gradients computed analytically from the pixel's ray differential and the plane of the geometric normal, identically at every site; the
textured result matches a trilinear reference (DEC-5) including at a depth discontinuity inside the footprint, and the forced-overflow
capture matches the meshlet capture (DEC-6, textured form).

## Contracts touched
- `src/renderer/decal_math.h` (36): `decalPositionGradients(P, Ng, pixel, eye, ray00, rayDx, rayDy)` -> dP/dx, dP/dy per pixel.
  Ray convention of 02 (`GPUDecalFrame`, review m2): `ray00` is the unnormalised world-space ray of the CENTRE of pixel (0, 0), so the
  ray of the centre of pixel (x, y) (integer indices) is `r = ray00 + x rayDx + y rayDy`, no half-pixel term. With D = P − eye and the
  plane through P of normal Ng: `s = (D . r) / (r . r)`, `dP/dx = s rayDx − D (Ng . (s rayDx)) / (Ng . D)`, the same for y. When
  `|Ng . D| < 1e-4 |Ng| |D|` (grazing) the gradients are clamped to one decal box per pixel (coarsest mip). `decalUvGradients(rows,
  dPdx, dPdy)` = (row0.xyz . dP, row1.xyz . dP) x `mipScale`. Pixel index per site: the resolve and guides kernels' `pixel`
  (`shaders/visibility_resolve.metal:122`; the resolve evaluates the barycentrics at `pixel + 0.5`, `:151-152`, i.e. the same centre); the overflow
  fragments `uint2(in.position.xy)` (38c). Doctests (`tests/test_decal_math.cpp`): against central finite differences (± 0.5 pixel) of
  the exact ray-plane intersection in double precision, 10 000 random planes / pixels / cameras, relative error <= 1e-3 away from the
  grazing clamp; the pixel-centre convention is pinned by a case that projects a known world point to pixel (17, 9) and checks
  `ray00 + 17 rayDx + 9 rayDy` passes through it within 1e-6 relative, with `ray00`, `rayDx`, `rayDy` produced by 37's
  `decalRayBasis` (`src/renderer/decal_scene.h`) from the inverse of the same view-projection (the doctest pins the WRITER, review round
  3 m1) — negative controls: gradients without the plane term (`s rayDx` only) must fail the 1e-3 bound on tilted planes, and a basis
  built at pixel corners (`x_ndc = 2 x / width − 1`) must fail the (17, 9) case.
- Ray basis and `mipScale`: READ only (review round 3 m1, directive S13). Their one writer is 37 (`DecalPasses::prepareFrame` through
  `decalRayBasis`, from the inverse of `FrameConstants::viewProjection`, the matrix that rasterised the visibility buffer and that the
  resolve uses, `visibility_resolve.metal:146`, so jitter is included; `mipScale = exp2(mipBias)` of the frame). Why the hook needs
  them: the resolve scales its UV gradients by `exp2(p.mipBias)` (`visibility_resolve.metal:169-171`), the fragments by
  `exp2(temporal.mipBias)` (`shaders/forward_surface.inc:138-139`); the hook sees neither parameter block, only `FrameConstants` and the
  frame block. This ticket changes nothing in `decal_passes.cpp`.
- `shaders/decal_apply.h` (38b1): `constexpr sampler kDecalSampler(filter::linear, mip_filter::linear, address::clamp_to_edge)` — no
  anisotropy (the reference's rule), clamp (no wrap at the box border); `textures[index].tex.sample(kDecalSampler, uv, gradient2d(dx, dy))`
  through the bindless table every site already binds (`TextureHandle`, `shaders/material_shading.h:32-34`; precedent `sampleOr`, `:89-94`).
  `w = opacity x baseColor.a x texel.a`; colour = `baseColor.rgb x texel.rgb`; ORM texel: R occlusion, G roughness, B metallic (02), each
  times its factor; `~0u` texture index = constant (38b1's path, unchanged).
- Inputs per site (set by 38b1 / 38c, no new statement here): the resolve and the guides kernel pass the exact triangle normal
  `cross(w1 − w0, w2 − w0)` (`visibility_resolve.metal:182`, `:506`); the overflow fragments pass `cross(dfdx(worldPos), dfdy(worldPos))`
  (38c; recorded there as the deviation of review m11).
- Debug variant for the negative control (review m7: `resolveVisibilityPixel` is NOT restructured): `DECALS` bit 9
  (`DECALS_DEBUG_QUAD_DERIVATIVES`, set only by `--debug-decals-corrupt quad-derivatives`), guides kernel `material_lighting_guides`
  only (DEC-5 is measured on the guide captures). A guarded block of NEW statements appended after the existing guide write
  (`visibility_resolve.metal:508-517`): when the bit is set, for each decal row covering the pixel the kernel recomputes the decal's
  UV differences from the 2x2-quad partners `(x ^ 1, y)` and `(x, y ^ 1)` — partner world positions read from the per-pixel
  `GPUShadowSurface` buffer the kernel already binds (`geometry`, buffer 17, `:440`; the surface each partner pixel shows) — re-applies
  the decal to the receiver's factor-only base parameters (`materials[instance.materialIndex]`: the control is defined on the
  untextured stage receivers) with those gradients, and overwrites `albedo`, `roughness`, `metallic`, occlusion of the guide record.
  No existing statement moves; with the bit clear the block does not exist (function constant), so every product pipeline keeps its
  code. Compiled only when the control runs (never archived, never served in product runs).
- Pipeline descriptors: none new in product runs (same `DECALS = 1` pipelines; the code inside changes). Archive: no descriptor change;
  the metallib is rebuilt. Graph passes, barriers, graph key: unchanged.
- Consumers: the same as 38b1 (the decal's colour, roughness, metallic, occlusion now vary per pixel); proof = DEC-5 on `guide-albedo`
  and `guide-material`, DEC-6 textured on the overflow pair, DEC-1's pair re-run with a 1x1 white texture (below).

## F16 path matrix
- meshlet: DEC-5. indexed overflow: DEC-6 textured form on `decal-textured` through the runner key `dec-overflow-textured/rig=decal-textured` (gate below; backend `tools/f16_decal_overflow_check.sh`).
- forced Apple9 (N2): `decal-textured` with `--force-family apple9 --pipeline-sync`: DEC-5 verdict re-evaluated on the Apple9 run;
  `guide-albedo` / `guide-material` 0 ULP against the native run (guides read no preset); `fallbackDraws == 0`.
- `--rt on/off`: the rig runs the R mode (`--rt on`; guide captures and the `shadow-position` reference input need a lighting producer,
  `src/core/launch_options.cpp:1408`); one `-clustered` capture shows `guide-albedo` 0 ULP against the R run (the hook does not depend on
  the DI algorithm).
- reconstruction: native. MetalFX temporal (N10, unlit path, jittered): `decal-textured-unlit` HDR reported at render scale 1, and the
  mip scale follows `mipBias`: with the temporal upscaler's bias the reference takes `mipBias` from the report and the HDR is compared
  as information (no guide exists on the unlit path). Reactive mask: unchanged (38b1). MetalFX denoised: excluded (owner B3).
- fog / atmosphere / clouds: N/A — gates on guides, written before them.
- mirrored instances: `decal-textured-mirrored` (floor instance scaled (−1, 1, 1)): DEC-5 (the decal's uv is world-anchored).
- runtime activation: N/A — no new pipeline or pass (38c's activation check covers it).
- partial render: N/A — no geometry.
- async-compute and graph-transients: `decal-textured` with each flag: `guide-albedo` 0 ULP against the plain run. Split encoding: N/A.
- scenes without the feature: unchanged pipelines (0 px), as in 38b1.

## Fixture (decal stage of 38b1: floor, wall, sun, no local light, environment 0; R mode; 1280x720, 128 frames, capture of frame 127, seed 1, `--pipeline-sync`)
Texture T1, 256 x 256 RGBA8, procedural at load (no file): with u, v = (texel + 0.5) / 256, s(t) = clamp(4 sin(8 pi t), −1, 1),
c = 0.5 + 0.25 s(u) s(v): R = c, G = 1 − c, B = 0.5 (stored sRGB-encoded), A = 1 − smoothstep(0.42, 0.48, |(u, v) − 0.5|) (linear).
Texture T2 (ORM), 256 x 256, linear: R = 0.5 + 0.5 u, G = 0.2 + 0.6 v, B = step(0.5, u). Mips: the engine's `generateMipmaps`
(`src/platform/metal/metal_texture_manager.cpp:96`).
- `decal-textured`: D1 floor, centre (0, 0, 0.5), size (2.0, 2.0, 0.6), R_y(20 deg) R_x(−90 deg) (LOD about 0..1); D2 far, centre
  (−1.5, 0, −1.2), size (3.0, 3.0, 0.6), R_x(−90 deg): its box spans x in [−3, 0], z in [−2.7, 0.3], y in [−0.3, 0.3], so it covers
  the far floor (LOD about 1..2.5) AND the foot of the wall z = −2 (x in [−3, 0], y in [0, 0.3]); on that wall strip the projection runs
  along the wall plane (decal +Z = world +Y under R_x(−90 deg); decal +Y = world −Z), so on the wall v = (2.0 − 1.2) / 3 + 0.5 = 0.767
  is constant and u = (x + 1.5) / 3 + 0.5 varies with x: a horizontally varying, vertically stretched footprint whose v gradient is 0 (review round 3 m12; the reference has the wall plane, so DEC-5 covers the
  strip: it is part of the ROI, an intended grazing-projection case, not an accident); D0 magnified, centre (1.2, 0, 1.8), size (0.3, 0.3, 0.6),
  R_x(−90 deg) (LOD < 0); D3 over a step: receiver box 1.0 x 0.5 x 1.0 (stage grey) centred (2.2, 0.25, 0.3), decal centre
  (2.2, 0.3, 0.5), size (1.6, 1.6, 1.4), R_x(−90 deg): its footprint holds the box top, the floor around it and the depth edge between
  them. All four: T1 + T2, factors 1, opacity 1, channels colour | roughness | metallic | occlusion. 4 decals, applied in table order
  D0 < D1 < D2 < D3 (sort orders 0..3).
- Variants: `-mirrored` (floor instance scaled (−1, 1, 1)), `-away` (the four decals displaced by (0, −50, 0)), `-unlit` (U mode, HDR
  only), `-clustered` (C mode).
- `decal-textured-1x1-<mode>` (A) / `-ref` (B), modes unlit and restir: DEC-1 rigs of 38b1 with a 1 x 1 white base-colour texture and a
  1 x 1 white ORM texture on the decal (A); B unchanged.

## Reference
`tools/f16_reference.py decal --textured` (extension of 38b1's decal reference): inputs = the `--export-reference` snapshot (camera; the
complete device mip chain of T1 / T2, decoded, as `MetalTextureManager::referenceTextures` exports it, `metal_texture_manager.cpp:67-88`),
the rig constants, and the engine's `--capture-linear-signal shadow-position` capture (RGBA32F world position; legal in R) as the declared
source of WHICH surface a pixel shows (no band at the depth edge). Per pixel, in double precision: the analytic plane of that surface,
uv, analytic uv gradients (closed-form derivative of the ray-plane intersection with 02's pixel-centre rays), LOD =
log2(max(|(du/dx W, dv/dx H)|, |(du/dy W, dv/dy H)|)) + log2(mipScale) clamped to the chain, trilinear between the two levels, bilinear
with clamp-to-edge inside a level, sRGB decode before filtering (as the device samples sRGB textures); blend over the receiver in table
order. No noise. Modelled approximations: isotropic trilinear filtering (the declared sampler), 8-bit texels.
Independent validation: (a) D0 (magnified, level 0 only: no LOD rule) must match within p99 <= 0.5 %; (b) with T1 / T2 replaced by
constant textures the reference equals the DEC-2 reference of 38b1 exactly; (c) the reference LOD of D1 at the image centre equals the
value computed by hand from the camera distance and the texel density, recorded in the ticket's log.
ROI_edge (decision 12, review m6): pixels within 2 px (Chebyshev) of a depth discontinuity, a discontinuity being a pair of 4-neighbour
pixels whose view depths, computed from the `shadow-position` capture and the exported camera, differ by more than 2 % of the smaller
depth (the 0.5 m step at about 4 m gives ~12 %; adjacent floor pixels differ by about 0.3 % at this camera); restricted to the footprints.

## Gates (frozen before measurement; verbatim from decisions/12)
- [x] DEC-5 texture | procedural textured decal, reference with the same trilinear rule and the per-pixel surface from the position
      capture | `e` inside the footprint, including ROI_edge (pixels within 2 px of a depth discontinuity) | p99 <= 2 % — negative
      control: emulated quad differences (`--debug-decals-corrupt quad-derivatives`) at the discontinuity (ROI_edge error must exceed
      the bound). `e` = decision 12's relative error on linear luminance of `guide-albedo`, floor 0.05 x mean_ROI. ROI = the union of
      the four footprints minus a 1-pixel band at the box boundary (ROI_edge kept, no band at the depth edge); the excluded fraction is
      reported, the gate is void below 90 %. Expected control: p99 of `e` on ROI_edge > 2 % (about a quarter of ROI_edge has a quad
      partner on the other surface, with LOD 4-8 instead of 0-1).
- [x] DEC-6 overflow (textured form) | meshlet capture vs forced indexed overflow capture | textured decals: mean abs (the F15 overflow
      rule) | <= 2e-3 — negative control: decal hook removed from the overflow fragment (`--debug-decals-corrupt no-overflow`); expected
      mean abs inside the footprints >= 0.1. Signals: `guide-albedo` (rgb) and `guide-material` (roughness, metallic, occlusion), each
      channel separately, over the footprints of `decal-textured` (valid pixels of both captures). Realised as the runner key
      `dec-overflow-textured` (defined by 04, bound here to `decal-textured`, directive S3) with the red control key
      `dec-overflow-textured-no-overflow`; backend = 38c's `tools/f16_decal_overflow_check.sh` (textured column of the comparator table of `tools/f16_decal_overflow.py`).
Ticket acceptance:
- [x] DEC-5's metric and threshold also on `guide-material` (roughness, metallic, occlusion from T2) and on ROI_edge alone (reported
      with the control's value next to it).
- [x] `decal-textured-1x1` A against B: 0 px in `-unlit` (HDR) and `-restir` (HDR and guides) (a white texel keeps DEC-1's exactness:
      `value x 1.0`).
- [x] Doctests of `decalPositionGradients` / `decalUvGradients` (control: no plane term must fail).
- [x] Alpha edge of T1: no pixel where the reference texel alpha is 0 at every tap differs from the `-away` capture (0 ULP).
- [x] `tools/f16_exact.sh` 5 PFM byte-identical and the DEC-1/2/3 captures of 38b1 0 ULP against their pre-39 captures with the debug
      block compiled in (review m7: the guarded block moves no product code).
- [ ] API + shader validation clean; `GPU allocations` 0 in measured frames. — open at the final battery (attempt 6): shader validation not run (RT rig, 22.39.e1 API layer only) and GPU allocations 0 not evidenced (capture runs report 85-86 one-shot readback allocations, no warmed twin)
- [x] Budget (decision 13, verbatim): "resolve + guides delta <= 0.6 ms" on `cost-decals` (37, constant decals) re-measured after this
      ticket with the band tool's rotation (directive R24; A `cost-decals/bg=1`); the variant `cost-decals/tex=1` (registered here: the
      same 64 decals with T1 and T2 bound) is measured in the same window against the same A arm and reported next to it.
- [x] D2 band (review round 2 m9): `tools/f16_band.py` defaults (5-replica paired rotation, order reversed every replica, median of the
      per-replica GPU p95 deltas <= 0.10 ms against main 06750122, absolute <= 16.67 ms, 0 allocations, quiet gate): this ticket adds
      statements to `shadeSurface` behind `kDecals`, the codegen situation of `material_shading.h:104-105`.

## Feasibility
The gradients are exact derivatives of the surface the pixel shows, so nothing changes at the depth edge: ROI_edge behaves like the
interior. Error sources against the reference: the GPU's LOD computation for `gradient2d` (implementation defined in its last bits),
8-bit weights of the bilinear filter (<= 1/256 of the local contrast, 0.5 on T1: 0.2 %), LOD fraction quantisation (assume 1/256
level: negligible), float32 gradients (1e-6). T1 is band limited (ramps of about 10 texels), so one mip level changes a texel by at
most about 15 %; a LOD disagreement of 0.1 level stays below 2 %. The control: a quad partner on the other surface gives a uv jump of
order 0.1-1 per pixel, i.e. LOD 4-8 instead of 0-1, a change of tens of percent on T1 in ROI_edge.
Why an emulation (decision 12 names it): the resolve and the guides kernel are compute kernels (no raster derivative exists there), and
in the overflow fragments a raster derivative is per triangle with helper lanes on the same triangle (no 2x2 block at a depth edge
either); the artefact belongs to decals reconstructed from a depth buffer. A 1-pixel exclusion band at the depth edge would remove
exactly the pixels the control changes, hence the position capture as input and no band there.
DEC-6 textured: the two paths feed slightly different plane normals (exact triangle cross vs per-triangle screen derivative) and
different world positions (barycentric vs interpolated) into the gradients: LOD differences of rounding order; plus half-float receiver
storage (<= 4.9e-4). The mean over a footprint is far below 2e-3.

## Identity
Declared statistical bound (p99 <= 2 %), fast module (featureless rig). `decal-textured-1x1`: 0 px, same module on both sides.

## Determinism
Bit-reproducible (same seed and order); the reference is deterministic.

## Cost
Estimate: two texture samples per covering decal per site (+ one in 40), about +0.1 ms on `cost-decals/tex=1` at 1080p; budget (decision
13) resolve + guides delta <= 0.6 ms. D2 band: run (review round 2 m9): the new statements are behind `kDecals` and the debug bit, so
Sponza's descriptors do not change, but they sit inside `shadeSurface`, whose generated code moved once in F15 for guarded statements
(`material_shading.h:104-105`); evidence = `tools/f16_exact.sh` 5 PFM byte-identical AND the band. The `f15_check` and F13/F14 corpus
evidence of record is 46 rows 8-9 (not re-run here: no descriptor they use changes). The frame block grows by nothing (02 froze the
fields). Struct growth: none.

## Commands (one GPU process under the shared lock; every capture uses `--pipeline-sync`)
Runner key `dec-texture` (reserved by 04) is bound to `decal-textured`, the DEC-6 key `dec-overflow-textured` (04, S3) likewise; the
other keys are registered here with their controls.
```
F16="uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_check.py --out build/f16-check"
ctest --test-dir build/release -R "decal" --output-on-failure                                                     # seconds
$F16 --run --expect green --only decal-textured --only decal-textured-mirrored --only decal-textured-clustered \
     --only decal-textured-1x1-unlit --only decal-textured-1x1-restir                                            # ~5 min
$F16 --run --expect red   --only decal-textured-quad-derivatives      # control: must exceed on ROI_edge (runner exit 3 if it does not)
$F16 --run --expect green --only decal-textured-apple9 --only decal-textured-async --only decal-textured-transients   # ~3 min
$F16 --run --expect green --only dec-overflow-textured                 # DEC-6 textured form through 38c's backend, ~3 min
$F16 --run --expect red   --only dec-overflow-textured-no-overflow     # control: must FAIL (runner exit 3 if it passes)
python3 tools/gpu_lock.py zsh tools/f16_exact.sh build/release build/f16-exact-39      # cmp against build/f16-baseline/exact, 5 cases
python3 tools/gpu_lock.py tools/visual_check.sh build/release build/reference-f16-base   # ~3 min
```
Budget and band (directive R24: the band tool's rotation, never single runs or runner keys; the args file of 37 and 01a's `--scene-args`
/ `--statistic p50` / `--pass`, all defined by 01a), quiet machine, about 35 min:
```
python3 -I tools/f16_band.py run --out build/f16-band/t39-cost --scene-args build/f16-args/cost-decals.args --statistic p50 \
  --pass "Material resolve" --pass "Pre-resolve material lighting guides" --arm bg=build/release/phosphor,--material-scenario,cost-decals/bg=1 \
  --arm decals=build/release/phosphor,--material-scenario,cost-decals --arm tex=build/release/phosphor,--material-scenario,cost-decals/tex=1
python3 -I tools/f16_band.py run --out build/f16-band/t39 --arm base=build/f16-base/phosphor --arm new=build/release/phosphor   # D2 band
```
(three arms in one rotation, every delta against the first arm `bg`: 01a's band tool accepts two or more arms.) Launcher
check (R19): mode R (`--rt on`, `src/core/launch_options.cpp:1371-1372`) for the guide rigs and the `shadow-position` capture (`:1408`
needs a lighting producer); `-unlit` (U) with `--post --upscaler temporal` (no lighting flag, `:1360`); environment 0 everywhere
(`:1391`). Battery: `python3 tools/battery_pause.py --rest 120 --low 40 --high 60` between blocks.

## Timebox and fallback
One day. If the GPU's `gradient2d` LOD disagrees with the reference rule beyond the gate on interior pixels (validation (a) passing):
the hook computes the LOD itself with the reference's formula and samples with `level(lod)` (still isotropic trilinear, now fully
specified); the threshold stays. If the quad-derivative emulation does not fit the day, the ticket closes partial with the control
missing — a gate without its control is not a pass.

## Effect on existing checks
Scenes without decals: no decal code in their pipelines, descriptors byte-identical, 0 px on `visual_check`, the F13/F14 corpus and
`f15_check`; proof as in 38b1 (`tools/f16_exact.sh`, archive script unchanged by this ticket). DEC-1/2/3 of 38b1 are re-run and must hold.

## Ordering with the temporal probe (review m17)
39 does not depend on the outcome of 42: outcome B only adds a hash of the applied rows to the guide's `materialRevision` and to the
overflow pack (decision 04 item 6); it reads the same rows and box tests and changes neither the blended parameters nor the sampling
this ticket adds. Whichever lands second rebases its edit of `decal_apply.h`; no gate of either ticket changes.

## Out of this ticket
Normal texture and emission: 40. Anisotropic filtering of decals: not planned (declared: isotropic). A texture atlas: not needed
(bindless handles). Angle fade: out of F16 (A10; `GPUDecal::reserved[2]` stays zero).

## Names cited from 03 (directive R1; review round 2 m5)
- Support id `decal_textures_isotropic_trilinear` in 03's `decals` entry (the declared sampler: no anisotropic filtering of decals).

## Round 1 changes
- B1: the rig runs the R guide mode (the `shadow-position` reference input and the guides need a lighting producer); no legacy mode.
- m2: 02's pixel-centre ray convention `ray00 + x rayDx + y rayDy`, pinned by a doctest.
- m6: ROI_edge copied from decision 12 (within 2 px of a depth discontinuity), discontinuity rule declared.
- m7: `resolveVisibilityPixel` untouched; the control is a guarded block of new statements in the guides kernel; identity proven with
  `f16_exact.sh` and DEC-1/2/3 0 ULP.
- M14: DEC-6 textured gate box (mean abs <= 2e-3, `no-overflow` control); blocked by 38c.
- A10: angle fade removed. M3: `quad-derivatives` from 03's table. N2: forced Apple9 by verdict + preset-free guides.
- N17: blockers 01, 02, 03, 04, 38b1, 38c with reasons; the "amendment of 02" is gone (02 froze the frame block, review m1).
- m5: budget on the single rig `cost-decals` (+ reported `/tex=1`). m17: answered (no dependency on 42's outcome).
- Checklist (1): one-day risk stated, timebox and fallback kept.

## Round 2 changes
- Review round 2 m4 / directive R24: the budget re-measurement uses the band tool's rotation with the `/bg=1` A arm (the hand-run
  A B C / C B A pair is removed).
- Review round 2 m5: the isotropic-sampler support id is 03's `decal_textures_isotropic_trilinear` (proposal removed).
- Review round 2 m9: the D2 band is run by this ticket (guarded statements inside `shadeSurface`), next to `tools/f16_exact.sh`; the
  `f15_check` / F13-F14 corpus evidence is 46 rows 8-9, stated.
- Directive R22: the unlit variant reads HDR only (no guide capture in U). R4 / R6: Blocked by 01a / 01b. R19: commands checked
  against `src/core/launch_options.cpp` (`:1360`, `:1371-1372`, `:1391`, `:1408`).

## Round 3 changes
- Review round 3 m1 / directive S13 (one ray-basis writer): this ticket no longer fills `ray00`, `rayDx`, `rayDy`, `mipScale`; 37 writes
  them through `decalRayBasis`, and this ticket's (17, 9) doctest calls that function (pinning the writer), with a second control (a
  basis built at pixel corners must fail). Blocked by gains 37 (the writer it pins); the edge is transitive through 38b1 already, so
  no path length changes.
- Review round 3 M2 / directive S3: DEC-6 textured runs through the runner key `dec-overflow-textured` (control
  `dec-overflow-textured-no-overflow`), with 38c's backend; the shell wrapper is no longer the evidence.
- Review round 3 m12 / directive S13 (39's D2 footprint): D2's box also decorates the wall foot (x in [−3, 0], y in [0, 0.3] at
  z = −2) with a vertically stretched projection (v constant); the fixture text says so and the strip stays in DEC-5's ROI (the
  reference has the wall plane).
- Review round 3 m7: `--pass` is 01a's option. Review round 3 m8 / directive S13: Blocks = 40, 45, 46.
- Checklist re-run: (2) `visibility_resolve.metal:122,146,151-152,169-171,182,440,506,508-517`, `forward_surface.inc:138-139`,
  `material_shading.h:32-34,89-94`, `metal_texture_manager.cpp:67-88,96` re-verified; (3) fixture text corrected; (11) commands
  accepted (`src/core/launch_options.cpp:1360,1371-1372,1391,1408`; R19); (13) Blocked by 01a, 01b, 02, 03, 04, 37, 38b1, 38c, each
  with its reason.
