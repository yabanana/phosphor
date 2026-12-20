```json plan-ticket
{
 "id": "22",
 "title": "Depth-of-field kernel: dof_math.h shared by C++ and MSL (CoC, layers, ring samples, gathers, composite, debug view, corruptions, its two GPU blocks) with its doctest twin and an MSL probe over real textures",
 "epic": "F17.2",
 "kind": "kernel",
 "roadmap": [
  "F17.2"
 ],
 "blocked_by": [
  {
   "id": "02",
   "why": "tests/f17/22.cmake registers the ctest f17_22_doctest through the helper f17_add_doctest that ticket 02 adds"
  },
  {
   "id": "05",
   "why": "its prelude defines POST_FN, post_f2, post_f3, post_f4 and the scalar macros this header is written with"
  },
  {
   "id": "04",
   "why": "the circle-of-confusion scale (lensCocScalePx, GPULensParams::cocScalePx) and the maximum radius this header consumes are defined there; the twin compares dofCocRadius with half of lensCocPx; rule R2 forbids this header to repeat a field of its blocks"
  },
  {
   "id": "20",
   "why": "its `literals` command prints the same cases from the independent numpy model; the typed literals of the twin are compared with it before they are committed"
  }
 ],
 "needs": [],
 "decisions": [
  "D06",
  "D07",
  "D13",
  "D18"
 ],
 "lane": "dof",
 "owns": [
  "src/renderer/post/dof_math.h",
  "tests/f17/test_dof_math.cpp",
  "tests/f17/msl/22_dof_math.metal",
  "tests/f17/22.cmake"
 ],
 "anchors": [
  {
   "file": "src/renderer/decal_apply.h",
   "find": "template <typename Fetch>",
   "why": "the existing pattern of a shared C++/MSL function that takes its texture access as a template parameter"
  },
  {
   "file": "src/renderer/opaque_pyramid_math.h",
   "find": "PHOSPHOR_PYR_FN float opaquePyramidWeight(u32 tap, u32 corrupt) {",
   "why": "the existing pattern of a kernel function with a corruption parameter (never a program-scope array)"
  },
  {
   "file": "tests/f16/23.cmake",
   "find": "add_test(NAME f16_23_msl_math",
   "why": "the existing ctest that compiles a shared maths header as MSL with -fsyntax-only (no GPU): the form that the helper f17_add_msl of ticket 02 wraps"
  }
 ],
 "tests": [
  {
   "id": "F17 22: circle-of-confusion radius at the fixture depths",
   "level": "L1",
   "mutant": "return the diameter (omit the factor 0.5): the radius at 6 m is 25.387718 instead of 12.693859"
  },
  {
   "id": "F17 22: layer weights leave the sharp band out of both layers",
   "level": "L1",
   "mutant": "use saturate(r) without the 1 px sharp radius: dofFarWeight(1.5) is 1 instead of 0.5"
  },
  {
   "id": "F17 22: half size, mip levels, padding, tiles and reach",
   "level": "L1",
   "mutant": "halve with size >> 1: dofHalfSize(1081) is 540 instead of 541"
  },
  {
   "id": "F17 22: ring radii keep the second moment of the disc",
   "level": "L1",
   "mutant": "use ring / (rings + 0.5) as the ring radius: the second moment of three rings is 0.479800 instead of 0.499792"
  },
  {
   "id": "F17 22: sample table of the circle, the hexagon and the triangle",
   "level": "L1",
   "mutant": "omit the half-step rotation of even rings: sample 9 of the circle is (0.589015, 0) instead of (0.577697, 0.114911)"
  },
  {
   "id": "F17 22: prefilter writes premultiplied layers",
   "level": "L1",
   "mutant": "divide the far colour by the far weight sum: the far red of the block case is 1 instead of 0.5"
  },
  {
   "id": "F17 22: tile maximum and its neighbourhood",
   "level": "L1",
   "mutant": "search only the pixel's own tile: the neighbourhood case returns 0 instead of 20"
  },
  {
   "id": "F17 22: far gather rejects samples whose own circle does not reach the pixel",
   "level": "L1",
   "mutant": "set cover to 1 for every sample: the two-radii case returns (0.942857, 0.957143, 0.985714) instead of (0.2, 0.4, 0.8)"
  },
  {
   "id": "F17 22: near gather of a half plane is the fraction of the aperture over it",
   "level": "L1",
   "mutant": "mirror the near offsets (hq - offset): the triangle case returns alpha 0.183476 instead of 0.214038"
  },
  {
   "id": "F17 22: gather offsets keep the signs of the image axes and of the rotation",
   "level": "L1",
   "mutant": "flip the y offset of the far gather (cy + 0.5 R s.y): the far case of the turned triangle returns (0.37123, 0.528423, 0.842808) instead of (0.34678, 0.510085, 0.836695); theta + bladeRotation in dofApertureRadius gives the same wrong value, and the near case then returns alpha 0.183476 instead of 0.214038"
  },
  {
   "id": "F17 22: composite weights",
   "level": "L1",
   "mutant": "use the gathered alpha without the maximum with the near weight: the near-centre case returns (0.5, 0, 0.25) instead of (0, 0, 0.5)"
  },
  {
   "id": "F17 22: corruptions change exactly their target",
   "level": "L1",
   "mutant": "ignore the corrupt argument of dofCocRadius: the coc-sign case returns +12.693859 instead of -12.693859"
  },
  {
   "id": "F17 22: debug view modes",
   "level": "L1",
   "mutant": "write the near radius into the red channel of mode DOF_VIEW_COC (swap the two channels of dofDebugCoc): the near case returns (0.396683, 0, 0, 1) instead of (0, 0.396683, 0, 1)"
  },
  {
   "id": "F17 22: parameter blocks are 56 and 16 bytes",
   "level": "L1",
   "mutant": "remove the field pad of GPUDofParams: its size becomes 52"
  },
  {
   "id": "f17_22_msl_math",
   "level": "L0",
   "mutant": "declare dofHalfSize outside namespace phosphor: the Metal compiler stops with an error that names u32"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
One header holds all the arithmetic of the depth of field (signed radius from depth, layer weights, the ring sample table,
the half-resolution prefilter with its mip reduction, the tile maximum, the two gathers, the composite, the debug view, the
seven corruptions) and the two GPU blocks only this effect reads, and compiles both as C++ and as MSL; a doctest twin proves
it against literals that the reference of ticket 20 also prints, and an MSL probe compiles it over real textures.

## Contracts
- Decisions implemented: D06 (signed circle of confusion from the lens), D07 (half-resolution gather, separate near and far
  layers, scatter-as-gather weights, bounded ring samples shaped by the aperture, near dilation by tile maximum, depth-aware
  composite, no clamping of highlights; **as amended on 2026-12-13, open item F6: the prefilter writes a mip chain of the
  half-resolution layers and each gather reads the level that matches its sample spacing** — `dofReduce`, `dofSampleLod`,
  `dofMipLevels` and `dofPaddedSize` below are that amendment), D13 (the maths lives in a header shared by C++ and MSL), D18
  (pre-exposed radiance in half floats). Decision D11 as amended on 2026-12-17 (the look table of the grading lane is
  interpolated in the kernel, tetrahedrally, because [R126] tables are authored for it; hardware trilinear filtering is
  only a candidate of spike S1 there) does not concern this header: the layers are not an authored table, and the
  gathers read them through the hardware trilinear filter of ticket 24 (section D), whose weight precision is not
  assumed — ticket 20 bounds it with `weights='q8'`, and row `twin` of gate DOF-1 measures it (open item F9).
- Pattern: the anchor in `src/renderer/decal_apply.h` (a template parameter supplies every texture and buffer access). The
  header includes `renderer/gpu_types.h` and `renderer/post/post_prelude.h` and uses only `POST_FN`, `post_f2`, `post_f3`,
  `post_f4`, `POST_MAX`, `POST_MIN`, `POST_CLAMP`, `POST_FLOOR`, `POST_LOG2`, `POST_SQRT` (the square root of
  `dofRingRadius`), `u32`, `float`. No vector constructor is used
  (results are assigned member by member); no program-scope array; every loop has a literal bound. In C++ everything is in
  `namespace phosphor`. The part marked **C++ only** is inside `#ifndef __METAL_VERSION__` and may use `<cmath>`.
- **This specification has a second copy.** The unit, the constants, the paragraph "Sources of the formulas and
  constants", the corruption table and sections A to F below are repeated word for word in the appendix of ticket 20, whose numpy model is written before this header exists (review
  finding 20 M1). A change of one copy is a change of both tickets.
- Unit: every radius is a **signed radius in output pixels** (negative in front of the focus plane). "Half pixel" = one
  texel of the half-resolution grid = 2 output pixels. Texel centres are at integer + 0.5.

Constants: `kDofSharpRadiusPx = 1.0f`; `kDofMinRings = 2`, `kDofMaxRings = 5`, `kDofDefaultRings = 3`
(**open:spike S3 of ticket P09 chooses the default among 2…5 from the measured cost**); `kDofMaxSamples = 121`;
`kDofTileSize = 16` (half pixels); `kDofMaxMipLevels = 5`; `kDofEpsilon = 1.0e-6f`; `kDofGroup = 16` (threadgroup edge);
`DOF_VIEW_NONE = 0`, `DOF_VIEW_COC = 1`, `DOF_VIEW_NEAR = 2`, `DOF_VIEW_FAR = 3` (what the pass `Post debug view` writes;
the values of `PostDebugView::None`, `Coc`, `DofNear`, `DofFar` of ticket 03a).

Sources of the formulas and constants (the rule decision D09 as amended on 2026-12-17 states for motion blur, applied to
this effect: every constant names its source or is a declared design choice). `[Rn]` are the keys of
`docs/RESEARCH_REFERENCES.md`; "note Dn" are the keys of `research/depth-of-field.md` (one digit or two, not decision
ids, which have two digits with a leading zero for the first nine, D01 … D20):
- the signed radius of section B: formula and sign (negative in front of the focus plane) are [R125] slide 13,
  `CoC(z) = (1 − P / z) · MaxBgdCoC`, `MaxBgdCoC = A · F / (P − F)`, "Foreground < 0 / Background > 0" (note D1; note
  D2: term by term decision D06); it is a diameter on the sensor (note D3), and the factor 0.5 makes it the radius in
  pixels that [R122] slide 98 works with (note D5); the clamp to the maximum radius is decision D06.
- separate near and far layers at half resolution, recombined at full resolution: [R125] slide 15, [R122] slide 92
  (notes D8, D13); the near field dilated by a tile maximum and its neighbours: [R122] slides 90 and 97, [R125] slides
  22–23 (notes D11, D12). `kDofTileSize` = 16 half pixels (32 output pixels: one tile spans the default maximum radius)
  is a declared design choice of decision D07; [R125] slide 22 and [R134] (`minMaxCoCTileSize = 8`) use 8 × 8 tiles
  (note D12).
- the weight `1 / max(ρ, 1)²` of kernels 5 and 6 has the form of `SampleAlpha` of [R122] slide 98: inversely
  proportional to the area of the sample's circle, capped near one pixel (notes D7, D9); the cap radius 1 px is a
  declared design choice of D07 (the source does not print `DOF_SINGLE_PIXEL_RADIUS`), and the factor π of that slide
  cancels in the normalised far gather. The factor `R²` of kernel 6 is the normalisation by `1 / SampleAlpha(tileMaxCoc)`
  of [R122] slide 99 (note D10).
- the cover term `ρ − R·t + 1` is the test "does the sample's circle overlap the pixel" of [R122] slide 91 (note D7)
  with a ramp of one pixel; that ramp, `kDofSharpRadiusPx = 1` and the layer ramps of section B are declared design
  choices of D07 (no source fixes them: [R122] slide 92 ramps over depth, [R125] slide 19 over the radius difference).
- the mip chain (`dofReduce`, `dofSampleLod`, `dofMipLevels`): [R125] slides 49 and 51, [R134] `dofMipCS` (notes D16,
  D17; verdict note D19). The box mean of `dofReduce` is a declared departure of D07 as amended: [R125] and [R122]
  weight HDR samples with the Karis average while reducing (notes D18, D19), which is not linear and loses impulse
  energy (gate DOF-5 measures the energy). `kDofMaxMipLevels = 5` is what the largest maximum radius, 64, needs with two
  or three rings (section F, sizes: 5 levels for 64 px), one more than "rare to need more than 4" of [R125] slide 51.
- ring count and ring radii: declared design choices of D07 (spike S3 chooses the count); the default three rings give
  the 49 taps at half resolution of [R122] slide 89 (note D6). The polygon of `dofApertureRadius` is analytic, as
  [R125] slide 126 recommends; `bladeRotation` turns the polygon image itself (not the blade rotation of [R125] slide
  120, which turns the bokeh by half its angle), and the blade curvature of [R125] slides 119–125 is not modelled:
  decision D06 has neither (note D21).
- the signs of the gather offsets (far subtracted, near added) follow from the thin-lens image of ticket 21, not from
  a source constant; `kDofEpsilon` and `kDofGroup` are numerical and dispatch constants with no effect on the image.

Corruptions (conventions, "Negative controls on the device" and rule R3). The ids are constants of this header; the names
are the words of `--debug-post-corrupt` that ticket 03a freezes in its closed list and ticket 23 maps to the ids
(`dofCorruptFromName`). No other name selects a depth-of-field corruption.

| id | constant | name of `--debug-post-corrupt` | deliberate error | honoured in |
|---|---|---|---|---|
| 0 | `DOF_CORRUPT_NONE` | (none) | — | — |
| 1 | `DOF_CORRUPT_COC_SIGN` | `coc-sign` | the radius changes sign | `dofCocRadius` |
| 2 | `DOF_CORRUPT_RADIUS_HALF` | `dof-radius-half` | both gathers use half the radius | `dofGatherFar`, `dofGatherNear` |
| 3 | `DOF_CORRUPT_NEAR_BLEED` | `dof-near-bleed` | the composite ignores the pixel's own near weight | `dofComposite` |
| 4 | `DOF_CORRUPT_FAR_BLEED` | `dof-far-bleed` | sharp pixels enter the far layer and every far sample covers | `dofPrefilter`, `dofGatherFar` |
| 5 | `DOF_CORRUPT_UNNORMALISED` | `dof-unnormalised` | the far gather divides by 1.1 times its weight sum | `dofGatherFar` |
| 6 | `DOF_CORRUPT_RADIUS_QUANTISE` | `dof-radius-quantise` | the radius snaps to multiples of 4 px | `dofCocRadius` |
| 7 | `DOF_CORRUPT_DEPTH_JITTER` | `dof-depth-jitter` | the depth lookup ignores the frame jitter | `dofDepthTexelCoord` (ticket 25) |

GPU layouts (conventions rule R2, open item F5: a block one effect alone reads lives in that effect's maths header, with its
own size assert, and is filled by that effect's rules header, here `dof_rules.h` of ticket 23):
- `struct GPUDofSample { float x, y, t, area; }` — 16 bytes: offset in units of the gather radius (image orientation), ring
  fraction `t`, area weight.
- `struct GPUDofParams { u32 halfWidth, halfHeight, paddedWidth, paddedHeight; u32 mipLevels, rings, sampleCount, tileReach;
  u32 tilesX, tilesY, corrupt, viewMode; u32 level, pad; }` — 56 bytes (`level` is the mip level a reduce dispatch writes;
  one copy of the block per level; `viewMode` is a `DOF_VIEW_*` value; `pad` is 0 and keeps the size a multiple of 8).
  Sizes by `python3 -c "print(14*4, 13*4, 4*4)"` → `56 52 16`. Both carry a `PHOSPHOR_STATIC_ASSERT` on their size.
- **Rule R2, never a second home for a field:** `GPUDofParams` holds no output size, no render size, no render-to-output
  scale, no near plane and no jitter. The kernels of ticket 24 read those from `GPUPostChainParams` (ticket 04:
  `outputWidth`, `outputHeight`, `renderWidth`, `renderHeight`, `renderToOutputX`, `renderToOutputY`, `nearPlane`,
  `jitterX`, `jitterY`) and the lens from `GPULensParams` (`cocScalePx`, `focusDistance`, `maxCocRadiusPx`). The draft of
  this ticket carried `jitterX, jitterY` here (64 bytes); rule R1 moved them to `GPUPostChainParams` (open item F1).

### A. Sizes (all `POST_FN`)
- `u32 dofHalfSize(u32 size)` = `(size + 1) >> 1`.
- `u32 dofSampleCount(u32 rings)` = `1 + 4 * rings * (rings + 1)`: 25, 49, 81, 121 for 2, 3, 4, 5 rings.
- `float dofSampleLod(float radiusPx, u32 rings)` = `POST_LOG2(POST_MAX(radiusPx / (2 * rings + 1), 1.0f))`: the mip level
  whose texel equals the ring spacing in half pixels (`(radiusPx / 2) / (rings + 0.5)`).
- `u32 dofMipLevels(float maxRadiusPx, u32 rings)`: the smallest L in 1…5 with `2^(L-1) >= maxRadiusPx / (2 * rings + 1)`.
- `u32 dofPaddedSize(u32 halfSize, u32 mipLevels)`: `halfSize` rounded up to a multiple of `1 << (mipLevels - 1)`.
- `u32 dofTileCount(u32 halfSize)` = `(halfSize + 15) / 16`; `u32 dofTileReach(float maxRadiusPx)` = 2 when
  `maxRadiusPx > 32`, else 1 (a radius of 32 output pixels is 16 half pixels: one tile).

### B. Radius and layers (all `POST_FN`)
- `float dofCocRadius(float depth, float cocScalePx, float focusDistance, float nearPlane, float maxRadiusPx, u32 corrupt)`:
  `r = 0.5f * cocScalePx * (1.0f - depth * focusDistance / nearPlane)`; `r = POST_CLAMP(r, -maxRadiusPx, maxRadiusPx)`;
  `COC_SIGN`: `r = -r`; `RADIUS_QUANTISE`: `r = POST_FLOOR(r / 4.0f + 0.5f) * 4.0f`. `depth` is the reverse-Z depth
  (`nearPlane / distance`, 0 at infinity); `cocScalePx` is the value of ticket 04 **for the output height**.
- `float dofFarWeight(float r)` = `POST_CLAMP(r - kDofSharpRadiusPx, 0, 1)`;
  `float dofNearWeight(float r)` = `POST_CLAMP(-r - kDofSharpRadiusPx, 0, 1)`. A pixel with |r| ≤ 1 is in neither layer.
- `post_f3 dofDebugCoc(float r, float maxRadiusPx)` = `(max(r, 0) / maxRadiusPx, max(-r, 0) / maxRadiusPx, 0)`.

### C. Ring sample table
- `float dofRingRadius(u32 ring, u32 rings)` (`POST_FN`): 0 for ring 0, else `sqrt(ring² + 0.25) / (rings + 0.5)` — the
  root-mean-square radius of the annulus `[(ring − 0.5), (ring + 0.5)] / (rings + 0.5)`, which makes the second moment of the
  table `0.5 · (1 − 1/M²)` with M the sample count (a uniform disc has 0.5).
- **C++ only:** `float dofApertureRadius(float theta, u32 bladeCount, float bladeRotation)`: 1 for `bladeCount == 0`;
  otherwise with `w = 2π / bladeCount` and `p = (theta − bladeRotation) − w · floor((theta − bladeRotation) / w)`:
  `cos(π / bladeCount) / cos(p − π / bladeCount)` (regular polygon with its vertices on the unit circle, one vertex at
  `bladeRotation`).
- **C++ only:** `GPUDofSample dofSample(u32 index, u32 rings, u32 bladeCount, float bladeRotation)`: index 0 →
  `(0, 0, 0, κ)` with `κ = 1` for the circle and `(bladeCount / 2π) · sin(2π / bladeCount)` otherwise (polygon area / disc
  area). Index ≥ 1: ring `k` is the smallest k with `index < 1 + 4k(k + 1)`, `j = index − (1 + 4k(k − 1))` (0 … 8k − 1),
  `theta = 2π · (j + (k even ? 0.5 : 0)) / (8k)`, `q = dofApertureRadius(theta, …)`, `t = dofRingRadius(k, rings)`; result
  `(t·q·cos(theta), t·q·sin(theta), t, q²)`.
- **C++ only:** `void dofBuildSampleTable(GPUDofSample *out, u32 rings, u32 bladeCount, float bladeRotation)` writes
  `dofSampleCount(rings)` entries.

### D. Abstract accessors (types the caller supplies, passed by value, all member functions `const`)
- `Scene`: `post_f3 colour(u32 x, u32 y)` (pre-exposed radiance at output pixel), `float coc(u32 x, u32 y)` (signed radius).
- `Layers`: `post_f4 farLayer(float x, float y, float lod)`, `post_f4 nearLayer(float x, float y, float lod)`,
  `post_f4 radii(float x, float y, float lod)` — the three prefilter textures at a continuous half-pixel coordinate, zero
  outside; `GPUDofSample sample(u32 index)`. (Metal: trilinear with a zero border, ticket 24. Twin: analytic fields.)
- `Tiles`: `float value(int tx, int ty)` — 0 outside the tile grid.
- `Blur`: `post_f4 farBlur(float x, float y)`, `post_f4 nearBlur(float x, float y)` — bilinear, zero outside.

### E. Kernels (all `POST_FN` templates)
1. `struct DofPrefilterTexel { post_f4 farLayer; post_f4 nearLayer; post_f4 radii; }` and
   `dofPrefilter(Scene scene, u32 hx, u32 hy, u32 width, u32 height, u32 corrupt)`: over the up to four output pixels
   `(2hx + i, 2hy + j)`, i, j ∈ {0, 1}, that are inside `width × height`, with `r = scene.coc(…)`, `c = scene.colour(…)`,
   `f = dofFarWeight(r)` (`FAR_BLEED`: `f = 1 − dofNearWeight(r)`), `n = dofNearWeight(r)`:
   `farLayer = ¼ Σ (f·c, f)`, `nearLayer = ¼ Σ (n·c, n)`, `radii = (¼ Σ f·max(r, 0), ¼ Σ n·max(−r, 0), 0, 0)`.
   A texel wholly outside the image is zero. The divisor is always 4 (a missing pixel weighs zero).
2. `post_f4 dofReduce(Level level, u32 x, u32 y)` with `Level::texel(u32 x, u32 y)`: the mean of the four texels
   `(2x + i, 2y + j)` of the finer level (the padded size guarantees that the four exist).
3. `float dofTileMax(Scene scene, u32 tx, u32 ty, u32 width, u32 height)`: the maximum over the output pixels
   `x ∈ [32tx, 32tx + 32) ∩ [0, width)`, `y` likewise, of `−r` where `−r > kDofSharpRadiusPx`, else 0 (loop bound 32 × 32).
4. `float dofNearRadius(Tiles tiles, u32 hx, u32 hy, u32 reach)`: the maximum of `tiles.value(hx / 16 + i, hy / 16 + j)` for
   i, j ∈ [−reach, reach] (loop bound 5 × 5, entries beyond `reach` skipped).
5. `post_f4 dofGatherFar(Layers layers, u32 hx, u32 hy, u32 rings, u32 corrupt)`, with `cx = hx + 0.5`, `cy = hy + 0.5`:
   `c0 = layers.farLayer(cx, cy, 0)`; when `c0.w <= kDofEpsilon` return zero. `R = layers.radii(cx, cy, 0).x / c0.w`
   (`RADIUS_HALF`: `R *= 0.5`); `lod = dofSampleLod(R, rings)`. For m = 0 … `dofSampleCount(rings)` − 1 (literal bound 121):
   `s = layers.sample(m)`; `C = layers.farLayer(cx − 0.5·R·s.x, cy − 0.5·R·s.y, lod)`; `q = layers.radii(same, lod)`;
   `ρ = C.w > kDofEpsilon ? q.x / C.w : 0`; `cover = POST_CLAMP(ρ − R·s.t + 1, 0, 1)` (`FAR_BLEED`: 1);
   `w = s.area · cover / POST_MAX(ρ, 1)²`; `sum += C · w`. Result `(sum.xyz / sum.w, 1)`; `UNNORMALISED`: divide by
   `1.1 · sum.w`. (The centre sample always has cover 1, so `sum.w > 0`.) The offset is **subtracted**: the image of a far
   point is the aperture itself.
6. `post_f4 dofGatherNear(Layers layers, u32 hx, u32 hy, float tileRadius, u32 rings, u32 corrupt)`: `R = tileRadius`
   (`RADIUS_HALF`: `R *= 0.5`); when `R <= kDofSharpRadiusPx` return zero. `cx = hx + 0.5`, `cy = hy + 0.5` as in 5;
   `lod = dofSampleLod(R, rings)`, computed after the `RADIUS_HALF` halving. For m = 0 … `dofSampleCount(rings)` − 1
   (literal bound 121), with `s = layers.sample(m)`:
   `C = layers.nearLayer(cx + 0.5·R·s.x, cy + 0.5·R·s.y, lod)`, `q = layers.radii(cx + 0.5·R·s.x, cy + 0.5·R·s.y, lod)`,
   `ρ = C.w > kDofEpsilon ? q.y / C.w : 0`, `cover = POST_CLAMP(ρ − R·s.t + 1, 0, 1)` (the formula of 5; `FAR_BLEED`
   does not apply here),
   `w = s.area · cover · R² / POST_MAX(ρ, 1)²`; `sum += C · w`; `area += s.area`. `alphaRaw = sum.w / area`;
   result `(sum.xyz / (area · POST_MAX(alphaRaw, 1)), POST_MIN(alphaRaw, 1))` (premultiplied). The offset is **added**: the
   image of a near point is the point mirror of the aperture.
7. `post_f3 dofComposite(Blur blur, post_f3 sharp, float r, u32 x, u32 y, u32 corrupt)`: `cx = (x + 0.5) · 0.5`,
   `cy = (y + 0.5) · 0.5`; `fb = blur.farBlur(cx, cy)`; `nb = blur.nearBlur(cx, cy)`;
   `F = fb.w > kDofEpsilon ? dofFarWeight(r) : 0`; `base = sharp · (1 − F) + (fb.xyz / fb.w) · F`;
   `α = nb.w > kDofEpsilon ? POST_MAX(nb.w, dofNearWeight(r)) : 0` (`NEAR_BLEED`: `α = nb.w`);
   result `base · (1 − α) + (nb.xyz / nb.w) · α` (no division when the factor is 0). No value is clamped.
8. `post_f4 dofView(Blur blur, float r, float maxRadiusPx, u32 x, u32 y, u32 mode)` — the texel of the pass
   `Post debug view` (conventions rule R3; an output-sized RGBA16Float texture, alpha always 1), with `cx`, `cy` as in 7:
   `DOF_VIEW_COC` → `dofDebugCoc(r, maxRadiusPx)`; `DOF_VIEW_NEAR` → `blur.nearBlur(cx, cy).xyz` (premultiplied);
   `DOF_VIEW_FAR` → `blur.farBlur(cx, cy).xyz`; any other mode → `(0, 0, 0)`.
   **Encoding of the view `coc`, which is also capture signal 25 (`post-coc`; ticket 03a leaves the encoding to this
   lane):** red = `max(r, 0) / maxRadiusPx`, green = `max(−r, 0) / maxRadiusPx`, blue = 0, alpha = 1, so a reader recovers
   the signed radius in output pixels as `r = (red − green) · maxRadiusPx`. Both channels are in [0, 1]; a half float in
   [0.5, 1) has a step of 2^−11, so the recovered radius has a step of at most `maxRadiusPx · 2^−11`: 0.015625 px at the
   default maximum 32 and 0.03125 px at the largest maximum 64
   (`python3 -c "print(32*2.0**-11, 64*2.0**-11)"` → `0.015625 0.03125`).

Declared approximation A1 (measured by gates DOF-2 and DOF-4 of ticket 29): nothing reconstructs the scene behind a near
occluder, so a near object narrower than its own blur keeps an opaque core of its own colour.

### F. Literals of the twin (each computed by the command quoted; the generator below is run with `python3 -`)
```python
import math
def g(th,N,rot=0.0):
    if N==0: return 1.0
    w=2*math.pi/N; return math.cos(math.pi/N)/math.cos((th-rot)%w-math.pi/N)
def tab(K,N=0,rot=0.0):
    T=[(0.0,0.0,0.0,1.0 if N==0 else N/(2*math.pi)*math.sin(2*math.pi/N))]
    for k in range(1,K+1):
        t=math.sqrt(k*k+.25)/(K+.5)
        for j in range(8*k):
            th=2*math.pi*(j+(0.5 if k%2==0 else 0.0))/(8*k); q=g(th,N,rot); T.append((t*q*math.cos(th),t*q*math.sin(th),t,q*q))
    return T
T=tab(3); H=tab(3,6); V=tab(3,3); S=sum(s[3] for s in V)
print([[round(v,6) for v in T[i]] for i in (1,9,48)], [[round(v,6) for v in H[i]] for i in (0,3,9)], [round(v,6) for v in V[2]])
nB=sum(1 for s in T if s[0]>1/3); print(nB, [round(((49-nB)/144*a+nB/4)/((49-nB)/144+nB/4),6) for a in (0.2,0.4,0.8)], nB/49)
print(round(sum(s[3] for s in V if s[0]<-1/3)/S,6), round(sum(s[3] for s in V if s[0]>1/3)/S,6), round(sum(s[3] for s in H),6))
Q=tab(3,3,math.pi/2); M=tab(3,3,-math.pi/2); f=lambda T,c: sum(s[3] for s in T if c(s))/sum(s[3] for s in T); mix=lambda a: [round(a+(1-a)*b,6) for b in (0.2,0.4,0.8)]
print(round(f(Q,lambda s:s[1]<-1/3),6), round(f(Q,lambda s:s[1]>1/3),6), round(f(M,lambda s:s[1]<-1/3),6), mix(f(Q,lambda s:s[1]>1/3)), mix(f(Q,lambda s:s[1]<-1/3)), mix(f(M,lambda s:s[1]>1/3)), mix(f(V,lambda s:s[0]>1/3)), mix(f(V,lambda s:s[0]<-1/3)), round(min(abs(abs(s[1])-1/3) for s in Q),6))
```
(the last number of the third line, 40.895406, is the sum of the area weights of the hexagon table; step 3 uses it. The
fourth line prints `0.214038 0.183476 0.183476 [0.34678, 0.510085, 0.836695] [0.37123, 0.528423, 0.842808]
[0.37123, 0.528423, 0.842808] [0.34678, 0.510085, 0.836695] [0.37123, 0.528423, 0.842808] 0.013895`, run on 2026-12-18.)
- Radius, lens of ticket 21 (`cocScalePx` 50.77543649044635, `focusDistance` 3, `nearPlane` 0.05, maximum 32), by
  `python3 -c "S=50.77543649044635; r=lambda z,m=32.0: max(-m,min(m,0.5*S*(1-(0.05/z if z else 0.0)*3/0.05))); print(r(6), r(2), r(1.5), r(0), r(0,16.0), r(3))"`:
  depth 0.05/6 → 12.693859; 0.05/2 → −12.693859; 0.05/1.5 → −25.387718; 0 → 25.387718; 0 with maximum 16 → 16; 0.05/3 → 0
  (tolerance 2e-5).
- Weights: `dofFarWeight` of 0.5, 1.5, 3 → 0, 0.5, 1; `dofNearWeight` of −1.5, −3, 1.5 → 0.5, 1, 0.
- Sizes, by
  `python3 -c "import math; lev=lambda R,K: 1+max(0,math.ceil(math.log2(max(R/(2*K+1),1.0)))); pad=lambda e,L: ((e+(1<<(L-1))-1)>>(L-1))<<(L-1); print(lev(32,3), lev(64,3), lev(7,3), lev(64,2), pad(540,4), pad(960,4), (960+15)//16, (540+15)//16, math.log2(25.387718245223176/7), math.log2(12.693859122611588/7))"`
  → levels 4, 5, 1, 5; padded 544 and 960; tiles 60 and 34; `dofSampleLod` 1.858704 and 0.858704 (and 0 for radius 7 or
  less with three rings); `dofHalfSize(1920)` 960, `(1080)` 540, `(1081)` 541; reach 1 for 1 and 32, 2 for 33 and 64.
- Ring radii, by
  `python3 -c "import math; K=3; t=[math.sqrt(k*k+.25)/(K+.5) for k in (1,2,3)]; print(t, sum(8*k*t[k-1]**2 for k in (1,2,3))/49, sum(8*k*(k/3.5)**2 for k in (1,2,3))/49)"`
  → 0.319438, 0.589015, 0.868966; second moment 0.499792; the mutant 0.479800.
- Table (generator, first line), three rings: circle sample 1 (0.319438, 0, 0.319438, 1), 9 (0.577697, 0.114911, 0.589015,
  1), 48 (0.839357, −0.224905, 0.868966, 1); hexagon (rotation 0) sample 0 (0, 0, 0, 0.826993), 3 (0, 0.276642, 0.319438,
  0.75), 9 (0.528339, 0.105093, 0.589015, 0.836422); triangle sample 2 (0.116923, 0.116923, 0.319438, 0.267949). Tolerance
  2e-6.
- Prefilter block: pixels (0,0), (1,0), (0,1), (1,1) with radius 3, 3, 0, −3 and colour (1,0,0), (1,0,0), (0,1,0), (0,0,1)
  → `farLayer` (0.5, 0, 0, 0.5), `nearLayer` (0, 0, 0.25, 0.25), `radii` (1.5, 0.75, 0, 0). With `width = 1` (the right
  column outside): `farLayer` (0.25, 0, 0, 0.25), `nearLayer` zero.
- Tiles: a 64 × 64 radius field that is 0 except −20 at pixel (40, 5) and −0.5 at (3, 3): `dofTileMax` of tile (1, 0) is 20,
  of tile (0, 0) is 0; with those tile values, `dofNearRadius` at half pixel (15, 2) with reach 1 is 20, at (15, 40) is 0.
- Far gather, analytic `Layers`, circle, three rings: far colour (0.2, 0.4, 0.8) with radius 12 where `x >= 99.5`, far
  colour (1, 1, 1) with radius 2 where `x < 99.5`; at `hx = 101`, `hy = 50` (centre 101.5, 2 half pixels inside the first
  region; a sample lands in the second region when `s.x > 1/3`): result (0.2, 0.4, 0.8, 1) — the 13 samples that land there
  have cover 0 (generator, second line: 13, and the mutant value).
- Near gather, analytic `Layers`: near colour (0.2, 0.4, 0.8) with radius 12 where `x < 99.5`, nothing elsewhere; `hx = 101`
  (centre 2 half pixels outside; a sample lands on the near region when `s.x < -1/3`), `tileRadius` 12: circle → alpha
  13/49 = 0.265306 and colour alpha × (0.2, 0.4, 0.8); triangle (rotation 0) → alpha 0.214038 (mutant 0.183476)
  (generator, lines two and three). Tolerance 1e-5. The nearest sample is 0.006 away from the threshold 1/3, that is 0.036
  half pixels at this radius: far above single-precision error.
- Gather offsets keep the signs of the image axes and of the rotation (review finding 22-r2 m1: every literal above
  uses a vertical edge, and the circle, hexagon and triangle tables at rotation 0 are symmetric about the x axis, so a
  wrong y sign of either gather offset, or `theta + bladeRotation` in `dofApertureRadius`, passed every case). Table:
  three rings,
  `bladeCount` 3, `bladeRotation` = π/2 (vertex 0 towards image +y, down; its flat edge towards −y). The analytic
  `Layers` holds a ROW edge `y = 49.5` (the coordinate compared with the edge is y); the centre is `cy = 51.5`
  (`hy = 51`, any `hx`, here 50), 2 half pixels below the edge; `R` = 12, so a sample lands above the edge (`y < 49.5`)
  when `51.5 − 6·s.y < 49.5`, that is `s.y > 1/3`, for the far gather (offset subtracted) and when `s.y < −1/3` for the
  near gather (offset added). Generator, fourth line (the nearest `|s.y|` is 0.013895 from 1/3: 0.083 half pixels):
  - near: near colour (0.2, 0.4, 0.8) with radius 12 where `y < 49.5`, nothing elsewhere, `tileRadius` 12 → alpha
    0.214038 and colour alpha × (0.2, 0.4, 0.8) (the triangle's flat edge lies over the near region; the quarter turn of
    the rotation-0 case, same alpha). Mutants: the y offset negated, or the table built with `theta + bladeRotation`
    (the triangle at −π/2), → alpha 0.183476.
  - far: far colour (1, 1, 1) with radius 12 where `y < 49.5`, far colour (0.2, 0.4, 0.8) with radius 12 where
    `y >= 49.5`: every sample covers (`ρ` = 12 everywhere, `cover = 12 − 12·t + 1 ≥ 1`), so the result is the area
    fraction `a` of the samples with `s.y > 1/3` times (1, 1, 1) plus `1 − a` times (0.2, 0.4, 0.8): `a` = 0.183476 →
    (0.34678, 0.510085, 0.836695, 1). Mutants: the y offset negated (`cy + 0.5·R·s.y`), or `theta + bladeRotation` →
    (0.37123, 0.528423, 0.842808, 1).
  - far, the x sign (no earlier case pins it: in the two-radii case every rejected sample has cover 0, whichever side
    it reads): the triangle at rotation 0 and the COLUMN edge `x = 99.5`, far colour (1, 1, 1) with radius 12 where
    `x < 99.5` and (0.2, 0.4, 0.8) with radius 12 where `x >= 99.5`, at `hx = 101`, `hy = 50` → (0.34678, 0.510085,
    0.836695, 1); the x offset negated → (0.37123, 0.528423, 0.842808, 1).
  Tolerance 1e-5.
- Composite, `sharp` (1, 0, 0), `farBlur` (0, 1, 0, 1), `nearBlur` (0, 0, 0.25, 0.5): r = 1.5 → (0.25, 0.25, 0.25);
  r = −3 → (0, 0, 0.5); r = 0 with `nearBlur` zero → (1, 0, 0); `NEAR_BLEED`, r = −3 → (0.5, 0, 0.25).
- Debug view, the same `Blur`, maximum radius 32, r = −12.693859 (the 2 m plane), by
  `python3 -c "print(round(12.693859122611588/32, 6))"` → `0.396683`: `DOF_VIEW_COC` → (0, 0.396683, 0, 1);
  with r = +12.693859 (the 6 m plane) → (0.396683, 0, 0, 1); `DOF_VIEW_NEAR` → (0, 0, 0.25, 1); `DOF_VIEW_FAR` →
  (0, 1, 0, 1); mode 0 and mode 9 → (0, 0, 0, 1). Decoding `(red − green) · 32` of the two `coc` cases gives −12.693859
  and +12.693859. Tolerance 2e-5.
- Corruptions: `COC_SIGN` at 6 m → −12.693859; `RADIUS_QUANTISE` at 6 m → 12 and at 1.5 m → −24
  (`python3 -c "import math; print(math.floor(12.693859/4+0.5)*4, math.floor(-25.387718/4+0.5)*4)"`); `UNNORMALISED` on a
  uniform far field (0.2, 0.4, 0.8) → (0.181818, 0.363636, 0.727273); `RADIUS_HALF` on the two-radii case leaves
  (0.2, 0.4, 0.8) but `dofSampleLod` of the uniform radius-25.387718 field drops from 1.858704 to 0.858704 (observed
  through a `Layers` that records the last `lod`); `FAR_BLEED` on the prefilter block → `farLayer.w` 0.75 instead of 0.5.

## Steps
### Step 1 — Stubs and the twin
- **Do:** Write `src/renderer/post/dof_math.h` with the constants, the corruption and view ids, the two layouts with their
  size asserts (complete: a struct has no stub), and **every function of sections A, B, C and E as a stub**: a scalar
  function returns 0, a function that returns a struct returns it zero-initialised (`post_f3 v; v.x = v.y = v.z = 0;`),
  `dofBuildSampleTable` writes nothing. Write `tests/f17/22.cmake` with the one line
  `f17_add_doctest(22 test_dof_math.cpp)` (helper of ticket 02: it registers ctest `f17_22_doctest`). Write
  `tests/f17/test_dof_math.cpp` with the fourteen cases of the JSON block. Expected values are the literals of section F,
  never a call of the function under test. The analytic accessors are small structs in the test file (`TestScene` over a
  `std::vector`, `HalfPlaneLayers` holding edge, two colours, two radii and a sample table built by `dofBuildSampleTable`,
  `TestTiles`, `ConstantBlur`). `HalfPlaneLayers` also holds the axis its edge cuts: a column edge `x = edge` (every
  half-plane literal but two) or a row edge `y = edge` (the turned triangle of the case `gather offsets keep the signs
  …`).
- **Red:** the writer build succeeds and `{TESTS} -tc="F17 22:*"` reports `test cases: 14 | 1 passed | 13 failed` (only
  `parameter blocks are 56 and 16 bytes` passes: the layouts are already complete).
- **Green:** after step 4, `{TESTS} -tc="F17 22:*"` reports `test cases: 14 | 14 passed | 0 failed`.
- **Stop if:** a literal of section F differs from `{NPY} tools/f17_reference_dof.py literals` (one of the two tickets is
  wrong: report both values, change neither); or a case other than the layout case passes against the stubs (it asserts
  nothing the code must compute: rewrite the case, do not lower the count).

### Step 2 — Sizes, radius, weights
- **Do:** Replace the stubs of sections A and B.
- **Green:** the cases `circle-of-confusion radius…`, `layer weights…` and `half size…` pass
  (`test cases: 14 | 4 passed | 10 failed`).
- **Stop if:** `dofCocRadius` at 6 m differs from `0.5f * lensCocPx(…)` of ticket 04 by more than 2e-5 (the two tickets
  disagree on the formula: report both); or `GPUPostChainParams` of ticket 04 as merged lacks one of the nine fields listed
  under rule R2 in Contracts (name it: the field would otherwise have to live here, which rule R2 forbids).

### Step 3 — Sample table
- **Do:** Replace the stubs of section C.
- **Green:** the cases `ring radii…` and `sample table…` pass (`test cases: 14 | 6 passed | 8 failed`).
- **Stop if:** the sum of `area` over the hexagon table differs from 40.895406 by more than 1e-4 (the polygon radius or
  the ring order is not the one of this ticket).

### Step 4 — Prefilter, tiles, gathers, composite, debug view, corruptions
- **Do:** Replace the stubs of section E.
- **Green:** `{TESTS} -tc="F17 22:*"` reports `test cases: 14 | 14 passed | 0 failed`.
- **Stop if:** `post_f4` of ticket 05 lacks an operator these kernels need (only `+`, `-`, `*` and member access are used).

### Step 5 — The MSL side compiles the same source over real textures (open item F9)
- **Do:** Write `tests/f17/msl/22_dof_math.metal`. It includes `<metal_stdlib>` and the header and defines the accessors of
  section D **with real texture members, in the form ticket 24 will use**, so that the three language questions of open
  item F9 are answered by the compiler before any device run:
  - one sampler `constexpr sampler kProbeTrilinear(coord::normalized, address::clamp_to_zero, filter::linear,
    mip_filter::linear);` (question 1: zero-border addressing with an explicit level in a compute kernel);
  - `struct ProbeLayers { texture2d<float, access::sample> farTex, nearTex, radiiTex; float2 invPadded;
    const device GPUDofSample *samples; … }` whose `farLayer(x, y, lod)` is
    `farTex.sample(kProbeTrilinear, float2(x, y) * invPadded, level(lod))` (question 2: a templated function of the header
    instantiated over a struct that holds textures and is passed by value);
  - `struct ProbeLevel { texture2d<float, access::read> tex; uint level; post_f4 texel(u32 x, u32 y) const {
    return tex.read(uint2(x, y), level); } }` (the access of `opaque_pyramid_reduce`, anchor of ticket 24), `ProbeScene`
    and `ProbeTiles` over `access::read` textures, `ProbeBlur` over `access::sample` textures;
  - two kernels: `test_dof_math` (three layer textures `access::sample`, the scene, tile and blur textures) calls every
    `POST_FN` of sections A, B and E except `dofReduce`, and `dofRingRadius`, once and writes the sum of the scalar
    results to element 0 of a `device float*` at buffer 0; `test_dof_reduce` takes the three layer textures as
    `access::read` at texture slots 0–2 and again as `access::write` at slots 3–5 and writes `dofReduce` of level 0 of
    each into level 1 with `dst.write(value, gid, 1)` (question 3, the compile-time half: three mip chains read and
    written by one kernel).
  Register it in `tests/f17/22.cmake` with the helper of ticket 02 (rule R7) as ctest `f17_22_msl_math`:
  `f17_add_msl(22 math tests/f17/msl/22_dof_math.metal)` — the stem `math`, as tickets 11 and 32 name theirs; the
  helper wraps the command, the flags and the guard of the anchor in `tests/f16/23.cmake`.
- **Green:** `{SYNTAX}` passes; ctest `f17_22_msl_math` passes (a run of the Metal compiler, no GPU; the writer runs it:
  conventions rule R9, a header shared by C++ and MSL is first compiled as MSL in the ticket that owns it).
- **Stop if:** the Metal compiler rejects a construct the C++ compiler needs (report the diagnostic; do not fork a function
  per language); or it rejects a texture member in an accessor passed by value (report the diagnostic: the accessor then
  takes its textures through a pointer to a struct, the form of the anchor in `src/renderer/decal_apply.h`, and ticket 24
  is told before it starts).

## Done when
ctest `f17_22_doctest` passes (`{TESTS} -tc="F17 22:*"` → `14 passed`, `0 failed`) and `{SYNTAX}` → exit 0 (writer, L0 and
L1); ctest `f17_22_msl_math` passes (writer, L0: a compiler run). Nothing in this ticket runs on the GPU.

## Out of scope
The depth lookup under the temporal scaler (ticket 25). Passes, textures and sizes in the graph, the mapping from a
corruption name to its id (ticket 23). Samplers, kernels and pipelines of the product shader (ticket 24). The camera
aperture pattern (ticket 21). The run-time half of open item F9 (the value a zero-border sample returns on the device, and
three mip chains written inside one encoder): smoke gate DOF-S1 of ticket 24 and row `twin` of gate DOF-1.

## Cold-read answer key
- Files touched: the four files of `owns`.
- First red test: `F17 22: circle-of-confusion radius at the fixture depths`; the build succeeds and the stub returns 0
  where 12.693859 is expected. Red count: 13 failed, 1 passed.
- Unit of every radius: signed output pixels, negative = near.
- Why `GPUDofParams` has no jitter and no size of the image: rule R2, those fields live in `GPUPostChainParams`.
- Why the far offset is subtracted and the near offset added: a far point images as the aperture, a near point as its
  point mirror.
- Command that proves the ticket is written: `{TESTS} -tc="F17 22:*"` reporting 14 passed, then `{SYNTAX}`.
- Stops: a literal that differs from the reference; a case green against the stubs; disagreement with `lensCocPx`; a field
  missing from `GPUPostChainParams`; the hexagon area sum; a missing operator; a construct the Metal compiler rejects.
