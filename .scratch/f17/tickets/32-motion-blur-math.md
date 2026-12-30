```json plan-ticket
{
 "id": "32",
 "title": "Motion blur kernels: blur vector, sky motion, tile reductions, reconstruction weights, jitter and corruptions",
 "epic": "F17.3",
 "kind": "kernel",
 "roadmap": [
  "F17.3"
 ],
 "blocked_by": [
  {
   "id": "05",
   "why": "post_prelude.h supplies POST_FN, post_f2, post_f4 and the POST_* float macros this header is written with"
  },
  {
   "id": "30",
   "why": "its export tests/f17/motion_blur_literals.h holds the literal inputs and expected outputs of the twin case"
  },
  {
   "id": "02",
   "why": "tests/f17/32.cmake calls the helper f17_add_doctest of ticket 02, which registers the ctest f17_32_doctest"
  }
 ],
 "needs": [],
 "decisions": [
  "D09",
  "D10",
  "D13"
 ],
 "lane": "motion-blur",
 "owns": [
  "src/renderer/post/motion_blur_math.h",
  "tests/f17/test_motion_blur_math.cpp",
  "tests/f17/msl/32_motion_blur_math.metal",
  "tests/f17/32.cmake"
 ],
 "anchors": [
  {
   "file": "tests/f16/23.cmake",
   "find": "add_test(NAME f16_23_msl_math",
   "why": "the existing ctest that compiles a shared maths header as MSL with -fsyntax-only (no GPU): the form that the helper f17_add_msl of ticket 02 wraps"
  },
  {
   "file": "shaders/temporal_motion.h",
   "find": "static float2 temporalMotion(",
   "why": "the convention of Motion pixels that motionBlurSkyMotion must reproduce for sky pixels"
  },
  {
   "file": "src/renderer/temporal_layout.h",
   "find": "float previousViewProjection[16]; // unjittered, same view",
   "why": "the two unjittered matrices (16 floats, column-major) the sky motion is computed from"
  },
  {
   "file": "src/scene/camera.cpp",
   "find": "projection_[3][2] =  nearPlane_;        // reversed: near maps to 1",
   "why": "the reverse-Z infinite projection the test builds its matrices with"
  },
  {
   "file": "src/renderer/decal_apply.h",
   "find": "#define DECAL_APPLY_THREAD thread",
   "why": "the existing pattern of a template with a fetch object in a header compiled as C++ and as MSL"
  },
  {
   "file": "src/renderer/cull_math.h",
   "find": "#define PHOSPHOR_CONSTANT_AS constant",
   "why": "the existing pattern of an address-space macro for a pointer parameter"
  }
 ],
 "tests": [
  {
   "id": "F17 32: jitter hash matches the reference integers",
   "level": "L1",
   "mutant": "drop the frameIndex term of the hash: motionBlurHash24(0, 0, 1) returns 0 instead of 11169684"
  },
  {
   "id": "F17 32: blur vector scales and applies the shutter",
   "level": "L1",
   "mutant": "multiply by renderToOutput instead of dividing: motion (12, -5) with renderToOutput (0.5, 0.5), shutter 0.5 and radius 32 gives (2.9999815, -1.2499923) instead of (11.9999815, -4.9999923)"
  },
  {
   "id": "F17 32: blur vector clamps to twice the radius and raises short half-spreads",
   "level": "L1",
   "mutant": "zero a half-spread below 0.5 px instead of raising it (the rule of the first draft): motion (0.6, 0) with renderToOutput (1, 1) and shutter 0.5 gives (0, 0) instead of (0.9999333, 0); or clamp the whole vector to the radius instead of twice the radius: the (12, -5) case at radius 3.25 has the length 3.25 instead of 6.49999"
  },
  {
   "id": "F17 32: gate is zero without valid history or frame time",
   "level": "L1",
   "mutant": "omit the deltaTime test: motionBlurGate(1, 0.0f, 0) returns 1 instead of 0"
  },
  {
   "id": "F17 32: view value of each mode",
   "level": "L1",
   "mutant": "write the vector length instead of the depth in the third component of MOTION_BLUR_VIEW_VECTOR: vector (3, -4) with depth 0.25 gives (3, -4, 5, 1) instead of (3, -4, 0.25, 1)"
  },
  {
   "id": "F17 32: sky motion under a pure yaw and a pure pitch",
   "level": "L1",
   "mutant": "use +renderSize.y * 0.5 for the y component (no flip): the pitch case gives (0, +16.3279) instead of (0, -16.3279)"
  },
  {
   "id": "F17 32: tile helpers and the longer-vector step",
   "level": "L1",
   "mutant": "compare the x components instead of the squared lengths in motionBlurLonger: for a = (3, 4) and b = (-6, 0) it returns (3, 4) instead of (-6, 0)"
  },
  {
   "id": "F17 32: depth weights and spread comparison of the source",
   "level": "L1",
   "mutant": "remove the + 1 of motionBlurSpread: motionBlurSpread(8, 8) returns 0 instead of 1; or take the depth difference in reverse-Z values instead of metres: motionBlurDepthWeights(0.5, 0.45, 1, 0) returns (0.45, 0.55) instead of (0.7222222, 0.2777778)"
  },
  {
   "id": "F17 32: sample offsets are centred on the pixel",
   "level": "L1",
   "mutant": "map the samples to [0, 1) instead of [-1, 1): for 4 samples, jitter 0.5 and vector (16, 0) the x offsets are 2, 6, 10, 14 instead of -6, -2, 2, 6"
  },
  {
   "id": "F17 32: gather reproduces the hand-computed cases",
   "level": "L1",
   "mutant": "divide the accumulated sum by the sum of the weights instead of the sample count: the static background pixel 4 of case A becomes 1.0 instead of 0.25"
  },
  {
   "id": "F17 32: gather returns early at the half-spread floor",
   "level": "L1",
   "mutant": "test neighbourMax == (0, 0) instead of the half-spread against 0.5 px + epsilon: with the neighbour maximum (1, 0) the counting source is fetched 5 times instead of once"
  },
  {
   "id": "F17 32: gather follows both axes",
   "level": "L1",
   "mutant": "use the x offset for both coordinates of the sample pixel: pixel (0, 6) of the vertical case stays 0 instead of 0.25"
  },
  {
   "id": "F17 32: each corruption changes the stated value",
   "level": "L1",
   "mutant": "ignore the corrupt argument in motionBlurDepthWeights: under MOTION_BLUR_CORRUPT_DEPTH the static foreground pixel 7 of case B stays 0.2 instead of 0.6"
  },
  {
   "id": "F17 32: twin against the reference literals",
   "level": "L1",
   "mutant": "change MOTION_BLUR_DEPTH_SCALE from 1 to 2: at least one value of kBlur differs from the C++ result by more than kTolerance (the scene twin has 195 sample pairs with unclamped depth weights); the first differing pixel and value are open:the output of {TESTS} -tc=\"F17 32: twin*\" run with the mutant once tests/f17/motion_blur_literals.h of ticket 30 is committed"
  },
  {
   "id": "f17_32_msl_math",
   "level": "L0",
   "mutant": "declare motionBlurGather outside namespace phosphor: the Metal compiler stops with an error that names u32"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
One header holds every formula of the motion blur stage, written once for C++ and MSL, and a doctest twin proves each formula
against hand-computed values and against the literals exported by the reference of ticket 30.

## Contracts
Decisions implemented: D09 (tile maximum, neighbour maximum, depth-aware reconstruction with a bounded number of samples along
the dominant direction, deterministic jitter from the frame index, shutter centred on the frame time, no blur without valid
history or frame time), D10 (`Motion pixels` scaled to output pixels and multiplied by the shutter fraction; sky motion from
the two unjittered matrices; as amended, no camera-only mode exists: nothing in this header computes one; the default shutter
0.5 is a declared design choice, amendment of 2026-12-17), D13 (maths in a header shared by C++ and MSL).

**Decision D09 as amended 2026-12-17** (research note `.scratch/f17/research/motion-blur.md`, contradictions 1–4; this
supersedes the proposal of the first draft and the tile rule of the 2026-12-13 amendment). F17 follows the sources:
- `maxRadiusPx` (option `--motion-blur-max-radius`, `R`, output pixels) is the maximum **half-spread** of a pixel's blur, the
  `k` of [R123] p. 4 and the `r` of [R124] §5: the whole blur vector is clamped to the length `2R`.
- A half-spread below 0.5 px is **raised** to 0.5 px, never zeroed: `V = q · max(0.5px, min(‖q‖, R)) / (‖q‖ + ε)` with `q` the
  half-spread vector ([R123] p. 4, research M1; [R124] §5 p. 7 with `e = 10^-5`, research M2).
- The tile side equals `R` ([R123] p. 3 Eqs. 1–2 and [R124] p. 2: square tiles whose side is the maximum radius; research
  M6, M9, M11; [R122] slides 40–42 use fixed 20 × 20 tiles, M8). The
  rules header of ticket 33 computes it; this header only declares its bound `MOTION_BLUR_MAX_TILE`, which no function
  here uses: ticket 33's `motionBlurTileSize` clamps the tile side with it and the tile loops of ticket 34 take it as
  their bound.
- The reconstruction weights are those of [R122] slides 62–64 (research M16): two depth weights (background, foreground)
  that sum to 1, each multiplied by a spread comparison, and the result `sum / n + (1 − Σw / n) · centre`. The relative soft
  depth 0.05, the `closer` pair and the `min(…, 1)` clamp of the first draft are removed: no source has them (research,
  table of section 4).
- The early return of [R123] Listing 1: a pixel whose neighbour maximum has a half-spread of at most `0.5 px + ε` is copied.

Every constant below names its source key or is a declared design choice of decision D09.

File `src/renderer/post/motion_blur_math.h`: header-only; includes `renderer/post/post_prelude.h` and
`renderer/gpu_types.h` and, inside `#ifndef __METAL_VERSION__` only, `<string_view>` (item 12 is C++ only; the two shared
headers provide no standard-library type); everything inside `namespace phosphor`; every function of items 1 to 11 is `POST_FN` (item 12, C++ only, is spelled
`inline` as written: `POST_FN` is `inline` in C++). Local spelling macros, defined at
the top with `#ifdef __METAL_VERSION__` in the style of the two macro anchors and, as both anchors do, removed with
`#undef` at the end of the header (no test or kernel spells a type with them: they write `post_f2{…}` or `float2(…)`):

| macro | MSL | C++ |
|---|---|---|
| `MOTION_BLUR_F2(x, y)` | `float2((x), (y))` | `post_f2{(x), (y)}` |
| `MOTION_BLUR_F4(x, y, z, w)` | `float4((x), (y), (z), (w))` | `post_f4{(x), (y), (z), (w)}` |
| `MOTION_BLUR_THREAD` | `thread` | empty |
| `MOTION_BLUR_MATRIX` | `constant float *` | `const float *` |

Units and conventions: pixels have their centre at integer + 0.5, +Y down. `Motion pixels` is the displacement from the current
position to the previous-frame position in render pixels (anchor `temporalMotion`). Depth `d` is reverse-Z: larger is nearer,
0 is the sky; view distance `z = nearPlane / d` metres (`GPUPostChainParams::nearPlane`, ticket 04; 0.05 m in the engine,
`std::make_unique<Camera>(glm::radians(60.0f), …, 0.05f, 1000.0f)` in `src/app/engine.cpp`). A matrix is 16 floats,
column-major: element (row r, column c) is `m[c * 4 + r]`. A **blur vector** is the whole vector in output pixels; its
**half-spread** is half its length, how far the pixel's blur reaches on each side.

Constants (`PHOSPHOR_GPU_CONSTANT`, owner: this ticket):

| name | value | meaning | source |
|---|---|---|---|
| `MOTION_BLUR_MIN_HALF_SPREAD_PX` | `0.5f` | the floor of a half-spread, output pixels | [R123] p. 4 `max(0.5px, …)`; [R124] §5 p. 7 `max(…, 0.5)` (research M1, M2) |
| `MOTION_BLUR_EPSILON` | `1e-5f` | the `ε` of the half-spread formula and of the early return, output pixels | [R124] §5 p. 7 "e = 10^-5" (research M2); [R123] p. 4 and Listing 1 use an unnamed `ε` in the same two places |
| `MOTION_BLUR_DEPTH_SCALE` | `1.0f` | per metre: the depth weights move from (0.5, 0.5) to (1, 0) or (0, 1) over 0.5 m of view-distance difference | declared design choice of D09: [R122] slides 62 and 69 fix the form `saturate(0.5 ± scale · Δz)` with an absolute scale (`MB_SOFTZ_INCHES`) whose value is not printed (research M17); [R134] defaults its `depthComparisonExtent` to 1.0 (research M18) without the note quoting how it maps to the scale; 1 per metre makes the transition 1 m wide |
| `MOTION_BLUR_MAX_SAMPLES` | `32u` | hard bound of the gather loop (upper end of `MotionBlurSettings::samples`, ticket 04) | a loop bound, not a measured choice (research M26); the sources use 5 to 25 samples (M20–M22) |
| `MOTION_BLUR_MAX_TILE` | `64u` | hard bound of a tile side (upper end of `MotionBlurSettings::maxRadiusPx`, ticket 04; tile side = `R`) | loop bound; [R123] warns that radii near 40 px "may adversely affect texture cache performance" (M7) |
| `MOTION_BLUR_CORRUPT_NONE`, `_SCALE`, `_SIGN`, `_STALE`, `_DEPTH`, `_SKY` | `0u`, `1u`, `2u`, `3u`, `4u`, `5u` in this order | the active negative control | ticket 03a list (rule R3) |
| `MOTION_BLUR_VIEW_NONE`, `_VECTOR`, `_TILES` | `0u`, `1u`, `2u` | what the pass `Post debug view` writes (item 11): nothing, the view `blur-vector`, the view `blur-tiles` | this lane |

The `+ 1` of item 7 and the `0.5` of item 6 are the literal constants of [R122] slide 62 (`SpreadCmp`, `DepthCmp`), typed in
the two functions with that key in a comment.

Struct `GPUMotionBlurFrame { u32 corrupt; u32 view; u32 temporalValid; u32 pad0; }` with
`PHOSPHOR_STATIC_ASSERT(sizeof(GPUMotionBlurFrame) == 16, "motion blur frame block");` (4 fields of 4 bytes:
`python3 -c "print(4*4)"` → `16`): the block that the motion blur stage alone reads, so by conventions rule R2 it lives in
this header, with its own size assert, and not in ticket 04's layout header. `corrupt` is one of the `MOTION_BLUR_CORRUPT_*`
values, `view` one of the `MOTION_BLUR_VIEW_*` values (what the pass `Post debug view` writes; `MOTION_BLUR_VIEW_NONE` when
the pass is absent), `temporalValid` is 1 when the frame's `GPUTemporalParams` block is bound and 0 when the frame has
none (`PostFrameBlocks::temporalParams == 0`, conventions rule R1: "history invalid"; the kernel of ticket 34 passes
`chain.historyValid & frame.temporalValid` to `motionBlurGate`), the pad is 0. The rules header of ticket 33 fills it
(`motionBlurFrameBlock`), ticket 34 uploads it.
It duplicates no field of a ticket-04 block: the history word, the frame time, the frame index and the near plane reach the
kernels through `GPUPostChainParams::historyValid`, `deltaTime`, `frameIndex` and `nearPlane`; shutter, radius, sample count
and tile size through `GPUMotionBlurParams` (tickets 04 and 06).

Functions (exact signatures; `len(v)` below means `POST_SQRT(v.x * v.x + v.y * v.y)`, written out inline at each use: it
is notation, and the header declares no function for it — it holds exactly the functions listed here):

1. `u32 motionBlurHash24(u32 px, u32 py, u32 frameIndex)`: with all operations in wrapping 32-bit unsigned arithmetic,
   `h = (px * 0x9E3779B1u) ^ (py * 0x85EBCA77u) ^ (frameIndex * 0xC2B2AE3Du); h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15;
   h *= 0x846CA68Bu; h ^= h >> 16; return h >> 8;` (a value below 2^24).
   `float motionBlurJitter(u32 px, u32 py, u32 frameIndex)` = `float(motionBlurHash24(px, py, frameIndex)) * (1.0f / 16777216.0f)`,
   in [0, 1), exact in `float`.
2. `float motionBlurGate(u32 historyValid, float deltaTime, u32 corrupt)`: returns `1.0f` when `corrupt == MOTION_BLUR_CORRUPT_STALE`;
   otherwise `1.0f` when `historyValid != 0u && deltaTime > 0.0f`, else `0.0f`.
3. `post_f2 motionBlurVector(post_f2 motionRenderPx, post_f2 renderToOutput, float shutterFraction, float maxRadiusPx, float gate,
   u32 corrupt)`: the blur vector in output pixels. `renderToOutput` = render size / output size
   (`GPUPostChainParams::renderToOutputX/Y`, ticket 04). In this order:
   `u = (motionRenderPx.x / renderToOutput.x, motionRenderPx.y / renderToOutput.y)`; `v = u * (shutterFraction * gate)`;
   if `corrupt == MOTION_BLUR_CORRUPT_SCALE` then `v = v * 0.5f`; if `corrupt == MOTION_BLUR_CORRUPT_SIGN` then `v.y = -v.y`
   (a flip of both components would leave the centred filter unchanged, so it is not a control);
   `q = v * 0.5f` (the half-spread vector); `l = len(q)`;
   `h = POST_MAX(POST_MIN(l, maxRadiusPx), MOTION_BLUR_MIN_HALF_SPREAD_PX)`; return `q * (2.0f * h / (l + MOTION_BLUR_EPSILON))`.
   This is `2 · V` with `V = q · max(0.5, min(‖q‖, R)) / (‖q‖ + ε)` of [R123] p. 4 and [R124] §5: the returned length is
   `2h · l / (l + ε)`, at most `2 · maxRadiusPx`; a zero vector stays exactly zero (`q = 0` gives `0 · …`, the sign of a zero
   component may be negative); a half-spread `l` below 0.5 px becomes `0.5 · l / (l + ε)` px, which is 0.5 px within 0.1 % for
   `l ≥ 0.01` px and stays below 0.5 px for every `l < 0.5`. The `ε` keeps the floor continuous at 0: the float noise of
   `Motion pixels` on static geometry (about 10^-4 px: `visibility_resolve.metal` compares an interpolation of transformed
   vertices with the transform of the interpolated vertex) is raised to a half-spread between 0 and 0.5 px, never above
   (0.36 px for 10^-4 render px of motion at shutter 0.5 and `renderToOutput` 1, 0.48 px for 2^-10, 0.1 px for 10^-5,
   exactly 0 for zero motion:
   `python3 -I -c "h=lambda m: (lambda l: 0.5*l/(l+1e-5))(m*0.5*0.5); print([round(h(m),3) for m in (1e-4, 2**-10, 1e-5, 0.0)])"`
   → `[0.357, 0.48, 0.1, 0.0]`; review 32-r3, m1), which the early return of item 10 copies when it is all a tile holds.
4. `post_f2 motionBlurSkyMotion(post_f2 renderPosition, post_f2 renderSize, MOTION_BLUR_MATRIX current, MOTION_BLUR_MATRIX previous,
   u32 corrupt)`: the `Motion pixels` value of a sky pixel. `renderPosition` is a continuous render-pixel position (a pixel
   centre is index + 0.5). If `corrupt == MOTION_BLUR_CORRUPT_SKY` return (0, 0). `a`, `b` and `dir` below are three
   `float`s each (`ax, ay, az`, …), not `post_f3`: the prelude of ticket 05 gives `post_f3` no division and no unary minus,
   so every vector operation of this item is written per component. The thresholds `0.0f` and `1e-6f` are typed in the
   function as written (`1e-6f` is the anchor's, `shaders/temporal_motion.h`): the header declares no constant beyond the
   table above. Otherwise:
   `nx = 2 * renderPosition.x / renderSize.x - 1`; `ny = 1 - 2 * renderPosition.y / renderSize.y`;
   `a = (current[0] - nx * current[3], current[4] - nx * current[7], current[8] - nx * current[11])`;
   `b = (current[1] - ny * current[3], current[5] - ny * current[7], current[9] - ny * current[11])`;
   `dir = cross(a, b)` (`dx = ay * bz - az * by; dy = az * bx - ax * bz; dz = ax * by - ay * bx;`); `n = POST_SQRT(dx * dx + dy * dy + dz * dz)`; if `n <= 0.0f` return (0, 0); `dir = dir / n`
   (`dx = dx / n; dy = dy / n; dz = dz / n;`, a division, not a multiplication by `1 / n`);
   `w = current[3] * dx + current[7] * dy + current[11] * dz`; if `w < 0.0f` then `dir = -dir` (`dx = -dx; dy = -dy;
   dz = -dz;`) and `w = -w`;
   if `w <= 1e-6f` return (0, 0); `pw = previous[3] * dx + previous[7] * dy + previous[11] * dz`;
   if `pw <= 1e-6f` return (0, 0) (the direction was behind the previous camera: the same rule as the anchor);
   `px = (previous[0] * dx + previous[4] * dy + previous[8] * dz) / pw`;
   `py = (previous[1] * dx + previous[5] * dy + previous[9] * dz) / pw`;
   return `((px - nx) * renderSize.x * 0.5f, (py - ny) * (-renderSize.y * 0.5f))`.
   Reason: `dir` is the world direction whose current projection is (nx, ny) (it is orthogonal to rows 0 and 1 of the matrix
   minus nx and ny times row 3); a direction has homogeneous w = 0, so the translation column never enters.
5. `post_f2 motionBlurLonger(post_f2 a, post_f2 b)`: returns `b` when `b.x * b.x + b.y * b.y > a.x * a.x + a.y * a.y`, else `a`
   (a tie keeps `a`). `u32 motionBlurTileCount(u32 pixels, u32 tileSize)` = `(pixels + tileSize - 1u) / tileSize`.
   `u32 motionBlurTileIndex(u32 pixel, u32 tileSize)` = `pixel / tileSize`.
   Tile maximum of tile (tx, ty): `motionBlurLonger` folded, starting from (0, 0), over the blur vectors of the output pixels
   `(tx * tileSize + i, ty * tileSize + j)`, `j` outer and `i` inner, both from 0 to `tileSize - 1`, pixels outside the image
   skipped. Neighbour maximum of tile (tx, ty): the same fold over the tile maxima of the tiles `(tx + i, ty + j)`, `j` outer
   and `i` inner, both from -1 to 1, tiles outside the grid skipped ([R123] Eqs. 1–2, research M6). With the tile side `R`
   and a half-spread at most `R`, a pixel's blur reaches at most into the adjacent tile, so the neighbour maximum bounds every
   blur that can reach a pixel. The header holds no function for the two folds: the test writes them as loops (step 3 and
   the twin of step 4) and the kernels `post_blur_tile_max` and `post_blur_neighbour_max` of ticket 34 write the same loops
   around `motionBlurLonger`.
6. `post_f2 motionBlurDepthWeights(float depthCentre, float depthSample, float nearPlane, u32 corrupt)`: the pair
   (background, foreground) of [R122] slide 62 `DepthCmp`, which sums to 1 ("two weights (background and foreground) that sum
   one"). In this order: when `depthCentre <= 0.0f && depthSample <= 0.0f` (both sky) `w = (0.5, 0.5)`; else when
   `depthSample <= 0.0f` (the sample is the sky, behind) `w = (1, 0)`; else when `depthCentre <= 0.0f` (the centre is the sky)
   `w = (0, 1)`; otherwise `dz = nearPlane / depthSample - nearPlane / depthCentre` (metres, positive when the sample is
   farther) and `w = (POST_CLAMP(0.5f + MOTION_BLUR_DEPTH_SCALE * dz, 0.0f, 1.0f), POST_CLAMP(0.5f - MOTION_BLUR_DEPTH_SCALE * dz, 0.0f, 1.0f))`.
   The three sky branches are the limits of the formula for an infinite distance, written out so that no infinity enters
   the arithmetic under fast math. If `corrupt == MOTION_BLUR_CORRUPT_DEPTH` the two components are swapped before the
   return (every sample behind the centre is treated as in front and the reverse: the classic sign error of a reverse-Z
   comparison).
7. `float motionBlurSpread(float offsetPx, float halfSpreadPx)` = `POST_CLAMP(halfSpreadPx - offsetPx + 1.0f, 0.0f, 1.0f)`:
   [R122] slide 62 `SpreadCmp` with `pixelToSampleUnitsScale = 1` (offsets and half-spreads are both in output pixels): 1
   while the offset is within the half-spread, falling to 0 over one more pixel (the pixel footprint). A half-spread of
   exactly 0 (a vector that is exactly zero: the gate is 0 or the motion is exactly 0) still gives `1 − offset` for an
   offset below 1 px, which item 10 only produces for samples inside the centre pixel or its direct neighbours.
8. `float motionBlurSampleWeight(float depthCentre, float depthSample, float halfSpreadCentre, float halfSpreadSample,
   float offsetPx, float nearPlane, u32 corrupt)` = with `w = motionBlurDepthWeights(depthCentre, depthSample, nearPlane,
   corrupt)`: `w.x * motionBlurSpread(offsetPx, halfSpreadCentre) + w.y * motionBlurSpread(offsetPx, halfSpreadSample)`
   ([R122] slide 63: `dot(DepthCmp(centerDepth, sampleDepth), SpreadCmp(offsetLen, (centerSpreadLen, sampleSpreadLen)))`).
   A sample behind the centre counts where the centre's own blur uncovers it; a sample in front counts where its own blur
   reaches the centre; at equal depth each counts half. The weight is in [0, 1] (a convex combination of two values in
   [0, 1]) with no clamp.
9. `post_f2 motionBlurSampleOffset(post_f2 neighbourMax, u32 index, u32 samples, float jitter)` =
   `neighbourMax * ((((float(index) + jitter) / float(samples)) * 2.0f - 1.0f) * 0.5f)`: sample `index` of `samples`,
   stratified, on the segment from `-neighbourMax / 2` to `+neighbourMax / 2`, i.e. ±the neighbour maximum's half-spread,
   the span of [R123] Listing 1 (`t` from −1 to 1 over the half-spread `v_N`). The pattern (one jittered sample per stratum,
   no tap set apart for the centre) is the declared design choice of D09; [R123] skips its middle tap and [R122] slide 81
   (hidden) prefers excluding the centre tap — neither is adopted.
10. `struct MotionBlurTexel { post_f4 color; post_f2 vector; float depth; float inside; };` and
    `template <typename Source> POST_FN post_f4 motionBlurGather(MOTION_BLUR_THREAD const Source &source, int px, int py,
    post_f2 neighbourMax, u32 samples, float jitter, float nearPlane, u32 corrupt)`, where `Source` has a member
    `MotionBlurTexel fetch(int x, int y) const` that returns `inside = 1.0f` and the pixel's data for a pixel of the image and
    `inside = 0.0f` with zeros otherwise. Algorithm:
    `c = source.fetch(px, py)`; if `0.5f * len(neighbourMax) <= MOTION_BLUR_MIN_HALF_SPREAD_PX + MOTION_BLUR_EPSILON` return
    `c.color` unchanged ([R123] Listing 1, `if ‖v_N‖ ≤ ε + 0.5px: return C[X]`; it fetches nothing more);
    `n = samples < 1u ? 1u : (samples > MOTION_BLUR_MAX_SAMPLES ? MOTION_BLUR_MAX_SAMPLES : samples)` (a `u32` clamp
    written with comparisons: the `POST_MIN` and `POST_MAX` macros of ticket 05 are for `float` only); `hC = 0.5f * len(c.vector)`; `acc = 0`;
    for `i` from 0 to `n - 1`: `o = motionBlurSampleOffset(neighbourMax, i, n, jitter)`;
    `qx = int(POST_FLOOR(float(px) + 0.5f + o.x))`, `qy = int(POST_FLOOR(float(py) + 0.5f + o.y))`; `s = source.fetch(qx, qy)`;
    `w = s.inside * motionBlurSampleWeight(c.depth, s.depth, hC, 0.5f * len(s.vector), len(o), nearPlane, corrupt)`;
    `acc = acc + (s.color - c.color) * w`. Result `c.color + acc * (1.0f / float(n))`, with its `w` component replaced by
    `c.color.w`. This is [R122] slide 64 written out: `sum.rgbw *= 1/SAMPLE_COUNT; color.rgb = sum.rgb + (1 − sum.w) ·
    centerColor.rgb` = `(Σ w_i C_i + (n − Σ w_i) C_centre) / n` (research, section 4: "Identical"). A uniform field gives the
    plain average of the n samples (a box filter) and a pixel no sample covers keeps its colour exactly. Because every
    offset is below half the neighbour maximum, a neighbour maximum of at most 1 px gives samples inside the centre pixel
    only: the early return changes no image, it saves the loop.
11. `post_f4 motionBlurViewValue(u32 view, post_f2 vector, float depth, post_f2 tileMax, post_f2 neighbourMax)`: the texel
    the pass `Post debug view` writes for an output pixel whose blur vector is `vector`, whose depth is `depth` and whose
    tile has the maxima `tileMax` and `neighbourMax`. This is the encoding of the two blur views that ticket 03a leaves to
    the stage ticket; a view has ONE encoding, the same for the capture signal and for the screen:
    `MOTION_BLUR_VIEW_VECTOR` → `(vector.x, vector.y, depth, 1)` (view `blur-vector`, capture signal 26: output pixels and
    reverse-Z depth, the layout the evaluators of ticket 37 read); `MOTION_BLUR_VIEW_TILES` →
    `(tileMax.x, tileMax.y, len(neighbourMax), 1)` (view `blur-tiles`, capture signal 27); any other value → `(0, 0, 0, 1)`.
    The values are raw, not a colour ramp: a ramp `0.5 + 0.5·v / (2R)` would quantise a vector to `4R · 2^−11` =
    0.0625 pixel at R = 32 in a half-float texture (`python3 -c "print(4*32*2**-11)"` → `0.0625`) and would leave no
    channel for the depth, which the gates need to tell sky, static and moving pixels apart. On the screen
    (`--debug-post-view blur-vector`) the tone curve therefore shows only positive components; that is a declared limit of
    the view, which exists for the captures.
12. C++ only (`#ifndef __METAL_VERSION__`): `inline u32 motionBlurCorruptionId(std::string_view name)` maps `blur-scale` → 1,
    `blur-sign` → 2, `blur-stale` → 3, `blur-depth` → 4, `blur-sky` → 5, anything else → 0. These five names are this
    ticket's entries of the closed corruption list that ticket 03a freezes (conventions rule R3: the launcher refuses an
    unknown name, so the value 0 is reached only by a name of another effect or by no corruption).

Stub values (step 1 creates every declaration of this section with a stub body, so that every later red run builds): a stub
returns `-1.0f` (float), `MOTION_BLUR_F2(-1.0f, -1.0f)` (`post_f2`), `MOTION_BLUR_F4(-1.0f, -1.0f, -1.0f, -1.0f)`
(`post_f4`), `0xFFFFFFFFu` (`u32`). No expected value of any case equals a stub value.

Reference values (each computed by the command quoted):
- hash: `python3 -c "M=0xFFFFFFFF;j=lambda x,y,f:[h:=(x*0x9E3779B1^y*0x85EBCA77^f*0xC2B2AE3D)&M,h:=h^h>>16,h:=h*0x7FEB352D&M,h:=h^h>>15,h:=h*0x846CA68B&M,h:=h^h>>16][-1]>>8;print([j(*a) for a in ((0,0,0),(1,0,0),(0,1,0),(0,0,1),(7,3,5),(1919,1079,4095))])"`
  → `[0, 7164471, 12886244, 11169684, 1085969, 11578495]`.
- vector (item 3 typed as a lambda `B(motion, renderToOutput, shutter, R)` with gate 1):
  `python3 -I -c "import math;e=1e-5;B=lambda m,r,s,R:(lambda q:(lambda l:(q[0]*2*max(min(l,R),0.5)/(l+e),q[1]*2*max(min(l,R),0.5)/(l+e)))(math.hypot(*q)))((0.5*m[0]/r[0]*s,0.5*m[1]/r[1]*s));print(B((12,-5),(0.5,0.5),0.5,32),B((12,-5),(0.5,0.5),0.5,3.25),B((0.6,0),(1,1),0.5,32),B((1.2,0),(1,1),0.5,32),B((2.4,0),(1,1),0.5,32),B((0,0),(1,1),0.5,32),B((6,-2.5),(1,1),0.5,32),B((6,-2.5),(0.5,0.5),0.5,32),math.hypot(*B((12,-5),(0.5,0.5),0.5,3.25)))"`
  → `(11.99998153848994, -4.999992307704142) (5.99999076924497, -2.499996153852071) (0.9999333377774814, 0.0)
  (0.9999666677777407, 0.0) (1.1999800003333279, 0.0) (0.0, 0.0) (2.999981538575147, -1.2499923077396446)
  (5.999981538518343, -2.499992307715976) 6.4999900000153845`: unclamped at R = 32; clamped to the length 2R = 6.5 at
  R = 3.25; the half-spreads 0.15 and 0.3 raised to 0.5 (whole length 1); 0.6 kept; zero stays zero; the mutant that
  multiplies by `renderToOutput`; the control `blur-scale` (the vector halved before the clamp).
- depth weights (item 6 as a lambda `D(depthCentre, depthSample, nearPlane)`):
  `python3 -I -c "c=lambda v:min(max(v,0.0),1.0);D=lambda dc,ds,n:(0.5,0.5) if dc<=0 and ds<=0 else ((1.0,0.0) if ds<=0 else ((0.0,1.0) if dc<=0 else (c(0.5+(n/ds-n/dc)),c(0.5-(n/ds-n/dc)))));print(D(0.5,0.5,1),D(0.5,0.25,1),D(0.25,0.5,1),D(0.5,0.45,1),D(0,0,1),D(0.5,0,1),D(0,0.5,1))"`
  → `(0.5, 0.5) (1.0, 0.0) (0.0, 1.0) (0.7222222222222223, 0.2777777777777777) (0.5, 0.5) (1.0, 0.0) (0.0, 1.0)` (with
  `nearPlane` 1 the depths 0.5, 0.45 and 0.25 are 2, 2.2222 and 4 m).
- spread and one sample weight: `python3 -I -c "s=lambda o,h:min(max(h-o+1,0.0),1.0);print(s(0,8),s(8,8),s(8.5,8),s(9,8),s(0.25,0),s(1,0),s(1.5,0.5),0.7222222222222223*s(1.5,2)+0.2777777777777777*s(1.5,0))"`
  → `1.0 1 0.5 0 0.75 0 0.0 0.7222222222222223`.
- sky: `python3 -c "import math;print(360/math.tan(math.radians(30))*math.tan(math.radians(1.5)))"` → `16.327924776304382`
  (focal length in pixels of a 720-pixel-high image at 60° times the tangent of the 1.5° turn).
- offsets: `python3 -c "N=4;j=0.5;print([16*(((i+j)/N*2-1)/2) for i in range(N)])"` → `[-6.0, -2.0, 2.0, 6.0]`.
- gather: `python3 -c "print(0+1*(1-0)/4, 1+((0-1)+(0-1))/4, 0.2+2*(1-0.2)/4, 4+((1-4)+(3-4)+(5-4))/4)"` → `0.25 0.5 0.6000000000000001 3.25`
  (the weights of each sample are derived in the worked example below).
- sky tolerance: `python3 -c "print(2**-10, 2**-10/(16*2**-23))"` → `0.0009765625 512.0` (1/1024 pixel is 512 units in the
  last place of a `float` near 16).

Float comparisons in the tests use an absolute tolerance of 1e-5 unless stated; integers and the cases marked exact use `==`.
No function of this header is `PHOSPHOR_FP_STRICT` and none needs `fp contract(off)`: every case marked exact is exact by
construction whatever the contraction (an early return, a weight that is exactly 0 so that `c.color` comes back unchanged,
a zero vector, a branch that returns (0, 0)); no C++ result is compared bit for bit with an MSL one.

The one-dimensional scenes of the gather cases (16 pixels wide, 1 high, scalar value copied into the four colour channels; 4
samples, jitter 0.5, neighbour maximum (8, 0) for every pixel, `nearPlane` 1, so the depth 0.5 is 2 m and 0.25 is 4 m: a
difference of 2 m, beyond the 0.5 m where the depth weights reach (1, 0) or (0, 1)):

| case | colour | blur vector | depth | pixel → expected |
|---|---|---|---|---|
| U (uniform motion) | 1 for x ≥ 8, else 0 | (8, 0) everywhere | 0.5 everywhere | 6 → 0.25; 8 → 0.5 |
| A (object moving over a static background) | 1 for 6 ≤ x < 10, else 0 | (8, 0) for 6 ≤ x < 10, else (0, 0) | 0.5 for 6 ≤ x < 10, else 0.25 | 4 → 0.25; 7 → 0.5; 0 → 0 exactly |
| B (static foreground over a moving background) | 0.2 for 6 ≤ x < 10, else 1 | (0, 0) for 6 ≤ x < 10, else (8, 0) | 0.5 for 6 ≤ x < 10, else 0.25 | 7 → 0.2 exactly; 4 → 1 |
| B′ (case B with background colour `float(x)`) | 0.2 for 6 ≤ x < 10, else x | as B | as B | 4 → 3.25 |

Worked example, case A pixel 4: offsets −3, −1, 1, 3 (jitter 0.5), sample positions 1.5, 3.5, 5.5, 7.5, pixels 1, 3, 5, 7.
Pixel 7 is on the object, 2 m nearer: depth weights (0, 1), its half-spread 4 covers the offset 3 (`motionBlurSpread(3, 4)` =
1), weight 1. Pixels 1, 3 and 5 are background at the centre's depth: weights (0.5, 0.5), half-spreads 0 and 0, offsets 3, 1,
1 give `motionBlurSpread` 0 each, weight 0. Result `0 + (1 / 4) * 1 * (1 - 0) = 0.25`. Case B pixel 7: samples 4 and 10
(background, 2 m behind: weights (1, 0), the centre's half-spread 0 at offset 3 gives 0) and 6, 8 (foreground, offset 1,
half-spreads 0: 0); every weight is exactly 0, so the colour 0.2 is returned bit for bit. Under `MOTION_BLUR_CORRUPT_DEPTH`
samples 4 and 10 get the weights (0, 1) and their own half-spread 4 covers the offset 3: `0.2 + 2·(1 − 0.2)/4` = 0.6.

The early-return case: case U with every vector (1, 0) (half-spread 0.5) and the neighbour maximum (1, 0) returns every
pixel exactly; with the neighbour maximum (1.0001, 0) the loop runs (half-spread 0.50005 > 0.50001) and, all offsets being
below 0.5 px, every sample is the centre pixel and the result is still exact. The test's `Source` counts its `fetch` calls:
1 per pixel with (1, 0), `1 + 4` with (1.0001, 0).

## Steps
### Step 1 — Stub header, registration and the first five cases (red by value)
- **Do:** Create `src/renderer/post/motion_blur_math.h` with the macro table, the constants, `GPUMotionBlurFrame` with its
  assert, `MotionBlurTexel` and **every** function of Contracts (items 1 to 12, the template of item 10 included) with the
  stub bodies of "Stub values". Write `tests/f17/32.cmake` with the line `f17_add_doctest(32 test_motion_blur_math.cpp)`
  (helper of ticket 02; ctest `f17_32_doctest`) and `tests/f17/test_motion_blur_math.cpp` with the first five cases of the
  JSON block:
  - the six hash integers with `==` and `motionBlurJitter(1, 0, 0) == 7164471.0f / 16777216.0f`;
  - `blur vector scales and applies the shutter`: motion (12, -5), `renderToOutput` (0.5, 0.5), shutter 0.5, radius 32,
    gate 1, corruption 0 → (11.9999815, -4.9999923); the same with gate 0 → (0, 0) exactly; motion (0, 0) → (0, 0) exactly;
  - `blur vector clamps to twice the radius and raises short half-spreads`: the (12, -5) case at radius 3.25 →
    (5.9999908, -2.4999962), length within 1e-5 of 6.49999; with `renderToOutput` (1, 1) and shutter 0.5, motion (0.6, 0) →
    (0.9999333, 0), (1.2, 0) → (0.9999667, 0), (2.4, 0) → (1.19998, 0);
  - the gate cases (1, 1/60) → 1, (0, 1/60) → 0, (1, 0) → 0, (0, 0) → 0;
  - the view values, with vector (3, -4), depth 0.25, tile maximum (6, 8) and neighbour maximum (-16, 12):
    `MOTION_BLUR_VIEW_VECTOR` → (3, -4, 0.25, 1), `MOTION_BLUR_VIEW_TILES` → (6, 8, 20, 1), `MOTION_BLUR_VIEW_NONE` →
    (0, 0, 0, 1), all exact (`python3 -c "import math;print(math.hypot(-16,12))"` → `20.0`).
  The literals are those of "Reference values", compared within 1e-5. A comparison of two pairs or quadruples in this
  ticket (`==`, "→", "within") is made component by component on `.x`, `.y` (`.z`, `.w`): the prelude of ticket 05 defines
  no `operator==` for `post_f2` and `post_f4`.
- **Red:** `{TESTS} -tc="F17 32:*"` builds and reports `test cases: 5 | 0 passed | 5 failed`.
- **Green:** after step 2, `{TESTS} -tc="F17 32:*"` reports `test cases: 5 | 5 passed`.
- **Stop if:** `post_prelude.h` lacks `POST_FN`, `post_f2`, `post_f4`, `POST_SQRT`, `POST_CLAMP`, `POST_MIN`, `POST_MAX` or
  `POST_FLOOR` (ticket 05 changed: report the missing name); `tests/CMakeLists.txt` has no `f17_add_doctest` (ticket 02 is
  not in the base); the C++ `post_f2` of the prelude cannot be built by `post_f2{x, y}` (it is not an aggregate with members
  `x`, `y`).

### Step 2 — Items 1, 2, 3, 11 and 12 without the corruption branches
- **Do:** Replace the stub bodies of functions 1, 2, 3, 11 and 12 by the formulas of Contracts, **leaving out every branch on
  `corrupt`** in items 2 and 3 (the argument is accepted and ignored; step 5 adds the branches after their test).
- **Green:** `{TESTS} -tc="F17 32:*"` → `test cases: 5 | 5 passed`.
- **Stop if:** an exact (`==`) check fails with the formula of Contracts: report the printed value, do not add a tolerance;
  the motion (0.6, 0) case returns (0, 0) (the floor was written as a zero rule, the first draft's: decision D09 as amended
  raises it).

### Step 3 — Sky motion and tile helpers
- **Do:** Add the cases `F17 32: sky motion under a pure yaw and a pure pitch` and `F17 32: tile helpers and the longer-vector
  step`, run the red, then replace the stubs of functions 4 (without its `corrupt` branch) and 5. The sky case builds its
  matrices in the test, independently of the function: projection `P`
  with `g = 1 / tan(30°)`, aspect 1280 / 720, near plane 0.05 as at the anchor in `src/scene/camera.cpp` (`P[0][0] = g / aspect`,
  `P[1][1] = g`, `P[2][3] = -1`, `P[3][2] = 0.05`, everything else 0), view `glm::lookAt(eye, eye + front, (0, 1, 0))` with
  `front = (cos(pitch) cos(yaw), sin(pitch), cos(pitch) sin(yaw))`, matrix `P * view`, passed as `&m[0][0]`. Checks, render
  size (1280, 720), position (640, 360), tolerance 1/1024 pixel: yaw -88.5° now and -90° before, pitch 0, eye (0, 0, 0) →
  (16.327925, 0); pitch 1.5° now and 0° before, yaw -90° → (0, -16.327925); eye (3, 1, 2) now and (0, 0, 0) before, yaw
  -90° and pitch 0 in both (a pure translation) → (0, 0); yaw 30° now and -90° before, pitch 0, eye (0, 0, 0) → (0, 0)
  exactly. Tile case: `motionBlurTileCount(1920, 32) == 60`,
  `(1080, 32) == 34`, `(1280, 32) == 40`, `(720, 32) == 23` (computed by
  `python3 -c "print((1920+31)//32, (1080+31)//32, (1280+31)//32, (720+31)//32)"` → `60 34 40 23`),
  `motionBlurTileIndex(63, 32) == 1`, `motionBlurLonger((3, 4), (-6, 0)) == (-6, 0)`, `motionBlurLonger((3, 4), (4, 3)) == (3, 4)`;
  then an 8 × 2 image with tile size 2, all vectors zero except pixel (0, 0) = (-6, 0) and pixel (5, 1) = (3, 4): the fold of
  Contracts item 5, written as loops in the test, gives tile maxima `(-6, 0), (0, 0), (3, 4), (0, 0)` and neighbour maxima
  `(-6, 0), (-6, 0), (3, 4), (3, 4)`.
- **Red:** before the two functions are replaced, `{TESTS} -tc="F17 32:*"` builds and reports
  `test cases: 7 | 5 passed | 2 failed` (the stubs return (-1, -1) and 4294967295).
- **Green:** `{TESTS} -tc="F17 32:*"` → `test cases: 7 | 7 passed`.
- **Stop if:** the yaw case returns (-16.33, 0): the sign convention of the test matrices differs from the engine's; report
  it, do not flip a sign in the function.

### Step 4 — Weights, offsets, the gather and the twin
- **Do:** Add the cases `depth weights and spread comparison of the source`, `sample offsets are centred on the pixel`,
  `gather reproduces the hand-computed cases`, `gather returns early at the half-spread floor`, `gather follows both axes` and
  `twin against the reference literals`, run the red, then replace the stubs of functions 6 (without its `corrupt` branch) to
  10. The weight case checks the seven depth-weight pairs and the eight spread and weight values of "Reference values"
  (`motionBlurSampleWeight(0.5, 0.45, 2, 0, 1.5, 1, 0)` → 0.7222222), and that every pair sums to 1 within 1e-6. The test
  `Source` is a struct holding a width, a height, three `std::vector`s indexed `y · width + x` (`std::vector<post_f4> color`,
  `std::vector<post_f2> vector`, `std::vector<float> depth`) and a `mutable int fetches` that `fetch` increments;
  its `fetch` returns `inside = 0` outside the image. The gather cases are the table of Contracts with `nearPlane` 1; the
  cases marked exact use `==`. The early-return case is the one of Contracts: with neighbour maximum (1, 0) every pixel of
  case U (vectors (1, 0)) equals its input exactly and `fetches` grows by 1 per pixel; with (1.0001, 0) it grows by 5 per
  pixel and the pixels are still exact. The vertical case is case U transposed: 1 pixel wide, 16 high, vector and neighbour
  maximum (0, 8): pixel (0, 6) → 0.25 and pixel (0, 8) → 0.5. The twin case includes `tests/f17/motion_blur_literals.h`
  as `#include "motion_blur_literals.h"` (the same folder as the test file, found relative to it; ticket 30, namespace
  `phosphor::f17_motion_blur_literals`) and, for the scene it holds (output `kOutputWidth` ×
  `kOutputHeight` = 16 × 8, render `kRenderWidth` × `kRenderHeight` = 8 × 4, so `renderToOutput` = (0.5, 0.5) and
  `renderSize` = (8, 4); tile grid `kTilesX` × `kTilesY`; `kShutter`, `kMaxRadius`, `kTileSize`, `kSamples`,
  `kFrames`, `kNearPlane`), with the array layout of ticket 30, "The export" (output pixel (x, y) at index `y·16 + x`,
  render pixel (x, y) at `y·8 + x`, tile (tx, ty) at `ty·8 + tx`; a pair stored x then y at `2·index` and `2·index + 1`;
  `kBlur[f][y·16 + x]` for frame `kFrames[f]`; `kColor` copied into r, g and b with the fourth channel 1; integer
  constants and `kStable` are `unsigned int`, the others `float`), computes with the C++ functions: for
  output pixel p the render position `rp = (p + 0.5) * renderToOutput`, the render pixel `floor(rp)` clamped to
  [0, renderSize − 1] per axis, its depth and motion from `kDepth` and `kMotion`, or `motionBlurSkyMotion(rp, renderSize, kCurrent, kPrevious, 0)`
  when the depth is 0; the blur vector (item 3, gate 1); the tile maxima and neighbour maxima by the fold of item 5 with
  `kTileSize`; the gather (item 10) for the two frame indices of the header with the jitter `motionBlurJitter(x, y, kFrames[f])` of the
  OUTPUT pixel p = (x, y) (ticket 30 item 6: `jitter(px, py, frame)` of the output pixel, not of its render pixel) and
  `kNearPlane`, in
  the order of the model of ticket 30 (item 7: tile maxima, then neighbour maxima, then the gather): its `Source` holds for
  output pixel p the colour of `kColor`, the blur vector computed above and the depth of p's render pixel, and the gather
  of p takes the neighbour maximum of p's tile (`motionBlurTileIndex(x, kTileSize)`, `motionBlurTileIndex(y, kTileSize)`)
  from the test's own fold, not the literal `kNeighbourMax`, which the case compares separately. It
  compares with `kTileMax` and `kNeighbourMax` at every element and with `kVector` and `kBlur` at the pixels whose `kStable`
  is 1, with the absolute tolerance `kTolerance` the header declares.
- **Red:** before the functions are replaced, `{TESTS} -tc="F17 32:*"` builds and reports
  `test cases: 13 | 7 passed | 6 failed`.
- **Green:** `{TESTS} -tc="F17 32:*"` → `test cases: 13 | 13 passed`.
- **Stop if:** `tests/f17/motion_blur_literals.h` does not exist (ticket 30 is not in the base); case A pixel 0 is not exactly
  0 or case B pixel 7 is not exactly 0.2f (a weight is non-zero where the worked example says 0: report the weights of
  the four samples); a twin value differs by more than `kTolerance` while every hand-computed case passes (the model of
  ticket 30 and this header disagree: report the pixel and both values, change neither file to match).

### Step 5 — Corruption branches
- **Do:** Add `F17 32: each corruption changes the stated value`: `_SCALE` turns the (12, -5) case into (5.9999815,
  -2.4999923); `_SIGN` into (11.9999815, 4.9999923); `_STALE` makes `motionBlurGate(0, 0.0f, _STALE) == 1`; `_DEPTH` turns
  `motionBlurDepthWeights(0.5, 0.25, 1, _DEPTH)` into (0, 1), case B pixel 7 into 0.6 and case B′ pixel 4 into 2.3
  (`python3 -c "print(4+((1-4)+(3-4)+(5-4)+(0.2-4))/4)"` → `2.3`: sample 7, the foreground, gets the background weight 1 and
  the centre's half-spread 4 covers the offset 3); `_SKY` turns the yaw case into (0, 0); `motionBlurCorruptionId` returns
  1 to 5 for the five names and 0 for `"blur"`. Run the red, then add the `corrupt` branches of items 2, 3, 4 and 6 exactly
  as Contracts states them.
- **Red:** before the branches exist, `{TESTS} -tc="F17 32:*"` builds and reports `test cases: 14 | 13 passed | 1 failed`
  (the `_SCALE` check prints (11.9999815, -4.9999923) where (5.9999815, -2.4999923) is expected).
- **Green:** `{TESTS} -tc="F17 32:*"` → `test cases: 14 | 14 passed`.
- **Stop if:** a case of steps 1 to 4 changes its result after the branches are added (a branch acts with `corrupt == 0`).

### Step 6 — The MSL side compiles the same source
- **Do:** Write `tests/f17/msl/32_motion_blur_math.metal`: its first lines are the form ticket 05 states for every F17
  `.metal` file — `#include <metal_stdlib>`, `#include "renderer/post/post_prelude.h"`,
  `#include "renderer/post/post_common_math.h"`, then this ticket's `#include "renderer/post/motion_blur_math.h"` and
  `#include "renderer/temporal_layout.h"`, then `using namespace metal;` and `using namespace phosphor;` — and it defines `struct ProbeSource { MotionBlurTexel fetch(int x, int y)
  const { MotionBlurTexel t; t.color = float4(0.0f); t.vector = float2(0.0f); t.depth = 0.0f; t.inside = 0.0f; return t; } };`
  and one kernel `test_motion_blur_math` with the arguments `device float *out [[buffer(0)]]`,
  `constant GPUTemporalParams &temporal [[buffer(1)]]`, which calls each of the 14 functions declared in items 1 to 11 once
  (`motionBlurHash24`, `motionBlurJitter`, `motionBlurGate`, `motionBlurVector`, `motionBlurSkyMotion`, `motionBlurLonger`,
  `motionBlurTileCount`, `motionBlurTileIndex`, `motionBlurDepthWeights`, `motionBlurSpread`, `motionBlurSampleWeight`,
  `motionBlurSampleOffset`, `motionBlurGather`, `motionBlurViewValue`; the gather with a local `ProbeSource` and the near plane 0.05f; the sky motion as
  `motionBlurSkyMotion(p, size, temporal.currentViewProjection, temporal.previousViewProjection, 0u)`, the exact call the
  kernel of ticket 34 makes: the member arrays `float[16]` of a `constant` struct must convert to `MOTION_BLUR_MATRIX`) and
  writes the sum of their results' first components (`.x` of a vector result, a `float` result itself, a `u32` result
  converted with `float(…)`) to `out[0]`; the inputs are free (the probe is compiled with `-fsyntax-only`: nothing is
  folded or run). Register it in `tests/f17/32.cmake` as ctest
  `f17_32_msl_math`: the registration is the one line `f17_add_msl(32 math tests/f17/msl/32_motion_blur_math.metal)` of ticket 02 (rule R7, the form ticket 05
  states once for every F17 probe); the helper wraps the command, the flags and the guard of the anchor.
- **Green:** ctest `f17_32_msl_math` passes (a compiler run with warnings as errors, no GPU: the writer runs it — on macOS the writer's build already runs the Metal
  compiler on every `shaders/*.metal`, rule R9 — and the orchestrator runs it again at merge).
- **Stop if:** the Metal compiler rejects a construct of the header that the C++ compiler needs, or rejects the conversion of
  `temporal.currentViewProjection` to `constant float *` (report the diagnostic; do not fork a function per language. For
  the conversion the existing precedent is `temporalMatrix(temporal.currentViewProjection)` in `shaders/forward_surface.inc`,
  whose parameter is `constant float *m` in `shaders/temporal_motion.h`).

## Done when
ctest `f17_32_doctest` passes (it runs `{TESTS} -tc="F17 32:*"` → `test cases: 14 | 14 passed`; writer, L1); ctest
`f17_32_msl_math` passes (writer, and the orchestrator again at merge, L0). Nothing in this ticket runs on the GPU.

## Out of scope
The kernels that call these functions and the per-frame block upload (ticket 34). The passes, the tile side (`R`, decision
D09) and the rule that maps engine state to `historyValid` and `deltaTime` (ticket 33). The registration of the corruption
names in the launcher and the runner (tickets 03a and 37). A camera-only motion mode: decision D10 as amended has none; the
gates separate object and camera motion by scene (tickets 35 and 35b). The pass `Post debug view` that writes
`motionBlurViewValue` (tickets 33 and 34). The mirrored background reconstruction of [R122] slide 69 and the velocity-direction
weights of [R124] (research MF1, MF3): not part of decision D09.

## Cold-read answer key
- Files touched: the four files of `owns`.
- First red test: `F17 32: jitter hash matches the reference integers`; the first red run builds and reports
  `test cases: 5 | 0 passed | 5 failed` (every function is a stub). Later reds: 7 | 5 passed, 13 | 7 passed, 14 | 13 passed.
- Command that proves the ticket is written: `{TESTS} -tc="F17 32:*"` reporting 14 passed (ctest `f17_32_doctest`), then
  ctest `f17_32_msl_math`.
- What `maxRadiusPx` means: the maximum half-spread `R`; the blur vector is clamped to `2R`; a half-spread below 0.5 px is
  raised to `0.5 · l / (l + ε)` px (between 0 and 0.5 px, never above), never zeroed (D09 as amended 2026-12-17, [R123],
  [R124]).
- Where the weights come from: [R122] slides 62–64 (depth weights summing to 1, spread comparison, normalisation by `n`);
  `MOTION_BLUR_DEPTH_SCALE` = 1 per metre is a declared design choice.
- Where `GPUMotionBlurFrame` lives and why: in this header (rule R2: one effect alone reads it); ticket 33 fills it.
- Corruption names owned here: `blur-scale`, `blur-sign`, `blur-stale`, `blur-depth` (the two depth weights swapped),
  `blur-sky`.
- Stops: a prelude name or the helper `f17_add_doctest` missing; `post_f2` not an aggregate; the floor written as a zero
  rule; the yaw case with the opposite sign; an exact gather case not exact; the literals header missing; a twin value
  outside `kTolerance`; a branch acting without its corruption; a construct or the matrix conversion the Metal compiler
  rejects.
