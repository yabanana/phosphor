# Pass fusion on tile-based Apple GPUs: primary-source research (P03 step 5)

Scope:
- what Apple documents about fusing full-screen work (tile shaders, imageblocks, fused render passes against compute), with
  the limits that apply to a post chain (D13);
- the accuracy of `log2`, `exp2` and arithmetic in the Metal Shading Language, for gate FUS-1 (tickets 51, 53, 54).

Legend: **Fact** (Apple documentation or specification, verbatim quote), **Derived** (reasoning or arithmetic on quoted
facts, shown), **Hypothesis** (names the P09 spike that would measure it, or says none does). No hardware number is stated
as a fact. The only hardware rules quoted from this project are its own measurements, cited as such.

Sources:
- [R127] Metal Shading Language Specification, Version 4.1, dated 2026-06-04, 383 pages.
- [R108] Metal Feature Set Tables, revision of October 23, 2026, 18 pages.
- [R129] the Apple article "Tailor your apps for Apple GPUs and tile-based deferred rendering".
- [R130] WWDC20 session 10632, transcript.
- [R91] Apple tech talk 111431, transcript.
- [R128] the Apple EDR/CAMetalLayer documentation.
- Page numbers are the printed page footers.

## 1. What Apple documents

- **T1** Fact. [R129], section "Add customizations to your fragment shaders with imageblocks":
  - "Imageblocks are available to both kernel and fragment functions and persist for the lifetime of a tile, across draws
    and dispatches. Imageblock persistence means that you can mix render and compute operations in a single rendering pass
    with tile shaders, where both can access the same local memory."
  - "Within a fragment shader, the current fragment has access to only the imageblock data associated with that fragment's
    position in the tile. In a compute function, a thread can access all of the imageblock data."
- **T2** Fact. [R129], section "Save memory bandwidth across render and compute passes with tile shaders":
  - "Tile shading lets you combine rendering and compute operations into a single render pass while sharing local memory."
  - "Tile shaders are compute or fragment functions that execute as part of a render pass."
  - "Apps that use tiles shaders can avoid storing intermediate results out to device memory and save time by storing data
    in faster tile memory."
- **T3** Fact. [R127] §2.11 "Imageblocks" (p. 48): "For fragment functions, you can access only the fragment's imageblock
  data (identified by the fragment's pixel position in the tile) … For kernel functions, all threads in the threadgroup can
  access the imageblock."
- **T4** Fact. [R127] §5.1.9 "Tile Functions" (pp. 130–131):
  - "Tile functions barrier against previous and subsequent draws, so a tile function does not execute until all earlier
    draws have completed. Likewise, later draws do not execute until the tile function completes."
  - "Tile functions have access to 32 KB of threadgroup memory that may be divided between imageblock storage and
    threadgroup storage."
- **T5** Fact. [R108]:
  - p. 4: "Tile shaders" and "Imageblocks" are available from Apple4.
  - p. 7: for Apple9 and Apple10, "Maximum total threadgroup memory allocation" 32 KB, "Maximum explicit image block
    allocation" 32 KB, and "Maximum implicit image block allocation" 256 KB.
  - p. 8: "Maximum explicit image block size, per pixel, per sample, when using multiple color render targets" 64 B, and
    the implicit one 128 B.
  - p. 9: "Maximum tile size in render passes without MSAA" 32 x 32; with 4x MSAA, 32 x 16.
- **T6** Fact. [R108] p. 6, footnote 3: "GPU devices in Apple3 through Apple11 families don't support memory barriers that
  include the MTLRenderStages.fragment or .tile stages in the after argument, or MTLBarrierScope.renderTargets in the scope
  argument of MTLRenderCommandEncoder.memoryBarrier(scope:after:before:)".
  - This agrees with this project's own F2.3 barrier spike (CLAUDE.md: "Tile synchronises nothing", "no fragment/tile
    producer inside a render encoder").
- **T7** Fact. [R130] (transcript):
  - "load and store actions make explicit how render pass attachments move in and out of this tile memory".
  - "Here I've merged the two passes … render passes don't need to be split when only load and store actions change."
  - "the depth buffer isn't used outside the pass either, so I mark it memoryless to save on footprint".
  - "Using tile shaders instead, you can access the whole image block data in a tile dispatch, so you can generate per-tile
    light lists in the middle of a render command encoder."
  - The session does not compare compute and render for full-screen post effects.
- **T8** Fact. [R91] (transcript):
  - "compression was disabled for textures with MTLTextureUsageShaderWrite. The hardware could not compress single pixel
    writes. This meant compute sha[ders] were limited to uncompressed textures, with modern engines relying heavily on
    compute for post-processing." The transcript reads "compute shares".
  - "M5 changes that compression now works with MTLTextureUsageShaderWrite."
  - "If compute fits your algorithm better than render, use it with compute."
  - "If you have a texture with inherently scattered access, maybe a lookup table, a noise texture, or certain specialized
    compute effects, you can disable compression by setting. Allow GPU optimized contents to false on your texture
    descriptor … But don't guess."
- **T9** Fact. [R128] `CAMetalLayer.framebufferOnly`: "If the value is true (the default), the CAMetalLayer class allocates
  its MTLTexture objects with only the renderTarget usage flag … you may not sample, read from, or write to those textures.
  To support sampling and pixel read/write operations (at a cost to performance), set this value to false."
- **T10** Fact, negative: no Apple source read documents a general rule for when a full-screen post pass should be a
  fragment pass rather than a compute dispatch. The only guidance found is T8's "If compute fits your algorithm better than
  render, use it".

## 2. Limits that apply to a post chain (derived)

- **T11** Derived from T1, T3, T4 and T5: a fragment function sees only its own pixel's imageblock, and a tile kernel sees
  one tile (at most 32 × 32 pixels without MSAA). So every operator whose footprint reaches other pixels across a tile
  boundary must read a texture written by an earlier pass:
  - the bloom down and up levels;
  - the depth-of-field and motion-blur gathers;
  - the chromatic-aberration resample;
  - the sharpening.
  - Derived example: D12's 0.01 radial scale at the corner of a 1920 × 1080 target is about 0.01 × 1101 ≈ 11 px.
- **T12** Derived: only the per-pixel part of the display chain needs nothing but its own pixel: vignette, exposure, LUT,
  tone curve, grain and encode. Fusing those into one kernel keeps the values in registers and needs no tile memory.
  Tile memory would help only to fuse them into a render pass that already holds the image in tile memory. D01 places the
  chain after reconstruction, so the display kernel's input is a texture written by an earlier encoder.
- **T13** Derived from T9: a compute display kernel cannot write the drawable while `framebufferOnly` is true (the
  default). It needs either `framebufferOnly = false` ("at a cost to performance", T9) or an intermediate texture plus a
  render pass or copy into the drawable.
- **T14** Fact, formats ([R128] `MTLPixelFormat` documentation):
  - `rg11b10Float`: "32-bit format with floating-point color components, 11 bits each for red and green and 10 bits for
    blue … The components have no sign bit. The 10-bit float has 5 bits of mantissa and 5 bits of exponent. The 11-bit
    floats have 6 bits of mantissa and 5 bits of exponent."
  - `rgb9e5Float`: "9 bits each for RGB and 5 bits for an exponent shared by RGB, packed into 32 bits."
  - Derived, round-to-nearest relative error: 2^−7 ≈ 0.78 % for 6 mantissa bits; 2^−6 ≈ 1.6 % for 5 bits; 2^−11 ≈ 0.049 %
    for half (10 bits).
  - The packed formats cannot hold negative values, and take 4 B per pixel against 8 B for RGBA16Float.

## 3. Hypotheses for the P09 spikes

- **T15** Hypothesis, S4:
  - The cost of a fragment display pass writing the drawable, against a compute kernel writing an intermediate followed by
    a copy or render pass (T13).
  - T10: no Apple source ranks them. T8: on M5, shader-write textures are compressed, which they were not before.
  - The ranking on M5 may therefore differ from Apple9 hardware.
- **T16** Hypothesis, S2:
  - The cost of the bloom mip chain as one render pass per level, one compute dispatch per level, or a single-pass
    downsampler with halo exchange (bloom.md B34).
  - T8 makes compute writes compressible on M5 but not on earlier generations. `--force-family apple9` changes only the
    effective feature set (CLAUDE.md), not the physical compression. So S2 run on M5 with forced Apple9 cannot stand in for
    M3. That measurement stays EXTERNAL_VALIDATION_PENDING.
- **T17** Hypothesis, S6: halving the bytes per pixel with `rg11b10Float` intermediates (T14) against RGBA16Float (D18).
  The precision cost (0.78–1.6 % relative step, no negatives) is derived above. The time saved on Apple GPUs is S6.
- **T18** Hypothesis, S1:
  - [R91] suggests that a lookup table with scattered access may favour `allowGPUOptimizedContents = false` (T8), "But
    don't guess".
  - Whether the 3D LUT's compression setting changes its lookup cost is not in S1's current scope, which covers precision.
    It can be added to S1 as one variant.
- **T19** Hypothesis, no P09 spike: whether a tile-shader fusion of the per-pixel display chain into an existing render
  pass would save anything here. T12 argues there is no render pass holding the image to fuse into. Not measured.

## Accuracy of log2 and exp2

Source: [R127], Version 4.1 (2026-06-04), §8.4 "ULPs and Relative Error", Tables 8.1–8.3, pp. 368–374, and §1.6.3 "Math
Intrinsics Compiler Options", pp. 15–16.

- **T20** Fact, default mode. §8.4 (p. 370): "Table 8.2 describes the minimum accuracy of single-precision floating-point
  arithmetic operations given as ULP values with fast math enabled (which is the default unless you specify -fno-fast-math
  as a compiler option)."
  - §1.6.3 (p. 15): "-fmetal-math-fp32-functions=<fast|precise> This option sets the single-precision floating-point math
    functions described in section 6.6 to call either the fast or precise version. The default is fast."
  - "-fmetal-math-mode=<fast, relaxed, safe> … The default is fast."
  - p. 16: "-fno-fast-math Equivalent to -fmetal-math-fp32-functions=precise and -fmetal-math-mode=safe."
  - §6.6 (p. 208): "the metal::precise and metal::fast nested namespaces provide an explicit way to select the fast or
    precise variant of these math functions for single precision floating-point."
- **T21** Fact, precise single precision. Table 8.1 (pp. 368–370):

  | operation | bound |
  |---|---|
  | `x + y`, `x - y`, `x * y`, `1.0 / x`, `x / y` | Correctly rounded |
  | `exp`, `exp2`, `exp10` | <= 4 ulp |
  | `log`, `log2`, `log10` | <= 4 ulp |
  | `pow`, `powr` | <= 16 ulp |
  | `fma`, `sqrt`, `rsqrt` | Correctly rounded |
- **T22** Fact, fast math single precision. Table 8.2 (pp. 370–372):

  | operation | bound |
  |---|---|
  | `x + y`, `x - y`, `x * y`, `fma` | Correctly rounded |
  | `1.0 / x` | <= 1 ulp for x in the domain of 2^-126 to 2^126 |
  | `x / y` | <= 2.5 ulp for y in the domain of 2^-126 to 2^126 |
  | `exp2(x)` (and `exp(x)`) | <= 3 + floor(fabs(2 * x)) ulp |
  | `log2(x)` | "For x in the domain [0.5, 2], the maximum absolute error is <= 2^-22; otherwise if x > 0 the maximum error is <= 2 ulp; otherwise the results are undefined." |
  | `log(x)` | absolute error <= 2^-21 on [0.5, 2]; otherwise <= 3 ulp for x > 0 |
  | `pow(x, y)`, `powr(x, y)` | "Implemented as exp2(y * log2(x)). Undefined for x = 0 and y = 0." |
  | `rsqrt` | <= 2 ulp |
  | `sqrt(x)` | "Implemented as x * rsqrt(x) with special cases handled correctly." |
- **T23** Fact, half precision. Table 8.3 (pp. 373–374): "Table 8.3 applies to iOS and macOS, starting with Apple GPU
  Family 4 hardware". `x + y` … `x / y` are correctly rounded, `exp2(x)` <= 1 ulp, and `log2(x)` <= 1 ulp, in half-precision
  ulps.
- **T24** Fact, caveats.
  - §8.2 (p. 368): "Either round ties to even or round toward zero rounding mode may be supported for single-precision,
    half-precision, and brain floating-point operations."
  - After Table 8.5 (p. 375): "Even though the precision of individual math operations and functions are specified in
    Table 8.1 … Table 8.5, the Metal compiler, in fast math mode (see section 1.6.5), may do various optimization like
    reassociate floating-point operations that may dramatically change results in floating-point. Reassociation may change
    or ignore the sign of zero, allow optimizations to assume the arguments and result are not NaN or +/-INF". The
    cross-reference "1.6.5" is the spec's; the options are in §1.6.3.
  - §1.6.3 (p. 15): fast mode allows "no NaNs, no INFs, no signed zeros, allow reciprocal, allow reassociation, and FP
    contract to be fast".

### Do the bounds hold for a fast-math build? Yes, with three caveats (derived)

- **T25** Table 8.2 is the spec's bound **for** fast math, so a bound exists for the engine's default build. Ticket 54 does
  not stop at step 1 for lack of a source.
- **T26** Caveat 1, log2 near 1: on [0.5, 2] fast `log2` has only an absolute bound of 2^−22, not a relative one.
  - In the units of ticket 53's `float32_term` (an absolute exponent error in units of 2^−20, valid for |log2 x| < 16),
    this is 0.25.
  - Outside [0.5, 2], 2 ulp of a result below 16 in magnitude is at most 2·2^−20, i.e. 2.
  - So **ulp_log = 2** under fast math, and 4 under `precise::` (4 ulp ≤ 4·2^−20).
  - `log2` of a value ≤ 0 is undefined under fast math (T22). D11 clamps negative components "to 0 before shaping", so
    `log2(0)` would be undefined in the default build.
  - The shaper of tickets 42 and 51 must clamp to a positive floor (for example `0.18·2^e_min`, where u = 0 anyway) before
    `log2`. This finding is for tickets 42 and 51.
- **T27** Caveat 2, exp2 grows with the argument: fast `exp2(x)` is bounded by `3 + floor(|2x|)` ulp, so
  **ulp_exp = 3 + floor(2·max|x|)** over the arguments the inverse shaper can pass.
  - With the stop range −12 … +12 of ticket 53's model and `exp2` applied to the stop value alone, this is 3 + 24 = **27**.
  - If the constant `log2(0.18)` is folded into the argument (`exp2(e + log2 0.18)`, |x| up to about 14.47), it is 3 + 28
    = 31.
  - Under `precise::` it is 4. Ticket 54 must quote the argument range of the statement it counts.
- **T28** Caveat 3, arithmetic and reassociation:
  - `+ − ×` and `fma` are "correctly rounded" in both modes. Correctly rounded is 0.5 ulp under round-to-nearest-even but
    up to 1 ulp under round-toward-zero, and §8.2 allows either without saying which a given GPU uses.
  - So the conservative per-operation value is **ulp_arith = 1 per + − ×** (0.5 only if round-to-nearest is shown).
  - Fast division `x / y` is ≤ 2.5 ulp and `1.0 / x` ≤ 1 ulp.
  - Fast mode also allows reassociation and contraction across statements (T24). The tables bound each operation the
    compiler emits, not a reassociated expression against its source form. The explicit and fused kernels may be compiled
    into different operation orders.
  - To make Tables 8.1/8.2 apply statement by statement, the two kernels need `-fmetal-math-mode=safe`, or
    `#pragma METAL fp math_mode(safe)` (§1.6.3, p. 16), with the same function variant on both sides.
- **T29** Derived, the engine build: engine shaders use the fast default. Only `material_passes_exact*` add
  `-fmetal-math-mode=safe` (`cmake/App.cmake` lines 140, 142).
  - By §1.6.3, `-fmetal-math-mode` does not change `-fmetal-math-fp32-functions`, whose default stays fast. So even those
    modules call the fast `log2`/`exp2` unless `-fmetal-math-fp32-functions=precise` or `precise::` is used.
  - This is a reading of the option text, not verified by compiling (this task runs no builds).
- **T30** Derived, half precision: if any value between the read and the encode is `half`, Table 8.3 applies (1 ulp of
  half = 2^−10 relative for `exp2`). The float32 units of `float32_term` would then not cover it.

Candidate triple for ticket 54 to freeze (ticket 54 decides and counts the operations):

| build | ulp_log | ulp_exp | ulp_arith per + − × (division) | source |
|---|---|---|---|---|
| fast (engine default) | 2 | 3 + floor(2·max\|x\|); 27 for \|x\| ≤ 12 | 1 (2.5 for `x/y`, 1 for `1/x`) | Table 8.2, §8.2 |
| `precise::` functions + safe mode | 4 | 4 | 1 (0.5 if round-to-nearest is shown) | Table 8.1, §8.2 |

## Contradictions with decisions.md

1. **D11 shaper:** "negative components are clamped to 0 before shaping" leads to `log2(0)`, which is undefined under the
   default fast math (T22, T26). This is not a contradiction of D11's maths, but the clamp floor must be positive.
2. **D13:** no Apple source states that a fused kernel or a tile-shader fusion is faster for a post chain (T10, T19). D13
   already makes the fused path conditional on a measurement.
