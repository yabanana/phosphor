```json plan-ticket
{
 "id": "43",
 "title": "Lens-effect maths: chromatic aberration coordinates, the cos4 vignette and seeded film grain, with their corruptions",
 "epic": "F17.4",
 "kind": "kernel",
 "roadmap": [
  "F17.4"
 ],
 "blocked_by": [
  {
   "id": "05",
   "why": "the header is written with POST_FN, post_f2, post_f3, POST_MAX, POST_MIN and POST_SQRT of post_prelude.h and calls postLuminance of post_common_math.h"
  },
  {
   "id": "40b",
   "why": "step 1 compares the literals of this ticket with the output of the literals subcommand of tools/f17_reference_lens.py before any code is written"
  },
  {
   "id": "04",
   "why": "the vignette takes the fields tanHalfFovY and aspect of GPUDisplayOpsParams (post_chain_layout.h); one test reads them from that struct so that a renamed field breaks here and not in the Metal ticket"
  },
  {
   "id": "02",
   "why": "tests/f17/43.cmake calls the helper f17_add_doctest of ticket 02, which registers the ctest f17_43_doctest"
  }
 ],
 "needs": [],
 "decisions": [
  "D12",
  "D13"
 ],
 "lane": "grading",
 "owns": [
  "src/renderer/post/lens_effects_math.h",
  "tests/f17/test_lens_effects_math.cpp",
  "tests/f17/msl/43_lens_effects_math.metal",
  "tests/f17/43.cmake"
 ],
 "anchors": [
  {
   "file": "tests/f16/23.cmake",
   "find": "add_test(NAME f16_23_msl_math",
   "why": "the existing ctest that compiles a shared maths header as MSL with -fsyntax-only -Wall -Werror (no GPU): the form that the helper f17_add_msl of ticket 02 wraps for tests/f17/43.cmake"
  },
  {
   "file": "src/renderer/gpu_types.h",
   "find": "#define PHOSPHOR_GPU_CONSTANT inline constexpr",
   "why": "the macro that declares a constant visible to C++ and to MSL, used for the strength scales and the corruption bits"
  }
 ],
 "tests": [
  {
   "id": "F17 43: chromatic scales are one plus and minus one percent of the strength",
   "level": "L1",
   "mutant": "type POST_CA_MAX_SCALE as 0.1: the red scale at strength 0.5 becomes 1.05 instead of 1.005"
  },
  {
   "id": "F17 43: chromatic coordinates scale about the image centre",
   "level": "L1",
   "mutant": "scale about the origin (pixelCentre * scale): the red coordinate of (480.5, 270.5) becomes (482.9025, 271.8525) instead of (478.1025, 269.1525)"
  },
  {
   "id": "F17 43: ca-swap exchanges the red and blue scales",
   "level": "L1",
   "mutant": "ignore the corruption mask in postChromaticScale: the red scale at strength 0.5 with POST_CORRUPT_CA_SWAP stays 1.005 instead of 0.995"
  },
  {
   "id": "F17 43: vignette cos4 is one on the axis and falls to the corner value",
   "level": "L1",
   "mutant": "omit the factor aspect in the horizontal tangent: the value at pixel centre (0.5, 0.5) becomes 0.36041686583405197 instead of 0.17578449371778426"
  },
  {
   "id": "F17 43: vignette-cos2 returns the square of the cosine only",
   "level": "L1",
   "mutant": "ignore the corruption mask in postVignetteCos4: the value at (0.5, 0.5) with POST_CORRUPT_VIGNETTE_COS2 stays 0.17578449371778426 instead of 0.41926661412254645"
  },
  {
   "id": "F17 43: vignette factor blends by the strength",
   "level": "L1",
   "mutant": "return 1 - strength * cos4: the factor for cos4 0.17578449371778426 at strength 0.5 becomes 0.9121077531411079 instead of 0.5878922468588921"
  },
  {
   "id": "F17 43: integer hash matches the literal words",
   "level": "L1",
   "mutant": "use a right shift of 16 in place of 15 in the middle step: postHash32(1) becomes 0xaac55747 instead of 0x688990c0"
  },
  {
   "id": "F17 43: grain hash depends on pixel, frame and seed",
   "level": "L1",
   "mutant": "omit the step that mixes the frame index (three hash steps in place of four): the hash of (0, 0, frame 1, seed 0) becomes 0x944fb554 instead of 0x13f967eb, and the hash of frame 0 becomes the same 0x944fb554 instead of 0x41f39e5e"
  },
  {
   "id": "F17 43: grain-unseeded ignores the seed",
   "level": "L1",
   "mutant": "ignore the corruption mask in postGrainHash: the hash of (640, 360, 30, seed 7) with POST_CORRUPT_GRAIN_UNSEEDED stays 0xc3fa47e1 instead of 0xa78f17df"
  },
  {
   "id": "F17 43: grain value spans minus one to just below plus one",
   "level": "L1",
   "mutant": "divide by 16777216 in place of 8388608: postGrainValue(0xffffffff) becomes -5.960464477539063e-08 instead of 0.9999998807907104"
  },
  {
   "id": "F17 43: grain amplitude follows L(1 - r sqrt L) and holds its white value above white",
   "level": "L1",
   "mutant": "drop the clamp of the luminance at 1: the amplitude at display luminance 2 and strength 1 becomes -0.2627416997969525 instead of 0.19999999999999996 (and dropping the factor (1 - r sqrt t) gives 1 instead of 0.19999999999999996 at luminance 1)"
  },
  {
   "id": "F17 43: grain is added to the three channels and clamped to the headroom",
   "level": "L1",
   "mutant": "clamp to 1 in place of headroom: the red result for (1, 0.2, 0.2), grain 1, strength 1, headroom 2 becomes 1 instead of 1.189971831426535"
  },
  {
   "id": "F17 43: lens corruption names map to their bits",
   "level": "L1",
   "mutant": "return POST_CORRUPT_CA_SWAP for the name vignette-cos2: postLensCorruptMask(\"vignette-cos2\") is 1 instead of 2"
  },
  {
   "id": "f17_43_msl_lens_effects_math",
   "level": "L0",
   "mutant": "move postLensCorruptMask out of the C++-only guard: the Metal compiler stops at the undeclared identifier std"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
One header, compiled as C++ and as MSL, holds every formula of chromatic aberration, vignette and grain with its units and the
three deliberate errors that the device gates use as negative controls.

## Contracts
- Decision D12 (as amended 2026-12-13 and 2026-12-17): chromatic aberration samples red and blue at radially scaled
  coordinates about the image centre, green unscaled; the vignette is `cos⁴` of the off-axis angle, blended by a strength;
  grain is additive after the tone curve with an amplitude that is a function of display luminance and a hash of pixel,
  frame index and seed. The amendment of 2026-12-17 (research `colour-pipeline.md` C26, C27, C29, C33) fixes the two
  constants this ticket writes:
  - grain amplitude `L · (1 − r · sqrt(L))` of the display luminance `L`, with the response `POST_GRAIN_RESPONSE` = 0.8,
    the default of [R134] (`FilmGrain.cs` line 93; the formula is `FinalPass.shader` lines 156–172, C26, C27): peak
    `25/108` ≈ 0.2315 at `L = 25/36` and 0.2 at reference white, at strength 1. The parabola and the constant
    `POST_GRAIN_MAX_AMPLITUDE` = 0.25 of the 2026-12-13 draft have no source (C29) and are removed;
  - `POST_CA_MAX_SCALE` = 0.01, the radial scale difference of red and of blue at strength 1: a **declared look parameter**
    (C33: no source gives a value; the linear radial model is the c1 term of [R137] Eq. 2, the cubic and tangential terms
    are out of scope).
  Two choices of this ticket on top of [R134], declared design choices: the luminance is clamped to [0, 1] before the
  formula, so a pixel at or above reference white receives the amplitude of white, `0.2 · strength` ([R134] lets
  `1 − r·sqrt(L)` fall below 0 above `L = 1/r²` = 1.5625, `python3 -c "print(1/0.64, 25/36, 25/108)"` →
  `1.5625 0.6944444444444444 0.23148148148148148`); and one amplitude, from the luminance, is added to the three
  channels (monochrome grain), where [R134] multiplies the grain by each channel (`outColor.xyz += outColor.xyz * grain *
  …`): the two agree on a grey pixel.
- The three corruption names of this ticket, `ca-swap`, `vignette-cos2` and `grain-unseeded`, are members of the closed
  list of `--debug-post-corrupt` that ticket 03a freezes (conventions rule R3).
- Decision D13: the explicit passes (ticket 45), the display fragment (ticket 46) and the fused kernel call these functions.
- Rule R9: this ticket is the first to compile the header as MSL. It owns the probe
  `tests/f17/msl/43_lens_effects_math.metal`, registered as ctest `f17_43_msl_lens_effects_math`; the probe includes the
  header BEFORE `using namespace metal;`, the position ticket 46 uses in `shaders/post.metal` and ticket 45 in its shader
  (ticket 05: a shared header is compiled before the `using` line, which is why the prelude macros are spelled
  `metal::…`).
- File `src/renderer/post/lens_effects_math.h`: header-only; includes `renderer/gpu_types.h` (`u32`,
  `PHOSPHOR_GPU_CONSTANT`), `renderer/post/post_prelude.h` and `renderer/post/post_common_math.h` (`postLuminance`);
  everything inside `namespace phosphor`; functions are `POST_FN`; only `POST_MAX(a, b)`, `POST_MIN(a, b)` and
  `POST_SQRT(x)` (function 8) from the prelude (never `POST_CLAMP`: ticket 05 does not state its argument order). A vector result is built by declaring a
  local and assigning its members. The "C++ only" part is inside `#ifndef __METAL_VERSION__` and may include `<string_view>`.
  All `u32` arithmetic wraps modulo 2³² in both languages.
- Every operator at strength 0 is the identity by absence: the pass is not in the graph (ticket 44) and the grain branch is
  not taken (ticket 46). No function here is required to return its input bit for bit at strength 0.

Constants:

```
PHOSPHOR_GPU_CONSTANT float POST_CA_MAX_SCALE           = 0.01f;    // declared look parameter: red/blue magnification difference at strength 1
PHOSPHOR_GPU_CONSTANT float POST_GRAIN_RESPONSE         = 0.8f;     // [R134] FilmGrain.cs response default: amplitude L * (1 - 0.8 * sqrt(L))
PHOSPHOR_GPU_CONSTANT u32   POST_CORRUPT_CA_SWAP        = 1u << 0;  // --debug-post-corrupt ca-swap
PHOSPHOR_GPU_CONSTANT u32   POST_CORRUPT_VIGNETTE_COS2  = 1u << 1;  // --debug-post-corrupt vignette-cos2
PHOSPHOR_GPU_CONSTANT u32   POST_CORRUPT_GRAIN_UNSEEDED = 1u << 2;  // --debug-post-corrupt grain-unseeded
```

Bits 3 and 4 of the same mask belong to ticket 42.

Units: `pixelCentre` is the centre of an output pixel in output pixels, (x + 0.5, y + 0.5), origin top-left, +Y down; `size`
= (output width, output height) in pixels; `strength` in [0, 1] (`LensEffectSettings`, ticket 04); `tanHalfFovY` =
`tan(fovY / 2)` of the vertical field of view, dimensionless (`GPUDisplayOpsParams::tanHalfFovY`); `aspect` = output width /
output height (`GPUDisplayOpsParams::aspect`); `displayLuminance` is the luminance of the tone-mapped, display-linear colour,
where 1 is SDR reference white and the EDR range extends to `headroom`.

**Chromatic aberration.**
1. `float postChromaticScale(u32 channel, float strength, u32 corrupt)` with `channel` 0 red, 1 green, 2 blue:
   `k = POST_CA_MAX_SCALE * strength`; when `(corrupt & POST_CORRUPT_CA_SWAP) != 0u` then `k = -k`; return `1.0f + k` for
   channel 0, `1.0f` for channel 1, `1.0f - k` for channel 2.
2. `post_f2 postChromaticCoord(post_f2 pixelCentre, post_f2 size, float scale)` =
   `size * 0.5f + (pixelCentre - size * 0.5f) * scale`, in pixels of the input image.
   The red value of output pixel p is the input's red sampled with a linear filter and clamp-to-edge addressing at the
   normalised coordinate `postChromaticCoord(p, size, postChromaticScale(0, …)) / size`; blue the same with channel 2; green
   and alpha are the unfiltered texel of p (three taps: two filtered samples and one read).
   At strength 1 the red sample of pixel centre (0.5, 0.5) of a 1920×1080 image is displaced by 11.007726831639673 pixels.

**Vignette.**
3. `float postVignetteCos4(post_f2 pixelCentre, post_f2 size, float tanHalfFovY, float aspect, u32 corrupt)`:
   `nx = (2.0f * pixelCentre.x / size.x - 1.0f) * aspect * tanHalfFovY`,
   `ny = (2.0f * pixelCentre.y / size.y - 1.0f) * tanHalfFovY` (the two components of the tangent of the off-axis angle θ of
   the view ray through the pixel), `t2 = nx * nx + ny * ny` (= tan²θ), `c2 = 1.0f / (1.0f + t2)` (= cos²θ); return `c2 * c2`
   (= cos⁴θ), or `c2` when `(corrupt & POST_CORRUPT_VIGNETTE_COS2) != 0u`.
4. `float postVignetteFactor(float cos4, float strength)` = `1.0f - strength * (1.0f - cos4)`. The pass multiplies red, green
   and blue by the factor and copies alpha.

**Grain.**
5. `u32 postHash32(u32 x)`: `x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;`
6. `u32 postGrainHash(u32 px, u32 py, u32 frame, u32 seed, u32 corrupt)`: `s = (corrupt & POST_CORRUPT_GRAIN_UNSEEDED) != 0u
   ? 0u : seed`; `h = postHash32(s + 0x9e3779b9u); h = postHash32(h ^ frame); h = postHash32(h ^ py); h = postHash32(h ^ px);
   return h;` — `px`, `py` the integer index of the output pixel, `frame` the frame index
   (`GPUPostParams::grainFrame`, ticket 46), `seed` = `LensEffectSettings::grainSeed` (carried by
   `GPUPostParams::grainSeed`, ticket 46). Grain has one home, the block `post_fs` reads: `GPUDisplayOpsParams` carries no
   grain field and no frame index (conventions rule R2).
7. `float postGrainValue(u32 hash)` = `float(hash >> 8) * (1.0f / 8388608.0f) - 1.0f`: a value in [−1, 1 − 2⁻²³], exact in
   single precision (a 24-bit integer, a power-of-two scale, one exact subtraction), so C++ and MSL agree bit for bit.
8. `float postGrainAmplitude(float displayLuminance, float strength)`: `t = POST_MIN(POST_MAX(displayLuminance, 0.0f), 1.0f)`;
   return `strength * t * (1.0f - POST_GRAIN_RESPONSE * POST_SQRT(t))`. It is 0 at black, largest at `t = 25/36` (where it
   is `strength * 25/108` ≈ `0.2315 · strength`), `0.2 · strength` at reference white **and everywhere above it**: in EDR
   the amplitude is defined against reference white, not against the headroom, so a pixel whose display luminance is below
   1 receives the same grain in SDR and in EDR and a highlight in the extended range receives the grain of white. Because
   `strength <= 1` and `1 − 0.8·sqrt(t) <= 1`, the amplitude never exceeds `t`: on a grey pixel the sum never falls below 0,
   so the dark half of the image keeps the zero mean of the grain. Near white the sum can exceed 1 and is clamped to the
   headroom (item 9): in SDR (headroom 1) a grey pixel keeps the zero mean up to `t` ≈ 0.7706 at strength 1 and ≈ 0.8909
   at strength 0.5 (the roots of `t + s · t · (1 − 0.8 · sqrt(t)) = 1`, computed below). The slope of the curve is finite
   at black (1 · strength), so the amplitude can be predicted from an 8-bit capture (gate LNS-3).
9. `post_f3 postGrainApply(post_f3 display, float grain, float strength, float headroom)`:
   `a = postGrainAmplitude(postLuminance(display), strength)`; each component `c` becomes
   `POST_MIN(POST_MAX(c + grain * a, 0.0f), headroom)` (the same `grain` on the three channels: monochrome grain).
   `headroom` is `GPUPostParams::headroom` (1 in SDR).
10. C++ only: `inline u32 postLensCorruptMask(std::string_view name)`: `POST_CORRUPT_CA_SWAP` for `"ca-swap"`,
    `POST_CORRUPT_VIGNETTE_COS2` for `"vignette-cos2"`, `POST_CORRUPT_GRAIN_UNSEEDED` for `"grain-unseeded"`, 0 otherwise.

Reference values (float64). The tests compare `float` results with `doctest::Approx(expected).epsilon(1e-5)`; hash words and
the five grain values of item 7 are compared with `==`; an expected 0 or 1 is compared with `==`.

- Chromatic scales and coordinates for a 1920×1080 image at strength 0.5, computed by
  `python3 -c "import math; print(1+0.01*0.5, 1-0.01*0.5, 1+0.1*0.5, math.hypot(960-0.5,540-0.5)*0.01)"` →
  `1.005 0.995 1.05 11.007726831639673` and
  `python3 -c "c=(960.0,540.0); f=lambda p,s:(c[0]+(p[0]-c[0])*s, c[1]+(p[1]-c[1])*s); print(f((480.5,270.5),1.005), f((480.5,270.5),0.995), f((1919.5,539.5),1.005), (480.5*1.005,270.5*1.005))"`
  → red of (480.5, 270.5) `(478.1025, 269.1525)`, blue `(482.8975, 271.8475)`, red of (1919.5, 539.5) `(1924.2975, 539.4975)`,
  origin mutant `(482.9025, 271.8525)` (printed with float64 tails such as 478.1025000000001).
- Vignette for 1920×1080 and a vertical field of view of 60°, computed by
  `python3 -c "import math; t=math.tan(math.radians(30)); a=1920/1080; f=lambda x,y,a=a:1/(1+((2*x/1920-1)*a*t)**2+((2*y/1080-1)*t)**2); print(t, a); print([f(x,y)**2 for x,y in ((960,540),(0.5,0.5),(1919.5,539.5),(959.5,0.5))]); print(f(0.5,0.5), f(0.5,0.5,1.0)**2, 1-0.5*(1-f(0.5,0.5)**2))"`:
  `tanHalfFovY` = `0.5773502691896256`, `aspect` = `1.7777777777777777`; cos⁴ at (960, 540), (0.5, 0.5), (1919.5, 539.5),
  (959.5, 0.5) = `1.0, 0.17578449371778426, 0.23739715714746773, 0.5630207123233506`; with `vignette-cos2` at (0.5, 0.5)
  `0.41926661412254645`; without `aspect` `0.36041686583405197`; factor at (0.5, 0.5) and strength 0.5
  `0.5878922468588921`; factor mutant `0.9121077531411079` (`python3 -c "print(1-0.5*0.17578449371778426)"`). By the formula
  the factor is 1 at strength 0 and equals cos⁴ at strength 1.
- Hash, grain hash and grain value, computed by
  `python3 -c "M=0xffffffff; h=lambda x,s=15:(lambda a:(lambda b:(lambda c:c^(c>>16))((b^(b>>s))*0x846ca68b&M))((a^(a>>16))*0x7feb352d&M))(x&M); g=lambda px,py,fr,seed:h(h(h(h((seed+0x9e3779b9)&M)^fr)^py)^px); v=lambda w:(w>>8)/8388608.0-1.0; print([hex(h(x)) for x in (0,1,2)], hex(h(1,16))); print([hex(g(*a)) for a in ((0,0,0,0),(1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1),(640,360,30,7),(640,360,30,0))]); print([repr(v(w)) for w in (0x41f39e5e,0xc3fa47e1,0,0x80000000,0xffffffff)], repr((0xffffffff>>8)/16777216.0-1.0))"`:
  `postHash32` of 0, 1, 2 = `0x0, 0x688990c0, 0xd1132181` (shift mutant of 1: `0xaac55747`); `postGrainHash(px, py, frame,
  seed, 0)` for (0,0,0,0), (1,0,0,0), (0,1,0,0), (0,0,1,0), (0,0,0,1), (640,360,30,7), (640,360,30,0) =
  `0x41f39e5e, 0x2b4b55bb, 0xb0ef959b, 0x13f967eb, 0xd3ec364e, 0xc3fa47e1, 0xa78f17df` (the last is also the value of
  (640,360,30,7) with `grain-unseeded`); `postGrainValue` of 0x41f39e5e, 0xc3fa47e1, 0, 0x80000000, 0xffffffff =
  `-0.484752893447876, 0.5310753583908081, -1.0, 0.0, 0.9999998807907104`; divisor mutant `-5.960464477539063e-08`.
  The mutant of the frame case (the step `h = postHash32(h ^ frame)` left out, so three hash steps in place of four),
  computed by
  `python3 -I -c "M=0xffffffff; h=lambda x:(lambda a:(lambda b:(lambda c:c^(c>>16))((b^(b>>15))*0x846ca68b&M))((a^(a>>16))*0x7feb352d&M))(x&M); print(hex(h(h(h(0x9e3779b9)^0)^0)), hex(h(h(h(h(0x9e3779b9)^0)^0)^0)))"`
  → `0x944fb554 0x41f39e5e`: without the step both frames give `0x944fb554`; `0x41f39e5e` is the correct value of
  frame 0 (a different mutant, "pass 0 in place of the frame index", would give `0x41f39e5e` for frame 1; the case catches
  both, because it checks the two literals `0x41f39e5e` for frame 0 and `0x13f967eb` for frame 1).
- Amplitude and application, computed on 2026-12-18 by
  `python3 -I -c "import math; R=0.8; amp=lambda Y,s:(lambda t:s*t*(1.0-R*math.sqrt(t)))(min(max(Y,0.0),1.0)); lum=lambda c:0.2126*c[0]+0.7152*c[1]+0.0722*c[2]; ap=lambda c,g,s,H:tuple(min(max(x+g*amp(lum(c),s),0.0),H) for x in c); print([amp(Y,1.0) for Y in (0.0,0.18,0.25,0.5,0.75,1.0,2.0)], amp(0.18,0.5), amp(25/36,1.0)); print(ap((0.18,0.18,0.18),0.5,1.0,1.0), ap((1.0,0.0,0.0),-1.0,1.0,1.0), ap((1.0,0.2,0.2),1.0,1.0,1.0), ap((1.0,0.2,0.2),1.0,1.0,2.0)); print(2.0*(1.0-R*math.sqrt(2.0)), 1.0*1.0)"`:
  amplitude at strength 1 for display luminance 0, 0.18, 0.25, 0.5, 0.75, 1, 2 =
  `0.0, 0.11890597410548229, 0.15, 0.21715728752538094, 0.2303847577293368, 0.19999999999999996, 0.19999999999999996`; at
  0.18 and strength 0.5 `0.059452987052741144`; the peak at 25/36 `0.23148148148148143`; `postGrainApply` of (0.18, 0.18,
  0.18), grain 0.5, strength 1, headroom 1 = `0.23945298705274115` on each channel; of (1, 0, 0), grain −1 =
  `(0.8658214516611367, 0.0, 0.0)` (green and blue clamp at 0); of (1, 0.2, 0.2), grain 1, headroom 1 =
  `(1.0, 0.389971831426535, 0.389971831426535)`; the same with headroom 2 =
  `(1.189971831426535, 0.389971831426535, 0.389971831426535)`. Mutants (last line): without the clamp of the luminance the
  amplitude at 2 is `-0.2627416997969525`; without the factor `(1 − r·sqrt t)` it is `1.0` at luminance 1.
- The two luminances up to which a grey pixel's sum stays at or below 1, by bisection:
  `python3 -I -c "exec('import math\ndef solve(s):\n lo,hi=0.0,1.0\n for _ in range(200):\n  m=(lo+hi)/2\n  if m+s*m*(1-0.8*math.sqrt(m))>1: hi=m\n  else: lo=m\n return lo\nprint(solve(1.0), solve(0.5))')"`
  → `0.7705680191436596 0.8909099521418925` (strength 1 and 0.5; prose only, no test compares them).

## Steps
### Step 1 — Literals against the reference, stubs and tests
- **Do:** Run `{NPY} tools/f17_reference_lens.py literals` and compare every reference value of Contracts that has a key in
  its JSON output with the `[inputs, value]` pair of the same inputs under that key (keys `ca_scale`, `ca_coord`,
  `vignette_cos4`, `vignette_factor`, `hash32`, `grain_hash`, `grain_value`, `grain_amplitude`, `grain_apply`; ticket 40b,
  "Command line"). The values without such a pair are not compared: the red coordinate of (1919.5, 539.5), the
  displacement `11.007726831639673`, the `grain-unseeded` hash of (640, 360, 30, 7), `postGrainAmplitude(0.18, 0.5)`, the
  peak `0.23148148148148143`, `postGrainApply` of (1, 0.2, 0.2) at headroom 1, the two bisection roots, and the mutant
  values of the JSON block and of Contracts (`1.05`, the origin mutant, the no-aspect value, the factor mutant,
  `0xaac55747`, `0x944fb554`, the divisor mutant, `-0.2627416997969525` and `1.0` without the factor). Then write `src/renderer/post/lens_effects_math.h` with
  the five constants and every function of Contracts as a stub: a `float` function returns `0.0f`, a `u32` function returns
  `0u`, a `post_f2` or `post_f3` function returns a local whose members are all assigned `0.0f`. Write `tests/f17/43.cmake`
  (in this step one line: `f17_add_doctest(43 test_lens_effects_math.cpp)`) and `tests/f17/test_lens_effects_math.cpp` with the thirteen
  doctest cases of the JSON block (every `id` that starts with `F17 43:`), named exactly as their `id`, each expected value typed as a literal from Contracts. The vignette
  case declares a `GPUDisplayOpsParams p{}` (include `renderer/post/post_chain_layout.h`), sets
  `p.tanHalfFovY = 0.5773502691896256f` and `p.aspect = 1920.0f / 1080.0f`, and passes these two fields. The grain cases
  pass literals for the frame and the seed. Three cases must hold a check that a zero stub fails: the hash case checks
  `postHash32(1u) == 0x688990c0u`; the grain-value case checks `postGrainValue(0xffffffffu) == 0.9999998807907104f`; the
  amplitude case checks the zero at black, the value `0.21715728752538094` at display luminance 0.5 and strength 1, and the
  values `0.19999999999999996` at luminance 1 and at luminance 2 (the white value held above white).
- **Red:** the writer build succeeds and `{TESTS} -tc="F17 43:*"` reports `test cases: 13 | 0 passed | 13 failed` (the first
  case reports `postChromaticScale(0u, 0.5f, 0u)` == 0 where 1.005 is expected).
- **Green:** every compared literal agrees with the reference output to 12 significant digits and every compared hash word
  exactly; the cases
  turn green in steps 2 and 3.
- **Stop if:** a compared literal of Contracts differs from the value of its pair (report both values and the key, write no
  code); or
  `GPUDisplayOpsParams` has no field `tanHalfFovY` or `aspect`; or the red run reports fewer than 13 failed cases (a case
  passes against the stubs: report its name).

### Step 2 — Chromatic aberration and vignette
- **Do:** Replace the stubs of functions 1 to 4 of Contracts.
- **Green:** `{TESTS} -tc="F17 43:*"` reports `test cases: 13 | 6 passed | 7 failed` (the seven grain and name cases still
  fail against their stubs).
- **Stop if:** the prelude of ticket 05 lacks `POST_MAX` or `POST_MIN`, or `post_f2` lacks the operators
  `+`, `-`, `*` with a `post_f2` and with a `float` that item 2 needs.

### Step 3 — Grain and names
- **Do:** Replace the stubs of functions 5 to 10.
- **Green:** `{TESTS} -tc="F17 43:*"` reports `test cases: 13 | 13 passed | 0 failed`.
- **Stop if:** a hash word differs from its literal although the five lines of item 5 are typed as written (unsigned
  arithmetic is not wrapping at 32 bits in the build: report the compiler and the word); or the prelude of ticket 05 lacks
  `POST_SQRT` (function 8 needs it).

### Step 4 — The same text as MSL
- **Do:** Check that the header uses no C++-only construct outside the `#ifndef __METAL_VERSION__` part: no `std::`, no
  references, no `auto`, no brace initialisation of vectors, casts only as `float(…)` and `u32(…)`, unsigned literals with
  the suffix `u`. Write `tests/f17/msl/43_lens_effects_math.metal` after the pattern of
  `tests/f16/msl/23_opaque_pyramid_math.metal`, starting with the first lines of ticket 05 in this order:
  `#include <metal_stdlib>`, `#include "renderer/post/post_prelude.h"`, `#include "renderer/post/post_common_math.h"`,
  `#include "renderer/post/lens_effects_math.h"`, `using namespace metal;`, `using namespace phosphor;`, then one kernel
  `kernel void test_lens_effects_math(device float *out [[buffer(0)]], constant float4 &in [[buffer(1)]], constant uint4 &bits [[buffer(2)]])`.
  With `float2 p = in.xy;`, `float2 size = in.zw;`, `float3 rgb = in.xyz;`, `u32 corrupt = bits.w;` (inputs read from
  buffers, so that nothing folds away) it calls every MSL-visible function once and the three corruption branches:
  `postChromaticScale(bits.x, in.x, corrupt)`, `postChromaticScale(0u, in.x, POST_CORRUPT_CA_SWAP)`,
  `postChromaticCoord(p, size, in.x)`, `postVignetteCos4(p, size, in.x, in.y, corrupt)`,
  `postVignetteCos4(p, size, in.x, in.y, POST_CORRUPT_VIGNETTE_COS2)`, `postVignetteFactor(in.x, in.y)`,
  `postHash32(bits.x)`, `postGrainHash(bits.x, bits.y, bits.z, bits.w, corrupt)`,
  `postGrainHash(bits.x, bits.y, bits.z, bits.w, POST_CORRUPT_GRAIN_UNSEEDED)`, `postGrainValue(bits.x)`,
  `postGrainAmplitude(in.x, in.y)`, `postGrainApply(rgb, in.x, in.y, in.w)`, and writes the sum of the first components
  of the results (hash words through `float(…)`), plus `POST_CA_MAX_SCALE + POST_GRAIN_RESPONSE`, to `out[0]`.
  Append to `tests/f17/43.cmake` the registration of ctest `f17_43_msl_lens_effects_math` with the helper of ticket 02
  (rule R7): `f17_add_msl(43 lens_effects_math tests/f17/msl/43_lens_effects_math.metal)`; the helper wraps the
  `find_program`, the guard `if(APPLE AND PHOSPHOR_XCRUN)`, the command and the flags of the anchor in `tests/f16/23.cmake`.
- **Green:** `{SYNTAX}` passes and ctest `f17_43_msl_lens_effects_math` passes (a compiler run with `-fsyntax-only`: no
  GPU, no device; the writer runs it, since the macOS build already needs the Metal compiler for the shader library).
- **Stop if:** `{SYNTAX}` reports an error in `lens_effects_math.h`; or the Metal compiler rejects a construct of the
  header that the C++ compiler needs — in particular the wrapping `u32` products of `postHash32`, the conversion
  `float(hash >> 8)` or a `POST_*` macro in front of `using namespace metal;` (report the diagnostic with its line; do not
  fork a function per language, and do not move the include after the `using` line to make it pass).

## Done when
1. `{TESTS} -tc="F17 43:*"` → exit 0, `test cases: 13 | 13 passed | 0 failed` (writer, L1).
2. ctest `f17_43_doctest` passes (writer, L1; the name the generated brief lists).
3. `{SYNTAX}` → exit 0 (writer, L0).
4. ctest `f17_43_msl_lens_effects_math` passes (writer, L0: the header compiled as MSL with warnings as errors).

Nothing in this ticket runs on the device.

## Out of scope
The passes `Post chromatic aberration` and `Post vignette` (tickets 44 and 45). The grain branch of `post_fs` (ticket 46).
The numpy model and the rehearsal of the lens gates (ticket 40b). Lens distortion, coloured or temporally filtered grain, a
vignette shape other than cos⁴: not in F17.

## Cold-read answer key
- Files touched: `src/renderer/post/lens_effects_math.h`, `tests/f17/test_lens_effects_math.cpp`,
  `tests/f17/msl/43_lens_effects_math.metal`, `tests/f17/43.cmake`.
- First red test: `F17 43: chromatic scales are one plus and minus one percent of the strength`; it builds and fails by
  value because the stub of `postChromaticScale` returns 0 where 1.005 is expected (the red run reports 13 failed of 13).
- Command that proves the ticket is written: `{TESTS} -tc="F17 43:*"` reporting `test cases: 13 | 13 passed | 0 failed`,
  then `{SYNTAX}` and ctest `f17_43_msl_lens_effects_math`; the doctest ctest is `f17_43_doctest`.
- Where the two look constants come from: `POST_GRAIN_RESPONSE` = 0.8 is the [R134] default (amplitude
  `L · (1 − 0.8 · sqrt L)`, D12 as amended 2026-12-17); `POST_CA_MAX_SCALE` = 0.01 is a declared look parameter.
- Stops: a literal differs from the reference output; a field of `GPUDisplayOpsParams` is missing; a case passes against
  the stubs; a prelude macro or operator is missing; a hash word differs; `{SYNTAX}` or the Metal compiler rejects the header.
