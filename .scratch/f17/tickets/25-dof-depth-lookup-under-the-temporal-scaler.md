```json plan-ticket
{
 "id": "25",
 "title": "Depth under the temporal scaler: the de-jittered render-resolution depth texel of an output pixel, as a shared kernel",
 "epic": "F17.2",
 "kind": "kernel",
 "roadmap": [
  "F17.2"
 ],
 "blocked_by": [
  {
   "id": "02",
   "why": "tests/f17/25.cmake registers the ctest f17_25_doctest through the helper f17_add_doctest that ticket 02 adds"
  },
  {
   "id": "05",
   "why": "the header is written with POST_FN, POST_FLOOR and POST_CLAMP of post_prelude.h, and its mapping is postOutputToRender of post_common_math.h plus the jitter"
  },
  {
   "id": "22",
   "why": "the corruption id DOF_CORRUPT_DEPTH_JITTER that this lookup honours is defined in dof_math.h"
  }
 ],
 "needs": [],
 "decisions": [
  "D01",
  "D06"
 ],
 "lane": "dof",
 "owns": [
  "src/renderer/post/dof_depth_lookup.h",
  "tests/f17/test_dof_depth_lookup.cpp",
  "tests/f17/msl/25_dof_depth_lookup.metal",
  "tests/f17/25.cmake"
 ],
 "anchors": [
  {
   "file": "src/renderer/temporal_layout.h",
   "find": "float jitter[2];",
   "why": "the jitter of the frame: a raster displacement in render pixels, +right and +down; the value this lookup receives"
  },
  {
   "file": "src/renderer/history_registry.cpp",
   "find": "void applyRasterJitter(float *output, const float *projection, float x, float y, u32 width, u32 height) {",
   "why": "how the jitter moves the raster: a scene point at unjittered render coordinate u is drawn at u + jitter"
  },
  {
   "file": "src/renderer/history_registry.cpp",
   "find": "std::array<float, 2> temporalJitter(u32 sample) {",
   "why": "the 16-sample Halton sequence the property test replays"
  },
  {
   "file": "tests/f16/23.cmake",
   "find": "add_test(NAME f16_23_msl_math",
   "why": "the existing ctest that compiles a shared maths header as MSL with -fsyntax-only (no GPU): the form that the helper f17_add_msl of ticket 02 wraps"
  }
 ],
 "tests": [
  {
   "id": "F17 25: de-jittered texel of the literal case",
   "level": "L1",
   "mutant": "subtract the jitter instead of adding it: the x texel of the literal case is 7 instead of 6"
  },
  {
   "id": "F17 25: the pixel centre is mapped, not its corner",
   "level": "L1",
   "mutant": "omit the + 0.5: output pixel 1 at scale 0.75 maps to texel 0 instead of 1"
  },
  {
   "id": "F17 25: the texel is clamped to the render target",
   "level": "L1",
   "mutant": "omit the upper clamp: output pixel 1919 at scale 0.5 with jitter 0.4375 returns 960 instead of 959"
  },
  {
   "id": "F17 25: the corruption ignores the jitter",
   "level": "L1",
   "mutant": "ignore the corrupt argument: the literal case under DOF_CORRUPT_DEPTH_JITTER returns 6 instead of 7"
  },
  {
   "id": "F17 25: a step edge is classified with a smaller mean error when the jitter is applied",
   "level": "L1",
   "mutant": "apply the jitter with the opposite sign: the mean misclassified width at scale 0.75 is 0.7266 px instead of 0.3333"
  },
  {
   "id": "f17_25_msl_math",
   "level": "L0",
   "mutant": "declare dofDepthTexelCoord outside namespace phosphor: the Metal compiler stops with an error that names u32"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
One shared function gives, for an output pixel, the render-resolution depth texel that holds the surface seen through that
pixel in the current jittered frame; the circle-of-confusion pass of ticket 24 reads depth only through it.

## Contracts
- Decision D01 (default implemented): depth of field runs after reconstruction, at output resolution, while depth stays at
  render resolution and is jittered when the temporal scaler is active. **As amended on 2026-12-13 (open item F7): this
  de-jittered lookup is the baseline; what it leaves, a per-frame change of the radius at depth edges, is the declared limit
  A2 below; gate DOF-7 measures accuracy only; spike S5 of ticket P09 measures the flicker.** **As amended on
  2026-12-17 (research P03, `research/depth-of-field.md` keys D26 and D28):** UE4 runs depth of field before temporal AA
  "for exactly 1:1 matching scene color and depth" ([R125] slide 14); F17 keeps the position after reconstruction for
  its own reason (the denoised scaler consumes noisy radiance and sharp guides, so nothing may blur its input, and one
  position serves the three reconstructions), and this lookup is what restores the 1:1 matching of depth and colour
  there. What it leaves is the defect [R19] slide 40 names ("Any non-color values used after temporal AA will jitter
  and alias / Depth!") and that [R134] removes with a temporal stabilisation of the radius (row F10 of the note): limit
  A2, measured by spike S5 against the "before reconstruction" variant. The order of decision D02 (depth of field first,
  before motion blur; amended on 2026-12-17 without change, key D29) does not touch this lookup. Decision D06: the
  radius is computed from that depth.
- Mapping of `conventions.md`: output pixel → render coordinate is `postOutputToRender(outputPixel, renderToOutput) =
  (outputPixel + 0.5) * renderToOutput` (ticket 05), with `renderToOutput = render size / output size`.
- Jitter (first anchor): `GPUTemporalParams::jitter` is the displacement of the raster in render pixels, +right and +down.
  The second anchor adds it to the projection, so a surface whose unjittered render coordinate is `u` is stored in the depth
  texel that contains `u + jitter`. **The sign, read from the source on 2026-12-13** (`applyRasterJitter` in
  `src/renderer/history_registry.cpp`): `output[c*4] += (2x / width) · projection[c*4 + 3]` adds `2x / width` to the
  NDC x of every point, that is `+x` render pixels to the right; `output[c*4 + 1] -= (2y / height) · projection[c*4 + 3]`
  lowers the NDC y (y up), that is `+y` render pixels down. A point whose unjittered render coordinate is `u` is
  therefore drawn at `u + jitter`, and the centre of depth texel `p` holds the scene of the unjittered position
  `p + 0.5 − jitter`. Whatever a comment of another file says (the first version of ticket 07, contract 4, wrote
  `p + 0.5 + jitter`: reported in the note of this lane), this header adds the jitter to the unjittered coordinate
  before it takes the texel, and its fifth test decides: 0.3333 with this sign, 0.7266 with the other. The jitter is zero unless the temporal scaler is the active reconstruction (it is set
  from the third anchor only then: `src/platform/metal/post_processor.cpp` assigns `temporal_.jitter` inside
  `if (temporalReady())`).
- Where the value comes from (conventions rule R1, open item F1): `PostFrameFacts::jitterX, jitterY` (ticket 06) carry
  exactly `GPUTemporalParams::jitter` of the frame, 0 when the frame has no jitter, and ticket 06 copies them into
  `GPUPostChainParams::jitterX, jitterY` (ticket 04). The circle-of-confusion kernel of ticket 24 passes
  `chain.jitterX` with the render width and `chain.jitterY` with the render height. This header takes the value as a
  plain argument and includes neither block.
- Fixtures: the depth a fixture pass writes (ticket 08b) is analytic and not jittered, and in a fixture frame the jitter
  given to the stages is 0 (conventions rule R8; ticket 06 zeroes `chain.jitterX`, `chain.jitterY` when a fixture is
  requested). Every depth-of-field key on a fixture also states `--upscaler native`; no gate of this lane depends on
  the rule.
- Why a nearest texel and not a filtered depth: a circle of confusion computed from a depth interpolated across an edge
  belongs to neither surface.

The definition and the three literal items below are repeated word for word in the appendix of ticket 20 (section G),
whose numpy model is written before this header exists: a change here is a change there.

File `src/renderer/post/dof_depth_lookup.h` (portable, header-only, C++ and MSL, `namespace phosphor` in C++; includes
`renderer/post/post_prelude.h` and `renderer/post/dof_math.h`):

`POST_FN u32 dofDepthTexelCoord(u32 outputCoord, float renderToOutput, float jitterPx, u32 renderExtent, u32 corrupt)`:
`q = (float(outputCoord) + 0.5f) * renderToOutput`; when `corrupt != DOF_CORRUPT_DEPTH_JITTER`: `q += jitterPx`;
`t = POST_FLOOR(q)`; `t = POST_CLAMP(t, 0.0f, float(renderExtent - 1))`; return `u32(t)`. One axis per call (x with the
x jitter and the render width, y with the y jitter and the render height).

Literals (each by the quoted command):
- `python3 -c "import math; X,Y,s,j=10,20,2/3,(-0.25,1/6); q=((X+.5)*s+j[0],(Y+.5)*s+j[1]); print(q, math.floor(q[0]), math.floor(q[1]), math.floor((X+.5)*s), math.floor((X+.5)*s-j[0]))"`
  → output pixel (10, 20), scale 2/3, jitter (−0.25, 1/6) (the second sample of the sequence): q = (6.75, 13.83), texel
  (6, 13); without the jitter the x texel is 7; with the opposite sign it is 7.
- `python3 -c "import math; print(math.floor(1.5*0.75), math.floor(1*0.75), math.floor(1919.5*0.5+0.4375), math.floor(0.5*0.5-0.46875))"`
  → `1 0 960 -1`: pixel 1 at scale 0.75 → texel 1 (0 without the half); pixel 1919 at scale 0.5 with jitter 0.4375 →
  960 before the clamp, 959 after (render extent 960); pixel 0 with jitter −0.46875 → −1 before the clamp, 0 after.
- Property (one dimension, a step edge between two depths, 16 jitters of the sequence, edge positions swept over three
  render pixels in 3000 steps; "misclassified width" = the mean over the 16 frames of the number of output pixels whose
  looked-up texel lies on the other side of the edge than the pixel centre; "flicker width" = the number of output pixels
  whose side changes within the 16 frames):
  ```
  python3 -c "
  import math
  h=lambda i:sum((i>>k&1)/2**(k+1) for k in range(5))-0.5
  J=[h(i) for i in range(1,17)]
  def w(s,d,N=3000):
      m=f=0
      for k in range(N):
          e=10+(k+.5)/N*3
          for X in range(int(30/s)):
              u=(X+.5)*s; c=[(math.floor(u+j*d)+.5-j>=e) for j in J]
              m+=sum(x!=(u>=e) for x in c)/16; f+=(any(c) and not all(c))
      return round(m/N,4),round(f/N,4)
  print(w(.75,1),w(.75,0),w(.75,-1),w(.5,1),w(.5,0),w(1,1),w(1,0))"
  ```
  → `(0.3333, 1.2493) (0.4349, 1.208) (0.7266, 2.5413) (0.5, 1.874) (0.6211, 1.812) (0.2481, 0.906) (0.2481, 0.906)`.
  The argument `d` is 1 for this lookup, 0 for the lookup without jitter, −1 for the wrong sign.

What the numbers say (the reason gate DOF-7 of ticket 29 is an accuracy gate):
- at render scale 1 the lookup changes nothing (the last two pairs are equal);
- when upscaling it lowers the mean misclassified width by 23 % at scale 0.75 (0.4349 → 0.3333) and by 19 % at 0.5
  (0.6211 → 0.5);
- it does **not** lower the flicker width (1.208 → 1.2493 at 0.75): an output pixel near a depth edge still changes side
  from frame to frame. **Declared limit A2**: the radius of pixels within about one render pixel of a depth edge is not
  temporally stable under the temporal scaler. Decision D01 as amended keeps it as a declared limit: a history of the
  radius, or depth of field before reconstruction, become candidates only if spike S5 of ticket P09 shows a visible defect.
  Gate DOF-7 of ticket 29 reports the measured flicker width beside its accuracy value, without a threshold.

## Steps
### Step 1 — Stub and tests
- **Do:** Write `src/renderer/post/dof_depth_lookup.h` with `dofDepthTexelCoord` as a stub that returns 0. Write
  `tests/f17/25.cmake` with the line `f17_add_doctest(25 test_dof_depth_lookup.cpp)` (helper of ticket 02: ctest
  `f17_25_doctest`) and `tests/f17/test_dof_depth_lookup.cpp` with the five cases of the JSON block. The fifth case replays
  the model of Contracts with `dofDepthTexelCoord` as the lookup (scales 0.75 and 0.5, both exact in binary; jitters
  `temporalJitter(i)[0]` for i = 0 … 15 from `renderer/history_registry.h`) and compares the four mean widths 0.3333,
  0.4349 (through `DOF_CORRUPT_DEPTH_JITTER`), 0.5, 0.6211 within 2e-3.
- **Red:** the writer build succeeds and `{TESTS} -tc="F17 25:*"` reports `test cases: 5 | 0 passed | 5 failed` (the stub
  returns texel 0 where 6, 1, 959 and 7 are expected, and the widths of the fifth case are far from the model).
- **Green:** after step 2, `{TESTS} -tc="F17 25:*"` reports `test cases: 5 | 5 passed | 0 failed`.
- **Stop if:** `temporalJitter(1)[0]` is not −0.25 (the sequence changed since this ticket was revised on the tree of
  2026-12-13: report the 16 values).

### Step 2 — The lookup
- **Do:** Replace the stub by `dofDepthTexelCoord` exactly as in Contracts.
- **Green:** `{TESTS} -tc="F17 25:*"` reports `test cases: 5 | 5 passed | 0 failed`.
- **Stop if:** the fifth case is green only with the jitter subtracted (then the sign convention of the first anchor is not
  the one stated here: report the measured widths for both signs).

### Step 3 — The MSL side compiles the same source
- **Do:** Write `tests/f17/msl/25_dof_depth_lookup.metal` (includes `<metal_stdlib>` and the header; one kernel
  `test_dof_depth_lookup` that calls the function once and writes the result to element 0 of a `device uint*` at buffer 0)
  and register it in `tests/f17/25.cmake` with the helper of ticket 02 (rule R7) as ctest `f17_25_msl_math`:
  `f17_add_msl(25 math tests/f17/msl/25_dof_depth_lookup.metal)` — the stem `math`, as tickets 11, 22 and 32 name
  theirs; the helper wraps the command, the flags and the guard of the fourth anchor.
- **Green:** `{SYNTAX}` passes; ctest `f17_25_msl_math` passes (a run of the Metal compiler, no GPU; the writer runs it:
  conventions rule R9).
- **Stop if:** the Metal compiler rejects the `u32(float)` conversion spelled as in C++ (report the diagnostic).

## Done when
ctest `f17_25_doctest` passes (`{TESTS} -tc="F17 25:*"` → `5 passed`, `0 failed`), `{SYNTAX}` → exit 0 (writer, L0 and
L1); ctest `f17_25_msl_math` passes (writer, L0: a compiler run). Nothing in this ticket runs on the GPU. The device evidence is gate
DOF-7 of ticket 29.

## Out of scope
Calling the lookup from the circle-of-confusion kernel with `chain.jitterX`, `chain.jitterY` (ticket 24). Filling the
jitter into the chain block (tickets 04 and 06, rule R1). The device gate with and without the lookup (DOF-7, ticket 29; its
CPU rehearsal is in ticket 20). A history of the radius, or depth of field before reconstruction (limit A2, decision D01 as
amended).

## Cold-read answer key
- Files touched: the four files of `owns`.
- First red test: `F17 25: de-jittered texel of the literal case`; the build succeeds and the stub returns 0 where 6 is
  expected. Red count: 5 failed.
- Sign of the jitter: added to the render coordinate (the raster moved by +jitter).
- Where the jitter comes from: `GPUPostChainParams::jitterX, jitterY` (rule R1), which is `GPUTemporalParams::jitter`.
- What the lookup improves: the mean error of the radius at depth edges when upscaling; what it does not: frame-to-frame
  stability (limit A2, declared by decision D01 as amended).
- Command that proves the ticket is written: `{TESTS} -tc="F17 25:*"` reporting 5 passed, then `{SYNTAX}`.
- Stops: the jitter sequence changed; the property holds only with the opposite sign; the conversion rejected by Metal.
