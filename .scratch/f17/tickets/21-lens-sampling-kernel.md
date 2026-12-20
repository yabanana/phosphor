```json plan-ticket
{
 "id": "21",
 "title": "Lens sampling: aperture sample i of n and the thin-lens view matrix that keeps the focus plane fixed",
 "epic": "F17.2",
 "kind": "kernel",
 "roadmap": [
  "F17.2"
 ],
 "blocked_by": [
  {
   "id": "02",
   "why": "tests/f17/21.cmake registers the ctest f17_21_doctest through the helper f17_add_doctest that ticket 02 adds"
  },
  {
   "id": "04",
   "why": "the lens quantities this header consumes (focal length, f-number, focus distance) and lensFocalLength are defined by its post_settings.h"
  },
  {
   "id": "05",
   "why": "the type post_f2 comes from its post_prelude.h"
  }
 ],
 "needs": [],
 "decisions": [
  "D06",
  "D15"
 ],
 "lane": "dof",
 "owns": [
  "src/renderer/post/lens_sampling.h",
  "tests/f17/test_lens_sampling.cpp",
  "tests/f17/21.cmake"
 ],
 "anchors": [
  {
   "file": "src/scene/camera.cpp",
   "find": "projection_[3][2] =  nearPlane_;",
   "why": "the reverse-Z infinite projection the tests rebuild (clip w = minus view z, view forward is minus z)"
  }
 ],
 "tests": [
  {
   "id": "F17 21: sample literals of the circular aperture",
   "level": "L1",
   "mutant": "compute u1 as index / count without the + 0.5: sample 0 of 64 becomes (0, 0) instead of (0.088388, 0)"
  },
  {
   "id": "F17 21: a quarter of the circular samples lie inside half the radius",
   "level": "L1",
   "mutant": "drop the square root of u1: 32 of 64 samples have a length below 0.5 instead of 16"
  },
  {
   "id": "F17 21: hexagon samples match their literals and stay inside the hexagon",
   "level": "L1",
   "mutant": "interpolate the angle instead of the two vertices: sample 1 of 64 becomes (-0.112886, -0.103413) instead of (-0.098883, -0.093895)"
  },
  {
   "id": "F17 21: a point on the focus plane projects to the same pixel for every sample",
   "level": "L1",
   "mutant": "omit the shear term (the multiple of the view z row): sample 63 moves the point by (-23.279923, +9.876538) px, i.e. -25.387718 * p with p = (0.916976, -0.389028) (left and down on the image), instead of (0, 0)"
  },
  {
   "id": "F17 21: a point off the focus plane shifts by its circle-of-confusion radius times the sample",
   "level": "L1",
   "mutant": "use focalLength / (2 * fNumber) without the factor focusDistance / (focusDistance - focalLength): the shift of a point at 6 m is 12.405897 px per unit sample instead of 12.693859"
  },
  {
   "id": "F17 21: image +Y of a sample is view -Y of the origin offset",
   "level": "L1",
   "mutant": "return (r * p.x, r * p.y) from lensOriginOffset: sample 7 moves a point at 6 m by -3.856 px vertically instead of +3.856"
  },
  {
   "id": "F17 21: the shift holds for a rotated and translated view",
   "level": "L1",
   "mutant": "read the view by rows (view[2*4+c] and view[3*4+c] in place of view[c*4+2] and view[c*4+3]): sample 63 moves the point by (-13.133756, 5.572014) px instead of (11.639961, -4.938269)"
  },
  {
   "id": "F17 21: a pentagon turned by 10 degrees turns towards image +y",
   "level": "L1",
   "mutant": "use -bladeRotation in V(k): sample 0 of the pentagon at 10 degrees becomes (0.087046, -0.015348) instead of (0.087046, 0.015348)"
  }
 ],
 "gates": [],
 "state": "frozen"
}
```

## Objective
One portable header gives sample `i` of `n` on the camera aperture and the view matrix of that sample, such that a point at
view distance `z` moves on the image by exactly `(signed circle of confusion of z in pixels / 2) × sample`.

## Contracts
- Decision D06 (default implemented): the circle of confusion in pixels of a target of height `H` is
  `coc(z) = cocScalePx · (1 − s / z)` with `cocScalePx = (A · f / (s − f)) · (H / h)`, `A = f / N`; `f` focal length (m),
  `N` f-number, `s` focus distance (m), `h` sensor height (m), `z` view distance (m). The formula and its sign (negative in
  front of the focus plane) are those of [R125] slide 13, `CoC(z) = (1 − P / z) · MaxBgdCoC` with `MaxBgdCoC = A · F /
  (P − F)` (`research/depth-of-field.md` D1, D2); it is a diameter on the sensor (D3), so the shift of a point is half of
  it. The functions `lensFocalLength` and `lensCocScalePx` belong to ticket 04 and are not redefined here.
- Decision D15: the accumulation reference of ticket 09e renders `n` sub-frames, one per sample of this header, and averages
  them in linear HDR. This header is the only definition of the samples and of the per-sample matrix.
- The file `src/renderer/post/lens_sampling.h` is C++ only (no function of it is needed by a shader: the samples are applied
  to the camera on the CPU). It is portable (`phosphor_core`: no Metal or Apple header), header-only, in `namespace phosphor`,
  every function `inline`. It includes `renderer/post/post_prelude.h` (for `post_f2`) and `<cmath>`. Functions are marked
  plain `inline` (not `POST_FN`) and call plain `std::sqrt`, `std::floor`, `std::cos`, `std::sin` on `float` arguments:
  ticket 05's rule "A standard-library FUNCTION is always reached through a `POST_*` macro or spelled `metal::<name>` in a
  shared header, never bare" applies to headers compiled by both languages, and this one is not (the prelude also has no
  `POST_COS`/`POST_SIN`). `std::` is the qualification, so no call is bare.
- Precision: every computation of items 2 to 6 is in `float` (no `double` intermediate), with `pi` written as the `float`
  literal `3.14159265358979323846f`, the angle as `2.0f * pi * u2` (circle) and `bladeRotation + 2.0f * pi * float(k) /
  float(bladeCount)` (vertex `k`), evaluated left to right. A stdlib float32 model of exactly these operations (each result
  rounded to `float` by `struct`) over every sample literal of this ticket, run on 2026-12-20:
  `python3 -I -c "
  import math, struct
  F=lambda v: struct.unpack('f', struct.pack('f', v))[0]
  PI=F(math.pi); TWO_PI=F(2*PI)
  def us(i,n): return F(F(i+0.5)/n), F(((i*2654435769)%2**32>>8))/F(16777216.0)
  def a(i,n,N,rot):
      u1,u2=us(i,n); r=F(math.sqrt(u1))
      if N==0:
          g=F(TWO_PI*u2); return F(r*F(math.cos(g))), F(r*F(math.sin(g)))
      x=F(u2*N); k=math.floor(x); t=F(x-k)
      V=lambda j:(lambda g:(F(math.cos(g)),F(math.sin(g))))(F(rot+F(F(TWO_PI*j)/N)))
      return tuple(F(r*F(F(F(1-t)*V(k)[c])+F(t*V(k+1)[c]))) for c in (0,1))
  def d(i,n,N,rot):
      u=math.sqrt((i+.5)/n); w=((i*2654435769)%2**32>>8)/2**24
      if N==0: return (u*math.cos(2*math.pi*w), u*math.sin(2*math.pi*w))
      x=w*N; k=math.floor(x); t=x-k; V=lambda j:(math.cos(rot+2*math.pi*j/N), math.sin(rot+2*math.pi*j/N))
      return tuple(u*((1-t)*V(k)[c]+t*V(k+1)[c]) for c in (0,1))
  R=F(0.17453292); e=0; e2=0
  for N,rot in ((0,0.0),(6,0.0),(5,R)):
      for i in (0,1,7,63):
          p=a(i,64,N,rot); q=d(i,64,N,math.radians(10) if N==5 else 0.0)
          e=max(e,max(abs(p[c]-round(q[c],6)) for c in (0,1))); e2=max(e2,max(abs(p[c]-q[c]) for c in (0,1)))
  h=max(p[0]*math.cos(math.pi/6+k*math.pi/3)+p[1]*math.sin(math.pi/6+k*math.pi/3) for p in [a(i,256,6,0.0) for i in range(256)] for k in range(6))
  print('%.3g %.3g %.9f %.9f %d' % (e, e2, h, math.cos(math.pi/6)+1e-5, sum(1 for i in range(64) if math.hypot(*a(i,64,0,0.0))<0.5)))"`
  → `5.96e-07 2.05e-07 0.865179240 0.866035404 16`: the float result differs from the six-decimal literals by at most
  5.96e-07 and from the double formula by at most 2.05e-07, inside the 2e-6 tolerance; the largest hexagon edge product
  over the 256 samples of case 3 (0.865179240) stays below its bound (0.866035404); 16 of 64 circular samples are shorter
  than 0.5 (case 2). A `float` libm call may differ from this model by 1 ulp of a result below 1 in magnitude, far less than
  the margin left to 2e-6.
- Domain of `bladeCount`: 0 or 3…16, the rule of ticket 04's validation in `src/renderer/post/post_settings.h`
  (`if (l.bladeCount != 0 && (l.bladeCount < 3 || l.bladeCount > 16)) return fail("lens.bladeCount");`), so a caller
  (ticket 09e) only passes validated values. `lensApertureSample` does not guard other values: every non-zero value takes
  the polygon formula of item 3 unchanged (1 and 2 give a degenerate segment; nothing divides by zero, since 0 is the
  circle). No case calls it with 1, 2 or more than 16.
- Conventions: image coordinates x right, **y down**; view space x right, **y up**, the camera looks along −z; matrices are
  16 floats in column-major order, element (row `r`, column `c`) at index `c * 4 + r` (the layout of `&glmMatrix[0][0]`).

Exact signatures and definitions (`pi` = 3.14159265358979323846):

1. `inline constexpr u32 kLensSequenceMultiplier = 2654435769u;` — `floor(2^32 / golden ratio)`, computed by
   `python3 -c "import math; print(math.floor(2**32/((1+5**0.5)/2)))"` → `2654435769`.
2. `post_f2 lensUnitSquareSample(u32 index, u32 count)`:
   `x = (index + 0.5f) / count`; `y = float((index * kLensSequenceMultiplier) >> 8) / 16777216.0f` (the multiplication wraps
   in 32 bits; the 24-bit result is exact in `float`).
3. `post_f2 lensApertureSample(u32 index, u32 count, u32 bladeCount, float bladeRotation)` — a point of the normalised
   aperture in **image** orientation, of length ≤ 1. With `(u1, u2) = lensUnitSquareSample(index, count)`:
   - `bladeCount == 0` (circle): `angle = 2 pi u2`; result `sqrt(u1) · (cos(angle), sin(angle))`.
   - `bladeCount` = 3…16 (regular polygon inscribed in the unit circle, vertex `k` at
     `V(k) = (cos(bladeRotation + 2 pi k / bladeCount), sin(bladeRotation + 2 pi k / bladeCount))`):
     `x = u2 · bladeCount`, `k = floor(x)`, `t = x − k`; result `sqrt(u1) · ((1 − t) · V(k) + t · V(k + 1))`.
     This is uniform over the polygon's area (uniform over each triangle centre–`V(k)`–`V(k+1)`).
4. `float lensEffectiveApertureRadius(float focalLength, float fNumber, float focusDistance)` =
   `(focalLength / (2 * fNumber)) * focusDistance / (focusDistance - focalLength)` (m). The second factor makes the pixel shift
   equal D06 exactly (the pixel scale of the engine uses `f`, not the image distance).
5. `post_f2 lensOriginOffset(post_f2 apertureSample, float effectiveApertureRadius)` =
   `(effectiveApertureRadius * apertureSample.x, -effectiveApertureRadius * apertureSample.y)`: the offset of the camera origin
   in view space (m).
6. `void lensViewMatrix(float out[16], const float view[16], post_f2 originOffset, float focusDistance)` — for every column
   `c` = 0…3:
   `out[c*4+0] = view[c*4+0] − (originOffset.x / focusDistance) · view[c*4+2] − originOffset.x · view[c*4+3]`;
   `out[c*4+1] = view[c*4+1] − (originOffset.y / focusDistance) · view[c*4+2] − originOffset.y · view[c*4+3]`;
   `out[c*4+2] = view[c*4+2]`; `out[c*4+3] = view[c*4+3]`. `out` may not alias `view`.
   Rows 2 and 3 are unchanged, so the view distance and the depth of every point are the same in every sub-frame.

How ticket 09e uses it for sub-frame `i` of `n` (stated here so that both tickets agree):
`p = lensApertureSample(i, n, bladeCount, bladeRotation)`;
`o = lensOriginOffset(p, lensEffectiveApertureRadius(focalLength, fNumber, focusDistance))`;
`lensViewMatrix(viewLens, view, o, focusDistance)`; the sub-frame renders with `projection · viewLens` in place of
`projection · view` (jitter, if any, is applied afterwards exactly as today).

Resulting image shift (the property the tests check): a point at view distance `z` moves by
`(cocScalePx / 2) · (1 − s / z) · p` pixels, x right and y down; 0 for `z = s`.

Test fixture and literals (all computed, never typed):
- Lens: vertical field of view 20°, `h` = 0.024 m, `N` = 1.4, `s` = 3 m, target 1920 × 1080.
  `python3 -c "import math; h=0.024; f=h/(2*math.tan(math.radians(10))); A=f/1.4; s=3.0; S=A*f/(s-f)*1080/h; print(repr(f), repr(S), repr(S/2), repr(S/2*(1-s/6)))"`
  → `f` = 0.06805538183541252 m, `cocScalePx` = 50.77543649044635, radius at infinity 25.387718245223176 px, radius at 6 m
  12.693859122611588 px.
- `python3 -c "import math; h=0.024; f=h/(2*math.tan(math.radians(10))); N=1.4; s=3.0; rho=f/(2*N)*s/(s-f); ppt=1080/(2*math.tan(math.radians(10))); print(repr(rho), repr(f/(2*N)), repr(ppt*f/(2*N)*(1/s-1/6)))"`
  → effective aperture radius 0.024869665029207844 m; the mutant radius 0.02430549351264733 m; the mutant shift
  12.405897312760167 px.
- Samples, by
  `python3 -c "import math; a=lambda i,n:(math.sqrt((i+.5)/n)*math.cos(2*math.pi*((i*2654435769)%2**32>>8)/2**24), math.sqrt((i+.5)/n)*math.sin(2*math.pi*((i*2654435769)%2**32>>8)/2**24)); print([a(i,64) for i in (0,1,7,63)])"`:
  circle, `count` 64 — sample 0 (0.088388, 0.000000), 1 (−0.112886, −0.103413), 7 (−0.157781, 0.303797),
  63 (0.916976, −0.389028). Hexagon (`bladeCount` 6, `bladeRotation` 0), same indices — (0.088388, 0.000000),
  (−0.098883, −0.093895), (−0.156590, 0.296464), (0.805260, −0.330521); computed with the polygon formula of item 3 by the
  same one-liner with `x=u2*6; k=floor(x); t=x-k` in place of the angle.
- Rotated pentagon (review finding 21-r2 m1: every polygon literal above is at rotation 0, where `+bladeRotation` and
  `−bladeRotation` give the same samples). `bladeCount` 5, `bladeRotation` = `10 · pi / 180` = 0.17453292519943295 rad
  (ticket 03a converts `--lens-blade-rotation 10` so; gate DOF-9 of ticket 29 runs at this rotation), same indices, and
  the mutant with `−bladeRotation`, by
  `python3 -I -c "
  import math
  def a(i,n,N,rot):
      u=math.sqrt((i+.5)/n); x=((i*2654435769)%2**32>>8)/2**24*N; k=math.floor(x); t=x-k
      V=lambda j:(math.cos(rot+2*math.pi*j/N), math.sin(rot+2*math.pi*j/N))
      return tuple(round(u*((1-t)*V(k)[c]+t*V(k+1)[c]),6) for c in (0,1))
  r=math.radians(10); print([a(i,64,5,r) for i in (0,1,7,63)], [a(i,64,5,-r) for i in (0,1,7,63)], [a(i,64,6,0.0) for i in (0,1,7,63)])"`
  → pentagon at 10°: (0.087046, 0.015348), (−0.090277, −0.112384), (−0.176634, 0.219745), (0.817054, −0.163075);
  mutant: (0.087046, −0.015348), (−0.123271, −0.074730), (−0.090824, 0.266905), (0.712004, −0.432690); the third list
  repeats the hexagon literals above (a check of the one-liner). Sample 0 has `u2` = 0 and lies in the direction of
  vertex 0, at +10° in image orientation (y down: below the x axis on screen), so its y component is positive:
  0.088388 · (cos 10°, sin 10°).
- Matrix of sample 63 over the identity view (the non-trivial part of the focus-plane case), by
  `python3 -c "import math; h=0.024; f=h/(2*math.tan(math.radians(10))); rho=f/(2*1.4)*3/(3-f); u=63.5/64; a=2*math.pi*((63*2654435769)%2**32>>8)/2**24; p=(math.sqrt(u)*math.cos(a), math.sqrt(u)*math.sin(a)); print(-rho*p[0], rho*p[1], -rho*p[0]/3)"`
  → `-0.022804880316426513 -0.00967500073921939 -0.007601626772142171`: `out[12]` = −0.022805, `out[13]` = −0.009675,
  `out[8]` = −0.007602 (tolerance 1e-6; index `c * 4 + r`). The shear mutant of case 4 (the JSON block), by
  `python3 -I -c "
  import math
  h=0.024; f=h/(2*math.tan(math.radians(10))); rho=f/(2*1.4)*3/(3-f); g=1/math.tan(math.radians(10))
  a=2*math.pi*((63*2654435769)%2**32>>8)/2**24; p=(math.sqrt(63.5/64)*math.cos(a), math.sqrt(63.5/64)*math.sin(a)); o=(rho*p[0],-rho*p[1])
  P=lambda v:((g*9/16*v[0]/-v[2]*0.5+0.5)*1920,(0.5-g*v[1]/-v[2]*0.5)*1080)
  w=(0.4,-0.3,-3.0); b=P(w); m=P((w[0]-o[0],w[1]-o[1],w[2])); print(m[0]-b[0], m[1]-b[1], -25.387718245223176*p[0], -25.387718245223176*p[1])"`
  → `-23.279922564679282 9.876538043482128 -23.27992256467934 9.876538043482109`: without the shear term the point
  (0.4, −0.3, −3) moves by (−23.279923, +9.876538) px (left and down), which is `−25.387718 · p`.
- Tolerances: samples 2e-6 absolute; pixel positions 5e-3 px (single-precision projection at coordinates near 1000 px).

Projection used by the tests (rebuilt in the test, not taken from the engine): `P[0][0] = g / aspect`, `P[1][1] = g`,
`P[2][3] = −1`, `P[3][2] = nearPlane`, every other element 0, with `g = 1 / tan(fovY / 2)`, `aspect = 1920 / 1080`,
`nearPlane = 0.05` (the anchor shows the engine's own construction), in `float`, `fovY = 20.0f * pi / 180.0f`. The test
file includes `<doctest/doctest.h>`, `<cmath>`, `renderer/post/lens_sampling.h` and `renderer/post/post_settings.h`
(ticket 04, in the tree): the focal length of every case is `f = lensFocalLength(fovY, 0.024f)` and the radius
`lensEffectiveApertureRadius(f, 1.4f, 3.0f)`; the literal `f` above is not typed in the test. Pixel of a clip position: `x = (clip.x / clip.w · 0.5 +
0.5) · 1920`, `y = (0.5 − clip.y / clip.w · 0.5) · 1080`. The view matrix of cases 4, 5 and 6 is the identity.

Case 7 uses a view that is neither symmetric nor free of translation, because with the identity `view[c*4+r]` equals
`view[r*4+c]` and a matrix read by rows would pass every other case (review finding 21 M1; ticket 09e and both scenes of
the lane also use an identity view, so nothing downstream would catch it). The view: all 16 elements 0 except
`view[2] = 1`, `view[5] = 1`, `view[8] = −1`, `view[15] = 1` (a quarter turn about the y axis: view x = −world z, view
y = world y, view z = world x) and the translation `view[12] = 0.3`, `view[13] = −0.1`, `view[14] = 0.25`. The world
point (−6.25, 0.3, −0.2) has the view position (0.5, 0.2, −6), the point of case 5. Literals, by a standard-library
transcription of item 6 and of the projection above, run on 2026-12-13:
`python3 -I -c "import math; h=0.024; f=h/(2*math.tan(math.radians(10))); rho=f/(2*1.4)*3/(3-f); V=[0.0]*16; V[8]=-1; V[5]=1; V[2]=1; V[15]=1; V[12]=0.3; V[13]=-0.1; V[14]=0.25; g=1/math.tan(math.radians(10)); w=(-6.25,0.3,-0.2,1.0); a=2*math.pi*((63*2654435769)%2**32>>8)/2**24; p=(math.sqrt(63.5/64)*math.cos(a), math.sqrt(63.5/64)*math.sin(a)); o=(rho*p[0],-rho*p[1]); L=lambda m: [V[c*4+r]-(o[r]/3*(V[8+c] if m else V[c*4+2])+o[r]*(V[12+c] if m else V[c*4+3]) if r<2 else 0) for c in range(4) for r in range(4)]; P=lambda M: (lambda v: ((g*9/16*v[0]/-v[2]*0.5+0.5)*1920, (0.5-g*v[1]/-v[2]*0.5)*1080))([sum(M[c*4+r]*w[c] for c in range(4)) for r in range(4)]); b=P(V); x=P(L(0)); y=P(L(1)); print(b, (x[0]-b[0], x[1]-b[1]), (y[0]-b[0], y[1]-b[1]), 12.693859122611588*p[0], 12.693859122611588*p[1], [round(L(0)[k],6) for k in (0,1,8,12,13)])"`
→ pinhole pixel (1215.207682, 437.916927); shift of sample 63 (11.639961, −4.938269), which is `12.693859 · p` for
p = (0.916976, −0.389028); the shift with the view read by rows (−13.133756, 5.572014); and the elements `out[0]` =
−0.007602, `out[1]` = −0.003225, `out[8]` = −1, `out[12]` = 0.275295, `out[13]` = −0.110481 (tolerance 1e-6). For sample
7 the shift is (−2.002846, 3.856359).

## Steps
### Step 1 — Stubs and the eight tests
- **Do:** Write `src/renderer/post/lens_sampling.h` with item 1 (the constant) and items 2 to 6 as stubs:
  `lensUnitSquareSample`, `lensApertureSample` and `lensOriginOffset` return `(0, 0)`, `lensEffectiveApertureRadius`
  returns 0, `lensViewMatrix` copies `view` to `out` unchanged. Write `tests/f17/21.cmake` with the line
  `f17_add_doctest(21 test_lens_sampling.cpp)` (helper of ticket 02: ctest `f17_21_doctest`) and
  `tests/f17/test_lens_sampling.cpp` with the eight cases of the JSON block:
  1. the four circular literals;
  2. the count of samples of `count` 64 with length < 0.5 equals 16;
  3. the four hexagon literals and, for all 256 samples of `count` 256, `dot(p, n_k) ≤ cos(pi / 6) + 1e-5` for the six
     outward edge normals `n_k = (cos(pi/6 + k pi/3), sin(pi/6 + k pi/3))`;
  4. focus plane: the matrix of sample 63 over the identity view has `out[12]`, `out[13]`, `out[8]` equal to the three
     literals of Contracts (so the case cannot pass with a matrix that does nothing), and the point (0.4, −0.3, −3)
     projected through `P · lensViewMatrix(...)` lands within 5e-3 px of its pinhole pixel for each of the 64 samples;
  5. shift: the point (0.5, 0.2, −6) lands at its pinhole pixel plus `12.693859 · p` (both components) for samples 0, 1, 7
     and 63. In cases 5, 6 and 7 the EXPECTED shift uses `p` typed as the circular literal of Contracts for that index
     (sample 0 (0.088388, 0.000000), 1 (−0.112886, −0.103413), 7 (−0.157781, 0.303797), 63 (0.916976, −0.389028)) and
     the radius 12.693859122611588 typed from the fixture command; never a call of `lensApertureSample`. Only the ACTUAL
     position calls the header: `lensApertureSample(i, 64, 0, 0.0f)` → `lensOriginOffset` → `lensViewMatrix` → `P ·
     viewLens`. The pinhole pixel is the projection through `P · view` (no header call). (With an expected `p` taken from
     the stub, `p` = (0, 0), the expected shift is 0, the stub matrix copies the view, and the case passes against the
     stubs.);
  6. sign: for sample 7 the vertical shift of that point is +3.856 px (`12.693859 × 0.303797`, tolerance 5e-3);
  7. rotated and translated view (the view, the world point and the literals of Contracts): `out[0]`, `out[1]`, `out[8]`,
     `out[12]`, `out[13]` of sample 63 equal their literals within 1e-6, and the world point lands at its pinhole pixel
     (1215.207682, 437.916927) plus `12.693859 · p` for samples 7 and 63 (tolerance 5e-3 px);
  8. rotated pentagon: `lensApertureSample(i, 64, 5, 0.17453292f)` for i = 0, 1, 7, 63 equals the four pentagon
     literals of Contracts (tolerance 2e-6), and sample 0 has a positive y component (the assertion that names the
     direction: a writer who turns the polygon the other way sees `y = -0.015348` here).
- **Red:** the writer build succeeds and `{TESTS} -tc="F17 21:*"` reports the counts 8 test cases, 0 passed, 8 failed on its
  `[doctest] test cases:` line (here and in every step the numbers are compared, not the spacing: doctest pads each count
  to a common width and appends `| <n> skipped`, n being the cases outside the filter, which is why ticket 02 matches
  `test cases: +0 \|`). Why each case fails against the stubs: cases 1 and 3, the stub gives (0, 0) where (0.088388, 0) is
  expected; case 2, all 64 stub samples have length 0, so the count is 64, not 16; case 4, `out[12]` is 0 (the identity
  copied) where −0.022805 is expected; case 5, the actual pixel is the pinhole pixel (stub matrix) and the expected one is
  shifted by `12.693859 · p` with the literal `p` of sample 0, i.e. by 12.693859 × 0.088388 px horizontally; case 6, the
  vertical shift is 0 where +3.856 is expected; case 7, `lensViewMatrix` copies the view, so `out[0]` is 0 where −0.007602
  is expected; case 8, the stub returns (0, 0) where (0.087046, 0.015348) is expected.
- **Green:** after step 3, `{TESTS} -tc="F17 21:*"` reports the counts 8 test cases, 8 passed, 0 failed.
- **Stop if:** a case passes against the stubs (it asserts nothing the code must compute: rewrite the case, do not lower
  the count; for cases 5 to 7 check first that the expected shift uses the typed literal `p`, not `lensApertureSample`).

### Step 2 — The samples
- **Do:** Replace the stubs of items 2 and 3.
- **Green:** `{TESTS} -tc="F17 21:*"` reports the counts 8 test cases, 4 passed, 4 failed (the first three cases and case 8
  pass; cases 4 to 7 still fail on the stub matrix, case 5 because its expected shift uses the literal `p`).
- **Stop if:** a literal of this ticket differs from the implementation by more than 2e-6 while the formula is implemented as
  written (the ticket's literal is wrong: report both values).

### Step 3 — The thin-lens matrix
- **Do:** Replace the stubs of items 4, 5 and 6.
- **Green:** `{TESTS} -tc="F17 21:*"` reports the counts 8 test cases, 8 passed, 0 failed.
- **Stop if:** the shift case can be made green only by changing the expected radius 12.693859 (then this header disagrees
  with decision D06: report the measured shift).

## Done when
ctest `f17_21_doctest` passes (`{TESTS} -tc="F17 21:*"` → `8 passed`, `0 failed`; writer, L1). The header is not compiled by
the Metal compiler, so `{SYNTAX}` is not affected; nothing runs on the device.

## Out of scope
Rendering and accumulating the sub-frames, the option `--post-reference lens:<n>` (ticket 09e). The gather kernel's ring
samples (ticket 22: a different pattern, for a different purpose). The numpy copy of the pattern (ticket 20). Choosing `n`
(ticket 27, record field `reference_samples`).

## Cold-read answer key
- Files touched: `src/renderer/post/lens_sampling.h`, `tests/f17/test_lens_sampling.cpp`, `tests/f17/21.cmake`.
- First red test: `F17 21: sample literals of the circular aperture`; the build succeeds and the stub returns (0, 0) where
  (0.088388, 0) is expected. Red count: 8 failed (counts, spacing padded by doctest); it holds because cases 5 to 7
  compare against the typed literal `p`, not against `lensApertureSample`.
- Precision and includes: `float` throughout with plain `std::` calls; the test includes `post_settings.h` for
  `lensFocalLength`; `bladeCount` outside 0 and 3…16 is neither guarded nor tested.
- Command that proves the ticket is written: `{TESTS} -tc="F17 21:*"` reporting 8 passed.
- Stops: a case green against the stubs; a literal that the written formula does not reproduce; a shift that differs from
  12.693859 px per unit sample.
