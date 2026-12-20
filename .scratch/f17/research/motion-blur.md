# Motion blur: primary-source research (P03 step 3)

Scope: reconstruction filters built on tile maximum and neighbour maximum velocity, with their depth and velocity weights;
the constants proposed by ticket 32 (0.05 relative soft depth, 0.5 px minimum); tile size against the maximum radius;
sample counts; shutter conventions; failure cases. Decisions D09 and D10.

Legend: **Fact** (stated at the location, verbatim quote or code), **Derived** (arithmetic on quoted facts, shown),
**Hypothesis** (names the P09 spike that would measure it, or says none does).

Notes on the sources:
- [R123] and [R124] page numbers are those of the PDFs.
- [R122] slide numbers are printed on the slides; slides 62–65 and 74–82 are hidden in the deck file.
- [R134] is Unity HDRP `master` as fetched on 2026-12-17.
- Timings in the sources come from the authors' GPUs and consoles. None is quoted here as a fact about Apple hardware.

## 1. Velocity, half-spread and the shutter

- **M1** Fact. [R123] p. 4: "The half-spread velocity in our equations is limited to the exposure time and clamped to
  maximum k, i.e.,
  `q_X = ½ (X − X′) · (exposure time) · (frame rate)`,
  `V[X] = q_X · max(0.5px, min(‖q_X‖, k)) / (‖q_X‖ + ε)`".
  - A pixel's blur covers X ± V[X], so the interval is centred on the frame.
  - Every pixel has at least a 0.5 px half-spread.
  - The scale `(exposure time)·(frame rate)` is the shutter fraction.
- **M2** Fact. [R124] §5 (p. 7): `V = v · max(min(|v|·E, r), 0.5) / (|v| + e)`, "where e = 10^-5 and the exposure time E
  is in seconds". This is the same clamp, with r the maximum blur radius (M9).
- **M3** Fact. [R134] `Runtime/PostProcessing/Components/MotionBlur.cs`:
  - line 63, `intensity` "Acts as a multiplier for velocities" (default 0);
  - line 69, `maximumVelocity` default 200 px;
  - line 75, `minimumVelocity` "the minimum velocity, in pixels, that a GameObject must have to contribute" (default
    2 px);
  - lines 100–114, camera clamps as a fraction of the screen.
- **M4** Fact, negative: no source read gives 0.5 (a 180° shutter) as a default shutter fraction. [R123] and [R124] leave
  the exposure time as an input, and [R134] defaults its intensity to 0. D10's 0.5 is not settled by a source read.
- **M5** Derived: D09/D10's centred interval matches [R123] (±V around X, from current-minus-previous positions). Both
  extrapolate the per-frame displacement symmetrically, so both assume linear motion within the frame.

## 2. Tile maximum and neighbour maximum; tile size against the radius

- **M6** Fact. [R123] p. 3, Figure 3 and Eqs. 1–2:
  - TileMax over k×k tiles (`w/k × h/k`), then NeighborMax as the vector of largest magnitude over the 3×3 neighbouring
    tiles.
  - "The reconstruction filter (listing 1) has application-specific parameters for maximum motion blur radius k pixels and
    S reconstruction filter sample taps."
- **M7** Fact. [R123] p. 3: "We choose k based on the expected distance from the viewer to objects, velocities of objects,
  and exposure time, with the caveat that large values (e.g., 40 pixels) may adversely affect texture cache performance."
  Same page: "Holding other aspects fixed, we hypothesize that the ratio k/S should be constant as resolution or velocity
  grows".
- **M8** Fact. [R122] slides 40–42: "Calculate maximum velocities in tiles (20x20 pixels)", "Calculate maximum velocity in
  a 3x3 kernel for each tile", "Apply a fullres variable-width blur in the tile velocity direction".
  - Slide 85 (hidden): "Horizontal pass from [width x height] to a [20 x height] buffer / Vertical pass from [20 x height]
    to [20 x 20]".
  - Same slide: velocity and depth packed "to a R11G11B10 buffer", and "we dither the texture coordinates used to access
    the tiles".
- **M9** Fact. [R124] p. 2: "the image is split into square r×r tiles according to a maximum blur radius r in
  image-space".
- **M10** Fact. [R134] `Shaders/MotionBlurTileCommon.hlsl` lines 5–9: `TILE_SIZE 16u` with scattering, otherwise
  `32u`.
- **M11** Derived, tile size: in [R123] and [R124] the tile side equals the maximum **half-spread** (radius). D09 sets the
  tile side to the maximum **whole-vector length**, which is twice the maximum half-spread. That is conservative by 2×,
  exactly as D09's own note says. The sources support the half-size variant that spike S7 measures.

## 3. Reconstruction weights, as formulas

### [R123] McGuire et al. 2012, Listing 1 (p. 4) and Figure 4 (p. 5)

```
v_N = NeighborMax[⌊X/k⌋]
if ‖v_N‖ ≤ ε + 0.5px: return C[X]                      // No blur
weight = 1.0/‖V[X]‖;  sum = C[X]·weight
j = random(−0.5, 0.5)
for i ∈ [0, S), i ≠ (S − 1)/2:
    t = mix(−1.0, 1.0, (i + j + 1.0)/(S + 1.0))
    Y = ⌊X + v_N·t + 0.5px⌋                              // round to nearest
    f = softDepthCompare(Z[X], Z[Y]);  b = softDepthCompare(Z[Y], Z[X])
    α_Y = f·cone(Y, X, V[Y]) + b·cone(X, Y, V[X]) + cylinder(Y, X, V[Y])·cylinder(X, Y, V[X])·2
    weight += α_Y;  sum += α_Y·C[Y]
return sum/weight
cone(X, Y, v)           = clamp(1 − ‖X − Y‖/‖v‖, 0, 1)
cylinder(X, Y, v)       = 1.0 − smoothstep(0.95‖v‖, 1.05‖v‖, ‖X − Y‖)
softDepthCompare(za,zb) = clamp(1 − (za − zb)/SOFT_Z_EXTENT, 0, 1)   // "SOFT Z EXTENT = 1mm to 10cm"
```
- **M12** Fact: quoted above from p. 4 (Listing 1) and p. 5 (Figure 4). Z is camera-space depth (p. 3: "stores
  camera-space depth"). The soft depth extent is **absolute**.

### [R124] Guertin et al. 2014, §4.3, §5 and Appendix A (pp. 6, 7, 10)

- **M13** Fact, centre weight (p. 6): "We instead set this center weight as `w_p = ‖v‖^-1 × N/κ` … We use κ = 40 in all
  of our results … The second term in w_p serves as a pseudo-energy conservation normalization … Lastly, we do not omit
  the mid-point sample".
- **M14** Fact, relative depth comparison (p. 7): "instead of using a hard-coded, scene-dependent depth-transition interval,
  we use the relative depth interval `zCompare[za,zb] = min(max(0, 1 − (za − zb)/min(za, zb)), 1)`".
- **M15** Fact, Appendix A (p. 10):
  - `totalWeight = N/(κ×‖v_c‖)`; `t = mix(−1, 1, (i + j×η + 1)/(N + 1))`.
  - Samples alternate between `v_c` (odd i) and `v_max` (even i).
  - `weight += f·cone(T, 1/‖v_s‖)×w_B; weight += b·cone(T, 1/‖v_c‖)×w_A; weight += cylinder(T, min(‖v_s‖, ‖v_c‖))×max(w_A, w_B)×2`,
    with `w_A = w_c·d` and `w_B = norm(v_s)·d`, the velocity-direction factors.
  - The result is `result/totalWeight`.
  - The early-out compares `‖v_max‖` with 0.5. The comparison operator is lost in the text extraction; by analogy with
    M12 it is ≤.

### [R122] Jimenez 2014, slides 49–64 and 69

- **M16** Fact. Slide 62 (hidden): "Depth compare function returns two weights (background and foreground) that sum one /
  Key for proper gradients":
  ```
  float2 DepthCmp(float centerDepth, float sampleDepth, float depthScale)
  { return saturate(0.5 + float2(depthScale, -depthScale) * (sampleDepth - centerDepth)); }
  float2 SpreadCmp(float offsetLen, float2 spreadLen, float pixelToSampleUnitsScale)
  { return saturate(pixelToSampleUnitsScale * spreadLen – offsetLen + 1.0); }
  ```
  - Slide 63 (hidden): `SampleWeight = dot(DepthCmp(centerDepth, sampleDepth, depthScale), SpreadCmp(offsetLen,
    float2(centerSpreadLen, sampleSpreadLen), pixelToSampleUnitsScale))`.
  - Slide 64 (hidden): "Center tap considered the background / Accumulated weights (sum.w) is the foreground alpha /
    `sum.rgbw *= 1.0 / SAMPLE_COUNT; color.rgb = sum.rgb + (1.0 - sum.w) * centerColor.rgb;`".
  - Slides 49 and 56–60: "Each sample receives a weight depending on its contribution / The total contribution is tracked /
    The average is then renormalized"; the centre receives the weight of the failing samples (slide 60: "7-1=6").
- **M17** Fact. Slide 69, mirrored background reconstruction: `SampleWeight(…, MB_SOFTZ_INCHES)`, swapping the weights of
  the two mirrored taps under `MB_MIRROR_FILTER`. The depth scale is an **absolute** length (inches); its value is not
  printed.

### [R134] Unity HDRP (an implementation of [R122]'s weights)

- **M18** Fact. `Shaders/MotionBlur.compute`:
  - lines 96–99: `DepthCompare = saturate(0.5 + float2(depthScale, -depthScale) * (sampleDepth - centralDepth))`;
  - lines 101–104: `SpreadCompare = saturate(pixelToSampleScale * spreadLength - max(offsetLength - 1.0, 0.0))`;
  - line 122: the weight is `dot(depthWeights, spread)`;
  - lines 177–200, `BlendMotionBlurLayers`, blend the normalised `accumulation.rgb/accumulation.w` (line 196) with
    `lerp(centralColor, top, accumulation.w * invSampleCount)` (lines 197–198) by how much the pixel scatters (line 200);
  - line 49: `MIRROR_WEIGHTS 0 // disabling this: seems to be causing a lot of haloing artifacts on motion blur`.
  - `MotionBlur.cs` line 121: `depthComparisonExtent` default 1.0, range 0–20, "Tweak if unwanted leak of background onto
    foreground or viceversa is detected".

## 4. Ticket 32's proposal checked against the sources

| Ticket 32 item | Source closest to it | Verdict |
|---|---|---|
| `motionBlurCover(d, reach) = clamp(reach − d + 1, 0, 1)` | [R122] slide 62 `SpreadCmp = saturate(scale·spreadLen − offsetLen + 1.0)` | **Same** with scale = 1 (pixels). [R134]'s variant subtracts `max(offset − 1, 0)` |
| weight = `min(closer(s,c)·cover(d, reach_s) + closer(c,s)·cover(d, reach_c), 1)` | [R122] slide 63 `dot((bg, fg), (spread_c, spread_s))`; [R123] cases 1–2 | **Same structure** (sample in front × its own reach + sample behind × centre reach). [R122]'s two depth weights sum to 1, which bounds the weight by 1 with no clamp. [R123]'s `f` and `b` are both 1 at equal depth, as in ticket 32, and add a third "both blurry" term `cylinder·cylinder·2` that ticket 32 omits. No source has the `min(…, 1)` clamp |
| result = `c + Σ(s − c)·w / n` = `(Σ w·s + (n − Σw)·c)/n` | [R122] slide 64 `sum *= 1/SAMPLE_COUNT; color = sum.rgb + (1 − sum.w)·center` | **Identical** (derived: expand). [R123] and [R124] instead divide by the summed weight with a centre weight `1/‖V‖` (×N/κ in [R124]) |
| `MOTION_BLUR_SOFT_DEPTH` = 0.05, relative to the nearer distance | [R124] p. 7: relative interval `min(za, zb)` (= 1.0, 100 %); [R123] absolute 1 mm–10 cm; [R122] absolute inches; [R134] `depthComparisonExtent` 1.0 | **Not supported as a number**. The relative form is [R124]'s, but [R124]'s extent is 20× wider than 5 %. No source uses 0.05 |
| `MOTION_BLUR_MIN_PX` = 0.5 on the **whole** vector length (shorter → zero) | [R123] p. 4: skip when `‖v_N‖ ≤ ε + 0.5px` with v_N a **half-spread**; per-pixel `max(0.5px, …)` on the half-spread; [R124] the same on `v_max` | **Factor 2 off**. 0.5 px on the half-spread equals 1 px on the whole vector. The sources also floor every pixel's half-spread at 0.5 px instead of zeroing it |
| offsets `t = ((i + j)/n·2 − 1)·0.5`, times the neighbour max (span ±v/2, centre included) | [R123] `t = mix(−1, 1, (i + j + 1)/(S + 1))` over ±v_N (v_N = half-spread), middle tap skipped; [R122] slide 81 (hidden): "This pattern is preferred: Center tap (background) is effectively excluded from the blur" | Same span. [R123] and [R122] exclude the centre tap from the loop and count it separately; [R124] keeps it (M13) |
| `MOTION_BLUR_MAX_SAMPLES` 32, `MOTION_BLUR_MAX_TILE` 64 | Section 5 | Bounds only; within the published ranges |

- **M19** Derived, equal depth: with ticket 32's `closer`, a sample at the same depth as the centre gets
  `min(cover_s + cover_c, 1)`. [R122] gives `(cover_s + cover_c)/2`. So ticket 32 weights same-depth neighbours up to 2×
  more than [R122], which is closer to [R123]'s behaviour, where `f = b = 1` at equal depth.

## 5. Sample counts reported

- **M20** Fact. [R123] p. 3: "images in this paper were rendered with k = 20, S = 15 at 1280×720", and "We choose S as an
  odd integer". p. 5: "We find that S = 5 is sufficient for consoles … For desktop graphics with more precise monitors, S =
  15 yields a perceptible increase in image quality".
- **M21** Fact. [R124] p. 7: "We use the same parameter settings for all our scenes: {N, r, τ, κ, η, γ} = {25, 40, 1,
  40, 0.95, 1.5}. All intermediate textures, TileMax, NeighborMax [MHBO12] and TileVariance … are stored in UINT8 format".
- **M22** Fact. [R134] `MotionBlur.cs` line 145: `m_SampleCount = new MinIntParameter(8, 2)` (default 8, minimum 2).
- **M23** Fact, negative: [R122] does not print its production sample count in the motion-blur slides. The illustrations
  on slides 56–60 use 7.

## 6. Failure cases and their fixes

| # | Failure | Source | Mitigation in the source |
|---|---|---|---|
| MF1 | Rotation: a tile is not dominated by one velocity, so the result is under-blurred | [R123] p. 5: "the assumption that each tile is dominated by a single motion vector does not hold. The resulting underblur artifact can be observed in the upper-right gear" | [R124] splits samples between `v_max` and the pixel's own `v_c` and adds direction factors (M15) |
| MF2 | Thin objects disappear or ghost | [R124] p. 6: "Underestimating this center weight causes thin objects to disappear or "ghost" (see Figure 11)" | Centre weight `‖v‖^-1·N/κ`, mid-point sample kept (M13) |
| MF3 | Disocclusion: the background behind a moving foreground is missing | [R123] case 2: "any distant point is a better estimator of background than none at all"; [R122] slide 69 | Mirrored background reconstruction ([R122] slide 69). [R134] disables mirroring for haloing (M18) |
| MF4 | Tile boundaries visible | [R124] p. 2: "artifacts both inside and between tiles"; [R122] slide 85 | Dithered tile lookup ([R122] slide 85; [R124] `sOffset`, Appendix A); bilinear TileVariance ([R124] p. 7) |
| MF5 | Noise from few samples, and sharp lines with non-uniform sampling | [R122] slides 78–81 (hidden); [R123] p. 5 (S against noise) | Per-pixel random and spatial (0.25) + temporal (0.125) dither ([R122] slide 80); centre tap excluded ([R122] slide 81); odd S ([R123]) |
| MF6 | Velocity buffer precision | [R124] p. 7: "We note the importance of properly quantizing and encoding the per-pixel velocity" | Velocity encoding ([R124] §5) |

## 7. Hypotheses for the P09 spikes

- **M24** Hypothesis, S7: the cost of the tile-max / neighbour-max passes on Apple GPUs, and of the half-size tile that M11
  allows. The separable reduction of [R122] slide 85 is one candidate layout. No hardware number is stated here.
- **M25** Hypothesis, S6: [R122] packs velocity and depth into R11G11B10 (slide 85) and [R124] stores its tile buffers as
  UINT8 (p. 7). Whether a packed velocity/depth intermediate is accurate enough here is a question for S6.
- **M26** Hypothesis: the gather cost against the sample count (5 / 8 / 15 / 25 in the sources) is not covered by any P09
  spike. S3 covers depth of field only. Ticket 32's bound of 32 is a loop bound, not a measured choice.

## Contradictions with decisions.md and ticket 32

1. **Ticket 32 / D09 `MOTION_BLUR_MIN_PX` = 0.5 px on the whole vector:** [R123] and [R124] apply 0.5 px to the
   half-spread, so the equivalent is 1 px on the whole vector. They also floor every half-spread at 0.5 px instead of
   zeroing it (M1, M2).
2. **Ticket 32 `MOTION_BLUR_SOFT_DEPTH` = 0.05 (relative):** no source uses 0.05. [R124]'s relative extent is
   `min(za, zb)` (100 %); [R123] and [R122] use absolute lengths (M12, M14, M17).
3. **Ticket 32 weight:** [R122]'s depth weights sum to 1, while ticket 32's `closer` pair does not (M19). [R123] adds a
   both-blurry term that ticket 32 omits. The `min(…, 1)` clamp is in no source. The normalisation by `n` matches [R122]
   exactly.
4. **D09 tile = whole-vector maximum:** the sources set the tile to the radius (half-spread), so D09 is 2× conservative
   (M11). This is consistent with D09's note, not a contradiction of correctness.
5. **D10 shutter 0.5:** no source read sets a default. [R134]'s intensity defaults to 0 (M4).
6. **D02 order DoF → motion blur:** [R124] p. 8 prefers depth of field after motion blur (depth-of-field.md D29).
