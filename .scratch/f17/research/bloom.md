# Bloom: primary-source research (P03 step 1)

Scope: the energy-conserving bloom of decision D04/D05 (normalised down and up kernels, mix instead of add, no threshold),
firefly treatments, border handling, level combination, lens dirt, the single-pass downsampler, and the sub-pixel flicker
bound for gate BLM-8.

Legend:
- **Fact**: the source states it at the given location. The quote is verbatim (slide text, code or spec).
- **Derived**: arithmetic on a quoted fact, done for this note (CPU only; the arithmetic is shown).
- **Hypothesis**: unproven. Each one names the P09 spike that would measure it, or says that no spike covers it.

Slide numbers are the numbers printed on the slides; for [R122] they match the slide order in the deck file (v17, 166
slides). Line numbers of [R134] are from Unity-Technologies/Graphics `master` as fetched on 2026-12-17 (no commit pinned).

## 1. Input and composite

- **B1** Fact. [R122] slide 140, "TYPICAL IMPLEMENTATION": "Thresholded color used as input / Downscale input image into
  mipmap chain / Upscales each mip to the original image resolution / Adds mips to original image".
- **B2** Fact. [R122] slide 141: "Non-thresholded color used as input for bloom / As suggested by [Ward1997]" and
  "Scattering in our eyes, like SSS, is not a thresholded phenomenon / Temporally stable". This supports D04's "no threshold".
- **B3** Fact. [R134] `Runtime/PostProcessing/Components/Bloom.cs` line 37: `threshold = new MinFloatParameter(0f, 0f)`,
  so the default is no threshold. Line 43: `intensity = new ClampedFloatParameter(0f, 0f, 1f)`.
- **B4** Fact. [R134] `Shaders/UberPost.compute` line 201:
  `color.xyz = lerp(color.xyz, (color.xyz - thresholdedColor) + (bloom * BloomTint), BloomIntensity);`.
  - Derived: with threshold 0, `thresholdedColor = color` (it is `QuadraticThreshold(color, 0, …)`, line 200), so the
    composite is `lerp(scene, bloom·tint, intensity)`. With tint 1 this is D04's `mix(scene, bloom, strength)`.
  - `HDRenderPipeline.PostProcess.cs` line 5688 maps the user intensity as `Mathf.Pow(2f, intensity) - 1f`.
- **B5** Fact. [R135] ("Bloom in Unreal Engine"): Standard bloom sums Gaussian blurs at 1/2 … 1/32 resolution with a
  per-level Tint and Size, and is described as "not conservative (it can result in an overall brightening of the image)".
  The Convolution method is called the energy-conserving scatter. A threshold of −1 makes all scene colour contribute. The
  paraphrase of the threshold is ours; the quoted fragment is verbatim.
- **B6** Fact. [R122] gives no composite formula (whether bloom is added to or mixed with the scene) in slides 139–166.
  Not stated.

## 2. Down chain: the 13-tap filter, explicit weights

- **B7** Fact. [R122] slide 145 ("1 FETCH"): "Average 4-texel (1 bilinear fetch) / Typical way to create mip chains /
  Creates pulsating artifacts and temporal stability issues".
- **B8** Fact. [R122] slide 146 ("4 FETCHES"): "Average 16-texel (4 bilinear fetches) / Mitigates the issues – but does
  not completely fix them" / "Used in Unreal Engine 4 [Mittring2012]".
- **B9** Fact. [R122] slides 148–153: "Custom hand-crafted 36-texel downsample (13 bilinear fetches) / Created by a weighted
  average of one-pixel shifts of [a 4×4 box] / … / Eliminates the pulsating artifacts and temporal stability issues". The
  slides annotate the weights as `0.5+0.125+0.125+0.125+0.125=1` (also on slide 163). That is one centred 4×4 box with
  weight 0.5 plus four 4×4 boxes shifted diagonally by one texel, each with weight 0.125.
- **B10** Derived from B9: the per-fetch weights. Each fetch is a bilinear fetch at a texel corner, so it averages a 2×2
  block equally. Positions are in source texels relative to the destination pixel centre.

  | fetch position | count | weight each | subtotal |
  |---|---|---|---|
  | (±1, ±1) | 4 | 1/8 | 1/2 |
  | (0, 0) | 1 | 1/8 | 1/8 |
  | (0, ±2), (±2, 0) | 4 | 1/16 | 1/4 |
  | (±2, ±2) | 4 | 1/32 | 1/8 |
  | **sum** | 13 | | **1** |

  Equivalent 6×6 texel kernel, in units of 1/128 (sum 128/128 = 1):
  ```
  1 1 2 2 1 1
  1 5 6 6 5 1
  2 6 8 8 6 2
  2 6 8 8 6 2
  1 5 6 6 5 1
  1 1 2 2 1 1
  ```
  - Each of the four polyphase classes of the 2× decimation (texel parity in x, y) sums to exactly 1/4.
  - So an interior impulse puts total weight 1/4 into the half-resolution image, whose texels cover 4 source texels. The
    image mean, and so the energy, is preserved away from the border.
  - Checked in exact rational arithmetic (python `fractions`) for this note.
  - The fetch positions drawn on the slides are schematic. The positions in this table follow from the "one-pixel shifts
    of a 4×4 box" construction.
- **B11** Fact. [R134] `Shaders/BloomPrefilter.compute`:
  - It cites "Post-Processing in CoD Advanced Warfare" [Jimenez14] and samples 13 bilinear taps at offsets
    (±1,±1), (0,±1), (±1,0), (0,0), (±0.5,±0.5) times `_PostProcessScreenSize.zw` (lines 24–26, 83–97).
  - Lines 100–104 combine them as `PartialAverage(D,E,I,J)*0.5 + 4 × PartialAverage(corner box)*0.125`.
  - Whether `_PostProcessScreenSize` is the source or the destination size, and so whether HDRP's footprint equals the 6×6
    source texels of B10 or half of it, was not resolved. The weight structure is the same as B9.

## 3. Up chain: the 3×3 tent, explicit weights

- **B12** Fact. [R122] slide 155: "Upsampling progressively yields the best results [Kraus2007] [Kawase2011]
  [Mittring2012] / Never bilinearly upsample mip6 to mip0 resolution directly / … / Progressively natural bilinearly
  upsampling is equivalent to bi-quadratic b-spline filtering". [Kraus2007] is cited by [R122] and was not read for this
  note.
- **B13** Fact. [R122] slide 156: "you can also do the sum with previous mip as you upscale [Mittring2012]".
- **B14** Fact. [R122] slide 157: "Progressive upsample (and sum the chain as you upscale) as found in [Mittring2012] / We
  use a 3x3 tent filter / Scaled by a radius parameter / The filter do not map to pixels, has "holes" in it / Repeated
  convolutions converge to a Gaussian [Kraus2007]".
  - The slide image shows the kernel `1/16 · [1 2 1; 2 4 2; 1 2 1]`, which sums to 16/16 = 1.
  - Slide 166 (wrap-up): "9-tap convolution for upsampling (3x3 Bartlett)", "13-tap custom convolution for downsampling",
    "6 R11G11B10 mips".
- **B15** Derived: the tent upsample preserves the mean in the interior.
  - Every tap is a bilinear interpolation of the coarser level, with weights summing to 1.
  - On an infinite grid, every bilinear resampling at a fixed sub-texel offset gives each coarse texel a total weight of 4
    over the fine pixels.
  - The tent is a convex combination (1/16 … 4/16) of such resamplings, so it also gives 4.
  - This holds for any radius scale, as long as no tap leaves the image (see section 5).
- **B16** Fact. [R134] `Shaders/BloomBlur.compute` lines 29–36: a separable 9-tap blur with weights
  `0.2734375, 2×0.21875, 2×0.109375, 2×0.03125, 2×0.00390625`. These are the binomial weights 70, 56, 28, 8, 1 over 256;
  the sum is 256/256 = 1. HDRP blurs each mip with it, then upsamples (B19).

## 4. How the levels are combined (D04 amended: weight 1/L each)

- **B17** Fact. [R122] slides 156–157: the chain is summed as it is upsampled (B13, B14). No per-level weight and no
  normalisation is given on those slides or on slide 166.
  - Derived: a plain progressive sum `up_i = level_i + tent(up_{i+1})` gives the sum of the L levels.
  - Each level preserves the interior mean (B10, B15), so the sum carries L times the impulse energy.
  - The mean (weight 1/L) restores it. 1/L therefore equals [R122]'s equal-weight sum up to a global scale. No source
    states the 1/L normalisation.
- **B18** Fact. [R134] `Shaders/BloomUpsample.compute` line 42: `float3 output = lerp(highRes, lowRes, Scatter);`.
  `HDRenderPipeline.PostProcess.cs` line 4942: `bloomScatterParam = Mathf.Lerp(0.05f, 0.95f, m_Bloom.scatter.value)`.
  `Bloom.cs` line 49: scatter default `0.7`, so s = 0.68.
  - Derived: the effective weight of level i (0 = finest) is `(1−s)·s^i` for i < L−1, and `s^(L−1)` for the coarsest.
    The weights sum to 1: geometric, favouring the fine levels.
  - Derived: a progressive lerp gives equal weights 1/L only with a level-dependent factor `s_i = (L−1−i)/(L−i)`. Then
    `A_i = (level_i + (L−1−i)·A_{i+1})/(L−i)`.
- **B19** Fact. [R134] `HDRenderPipeline.PostProcess.cs` line 4966: the mip count is
  `floor(log2(maxSize) − 2 − (half ? 0 : 1))`, clamped to 1…16.
- **B20** Fact. [R135]: Standard bloom weights each level by its own Tint (and Size, as a % of screen width) and is
  called "not conservative" (B5).
- **B21** Derived, energy: any set of level weights that sums to 1 keeps `mix(scene, bloom, strength)` energy-neutral for
  an interior impulse, because every level preserves the mean. The weights change the shape of the halo, not its energy.
  - Confirmation of D04's 1/L: consistent with [R122] up to scale, and energy-correct.
  - [R134] chooses a geometric distribution and [R135] per-level tints.
  - The choice of shape is free with respect to the energy gate. No source contradicts 1/L on energy grounds.

## 5. Border handling (D05)

- **B22** Fact. [R134] samples with clamp to edge:
  - `BloomPrefilter.compute` line 26: `s_linear_clamp_sampler` with `ClampAndScaleUVForBilinearPostProcessTexture`.
  - `BloomBlur.compute` lines 115–125: the same sampler, and `min(uthreadUL + …, size)` on the integer path.
  - `BloomUpsample.compute` line 36: `s_linear_clamp_sampler`.
  - Separately, guard bands zero the pixels outside the output rectangle: `output *= all(dispatchThreadId.xy <=
    uint2(_TexelSize.xy))` (`BloomUpsample.compute` lines 44–45, `BloomPrefilter.compute` line 108). This zeroes writes,
    not reads.
- **B23** Fact. [R122] (slides 139–166) and [R135] do not state border handling.
- **B24** Fact. [R20] README: "User controlled border handling". The policy is left to the user.
- **B25** Derived: with zero padding (D05), the fraction of the kernel outside the image is lost, so energy is ≤, and a
  flat field darkens within one footprint of the border.
  - With clamp to edge, out-of-image taps re-read the edge texel. A flat field stays flat, but an impulse on the edge
    texel receives more than its share, which is an energy gain. That matches D05's description of the alternative.
  - No primary source found uses zero padding. The one engine source read ([R134]) clamps.

## 6. Fireflies: what each treatment does to the energy

- **B26** Fact. [R122] slide 160: "[Karis2013] proposes reducing the dynamic range before averaging / We apply a similar
  technique for the mip0 to mip1 downsample".
- **B27** Fact. [R136] (Karis blog, secondary: the author's blog): `T(c) = c/(1 + luma/range)`, inverse
  `c/(1 − luma/range)`, and the equivalent weighting `weight = 1/(1 + luma)`; "sum all samples and divide by the summed
  weights". [R19] slide 20: "Weight samples instead based on luminance / … See my blog post: [Karis13]".
- **B28** Derived, full Karis average, energy:
  - Take an impulse of colour c with luminance L in a 4-sample box, the other three samples black.
  - The weighted mean is `c·w/(w + 3)` with `w = 1/(1+L)`, which equals `c/(4 + 3L)`. The linear mean is `c/4`.
  - So the ratio is `4/(4 + 3L)` < 1 for every L > 0, and the output luminance tends to 1/3 as L → ∞.
  - The reversible tone map of [R19] slide 19 / [R136] gives the same `L/(4 + 3L)`: `y = L/(4(1+L))`, then
    `y/(1−y) = L/(4+3L)`.
  - A flat block (four equal samples) is preserved exactly.
  - Verdict: impulse energy is **not** preserved; flat fields are.
- **B29** Fact. [R122] slides 163–164: "Partial Karis Average: apply the Karis average in blocks of 4 samples / Our
  approach" and "In both cases we only apply the Karis average on the mip0 to mip1 downsample". [R134]
  `BloomPrefilter.compute` lines 35–42 and 100–104 implements the same idea: `weight = 1.0 / (Luminance(c) + 1.0)`, and a
  `PartialAverage` per 2×2 group with the B9 group weights.
  - Derived: within each group B28 applies, so impulse energy is **not** preserved. The group weights still sum to 1, so
    flat fields are preserved.
- **B30** Fact. [R122] slide 162: "any non-linear intensity mapping before averaging yields produces pulsating artifacts /
  On small objects that move in steps similar to their size / Subpixel motion would solve this issue
  (multi/supersampling)".
- **B31** Derived: the linear 13-tap kernel without weighting (D04 baseline) preserves interior impulse energy (B10). It
  matches D04's reason for excluding firefly weighting: every firefly treatment above is non-linear and loses impulse
  energy.
- **B32** Hypothesis: on this engine, fireflies reach bloom only after reconstruction (D01), which [R19] slides 17–19
  argues stabilises post input ("No more flickering bloom"). Whether the baseline then needs no firefly weighting is
  measured by gate BLM-8 (tickets 10, 16) and spike-ticket 17. No P09 spike covers it.

## 7. Single-pass downsampler [R20]

- **B33** Fact. [R20] README: "Generates up to 12 MIP levels (maximum source texture size is 4096x4096) per slice.",
  "Single compute dispatch.", "User defined 2x2 reduction function.", "User controlled border handling.", "The global atomic
  counter is automatically reset to 0 by the shader at the end", "Uses optionally subgroup operations / SM6+ wave operations",
  and "Non-Packed: uses fp32" / packed fp16 versions.
- **B34** Derived: SPD's reduction is 2×2 → 1 per level. The 13-tap kernel reads a 6×6 source footprint per output texel
  (B10), which overlaps the neighbouring 2×2 blocks.
  - So a 13-tap chain does not fit SPD's user 2×2 reduction without halo exchange between threadgroups at every level.
  - A box-filter mip chain does fit, but it is the filter that [R122] slide 145 rejects for stability.
- **B35** Hypothesis, S2: the cost ranking of the three ways to build the down chain on Apple GPUs is unknown. The three
  ways are one dispatch per level, one render pass per level, and a single-pass downsampler with halo. Spike S2 measures
  it. No hardware number is stated here.

## 8. Lens dirt (D04 amended)

- **B36** Fact. [R134] `UberPost.compute` lines 202–210: `dirt = SAMPLE(_BloomDirtTexture, uvDistorted * DirtScale +
  DirtOffset).xyz; color.xyz += bloom * dirt * DirtIntensity;`. This is an additive term `bloom · dirt · intensity`,
  matching D04.
- **B37** Fact. [R134] `HDRenderPipeline.PostProcess.cs` lines 5696–5709:
  - `dirtRatio = width/height` of the texture and `screenRatio` of the viewport.
  - If `dirtRatio > screenRatio`: `scale.x = screenRatio/dirtRatio; offset.x = (1 − scale.x)·0.5`; symmetric in y
    otherwise.
  - This is a centred "cover" crop that keeps the texture's aspect ratio; the shader comment calls it "a cover-style scale
    on the dirt texture" (lines 204–206).
  - Line 5699: `dirtIntensity = m_Bloom.dirtIntensity.value * intensity`, so dirt scales with the bloom intensity.
- **B38** Fact. [R135] documents a bloom dirt mask texture but gives no UV mapping or composite formula. Not stated.
- **B39** Verdict on D04's dirt mapping:
  - The additive term `dirt(uv) · bloom · dirtIntensity` is **confirmed** by [R134].
  - The UV mapping is **replaced** in the one source that specifies it: [R134] crops to preserve aspect ratio, while D04
    stretches (`uv = pixel/size`). Stretching distorts a non-matching texture.
  - The sRGB decode of an 8-bit file is not addressed by any source read. It follows the usual treatment of 8-bit colour
    textures, as a convention, not a sourced claim.

## Sub-pixel flicker bound

- **B40** Fact, negative: no primary source read gives a numeric bound on the acceptable relative peak-to-peak modulation
  of a small highlight under sub-pixel motion. All the statements found are qualitative:
  - [R122] slide 145: "Creates pulsating artifacts and temporal stability issues".
  - [R122] slide 148: "Eliminates the pulsating artifacts and temporal stability issues".
  - [R122] slide 162: "pulsating artifacts / On small objects that move in steps similar to their size".
  - [R19] slide 17: "All post filters flicker".
  - [R19] slide 19: "No more flickering bloom".
  - [R19] slide 23: "Box filter is not stable under motion".
- **B41** Consequence for gate BLM-8 (tickets 10, 16): the threshold cannot be taken from the literature. It must come
  from the rehearsal of ticket 10, by measuring the modulation of the declared filter against the known-bad 1-fetch box
  chain of [R122] slide 145 as the negative control. That threshold is a project choice and must be labelled as such. No
  P09 spike covers it.

## Contradictions with decisions.md

1. **D04 levels (1/L):** not contradicted on energy grounds; it is consistent with [R122]'s equal sum up to scale (B17,
   B21). [R134] uses geometric weights (B18) and [R135] per-level tints (B20). No source uses exactly 1/L.
2. **D04 dirt UV:** [R134] crops to keep the aspect ratio (B37); D04 stretches. The additive term matches (B36).
3. **D05 zero padding:** the only engine source read, [R134], clamps to edge (B22). No source found uses zero padding.
4. **Firefly weighting:** [R122] uses it on mip0→1 (B29); D04 excludes it from the baseline. The sources confirm the
   reason: it loses impulse energy (B28) and can pulse (B30).
