# Depth of field: primary-source research (P03 step 2)

Scope:
- the thin-lens circle of confusion with its sign (D06);
- near and far layers, and gather and scatter-as-gather weights (D07);
- the prefilter mip chain (D07 amended);
- aperture shapes;
- the known failure cases and the techniques that address them;
- the position of depth of field relative to temporal reconstruction (D01).

Legend: **Fact** (stated at the location, verbatim quote), **Derived** (arithmetic on quoted facts, shown),
**Hypothesis** (names the P09 spike that would measure it, or says none does). Slide numbers are the numbers printed on
the slides. [R125] has 166 slides; "(hidden)" marks slides hidden in the deck file. Timings in the decks are measured on the
authors' consoles and GPUs; none is quoted here as a fact about Apple hardware.

## 1. Circle of confusion: formula, units, sign

- **D1** Fact. [R125] slide 13, "CIRCLE OF CONFUSION (COC)":
  - `CoC(z) = (1 - P / z) . MaxBgdCoC`, with `MaxBgdCoC = A . F / (P - F)`.
  - "A = Aperture diameter / F = Focal length / P = Focus distance".
  - "Foreground < 0 / Background > 0". The slide cites [Potmesil81].
- **D2** Derived: [R125]'s formula expands to `A·F·(z − P)/(z·(P − F))`, which is D06's `c(z) = A·f·(z − s)/(z·(s − f))`
  term by term, with the same sign: negative in front of the focus plane, positive behind it. Its limit
  `c(∞) = A·f/(s − f)` is [R125]'s `MaxBgdCoC`.
- **D3** Derived, units and diameter: the expression is the signed **diameter** of the blur circle on the sensor plane.
  - A thin lens focused at s places the sensor at `s' = s·f/(s − f)`. A point at z focuses at `z' = z·f/(z − f)`.
  - Similar triangles through the aperture of diameter A give `c = A·(s' − z')/z'`.
  - `s' − z' = f²·(z − s)/((s − f)(z − f))`, so `c = A·f·(z − s)/(z·(s − f))`.
  - With A, f, s and z in metres, c is in metres on the sensor; `c_px = c·H/h` converts it to pixels (D06).
  - [R125] titles the slide "Blurring radius per pixel" but does not label diameter or radius in the formula. The
    diameter follows from the derivation, not from the slide.
- **D4** Fact. [R142] §23.1.1:
  `CoC = abs(aperture * (focallength * (objectdistance - planeinfocus)) / (objectdistance * (planeinfocus - focallength)))`.
  - This is the same magnitude without the sign (an absolute value). The section does not define units.
  - D06's signed form is needed to separate the near and far layers (section 2).
- **D5** Fact. [R122] slide 98: `SampleAlpha(sampleCoc)` takes the CoC as a "Radius in pixels" (slide annotation). The COD
  implementation works with radii in pixels; D06 clamps `|c_px|/2`, also a radius. Both are consistent.

## 2. Near and far layers, scatter-as-gather weights

- **D6** Fact. [R122] slide 87: "Scatter as you gather ideas useful for both [motion blur and DOF]". Slide 89: "49-tap 2d
  filter ran in halfres", "Preferred circular Bokeh", having "Experimented with separable hexagonal [White2011] and
  octagonal [McIntosh2012] shapes … hard to make them to work with scatter-as-you-gather".
- **D7** Fact. [R122] slide 91, the ideal algorithm: "Check if a sample circle of confusion overlaps current pixel / Check if
  it is in the foreground / Sort … / Assign an alpha to each sample". The notes add: "assign an alpha value that is
  inversely proportional to the area of the circle of confusion, for preserving energy".
- **D8** Fact. [R122] slide 92: "Divide samples in two layers / Background / Foreground / … Additive alpha blending average /
  … Loose foreground/background categorization ramp / Distance 0 in: foreground / Distance 100 in: background". The notes:
  "this classification is done with respect to the minimum depth in a tile".
- **D9** Fact. [R122] slide 98 (presort), output R11G11B10 `r: coc, g: SampleAlpha()*DepthCmp2().x,
  b: SampleAlpha()*DepthCmp2().y`:
  ```
  float2 DepthCmp2(float depth, float tileMaxDepth) {
    float d = DOF_DEPTH_SCALE_FOREGROUND * (depth - tileMaxDepth);
    depthCmp.x = smoothstep(0.0, 1.0, d); depthCmp.y = 1.0 - depthCmp.x; }
  float SampleAlpha(float sampleCoc) {
    return min(rcp(PI * sampleCoc * sampleCoc), PI * DOF_SINGLE_PIXEL_RADIUS * DOF_SINGLE_PIXEL_RADIUS); }
  ```
  - Derived: `x` is the background weight and `y = 1 − x` the foreground weight; they sum to 1.
  - The ramp spans `1/DOF_DEPTH_SCALE_FOREGROUND`. Slide 92's 0 in → 100 in suggests a scale of 1/100 per inch, but the
    constant's value is not printed.
- **D10** Fact. [R122] slide 99: `float alpha = saturate((1.0 / SAMPLE_COUNT) * (1.0 / SampleAlpha(tileMaxCoc)) *
  foreground.a);`, with "We scatter-as-you-gather (vs. scatter), so it needs normalization".
  - Slides 100–101: for the near field, "We shift the alpha to start outwards the object",
    `alpha = saturate(2.0 * … * foreground.a)`.
  - Slide 102: "Far field: grow centered".
- **D11** Fact. [R122] slide 97: "For each tile / Compute closest depth and maximum COC / Gather information from neighbors
  / 3x3 filter, as in Motion Blur". Slide 90: "Calculate maximum COC in tiles / Main 2D Filter radius scaled wit it".
- **D12** Fact. [R125] slide 22: "Down res CoC to 8x8 tiles [Valient13][Sousa13][Jimenez2014]". The notes: "for background,
  the kernel radius will end up being the maximum CoC of the tile. Because CoC is negative for foreground, the kernel radius
  then becomes - min coc." Slide 23 notes: the gather samples outside the tile, so the tile data is dilated to its
  neighbours.
  - [R134] `HDRenderPipeline.PostProcess.cs` line 2765: `parameters.minMaxCoCTileSize = 8;`.
- **D13** Fact. [R125] slide 15: "Process foreground and background separately / Half resolution", recombined at full
  resolution.
  - Slide 19 (bonus), expected weight `saturate(1.0 - abs(OutputCoC - SampleCoC))`.
  - The weight used, to leak far geometry into closer geometry: `saturate(1.0 - (OutputCoC - SampleCoC))`. The reason
    given: "does not work for dithered material like air: either hair inflate or deflate".
- **D14** Fact. [R125] slides 37–39, descending ring bucketing.
  - Slide 38 (hidden): `const float CocRadiusError = 1.0; float BorderingRadius = (RingId + (1.5 + CocRadiusError)) *
    KernelRadius * rcp(0.5 + RingCount);`.
  - Slide 31: "Tolerate a COC_ERROR = 5%" for the fast-gather path.
- **D15** Fact. [R125] slide 74, "ENERGY CONSERVATIVENESS": `GatherColor = InputColor * (1 - ScatterFactor); ScatterColor =
  InputColor * ScatterFactor;`. Slide 69 covers the hybrid scatter of highlights through indirect sprites.

## 3. Prefilter and mip chain (D07 amended)

- **D16** Fact. [R125] slide 49, "REDUCE PASS": "Build mip chain [Gotanda15] / CoC based bilateral reduction / HDR color
  sample weighting [Karis13] / Gathering kernel size choose the mip level to sample".
  - The notes: "build mip chain so there is always a convenient input resolution so you don't end up undersampling … the
    gather pass just chooses its mip level", and "To avoid strong low res aliasing showing up in the convolution on
    highlights, HDR weight as downsampling".
  - Slide 51: "Single compute shader / 8x8 group size / Rare to need more than 4 mip level".
- **D17** Fact. [R134] builds a DoF colour mip chain: `dofMipCS` kernels `KMainColor`/`KMainColorCopy` and `KMainCoC`
  (`HDRenderPipeline.PostProcess.cs` lines 2731–2737).
- **D18** Fact. [R122] slides 104–107:
  - "Before filtering: Prefilter / After filtering: Median".
  - "We apply a circular 9-tap bilateral prefilter" (slide 105). The bilateral accepts samples on the same layer as the
    centre (slide 106).
  - "We use the Karis average [Karis2013] during prefiltering / With sharpness tweak … `1.0 / (1.0 + (1.0 – sharpness) *
    Luma(color))` / Prefilter radius clamped to at least 1 pixel wide" (slide 107).
  - Slide 109: "3x3 Median on halfres buffer", "Median instead of Max".
- **D19** Verdict: the D07 amendment (a mip chain of the half-resolution colour; the gather reads the level that matches
  its spacing) is **confirmed** by [R125] slides 49 and 51 and by [R134]. [R125] and [R122] both apply HDR (Karis)
  weighting while reducing. That is non-linear and loses impulse energy (bloom.md B28). D07 says nothing on it.

## 4. Aperture shapes

- **D20** Fact. [R122] slide 89: separable hexagonal and octagonal shapes were tried and abandoned for a circular bokeh,
  because of the separable filters.
- **D21** Fact. [R125] slides 119–126, procedural diaphragm:
  - "Maximum aperture = barrel diameter = blade curvature" and "Full aperture, bokeh is round shape".
  - Slide 120: "The bokeh rotation == blade rotation / 2".
  - Slide 125 notes: "5 blades, but aperture = max aperture, in which case the blade are no longer noticeable".
  - Slide 126 notes: generate the shape analytically rather than by rasterising a LUT.
  - D06's blade count and rotation fit this model. [R125]'s coupling of blade curvature to the maximum aperture, and the
    halved bokeh rotation, are not in D06.

## 5. Failure cases and the techniques that address them

| # | Failure | Source of the failure | Technique that addresses it |
|---|---|---|---|
| F1 | Blurry near field does not spread over the in-focus background. A pure gather reads only samples that land on the pixel. | [R142] §23.6.1: "a foreground (blurry) object won't blur out over midground (sharp) objects" | Tile max of the near CoC plus 3×3 neighbour dilation ([R122] slides 90, 97; [R125] slides 22–26); separate foreground layer with alpha ([R122] slides 91–99); alpha shifted outwards ([R122] slides 100–101) |
| F2 | Missing background behind a blurred foreground (partial occlusion) | [R122] slide 100: "we want to avoid reconstructing the missing background / Much harder in 2D" | Near field grown outwards, far field grown centred ([R122] slides 100–102); mirror hole filling, "Min() of CoC for 2 opposed sample of ring" ([R125] slide 95, after [Jimenez14]) |
| F3 | Thin foreground occluders and dithered materials (hair) lost or inflated at half resolution | [R125] slide 19: "either hair inflate or deflate"; [R122] slide 115: half-res haloing | Furthest sample of each 2×2 block ([R122] slide 115); slight out-of-focus gathered at full resolution in the recombine pass, "To ensure sub pixel accuracy" ([R125] slide 105); RGBA clamp, "Opacity for stability on dithered material like hair" ([R125] slide 111); full-res 9-tap upscale filter ([R122] slide 116) |
| F4 | Bright highlights undersampled: a defocused point becomes separate taps | [R122] slides 104, 107: "Aliasing issues accentuated when using a flat kernel"; [R125] slide 49 notes | Prefilter with Karis weighting and a radius of at least 1 px ([R122] slides 105–107); mip chain ([R125] slides 49–51); 3×3 median ([R122] slide 109); highlight scatter via sprites ([R125] slides 69, 74) |
| F5 | Flickering highlights dilated by the full-resolution convolution when DoF runs before TAA | [R125] slides 108–109 notes: "DOF is before TAA, which means full resolution scene color is still unstable" | RGBA clamp of the full-res gather against a 2×2 half-res neighbourhood ([R125] slide 111); its own half-res TAA ([R125] slide 20) |
| F6 | Sharp background bleeds into a blurred foreground through bilinear sampling | [R122] slide 110: "Produces bleeding artifacts" | Gather4 of the presort data and the minimum bilateral weight over the bilinear footprint ([R122] slides 112–113) |
| F7 | Far background bokeh scattered over closer background, which is impossible | [R125] slide 83 notes | Scatter occlusion ([R125] slide 84) |
| F8 | Far geometry leaking into closer geometry in the CoC downsample | [R125] slide 19 | Bilateral weight on the CoC difference ([R125] slide 19) |
| F9 | Sampling rings visible at small CoC, and wasted samples | [R122] slide 114 | Sample count reduced with the CoC [Valient2013] ([R122] slide 114); early-out and fast-gather tiles ([R125] slide 31) |
| F10 | CoC computed from jittered depth after the temporal pass changes from frame to frame at depth edges | [R19] slide 40 notes: "Any non-color values used after temporal AA will jitter and alias / Depth!"; [R134] line 3725: "If jitter is enabled, we need to stabilize the CoC buffer (because the upsampled depth is jittered)" | Temporal stabilisation of the CoC ([R134] `coCStabilization`, lines 3726, 3740) — this is D01's limit A2 |

## 6. Where depth of field sits relative to temporal reconstruction

- **D22** Fact. [R19] slide 40, "Temporal AA is a firewall" (the diagram puts Bloom, DOF and Post after TAA).
  - The notes: "Any spatial filter applied before temporal AA which expands an aliased signal larger than 3x3 pixels will
    flicker / Neighborhood clamping sees this as a change. / DOF is a perfect example."
  - Slide 41 adds a "DOF Setup" before TAA. The notes: "Used for DOF and light shafts / They add up but in each case half
    resolution / Uses simplified algorithm".
- **D23** Fact. [R132] README "Placement in the frame": the table lists "Depth of field" (with Film grain, Chromatic
  aberration, Vignette, Tonemapping, Bloom, Motion blur) under "Post processing B", "the techniques which are recommend to
  run after FSR2".
- **D24** Fact. [R133] §3.1 "Pipeline Placement", p. 9: "The DLSS evaluation call must occur during the post-processing
  phase of the rendering pipeline before tone mapping. For best image quality place DLSS as close to the start of post
  processing as possible (before any/as few effects as possible are applied to the frame)."
- **D25** Fact. [R131] (transcript): "MetalFX temporal AA and upscaling should run before any post processing effects,
  since these effects will interfere with the result of the upscaling."
- **D26** Fact. [R125] slide 14, "WHERE IS DOF BEING DONE ?": "Done before TAA because: Exactly 1:1 matching scene color and
  depth / Uses TAA as final post filter". The diagram order is DOF → TAA → Motion blur → Tone mapper.
  - Slide 20: DoF has its own half-resolution TAA.
  - Slide 150 notes: under TAAU with dynamic resolution, "temporally upsampling as well in DOF to static resolution. The
    reduce pass is also effectively done at static resolution."
- **D27** Fact. [R134] `com.unity.render-pipelines.core/Runtime/Common/DynamicResolutionHandler.cs` lines 215–229:
  - `BeforePost`: "upscaling must happen before post processing … Ideal for temporal upscalers".
  - `AfterDepthOfField`: "upscaling should happen after depth of field but before other post processing … More performant
    alternative for temporal upscalers at the expense of reduced image quality".
  - `HDRenderPipeline.PostProcess.cs` line 3934: with physically based DoF, "TAA runs two times, first to stabilize the
    color buffer before DoF and then after DoF to accumulate more aperture samples".
- **D28** Verdict on D01 (after reconstruction, at output resolution):
  - **Supported** by [R19], [R132], [R133], [R131] and [R134]'s default for temporal upscalers.
  - **Contradicted** by [R125] (UE4: DoF before TAA/TAAU, for exact colour/depth correspondence and with its own temporal
    pass).
  - D01's amendment (limit A2, CoC from jittered depth) is the defect that [R19] slide 40 names ("Depth!"), and that
    [R134] handles by stabilising the CoC (row F10).
- **D29** Fact. [R124] §5 (p. 8): "applying DoF after motion blur yields fewer visible edges in blurred regions and sharper
  features on in-focus regions. Applying DoF after motion blur has the added benefit of further blurring our noise
  artifacts". Figure 14 caption: "We note slightly better results when DoF is applied after motion blur."
  - [R134] runs DoF (line 905) before motion blur (line 919), with the comment "Motion blur after depth of field for
    aesthetic reasons (better to see motion blurred bokeh rather than out of focus motion blur)" (lines 917–918).
  - D02 (DoF → motion blur) agrees with [R134] and is **contradicted** by [R124]'s observation. The authors call it
    "subtle and our experiments far from comprehensive".

## 7. Hypotheses for the P09 spikes

- **D30** Hypothesis, S3: the gather cost against sample count at half resolution, native and forced Apple9. The published
  counts ([R122] 49 taps at half resolution, slide 89; 9-tap prefilter, slide 105; 9-tap full-res upscale "with temporal
  dithering to halve the sample count to 5", slide 116) are console choices. Their cost on Apple GPUs is unknown until S3.
- **D31** Hypothesis, S5: the visible CoC flicker of limit A2 (row F10) after the temporal scaler, and the alternative of
  DoF before the scaler ([R125] D26). S5 measures both.
- **D32** Hypothesis, S6: [R122] stores the presort and the half-res colour in R11G11B10 (slides 98, 115). [R125] slide 31
  has a "Permutation for R11G11B10 + CoC in Separate Red". The bit layout of the packed formats is quoted in
  tbdr-fusion.md (T14). Whether packed float intermediates are accurate enough for the DoF layers is S6.

## Contradictions with decisions.md

1. **D01:** [R125] (UE4) runs DoF before TAA/TAAU (D26). [R19], [R131], [R132], [R133] and [R134]'s default put it after.
   D01 keeps the before-reconstruction variant as a candidate behind S5.
2. **D02 order DoF → motion blur:** [R124] reports slightly better results with DoF after motion blur (D29). [R134] uses
   DoF → motion blur.
3. **D06:** no contradiction. The formula and sign equal [R125] slide 13 (D2). Its tile size is not fixed by D06/D07;
   [R125] and [R134] use 8×8 CoC tiles (D12).
4. **D07:** the mip-chain amendment is confirmed (D19). The sources weight HDR samples non-linearly when reducing (Karis);
   D07 does not.
