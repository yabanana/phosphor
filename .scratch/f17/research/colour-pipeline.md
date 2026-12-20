# Colour pipeline: primary-source research (P03 step 4)

Scope:
- 3D LUT practice: the `.cube` grammar of tickets 40 and 41 (open item G12), table size, shaper and interpolation error;
- grading before or after the tone curve (D11);
- SDR and EDR output on Apple displays: headroom query, pixel formats, transfer functions, offscreen headroom (open item
  G13);
- film grain models; lateral chromatic aberration; natural vignetting (D12, open item G4);
- the test look of ticket 40;
- verification of [R19] and [R20].

Legend: **Fact** (stated at the location, verbatim quote), **Derived** (arithmetic on quoted facts, shown),
**Hypothesis** (names the P09 spike that would measure it, or says none does). [R134] line numbers are Unity `master` as
fetched on 2026-12-17. [R126] was read from a mirror copy of the Adobe PDF (metadata: title "Cube LUT Specification 1.0",
author "Adobe Systems", created 2013-08-19). Its page numbers are the printed page footers.

## 1. The `.cube` format ([R126]) checked against ticket 41

- **C1** Fact. [R126] §4 (p. 3):
  - `<sp>` is "one or more characters, each character being a space character or a tab character".
  - "newline character" is the "single-byte character with value 0x0A (\n)".
  - A "text character" is a "single-byte character in the BASIC LATIN block of UTF-8 (code points 0020 (space) to 007E
    (tilde))".
- **C2** Fact. [R126] §5.3 (p. 4):
  - "A line of text shall not be longer than 250 bytes."
  - "One or more newline characters shall separate adjacent lines of text."
  - "Each line of text shall be a keyword with associated parameters, a comment, or table data."
  - NOTE: "Some files use carriage return (\r, 0x0D, 13) as line separator, alone or with a newline character. These
    files are not valid cube files, as some readers do not support files with carriage return."
- **C3** Fact. [R126] §5.4 (p. 4): "Numbers shall use decimal base and decimal point. Floating-point numbers may include a
  sign, shall include an integer part, a fractional part, or both, and may include an exponent part, comprising the
  character e or E followed by an integer. No number shall exceed the range ±1e+37".
- **C4** Fact. [R126] §5.5 (p. 4): "All keywords shall appear before any table data, and may otherwise appear in any order.
  Each keyword shall appear at most once. A line with a keyword may have leading and trailing <sp>."
- **C5** Fact. [R126] §5.6 (p. 5):
  - Syntax: `TITLE <sp> "<text>"`, `DOMAIN_MIN <sp> rl <sp> gl <sp> bl`, `DOMAIN_MAX <sp> rh <sp> gh <sp> bh`.
  - "rl, gl, bl … shall specify the lower bounds of the **input** domains for the three components", and rh, gh, bh "the
    upper bounds of the input domains".
  - "If DOMAIN_MIN is omitted from the file, the lower bounds shall be 0 0 0. If DOMAIN_MAX is omitted from the file, the
    upper bound shall be 1 1 1. The lower bounds shall be less than the upper bounds."
- **C6** Fact. [R126] §5.7 (p. 5): table lines are `red <sp> green <sp> blue`, "the output values for the Red, Green, and
  Blue components at the sample point corresponding to this line". The line may have leading and trailing `<sp>`. NOTE:
  "Table values are unconstrained (within the range of numbers), and can be non-monotonic."
- **C7** Fact. [R126] §5.8 (p. 5): "The file may, at any location, include any number of comment lines", each formatted as
  `# <text>`. NOTE: "A comment line does not have leading <sp>."
- **C8** Fact. [R126] §6.1–6.2 (p. 6): `LUT_1D_SIZE <sp> <nn>`, with "N shall be an integer in the range [2, 65536]".
- **C9** Fact. [R126] §7.1 (p. 7):
  - "N shall be an integer in the range [2, 256]."
  - "For each table dimension, the lower and upper bound of the input component's domain shall map to the first and last
    sample point in that dimension".
  - "The values in the table shall be set so that tetrahedral interpolation will generate correct output values."
  - NOTE 2: "Some readers do not have enough memory (200 MBytes) to support N = 256."
- **C10** Fact. [R126] §7.2 (p. 7):
  - `LUT_3D_SIZE <sp><nn>`; "N × N × N lines of table data".
  - "with the first component index (Red) changing most rapidly, and the last component index (Blue) changing least
    rapidly".
  - NOTE: "An equivalent C index would be r + N * g + N * N * b".
- **C11** Fact. [R126] §8 (p. 8):
  - "The reader shall use interpolation for any input value that is within the domain … The reader should use linear
    interpolation for one-dimensional tables, and tetrahedral interpolation for three-dimensional tables."
  - "When converting images with integer-encoded values, the reader shall scale the integer encoding range to the domain
    0.0 to 1.0".
  - Values outside the domain are not specified.
- **C12** Fact, negative: [R126] defines only TITLE, DOMAIN_MIN, DOMAIN_MAX, LUT_1D_SIZE and LUT_3D_SIZE. Other keywords
  found in the wild (for example an input-range keyword) are not part of it.

Ticket 41 against the specification:

| Ticket 41 rule | Specification | Verdict |
|---|---|---|
| 0: strip a UTF-8 BOM | BOM bytes are not "text characters" (C1) | More lenient than the spec; harmless |
| 1: split at `\n`, remove one trailing `\r` | CR-terminated files "are not valid cube files" (C2) | More lenient; harmless |
| 1: strip leading/trailing spaces and tabs | Keyword and table lines may have leading/trailing `<sp>` (C4, C6); a comment has no leading `<sp>` (C7) | Compatible (accepts more) |
| 2: skip empty lines and `#` lines anywhere | Blank lines follow from "one or more newline characters" (C2); comments "at any location" (C7) | **Confirmed** |
| 3: number syntax, finite | Decimal with optional sign and exponent, at most ±1e+37 (C3) | Compatible. The spec's limit is ±1e+37; ticket 41 only requires a finite value |
| 4: `TITLE`, rest ignored | `TITLE <sp> "<text>"`, quoted (C5) | Compatible (does not check the quotes) |
| 4: `LUT_3D_SIZE` in `CUBE_LUT_MIN_SIZE`…`CUBE_LUT_MAX_SIZE` | [2, 256] (C9) | The minimum 2 matches. A maximum of 65 is **engine policy**, below the spec's 256 |
| 4: `DOMAIN_MIN`/`DOMAIN_MAX`, three numbers, defaults 0 0 0 / 1 1 1 | Same, and they bound the **input** domain (C5, C9) | **Confirmed** (keywords, arity, defaults) |
| 4: `LUT_1D_SIZE` refused | 1D files are valid cube files (C8) | Engine policy (3D only) |
| 4: keywords before the table, at most once | C4 | **Confirmed** |
| 5: `domainMin < domainMax` per component | "The lower bounds shall be less than the upper bounds." (C5) | **Confirmed** |
| 5: red index fastest, `r + N·(g + N·b)` | C10 | **Confirmed** |
| 6: every table value inside `[domainMin, domainMax]` | "Table values are unconstrained … and can be non-monotonic" (C6); the domain bounds the input, not the output (C5) | **Contradicts** the spec: valid files with outputs outside the input domain are refused. This is policy, and it conflates the input domain with the output range |
| 7: exactly N³ table lines | C10 | **Confirmed** |

## 2. Table size, shaper, interpolation and its error

- **C13** Fact. [R134] `GlobalPostProcessSettings.cs` lines 56, 63–66, 72 and 77: `lutSize = 32` default; `k_MinLutSize = 16`,
  `k_MaxLutSize = 65`. The comment reads: "A lut size of 16^3 is barely usable (noticeable color banding in highly
  contrasted areas and harsh tonemappers like ACES'). 32 should be the minimum, the lut being encoded in log. Lower sizes
  would work better with an additional 1D shaper lut".
- **C14** Fact. [R134] `LutBuilder3D.compute` line 327: "We use Alexa LogC (El 1000) to store the LUT as it provides a good
  enough range (~58.85666) and is good enough to be stored in fp16 without losing precision in the darks. If HDR Output is
  enabled, then the LUT space is PQ."
  - `com.unity.render-pipelines.core/ShaderLibrary/Color.hlsl` lines 422–441: `LinearToLogC_Precise(x) = c·log10(a·x + b)
    + d` for `x > cut`, else `e·x + f`, with cut 0.011361, a 5.555556, b 0.047996, c 0.244161, d 0.386036, e 5.301883,
    f 0.092819.
- **C15** Fact. [R141] ACEScc, "Encoding Function", Equation 1 ("Linear AP1 to ACEScc"):
  `(log₂(2⁻¹⁶) + 9.72)/17.52` for lin ≤ 0; `(log₂(2⁻¹⁶ + lin·0.5) + 9.72)/17.52` for lin < 2⁻¹⁵;
  `(log₂(lin) + 9.72)/17.52` for lin ≥ 2⁻¹⁵. The document is "a 32-bit floating point encoding of ACES for use within color
  grading systems" (Scope).
  - Derived: for lin ≥ 2⁻¹⁵, ACEScc is D11's shaper `(log2(x/0.18) − e_min)/(e_max − e_min)` with
    `e_min = −9.72 − log2(0.18) = −7.246` and `e_max = e_min + 17.52 = 10.274` stops around 18 % grey. u = 0 at
    lin = 2^−9.72 ≈ 0.00119 and u = 1 at lin = 2^7.8 ≈ 223.
  - D11's form is a published grading shaper. D11's constants `e_min`, `e_max` are not fixed by D11. ACEScc's are one
    sourced choice, and ACEScc handles small and non-positive values with an explicit branch, where D11 clamps negatives
    to 0 and then shapes.
- **C16** Fact. [R134] `Color.hlsl` lines 547–553:
  `ApplyLut3D: uvw = uvw * scaleOffset.yyy * scaleOffset.xxx + scaleOffset.xxx * 0.5` with `scaleOffset = (1/lut_size,
  lut_size − 1)`. This is the half-texel remap for a hardware-filtered lookup: `uvw·(N−1)/N + 0.5/N`.
- **C17** Fact. [R126] §7.1 and §8: tables are made for tetrahedral interpolation, and readers "should use" it (C9, C11).
- **C18** Fact, abstract only. [R140] (Vandenberg & Andriani, SMPTE MIJ 2020, abstract): "tetrahedral interpolation
  outperformed all others for both Standard Dynamic Range (SDR) and HDR applications". The table sizes needed per bit
  depth come from a search summary, not from the paywalled text, and are not quoted as facts. **To verify**.
- **C19** Derived: trilinear and tetrahedral interpolation both reproduce any affine map of the lattice exactly. Trilinear
  also reproduces multilinear maps. So an identity LUT is reproduced by both, up to arithmetic rounding.
  - They differ on non-affine tables: a look, or the test look of ticket 40 (section 6).
  - So a `.cube` authored for tetrahedral readers (C9) and read trilinearly (D11) departs from the authoring tool by the
    interpolation difference inside each lattice cell.
  - No primary source read gives the size of that difference for a 33³ table. [R140] is the candidate, to verify.
- **C20** Hypothesis, S1:
  - The fractional precision of the hardware trilinear weights on Apple GPUs is not documented in any Apple source found.
  - S1 measures the identity-LUT error and the trilinear-vs-kernel difference.
  - The trilinear-vs-tetrahedral difference on a look can be computed on the CPU, with no GPU spike needed. It belongs to
    the ticket that chooses the interpolation (P05/S1 report).

## 3. Grading before or after the tone curve (D11)

- **C21** Fact. [R134] `LutBuilder3D.compute` lines 332–352:
  - "Color grade & tonemap": `gradedColor = ColorGrade(colorLutSpace)` (white balance, contrast "in log", colour filter,
    split toning, channel mixer, shadows/midtones/highlights, lift/gamma/gain, saturation; lines 139–252), then
    `gradedColor = Tonemap(gradedColor)` (line 352).
  - An external user LUT replaces the tone mapper (`TONEMAPPING_EXTERNAL`, lines 289–294) and is applied in LogC space.
  - `UberPost.compute` lines 252–259: `color.xyz *= PostExposure;` then `LinearToLogC`, then `ApplyLut3D`.
  - So grading acts on exposed scene-referred values before the tone curve, as in D11.
- **C22** Fact. [R141]: ACEScc is for "use within color grading systems" on scene-referred ACES data (C15). This supports
  D11's scene-referred, log-shaped grading.
- **C23** Fact, order of the display chain. [R134] `UberPost.compute`:
  - chromatic aberration first (line 135);
  - bloom composite (lines 190–210);
  - vignette (line 219), applied before `PostExposure` (line 252);
  - LUT, i.e. grading and tone map (lines 241–265).
  - Film grain comes later, in `FinalPass.shader` (lines 149–172), after the tone map.
  - D02's display order (CA → vignette → exposure → LUT → tone curve → sharpening → grain → encode) matches this order
    for CA, vignette, grading and grain.

## 4. SDR and EDR output on Apple displays: the API for each property

| Property | Apple API | Documentation quote |
|---|---|---|
| Current headroom | `NSScreen.maximumExtendedDynamicRangeColorComponentValue` (macOS 10.11) | "If no content on screen provides extended dynamic range (EDR) values, the value of this property is `1.0`. If any content onscreen has requested EDR, the value may be greater than `1.0`, depending on the capabilities of the display hardware and other conditions. Only rendering contexts that support EDR can use values greater than `1.0`. When the value changes, didChangeScreenParametersNotification is posted." |
| Potential headroom (does the display support EDR) | `NSScreen.maximumPotentialExtendedDynamicRangeColorComponentValue` (10.15) | "The value of this property is determined when you create the NSScreen object, and doesn't change afterwards. If this property is greater than `1.0`, the screen supports EDR values." Article "Determining support for EDR values": "A value greater than `1.0` indicates that the display supports EDR values; otherwise, the display supports only SDR values." |
| Reference headroom | `NSScreen.maximumReferenceExtendedDynamicRangeColorComponentValue` (10.15) | "If the display hardware doesn't support reference rendering, the value of this property is `0`. On reference displays, if you constrain pixel component values to values between `0` and [this value], the display hardware doesn't apply any additional tone mapping". |
| Change notification | `didChangeScreenParametersNotification` | Article "Performing your own tone mapping": "Register for the didChangeScreenParametersNotification notification to be informed when the current maximum value changes for a display. Also, note that a user may move the content to a different display." |
| EDR opt-in | `CAMetalLayer.wantsExtendedDynamicRangeContent` | "The default value is false. If any onscreen layer has this property set to true, all rendered content is clamped to the screen's maximumExtendedDynamicRangeColorComponentValue value rather than `1.0`." |
| Pixel format | `CAMetalLayer.pixelFormat` | "The default value is bgra8Unorm. You must use one of the following formats: bgra8Unorm, bgra8Unorm_srgb, rgba16Float, rgb10a2Unorm, bgr10a2Unorm, bgra10_xr, bgra10_xr_srgb, bgr10_xr, bgr10_xr_srgb" |
| Colour space / transfer function | `CAMetalLayer.colorspace` | "When a color space is present, Core Animation performs any necessary color space transformations when compositing this content. The default value is `nil`, indicating that the rendered content isn't color-matched." |
| Own tone mapping (linear EDR) | article "Performing your own tone mapping" | Code: `wantsExtendedDynamicRangeContent = YES; pixelFormat = MTLPixelFormatRGBA16Float; kCGColorSpaceExtendedLinearSRGB`. "If the UI brightness level is at `100` nits and the panel is capable of a maximum brightness of `400` nits, then enabling EDR allows values up to `4.0` to be displayed at `400` nits." "If you specify values above this value, the system clamps the value to be no higher than the current maximum value." It reads `view.window.screen.maximumExtendedDynamicRangeColorComponentValue` while processing each frame |
| Encoded transfer function (PQ) | article "Using color spaces to display HDR content" | Code: `wantsExtendedDynamicRangeContent = true; pixelFormat = .bgr10a2Unorm; colorspace = CGColorSpace(name: CGColorSpace.itur_2100_PQ)` for "content in the BT.2020 color space using the PQ transfer function" |
| System tone mapping | `CAMetalLayer.edrMetadata` (`CAEDRMetadata`) | "You must set this property before calling nextDrawable(). The default value is `nil`, which means that the system doesn't perform any tone mapping … Values above the maximum … may be clipped. If non-`nil` … You must also set pixelFormat to a pixel format that supports pixel values greater than `1.0` (such as rgba16Float) and colorspace to a color space that supports a linear transfer function." |
| Drawable access | `CAMetalLayer.framebufferOnly` | "If the value is true (the default), the CAMetalLayer class allocates its MTLTexture objects with only the renderTarget usage flag … you may not sample, read from, or write to those textures." (Relevant to S4, see tbdr-fusion.md.) |

- **C24** Fact. Article "Displaying HDR content in a Metal layer": "EDR works similarly to SDR; content is still
  display-referred, and brightness levels change when the user adjusts the display brightness … The range of permitted
  values isn't fixed; it adapts to the capabilities of the display and its current brightness setting."
- **C25** Hypothesis, offscreen headroom (open item G13):
  - Every Apple statement found ties the headroom to the screen and to **onscreen** content: "If any content onscreen has
    requested EDR"; "If any onscreen layer has this property set to true".
  - No document addresses a layer that is not on screen.
  - So an `--offscreen` run may read 1.0 even with an EDR layer. That would leave gate GRD-4 partial, as ticket 49
    already anticipates.
  - No P09 spike covers it. Ticket 49 step 4 observes it at run time.

## 5. Film grain (D12)

- **C26** Fact. [R134] `FinalPass.shader` lines 156–172: the grain value is taken from a texture "in range [0;1] with
  neutral at 0.5" and remapped `grain = (grain - 0.5) * 2.0`. Then `lum = Luminance(outColor)` (divided by the paper white
  for HDR input), `lum = 1.0 - sqrt(lum); lum = lerp(1.0, lum, _GrainParams.y);
  outColor.xyz += outColor.xyz * grain * _GrainParams.x * lum;`.
  - It is applied after the tone map.
  - `FilmGrain.cs` lines 87 and 93: intensity `ClampedFloatParameter(0f, 0f, 1f)`, response `ClampedFloatParameter(0.8f,
    0f, 1f)`, "The higher you set this value, the less noise there is in brighter areas."
- **C27** Derived from C26, for a grey of display luminance L and |grain| ≤ 1 at intensity 1:
  - The amplitude is `L·(1 − r·√L)`, with r the response.
  - With r = 1 it is `L(1 − √L)`: zero at black and at white, maximum `4/27 ≈ 0.148` at L = 4/9.
  - With the default r = 0.8 it is `L − 0.8·L^1.5`: maximum ≈ 0.231 at L ≈ 0.694, and 0.2 at white.
  - The curve is not a parabola, and the amplitude scales with the colour, i.e. it is relative.
- **C28** Fact. [R139] AV1, section "Film grain params semantics" ("It is a requirement of bitstream conformance that
  num_y_points is less than or equal to 14"), and the scaling lookup initialization and add noise processes, which the
  text numbers §7.18.3.4 and §7.18.3.5:
  - The noise is scaled by a piecewise-linear function of the luma value, given by up to 14 points `point_y_value[i]`
    (increasing) and `point_y_scaling[i]`.
  - Then `noise = Round2(scale_lut(0, orig) * noise, ScalingShift); OutY = Clip3(minValue, maxLuma, orig + noise)`, with
    `ScalingShift = grain_scaling_minus_8 + 8`.
  - The model is additive in the coded (display-encoded) domain, with an arbitrary piecewise-linear amplitude against luma.
- **C29** Verdict on D12's grain:
  - "Additive after the tone curve, amplitude a function of display luminance" is **confirmed** in kind by [R134] (after
    the tone map) and [R139] (additive, amplitude against luma).
  - The **parabola** is not used by either source: [R134] uses `L(1 − r√L)`, relative; [R139] any piecewise-linear
    shape.
  - `POST_GRAIN_MAX_AMPLITUDE = 0.25` has no source. [R134]'s peak at full intensity is 0.148 (r = 1) or 0.231
    (r = 0.8, default).

## 6. Lateral chromatic aberration (D12)

- **C30** Fact. [R137] p. 2: "LCA is the variation of image size with wavelength … In an image it is identified by a
  radially dependent misalignment of the colour planes".
  - §2.2 (p. 5): "The refraction index is quite linear within the visible spectrum Kingslake (1978), resulting in the
    addition of an extra first order term".
  - Eq. (2) (p. 5): `C_g(p_f, c_g)_x = c1·x_f + c2·x_f·r_f² + c3(3x_f² + y_f²) + 2c4·x_f·y_f` (and the y counterpart).
    That is a linear radial scale c1, a cubic radial term c2, and decentering terms c3 and c4, with green as the reference
    plane.
  - p. 12: "although radial chromatic aberration is predominant, there is a varying element of tangential aberration".
- **C31** Fact. [R137] Table 1 (p. 9) and Table 2 (p. 10):
  - Cameras of 2272 × 1704 and 2832 × 2128 pixels.
  - Mean colour-plane misalignments before correction, R/G 0.54–1.18 px and B/G 0.41–1.16 px across their three cameras.
  - These are the authors' cameras, not a property of a display or a GPU.
  - Derived, order of magnitude: about 1 px over half-diagonals of about 1400–1800 px is a relative radial scale of about
    10⁻³. The field mean, not the edge maximum.
- **C32** Fact. [R134] `UberPost.compute` lines 139–143: `coords = 2.0 * uv - 1.0; end = uv - coords * dot(coords, coords) *
  ChromaAmount;`, sampled along the segment through a spectral LUT with `clamp(…, 3, ChromaMaxSamples)` taps.
  - `HDRenderPipeline.PostProcess.cs` line 5649: `ChromaAmount = intensity * 0.05f`.
  - `ChromaticAberration.cs` line 25: intensity 0…1; line 49: max samples 6 (3…24).
  - Derived: with `p = uv − 0.5`, the endpoint is `p·(1 − 8·k·|p|²)`. At intensity 1 (k = 0.05) the colour spread spans a
    radial scale difference of 0.10 at the edge midpoint and 0.20 at the corner. This is a cubic model, not a linear one.
- **C33** Verdict on D12's CA:
  - The model (R and B radially scaled about the centre, G as reference) is the c1 (linear) term of [R137] Eq. 2. [R137]
    finds radial terms predominant, with a cubic term c2 and tangential terms also present.
  - `POST_CA_MAX_SCALE = 0.01` has no source. It is about 10× the measured lens order of C31, and 10–20× below [R134]'s
    stylised maximum. A creative cap, to be labelled as policy.

## 7. Natural vignetting: cos⁴ and its derivation (D12)

- **C34** Fact. [R138] abstract (p. 213):
  - "The cosine-fourth-power law states that the irradiance at any point in the image formed by a photographic lens, in the
    absence of vignetting, is equal to E₀cos⁴β, where E₀ is the irradiance at the center of the field, and β is the angle
    between the axis of the lens and the conjugate chief ray in the object space."
  - "this law involves the additional assumption that the lens is free from distortion. With this assumption, the law
    applies rigorously when the diaphragm is between the lens and object and the object is at an infinite distance."
  - "The departures from exactness of the cosine-fourth-power law arise partly because the effective area of the entrance
    pupil is a function of the obliquity of the incident chief ray."
- **C35** Fact. [R138] §2, Eqs. (1)–(2) (p. 214):
  - `dF = B cos α cos α′ dA dA′ / r²`, "where B is the radiance of the radiating surface, r is the distance between the two
    elementary areas, α is the angle between the radius vector and N, the normal to dA, and α′ is the similar angle".
  - "If the normals to the two elementary areas are parallel, α = α′ and eq 1 becomes `dF = (B/e²) cos⁴α dA dA′`, where e
    is the distance between the parallel planes".
- **C36** Derived, the engine's angle:
  - Eq. 2 follows from Eq. 1 with `r = e/cos α`: cos²α from the two obliquities, and cos²α from the inverse square of the
    longer path.
  - In a rectilinear pinhole projection with vertical field of view φ and aspect a, a pixel at NDC (x, y) has
    `tan β = tan(φ/2)·√((a·x)² + y²)`, so `cos⁴β = 1/(1 + tan²β)²`.
  - A distortion-free projection has the same angle in object and image space, which is [R138]'s assumption. So D12's
    "cos⁴ of the off-axis angle from the field of view" is the law under its stated assumptions: no mechanical vignetting,
    no distortion, object at infinity.
- **C37** Fact. [R134] `UberPost.compute` lines 219–228: HDRP's vignette is procedural,
  `vfactor = pow(saturate(1.0 - dot(d, d)), VignetteSmoothness)`, or a mask texture. It is not cos⁴.

## 8. The test look of ticket 40

- **C38** Fact, negative: no source sets `LOOK_SATURATION = 0.8` or `LOOK_OFFSET = (0.03, 0, −0.03)`. These are test
  constructs.
  - [R126] allows the resulting table: values are unconstrained (C6).
  - The look stays inside [0, 1] because of its final clip, so it also passes ticket 41's rule 6.
  - Derived from C19: because the look is neither affine nor separable, trilinear and tetrahedral reads of it differ inside
    a cell. This is what lets the test discriminate the interpolation and the table order.
  - The constants themselves are not settled by a source. P04 confirms them as a test choice.

## 9. Verification of [R19] and [R20]

- **C39** [R19] verified:
  - B. Karis, "High Quality Temporal Supersampling", SIGGRAPH 2014 Advances in Real-Time Rendering, deck
    `s2014/epic/TemporalAA.pptx`, 55 slides.
  - The slides cited in these notes were read: 17, 19, 20, 23 and 40–45.
- **C40** [R20] verified: AMD FidelityFX SPD README (GPUOpen-Effects/FidelityFX-SPD). The quotes are in bloom.md B33.

## Contradictions with decisions.md and the tickets

1. **D11 interpolation:** [R126] says tables are made for tetrahedral interpolation and that readers "should use" it (C9,
   C11). D11 plans trilinear, from hardware or computed in the kernel.
2. **Ticket 41 rule 6** (table values inside the domain) contradicts [R126] §5.7: values are unconstrained, and the
   domain bounds the input (C5, C6). The size cap of 65 and the refusal of 1D files are engine policy (the spec allows
   2…256 and 1D).
3. **D12 grain:** a parabola with a 0.25 maximum has no source. [R134] uses `L(1 − r√L)` (peak 0.148 or 0.231) and
   [R139] uses any piecewise-linear curve (C27–C29).
4. **D12 CA:** 0.01 has no source. [R137] shows the linear term plus cubic and tangential terms, with measured magnitudes
   around 10⁻³. [R134] uses a cubic model up to 0.10–0.20 (C31–C33).
5. **D11 shaper constants:** not contradicted. ACEScc gives a sourced pair (−7.25, +10.27 stops) for the same form (C15).
