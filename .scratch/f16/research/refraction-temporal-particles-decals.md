# F16 research: raster refraction, transparency under a temporal upscaler, GPU particles, deferred decals

Status: COMPLETE for sections A-F (research pass of 2026-11-18). Nothing was built, run or measured: this file
contains only what primary sources state. Section order in the file: B (MetalFX, local headers first), A, C, D, E,
F, then "Claims the plan must not make without measurement" and a source index.

Conventions
- Every claim is followed by its source (URL or local path + section / line).
- `UNVERIFIED` marks anything that was not confirmed from a primary source in this session.
- Quotes are kept short; formulas and code identifiers are transcribed from the cited source.
- Local SDK: Xcode 27.2 (27B52), MacOSX SDK 27.2. Header directory, abbreviated `<MetalFX>` below:
  `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/MetalFX.framework/Headers/`

---

## B. MetalFX (local SDK headers) — written first because the source is local

### B.1 Temporal scaler (`<MetalFX>/MTLFXTemporalScaler.h`)

- Reactive mask is opt-in on the descriptor: `reactiveMaskTextureEnabled` ("indicates whether a temporal scaler you
  create with the descriptor applies a reactive mask") and `reactiveMaskTextureFormat`, both
  `API_AVAILABLE(macos(14.4), ios(17.4))`. Source: `MTLFXTemporalScaler.h` lines 116-120.
- Reactive mask semantics (`reactiveMaskTexture`, lines 293-304):
  - purpose: "helps guide the denoiser when objects move quickly in a scene with inaccurate motion information, such
    as when they involve alpha blending"; the app guides "whether to favor the current frame on a per-pixel basis".
  - range: the app is "responsible for ensuring each pixel is in the range `[0.0, 1.0]`".
  - `0.0` = "follow its normal behavior for the corresponding pixel".
  - `1.0` = "ignore temporal history for the corresponding pixel".
  - `(0.0, 1.0)` = "proportionally blends the effect".
- The header does NOT say how the mask value should be computed (no "use alpha", no "max 0.9" style advice), does not
  state a required channel count/format, and does not say whether the mask is input- or output-resolution.
  Source: absence in `MTLFXTemporalScaler.h` (whole file read, 402 lines). Anything more specific is UNVERIFIED.
- Usage bits: `reactiveMaskTextureUsage` is `API_AVAILABLE(macos(27.0), ios(27.0))`; the older `reactiveTextureUsage`
  is `API_DEPRECATED_WITH_REPLACEMENT("reactiveMaskTextureUsage", macos(14.4, 27.0), ios(17.4, 27.0))`.
  Source: lines 228-232. (A code path that must run on macOS 26 has to use the deprecated name.)
- Content offsets for colour/depth/motion/reactive mask/output (`reactiveMaskContentOffsetX/Y` etc.) are new in
  macOS 27.0. Source: lines 243-266.
- Motion texture: `motionVectorScaleX/Y` convert the motion value into pixels; with scale 1.0 "each pixel's motion
  vector points to that pixel's location in the `colorTexture` at the time of the last call to encode"; an object
  moving down-right by 10 px has motion `(-10,-10)`. Source: lines 322-342.
- New in macOS 27.0 descriptor flags: `outputResolutionMotionVectorsEnabled` (motion texture at output resolution)
  and `jitteredMotionVectorsEnabled` (scaler subtracts the jitter itself). Source: lines 93-113.
- Depth: `depthTexture` + `depthReversed` ("whether the depth texture uses zero to represent the farthest distance").
  No default value is documented for the temporal scaler. Source: lines 271-272, 347-348.
- Exposure: `exposureTexture` is a 1x1 `MTLPixelFormatR16Float`; MetalFX reads R at (0,0) and "uses this value to
  multiply the input color"; ignored when `autoExposureEnabled`. `preExposure`: MetalFX divides the input colour by
  it. Source: lines 281-291, 305-310, 41-50.
- The temporal scaler has NO transparency-overlay input, no "transparency and composition" mask, no
  separate-translucency input: the only per-pixel history control is `reactiveMaskTexture`. Source: whole header.
- The header gives NO guidance on where transparent objects / particles should be rendered relative to the upscale
  (before at input resolution vs after at output resolution). Source: absence in the whole header. See B.4 for the
  web documentation check.

### B.2 Temporal denoised scaler (`<MetalFX>/MTLFXTemporalDenoisedScaler.h`)

Inputs that concern transparency:

- `transparencyOverlayTexture` (lines 321-330): "Use this RGBA texture to provide to the denoiser an overlay with
  your transparent pixels, such as the output of your particle systems. MetalFX interprets this to be a texture in
  linear color space, with the RGB channels ranging between `0` and infinity, and the alpha channel in the range
  `[0,1]`, representing the opacity of the pixel." Enabled by descriptor flag `transparencyOverlayTextureEnabled`
  (lines 125-126) with `transparencyOverlayTextureFormat` ("You typically set this to a 4-channel RGBA texture
  format", lines 60-63).
  - NOT stated in the header: whether RGB is premultiplied by alpha, the resolution of the overlay (input vs
    output), whether the overlay is jittered, how it is composited (before/after denoise, before/after upscale),
    and whether the overlay itself is temporally accumulated. All of these are UNVERIFIED and must be measured.
- `reactiveMaskTexture` (lines 358-369): identical wording and semantics to the temporal scaler ([0,1]; 0 = normal,
  1 = ignore temporal history, in between = proportional). Enabled by `reactiveMaskTextureEnabled` /
  `reactiveMaskTextureFormat` (lines 114-118).
- `denoiseStrengthMaskTexture` (lines 311-319): single channel; "mark, at a per-pixel level, areas that this
  denoiser ignores. To configure a pixel that the denoiser ignores, provide `1.0`". Not a transparency input as
  such, but it is the only documented way to exclude pixels from denoising.
- `specularHitDistanceTexture` (lines 304-309) with `specularHitDistanceTextureEnabled` (line 121): the header only
  says it is "the specular hit texture this scaler evaluates"; no units, no encoding, no transparency semantics.
- Guide buffers required in addition to colour/depth/motion: `diffuseAlbedoTexture`, `specularAlbedoTexture`,
  `normalTexture`, `roughnessTexture` (lines 276-302), plus `worldToViewMatrix` and `viewToClipMatrix`
  (lines 452-455). The header does not say what a transmissive/refractive surface should write in those guides.
- `depthReversed` default is documented as `true` for the denoised scaler (lines 410-413); history reset is
  `shouldResetHistory` (lines 404-408), not `reset`.
- Availability: descriptor `API_AVAILABLE(macos(26.0), ios(18.0))`, base protocol `macos(26.0), ios(26.0)`
  (lines 27, 211).
- The header gives no ordering guidance for transparents beyond the overlay sentence above.

### B.3 Other MetalFX headers

- A keyword search (`transparen|particle|reactive|overlay|alpha|blend`) over `MTLFXFrameInterpolator.h`,
  `MTLFXSpatialScaler.h` and the four `MTL4FX*.h` headers finds only the frame interpolator's `uiTexture` /
  `uiTextureComposited` (UI overlay on interpolated frames, lines 318-345). No other transparency input exists in
  the SDK 27.2 MetalFX headers. Source: `<MetalFX>/MTLFXFrameInterpolator.h`, grep over the directory.

### B.4 Apple web documentation / WWDC

- Apple's web reference for `reactiveMaskTexture` (temporal and denoised), `transparencyOverlayTexture`,
  `specularHitDistanceTexture`, `denoiseStrengthMaskTexture` repeats the header text; the only addition is that the
  reactive texture's usage "needs to be the same as, or a superset of" the scaler's usage property.
  Sources: https://developer.apple.com/documentation/metalfx/mtlfxtemporalscalerbase/reactivemasktexture ,
  https://developer.apple.com/documentation/metalfx/mtlfxtemporaldenoisedscalerbase/transparencyoverlaytexture ,
  https://developer.apple.com/documentation/metalfx/mtlfxtemporaldenoisedscalerbase/reactivemasktexture ,
  https://developer.apple.com/documentation/metalfx/mtlfxtemporaldenoisedscalerbase/specularhitdistancetexture ,
  https://developer.apple.com/documentation/metalfx/mtlfxtemporaldenoisedscalerbase/denoisestrengthmasktexture
  (read through the documentation JSON endpoint, 2026-11-18).
- WWDC25 session 211 "Go further with Metal 4 games" (https://developer.apple.com/videos/play/wwdc2025/211/,
  transcript; timestamps approximate):
  - Placement (~2:55-3:25): pipeline = raster/ray trace -> post effects such as motion blur -> exposure and tone
    mapping -> UI; "The ideal place to add MetalFX upscaling is after jittered rendering, and before post effects."
  - Colour space (~3:50): "the input and output color of the upscaler are in linear color space"; a wrong exposure
    "can lead to flickering and ghosting".
  - Transparency / particles (~6:00-7:10): "When your game is rendering transparent effects, or particles like the
    fireworks, it does not render them into motion and depth textures. At high scaling ratios and low input
    resolutions, you might find that such particles blend in a bit with the background or they might show
    ghosting." The reactive mask "allows you to mark areas covered by these effects"; "set a reactive mask value in
    the shader, for example, based on the material type in the G buffer"; "Only use the reactive mask if going to
    higher input resolutions is not an option. Also do not use a reactive mask that is tuned for another upscaler".
    => Apple's documented model is: transparents/particles are rendered INTO the jittered input colour before the
    upscale (without depth/motion), optionally flagged in the reactive mask. Apple does not document the
    alternative of rendering particles after the upscale at output resolution; it neither recommends nor forbids
    it. (The second half of this sentence is an absence, checked in the two transcripts and the headers only.)
  - Denoised upscaler (~20:15-23:35): it "is applied after the main rendering, and just before post processing";
    optional inputs: "specular hit distance, telling the ray length from the pixel primary visibility point to
    secondary bounce point"; "denoiser strength mask, which can be used to mark areas that don't need denoising";
    "transparency overlay, which is used based on the alpha channel to blend in color that is only upscaled and not
    denoised." Normals must be world space in a signed format (~24:35).
    => The overlay is upscaled (so it is an input-resolution, pre-upscale image) but bypasses the denoiser. Whether
    it is premultiplied is still not stated by Apple (compare DLSS-RR below, where premultiplication is required).
- WWDC22 session 10103 "Boost performance with MetalFX Upscaling"
  (https://developer.apple.com/videos/play/wwdc2022/10103/, ~8:10): "MetalFX temporal AA and upscaling should run
  before any post processing effects, since these effects will interfere with the result of the upscaling."
  (Spatial upscaling, by contrast, goes "right after the game's tone-mapping", ~2:00.) The 2022 session has no
  statement about transparency or particles (keyword search of the transcript).

### B.5 FSR 2/3 and DLSS / DLSS-RR primary docs (comparison only)

FSR (FidelityFX-SDK at commit 7539ae8b, files
https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/7539ae8b6568ad29ed78a753404351daf3b5cca7/Kits/FidelityFX/docs/techniques/super-resolution-temporal.md
(FSR 2) and `.../super-resolution-upscaler.md` (titled "FSR 3.1.6"); the quoted sections are worded identically in
both, with "FSR 2"/"FSR 3" swapped):
- Section "Reactive mask": reactivity = "how much influence the samples rendered for the current frame have over
  the production of the final upscaled image"; range [0.0..1.0], 0.0 = "not at all reactive (... default ...
  composition strategy)", 1.0 = "fully reactive"; "applications should write `alpha` to the reactive mask";
  "it is unlikely that a reactive value of close to 1 will ever produce good results. Therefore, we recommend
  clamping the maximum reactive value to around 0.9." Format `R8_UNORM`, render resolution (input table).
- Section on motion vectors (paragraph before "Reactive mask"): "all opaque, alpha-tested and alpha-blended objects
  should write their motion vectors for all covered pixels"; "The reactive mask is especially important for
  alpha-blended objects where writing motion vectors might be prohibitive, such as particles."
- Helper: `ffxDispatchDescUpscaleGenerateReactiveMask` takes "two versions of the color buffer, one containing
  opaque only geometry, and the other containing both opaque and alpha-blended objects" and uses "a
  luminance-based heuristic" (section "Reactive mask", automatic generation paragraph).
- Section "Transparency and composition mask": for "areas of raytraced reflections or animated textures"; "While
  the Reactive mask adjusts the accumulation balance, the Transparency & composition mask adjusts the pixel history
  protection mechanisms"; 0 = no change to the lock, 1 = "the lock for that pixel should be completely removed".
  Input table: the T&C mask "is a softer alternative compared to the reactive mask, as it only affects locks and
  color clamping, while the reactive mask reduces the influence of the history".
- Section "Camera jitter": "Jitter should be applied to *all* rendering. This includes opaque, alpha transparent,
  and raytraced objects."
- Section "Placement in the frame": before the upscale (render resolution): SSR, SSAO, denoisers, optional
  exposure; after: film grain, chromatic aberration, vignette, tonemapping, bloom, depth of field, motion blur;
  "for guidance purposes only". The FSR docs describe transparents as part of the jittered input colour; they do
  not describe a post-upscale transparency pass.
- MetalFX vs FSR: both masks are [0,1] with 1 = favour the current frame; Apple's wording for 1.0 is stronger
  ("ignore temporal history"), Apple gives no 0.9 clamp and no alpha rule, and explicitly warns against reusing a
  mask "tuned for another upscaler" (WWDC25 211). MetalFX has no counterpart of the T&C mask.

DLSS Super Resolution ("NVIDIA DLSS Super Resolution (version 310.6.0) Programming Guide", document revision
310.6.0, released March 2026;
https://github.com/NVIDIA/DLSS/blob/9981c6350dc58c0ce21f024fd65e31e851c31689/doc/DLSS_Programming_Guide_Release.pdf):
- Section 3.1 "Pipeline Placement": the evaluation "must occur during the post-processing phase of the rendering
  pipeline before tone mapping ... as close to the start of post processing as possible".
- Section 3.15 "Biasing the Current Frame": a 2D binary mask (`BiasCurrentColor`), "1.0" for masked pixels, same
  resolution as the colour input, for problematic assets such as "Small particles", "animated/scrolling texture",
  "Objects with missing motion vectors (many particle effects)"; "There may be increased aliasing within the mask
  borders"; and a NOTE that the buffer "has not been introduced for use with latest models and should not be used".
- Section 3.16 "Alpha Upscaling Support": experimental RGBA upscaling flag; "the RGB color should be premultiplied
  by alpha"; execution time expected "to increase by 15-25%".
- Section 9.4 "Future DLSS Parameters" lists an optional "Is-particle mask" and "Animated texture mask" for
  research purposes.
- The guide has no rule stating that particles must be rendered before or after DLSS (keyword search for
  "transparen" and "particle" in the extracted text).

DLSS Ray Reconstruction ("DLSS-RR Integration Guide", SWE-DLSS-001-PGRF;
https://github.com/NVIDIA/DLSS/blob/9981c6350dc58c0ce21f024fd65e31e851c31689/doc/DLSS-RR%20Integration%20Guide.pdf):
- 3.1 "Pipeline Placement": same rule as DLSS-SR; "Depth of Field absolutely needs to be after DLSS-RR".
- 3.4.10 "Transparency Overlay" (optional): "A buffer that has particles or other transparent effects rendered
  into it instead of passing it as part of the input color. Content in this buffer will not be denoised and
  upscaled only." Format: one 4-channel input "where RGB must be premultiplied with Alpha, Alpha channel is the
  blending factor", or two 3-channel inputs (colour + per-channel alpha).
- 3.4.11 "Color Before Transparency Guide" (optional): "Snapshot of noisy color buffer before any transparencies
  are rendered on top. The main purpose of this guide is to help with ghosting or disappearing particles"; must use
  the same image format as the noisy colour input.
- 3.4.1 "Diffuse Albedo": where an overlaid transparent surface dominates (strongly reflecting window or water)
  "it may be beneficial to blend albedos, normal, and roughness guides towards transparent surface values"; depth,
  normal and specular hit distance must be set "consistently based on either opaque background or transparent
  surface".
- 3.4.9 "Specular Hit Distance": "World Space distance between the Specular Ray Origin and Hit Point"; sky = FP16
  max; reflections from windows improve when depth/normal/hit distance are those of the window surface.
- Section 3.5 "Sampling and Noise", bullet "Resampling a noisy image" (guide pages 21-22): "one particularly tricky
  effect is screen space refraction implemented by resampling the color buffer. Resampling results in correlations
  between neighboring pixels"; advice: refract the guide buffers too, make motion vectors track the refracted
  background when possible ("Defaulting to background motion vectors is a sensible, but imperfect approximation"),
  otherwise dropout or a pre-denoise pass.
- MetalFX denoised scaler vs DLSS-RR: both expose a transparency overlay that is upscaled but not denoised and a
  specular hit distance; Apple's public text does not state premultiplication, a colour-before-transparency guide
  or any refraction guidance. Do not assume the MetalFX inputs behave like the DLSS-RR ones: measure.

---

## A. Raster transmission (Khronos)

Spec sources (glTF repo `main` at 8846b1aa, read 2026-11-18; the four README files):
- TR = https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_transmission/README.md
- VOL = https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_volume/README.md
- IOR = https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_ior/README.md
- DISP = https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_materials_dispersion/README.md

Implementation source (glTF-Sample-Renderer pinned at commit ff4031768b89e6bc3becb2121e158ce22e88d3e0, 2026-11-18):
- SR = https://github.com/KhronosGroup/glTF-Sample-Renderer/blob/ff4031768b89e6bc3becb2121e158ce22e88d3e0/source/Renderer/
  (files `renderer.js`, `shaders/ibl.glsl`, `shaders/punctual.glsl`, `shaders/functions.glsl`,
  `shaders/material_info.glsl`, `shaders/pbr.frag`; line numbers below refer to that commit).

### A.1 What the specifications say

Ratification status (section "Status" of each README): all four say "Complete, Ratified by the Khronos Group"
(TR, VOL, IOR, DISP; DISP copyright line is 2024).

KHR_materials_transmission
- Scope: "infinitely-thin materials with no refraction, scattering, or dispersion" (TR, Overview). Thin = "really
  two surfaces back-to-back ... there is no average refraction, but in the presence of roughness there is refraction
  at the microfacet level", and the blur "will be modulated by the material's index of refraction" (TR, Transmission
  BTDF).
- `transmissionFactor` is "a percentage of all the light that penetrates a surface (i.e. isn't specularly reflected)
  rather than a percentage of the total light that hits a surface"; `transmissionTexture` uses the R channel, linear,
  multiplied by the factor (TR, Properties).
- Tint: because the surface is infinitely thin the absorption "is constant and equal to `1.0 - baseColor`"
  (TR, Tinting). BSDF: `base = mix(diffuse_brdf(baseColor), specular_btdf(α = roughness^2) * baseColor, transmission)`;
  "Optical transparency does not require any changes whatsoever to the specular term" (TR, Transmission BTDF).
- alphaMode: "The glTF `alphaMode` is used for alpha-as-coverage, NOT for physically-based transparency ... If
  alpha-as-coverage is not being used, the blend mode of the material should be set to "OPAQUE" even though it is
  transparent." and "alpha-as-coverage can still be used along with transmission" (TR, Blend Mode). So
  `alphaMode = BLEND` + transmission means: alpha is coverage of the surface (surface partly absent); transmission
  applies to the part of the surface that exists.
- Metals: with `metallicFactor = 1.0` "the value of `transmissionFactor` doesn't matter" (TR, Transparent Metals).
- Rasteriser guidance (TR, Implementation Notes, non-normative): "this extension does not dictate rendering
  algorithms" (Extending Materials); "correct ordering is not an absolute requirement when implementing this
  extension in realtime renderers, nor is rendering all potentially overlapping layers"; transmitting only the IBL
  "will often fall short of what a model's author intended. We recommend that client implementations aim to display
  at least opaque objects through a transmissive material. When that is not feasible, it may be preferable to fall
  back to simple alpha blending with 0 < alpha < 1."; figure caption: "The minimum expectation for a compliant
  renderer is to render only opaque objects ... Additional transparent layers may be rendered but are not required."

KHR_materials_volume
- `thicknessFactor`: "The thickness of the volume beneath the surface. The value is given in the coordinate space of
  the mesh. If the value is 0 the material is thin-walled. Otherwise the material is a volume boundary. The
  `doubleSided` property has no effect on volume boundaries. Range is [0, +inf)", default 0 (VOL, Properties).
  "A non-zero thickness switches from thin-walled to volumetric behavior. This requires a manifold/closed mesh"
  (VOL, Extending Materials).
- `thicknessTexture`: G channel, [0,1], multiplied by the factor (VOL, Properties).
- Thickness as a raster hint (VOL, Thickness Texture): "The thickness of a volume enclosed by the mesh is typically
  quite difficult to compute at run-time in a rasterizer ... this extension allows for the thickness of the volume
  to be baked into a thickness map"; "Any transformations applied to the mesh's node will also be applied to the
  thickness"; "Computing volumetric effects with a thickness map is a lossy process ... The estimation takes place
  at the entrance point ... The actual distance, however, varies with the angle of incidence"; "Ray-tracers should
  ignore the thickness texture and use the actual, ray-traced distance instead ... it is still necessary to check
  the `thicknessFactor` to determine whether the object is thin-walled or volumetric."
- `attenuationDistance`: "average distance that light travels in the medium before interacting with a particle.
  The value is given in world space. Range is (0, +inf)", default +Infinity; `attenuationColor`: "The color that
  white light turns into due to absorption when reaching the attenuation distance", default [1,1,1]
  (VOL, Properties). Note the mixed spaces: thickness in mesh space, attenuation distance in world space.
- Beer-Lambert (VOL, Attenuation): scattering is not defined, σ_s = 0 so σ_t = σ_a;
  `σ_t = -log(c) / d`; `T(x) = e^(-σ_t x)`; simplified `T(x) = c^(x/d)` with c = attenuationColor,
  d = attenuationDistance, x = distance travelled.
- Base colour vs absorption: "Base color changes the color of light at the volume boundary. Absorption occurs while
  the light is traveling through the volume" (VOL, Base Color and Absorption).
- Refraction: "Light rays falling through the volume boundary are refracted according to the index of refraction
  (IOR) given in `KHR_materials_ior`. ... If `KHR_materials_ior` is not available, the IOR is 1.5" (VOL, Refraction).
  Non-normative BTDF: half vector `H_TR = -normalize(η_i V + η_o L)`; three Fresnel cases including total internal
  reflection `F = 1` (VOL, Implementation).
- Requires an extension that lets light through, e.g. KHR_materials_transmission (VOL, Dependencies).

KHR_materials_ior
- `ior` default 1.5; valid values >= 1, plus the special value 0 (specular-glossiness compatibility mode: Fresnel
  MUST evaluate to 1.0, dispersion has no effect) (IOR, table and "Specular-Glossiness Backwards Compatibility Mode").
- `dielectric_f0 = ((ior - 1)/(ior + 1))^2`, 0.04 at 1.5 (IOR, Implementation, non-normative). Water is listed as
  1.33 (IOR, table).

KHR_materials_dispersion
- Depends on KHR_materials_volume (DISP, Dependencies). Parameter `dispersion` = `20 / V_d` (Abbe number), default 0
  = no dispersion; realistic range [0,1], larger values valid (DISP, table and following paragraph).
- Abbe number: `V_d = (n_d - 1) / (n_F - n_C)` with λ_F = 486.13 nm, λ_d = 587.56 nm, λ_C = 656.27 nm;
  Cauchy two-term `n(λ) = A + B/λ²`, `B = (n_d - 1) / (V_d (λ_F^-2 - λ_C^-2))`, `A = n_d - B/λ_d²`; closed form
  `n(λ) = max(n_d + (n_d - 1)/V_d * (523655/λ² - 1.5168), 1)` (DISP, Overview).
- Raster method (DISP, Implementation, non-normative): "trace volume transmission separately for each of color
  channel accounting for the per channel IOR"; green uses the material IOR; `n_F - n_C = (n_d - 1)/V_d`;
  GLSL: `float halfSpread = (ior - 1.0) * 0.025 * dispersion; vec3 iors = vec3(ior - halfSpread, ior, ior + halfSpread);`
  "The red channel will always have the smallest IOR value. In extreme cases, a clamp may be required to prevent
  this value falling below `1.0`." Also: "gemstones have many internal reflections, and dispersion alone is not
  enough to capture their look in a real-time rasterizer."
  (0.025 = 0.5 / 20: half of the spread with V_d = 20/dispersion — arithmetic from the formulas above.)

### A.2 What the Khronos glTF-Sample-Renderer does

Drawable classification (`SR/renderer.js` lines 749-810):
- `opaqueDrawables`: `alphaMode !== "BLEND"` AND no `KHR_materials_transmission` extension (and not a splat).
- `transparentDrawables`: `alphaMode === "BLEND"` AND no transmission extension (or a Gaussian splat).
- `transmissionDrawables`: every material that has the `KHR_materials_transmission` extension, regardless of
  alphaMode. (Classification is by presence of the extension, not by `transmissionFactor > 0`.)

"Opaque" framebuffer contents (`SR/renderer.js` lines 1100-1199): only when `transmissionDrawables.length > 0`:
1. bind `opaqueFramebufferMSAA`, viewport = `opaqueFramebufferWidth x opaqueFramebufferHeight`;
2. draw the environment map (define `TRANSMISSION_PASS 1`);
3. draw all `opaqueDrawables` (`renderpassConfiguration.transmission = true`);
4. depth-sort and draw all `transparentDrawables` (alpha-blended, non-transmissive) into the same target — the
   comment says "render all opaque and transparent drawables into a separate framebuffer";
5. `blitFramebuffer` (NEAREST) MSAA -> `opaqueFramebuffer` (resolve);
6. `generateMipmap(TEXTURE_2D)` on `opaqueRenderTexture`.
Transmissive drawables are NOT drawn into that framebuffer, so a transmissive object never shows another
transmissive object behind it (this matches the spec's "minimum expectation").

Framebuffer format (`SR/renderer.js` lines 119-120, 229-235): fixed 1024 x 1024 (`opaqueFramebufferWidth/Height`),
`RGBA` / `UNSIGNED_BYTE` (8-bit), `TEXTURE_MIN_FILTER = LINEAR_MIPMAP_LINEAR`, mag `NEAREST`, wrap `CLAMP_TO_EDGE`.
I.e. it is NOT viewport-sized and NOT HDR, the mip chain is the driver's `generateMipmap` (no GGX/gaussian
pre-filter), and off-screen lookups clamp to the edge texel. Whether the stored colour is tone-mapped or linear in
the lit path was not traced end to end (the unlit path stores `toneMapInverse(baseColor)`, `pbr.frag` lines
157-160): UNVERIFIED.

Main pass order (`SR/renderer.js` lines 1232-1393): environment -> opaque drawables -> transmission drawables
(sorted by depth with `sortPrimitivesByDepth`, each bound to `transmissionSampleTexture = opaqueRenderTexture`) ->
transparent drawables (sorted). Blend state in `drawPrimitive` (lines 2291-2302) depends only on alphaMode:
`BLEND` -> blending `SRC_ALPHA, ONE_MINUS_SRC_ALPHA` (alpha `ONE, ONE_MINUS_SRC_ALPHA`) with `depthMask(false)`;
otherwise blending disabled and depth writes on. Hence a transmissive OPAQUE-alphaMode surface is drawn WITHOUT
blending and with depth write: the fragment shader itself outputs background-sample + reflection.

Rough-transmission LOD (`SR/shaders/ibl.glsl` lines 70-76, `SR/shaders/functions.glsl` lines 84-89):

```glsl
float applyIorToRoughness(float roughness, float ior)
{
    // Scale roughness with IOR so that an IOR of 1.0 results in no microfacet refraction and
    // an IOR of 1.5 results in the default amount of microfacet refraction.
    return roughness * clamp(ior * 2.0 - 2.0, 0.0, 1.0);
}
vec3 getTransmissionSample(vec2 fragCoord, float roughness, float ior)
{
    float framebufferLod = log2(float(u_TransmissionFramebufferSize.x)) * applyIorToRoughness(roughness, ior);
    vec3 transmittedLight = textureLod(u_TransmissionFramebufferSampler, fragCoord.xy, framebufferLod).rgb;
    return transmittedLight;
}
```
- The roughness passed in is `materialInfo.perceptualRoughness` (`pbr.frag` lines 319-323), i.e. LOD =
  `log2(framebufferWidth) * perceptualRoughness * clamp(2*ior - 2, 0, 1)`. With the fixed 1024 width,
  roughness 1 and ior >= 1.5 selects LOD 10 = the 1x1 mip (arithmetic). Uses width only (x).

Refracted exit point (`SR/shaders/punctual.glsl` lines 140-153, `SR/shaders/ibl.glsl` lines 108-119):

```glsl
vec3 getVolumeTransmissionRay(vec3 n, vec3 v, float thickness, float ior, mat4 modelMatrix)
{
    vec3 refractionVector = refract(-v, normalize(n), 1.0 / ior);
    vec3 modelScale;
    modelScale.x = length(vec3(modelMatrix[0].xyz));
    modelScale.y = length(vec3(modelMatrix[1].xyz));
    modelScale.z = length(vec3(modelMatrix[2].xyz));
    // The thickness is specified in local space.
    return normalize(refractionVector) * thickness * modelScale;
}
```
- then `refractedRayExit = position + transmissionRay`; `ndcPos = projMatrix * viewMatrix * vec4(refractedRayExit, 1.0)`;
  `refractionCoords = (ndcPos.xy / ndcPos.w + 1.0) / 2.0`; sample the opaque framebuffer there.
- Observations from the code (not statements by Khronos): one refraction event at entry only (no second refraction
  at the exit interface); `modelScale` is a vec3 multiplied component-wise into the world-space direction;
  with `thickness == 0` the ray is zero and the sample is taken exactly at the fragment's own screen position
  (thin-walled: no macroscopic refraction, matching TR "Refraction"); there is no depth test of the sampled texel
  against the refracting surface, and no handling of exit points behind the camera (w <= 0) — CLAMP_TO_EDGE is the
  only off-screen behaviour.
- `refract()` returns the zero vector on total internal reflection (GLSL built-in behaviour: UNVERIFIED here from
  the GLSL spec text) and the code then normalizes it; with ior >= 1 entering from air this case does not occur.

Attenuation (`SR/shaders/punctual.glsl` lines 124-137; applied in `ibl.glsl` lines 122-124):

```glsl
vec3 applyVolumeAttenuation(vec3 radiance, float transmissionDistance, vec3 attenuationColor, float attenuationDistance)
{
    if (attenuationDistance == 0.0) { return radiance; }  // +inf is indicated by zero
    vec3 transmittance = pow(attenuationColor, vec3(transmissionDistance / attenuationDistance));
    return transmittance * radiance;
}
```
- `transmissionDistance = length(transmissionRay)` (= thickness * |scaled direction|), result
  `attenuatedColor * baseColor`. Final mix: `f_diffuse = mix(f_diffuse, f_specular_transmission,
  materialInfo.transmissionFactor)` (`pbr.frag` line 336), i.e. the transmitted light replaces the diffuse lobe.

Dispersion (`SR/shaders/ibl.glsl` lines 84-106): `halfSpread = (ior - 1.0) * 0.025 * dispersion; iors = vec3(ior -
halfSpread, ior, ior + halfSpread)`; loop over 3 channels, each with its own `getVolumeTransmissionRay`, own screen
coordinate and own `getTransmissionSample(...)[i]` (3 framebuffer taps, each LOD from its own ior). The ray length
used for attenuation is the last (blue) one — the source has a TODO saying green would be ideal.

Punctual lights through the volume (`pbr.frag` lines 474-505): `pointToLight -= transmissionRay` (light evaluated
at the exit point), `getPunctualRadianceTransmission` mirrors L about the surface and evaluates
`baseColor * D_GGX * V_GGX` with `applyIorToRoughness(alphaRoughness, ior)` (`punctual.glsl` lines 84-105), then
`applyVolumeAttenuation` when `MATERIAL_VOLUME`.

Thickness texture: `info.thickness = u_ThicknessFactor; info.thickness *= thicknessSample.g`
(`material_info.glsl` lines 308-319).

## C. Screen-space refraction for water/liquids (Unreal, Unity HDRP, Filament)

### C.1 Unreal Engine — Single Layer Water

Source: https://dev.epicgames.com/documentation/en-us/unreal-engine/single-layer-water-shading-model-in-unreal-engine
(page title says "Unreal Engine 5.9 Documentation"; read 2026-11-18).

- Definition (intro): "a cost-effective translucency method using a single depth layer".
- Pipeline position (section "Single Layer Water's Implementation"): custom render pass; Blend Mode "either Opaque
  or Masked"; it "runs after the base pass and deferred lighting, but before regular translucency rendering,
  post-processing, and everything else"; "The fully lit scene and depth are used as input to the Single Layer Water
  pass, and reading the buffers is how refraction and translucency is achieved for an Opaque or Masked material."
- Refraction (same section): "Refraction is also handled by the volume function, which reads the depth and color
  below the surface before distorting the samples."
- Steps listed (same section): optional downsample of scene colour and depth "for the refraction reads" ("can speed
  up rendering but gives a slightly blurry (or low resolution) appearance"); (1) all SingleLayerWater objects are
  rendered "into the GBuffer (including depth)"; (2) a compute shader tile-classifies water by GBuffer MaterialID;
  (3) the tiles drive an indirect-draw SSR pass into a separate buffer; (4) the tiles drive an indirect full-screen
  pass compositing reflection captures, sky and SSR on the water.
  => The water writes depth: it behaves as an opaque surface for everything later (regular translucency sorts
  against it, and — an inference, not stated on the page — it can have valid depth/motion for a temporal upscaler).
- Medium model (same section): "a homogeneous volume of a participating medium that uses scattering and Schlick
  Phase Functions". Inputs: Scattering Coefficients, Absorption Coefficients, PhaseG, Color Scale Behind Water.
- Absorption (section "Absorption Coefficients"): per-RGB coefficients; "Large coefficients attenuate light more
  quickly"; example values "Red =0.0033, Green = 0.0016, Blue = 0.0011"; the distance is "expressed in reciprocal
  meters ... dividing 1 by the absorption distance". The page gives NO explicit formula for transmittance versus
  water depth. That it is `exp(-(σa+σs) * distance)` over the path between the water surface and the scene depth
  behind it is UNVERIFIED (the engine shader source is not publicly readable without an Epic account; not consulted).
- "Color Scale Behind Water" "multiplies the luminance of the surfaces below the water"; purely visual; it does not
  project caustics or shadows (section "Color Scale Behind Water").
- Opacity "controls the ratio between the volume's ... BSDF and the surface's ... BRDF" (implementation section).
- Low-end/mobile: "reverts the material to a simple translucent material with no volume integration, or screen
  space reflections" (section "Single Layer Water Low-end Systems and Mobile Support").
- NOT stated on the page: how off-screen refraction samples are handled, how samples in front of the water surface
  are rejected, limits on decals/shadows under water, interaction with TSR/temporal upscaling. All UNVERIFIED.

### C.2 Unity HDRP — screen-space refraction

Docs (package com.unity.render-pipelines.high-definition 17.0; base URL
https://docs.unity3d.com/Packages/com.unity.render-pipelines.high-definition@17.0/manual/):
- `understand-refraction.html` ("How refraction works in HDRP"): per transparent pixel HDRP bends the view ray on
  entry using "simple shapes that approximate the object's internal dimensions (the refraction model)", bends it
  back on exit, then "uses the intersection of the light with a Proxy Volume that contains a projection of the
  rendered scene, to find the color".
- `refraction-models.html`: Sphere model — entry refraction with the surface normal, travel distance from "the
  diameter of the sphere", second refraction with "the sphere's surface normal"; Planar model — "a parallel plane to
  approximate the exit surface", and on exit "HDRP bends the light back so it has the same direction as the light
  that entered the object"; Thin = planar with thickness fixed "at 5mm".
- `how-hdrp-calculates-color-for-reflection-and-refraction.html` ("Default hierarchy") — the missing-background
  rule: (1) screen-space colour buffer if "the light intersects a position in screen space", (2) Reflection Probe
  cubemap if the object is in its Influence Volume, (3) sky cubemap/colour, (4) black. And: "The color buffer HDRP
  uses is the first color pyramid that contains only opaque objects, so refractive objects won't be visible through
  other refractive objects."
- `Override-Screen-Space-Refraction.html`: "Screen Weight Distance ... sets how quickly screen space refractions
  fades from sampling colors from the color buffer to sampling colors from the next level of the reflection and
  refraction hierarchy" — "to reduce visible seams ... between refracted colors from the screen, and refracted
  colors from probes or the Skybox".
- `Custom-Pass-buffers-pyramids.html` ("Depth pyramid and color pyramid generation in HDRP"): the colour pyramid
  used for refraction is generated "After the BeforePreRefraction injection point ... contains opaque objects and
  objects rendered in BeforePreRefraction and is used for Screen space reflections next frame and the refraction
  effect in the current frame"; each mip is built "by downscaling and blurring the previous level's color values".
- `Surface-Type.html`: Rendering Pass "Before Refraction: Draws the GameObject before the refraction pass. This
  means that HDRP includes this Material when it processes refraction"; "Low Resolution: Draws the GameObject in
  half resolution after the Default pass"; "Transparent Writes Motion Vectors", "Transparent depth
  prepass/postpass", "Depth Write" are opt-in per material; "Refraction Thickness ... in meters";
  "Transmittance Absorption Distance: ... the distance of the object at which the Transmittance Color affects light
  passing through this Material at full strength". The manual gives no formula.

Source code (Unity-Technologies/Graphics, `master` at 0efc28ea742b1966b9dd9cc4489e58b986a13faf):
- Absorption coefficient: `return -log(transmittanceColor + REAL_EPS) / max(atDistance, REAL_EPS);`
  (`TransmittanceColorAtDistanceToAbsorption`,
  https://github.com/Unity-Technologies/Graphics/blob/0efc28ea742b1966b9dd9cc4489e58b986a13faf/Packages/com.unity.render-pipelines.core/ShaderLibrary/VolumeRendering.hlsl
  lines 415-418). Transmittance: `preLightData.transparentTransmittance = exp(-bsdfData.absorptionCoefficient *
  refraction.dist);` (`.../Packages/com.unity.render-pipelines.high-definition/Runtime/Material/Lit/Lit.hlsl` line
  1309). Same Beer-Lambert form as glTF `c^(x/d)`.
- Shape models (`.../Packages/com.unity.render-pipelines.core/ShaderLibrary/Refraction.hlsl` lines 15-69):
  - Sphere: `R1 = refract(-V, normalWS, 1.0 / ior)`; `C = positionWS - normalWS * thickness * 0.5`;
    `dist = -dot(normalWS, R1) * thickness`; `P1 = positionWS + R1 * dist`; `N1 = SafeNormalize(C - P1)`;
    `R2 = refract(R1, N1, ior)`; out position P1, out ray R2.
  - Box/planar: `R = refract(-V, normalWS, 1.0 / ior)`; `dist = thickness / max(dot(R, -normalWS), 1e-5f)`;
    out position `positionWS + R * dist`, out ray `-V` (unchanged view direction).
- Screen-space evaluation (`Lit.hlsl` lines 1831-1898, comment block "Refraction process"):
  - proxy raycast from the exit point along the exit ray (`ScreenSpaceProxyRaycastRefraction`); on failure return
    with no contribution so the hierarchy falls back to the probe;
  - `weight = EdgeOfScreenFade(hit.positionNDC, _SSRefractionInvScreenWeightDistance) * hitWeight`; weight 0 =>
    "fall back on refraction probe";
  - roughness LOD: `transparentSSMipLevel = PositivePow(iblPerceptualRoughness, 1.3) * uint(max(_ColorPyramidLodCount - 1, 0))`
    (line 1313; comment: "Empirical remap to try to match a bit the refraction probe blurring for the fallback");
  - halo hack: `refractionOffsetMultiplier = max(0.0f, 1.0f - transparentSSMipLevel * 0.08f)` ("empirically set
    hack/modifier to reduce haloes of objects visible in the refraction");
  - foreground rejection: `refractionOffsetMultiplier *= (hitLinearDepth > posInput.linearDepth)` — "If the hit
    object is in front of the refracting object, we use posInput.positionNDC to sample the color pyramid";
    `samplingPositionNDC = lerp(posInput.positionNDC, hit.positionNDC, refractionOffsetMultiplier)`;
  - UV clamp against the pyramid limit scaled by `pow(2.0, 2.0 + ceil(abs(mipLevel)))` ("avoid potential leaks
    around the edges when the dynamic resolution is set to low");
  - `preLD = SAMPLE_TEXTURE2D_X_LOD(_ColorPyramidTexture, s_trilinear_clamp_sampler, samplingUV, mipLevel)`,
    multiplied by `GetInverseCurrentExposureMultiplier()` (pyramid is pre-exposed);
  - `specularTransmitted = (1.0 - F) * preLD.rgb * transparentTransmittance * weight` with `F = specularFGD`;
  - final: `diffuseLighting = lerp(diffuseLighting, specularTransmitted, transmittanceMask * _EnableSSRefraction)`
    (line 2081).

### C.3 Filament

Docs: https://google.github.io/filament/Materials.md.html (sections named below; read 2026-11-18).
Source: https://github.com/google/filament/blob/db806f90db1793bbf649f48c4bc31afc629bd1d6/shaders/src/surface_light_indirect.fs

- `refractionMode` (section "Blending and transparency: refractionMode"): `none | cubemap | screenspace`, default
  none; cubemap refracts only the IBL ("no scene objects will be refracted"); screenspace "allows opaque objects in
  the scene to be refracted"; "In `cubemap` mode, refracted rays are assumed to emerge from the center of the
  object and the `thickness` parameter is only used for computing the absorption ... In `screenspace` mode,
  refracted rays are assumed to travel parallel to the view direction when they exit the refractive medium."
- `refractionType` (section "Blending and transparency: refractionType"): `solid | thin`, default solid; "In
  `solid` mode all refracive objects are assumed to be a sphere tangent to the entry point and of radius
  `thickness`. In `thin` mode, all refractive objects are assumed to be flat and thin and of thickness `thickness`."
- Absorption (section "Absorption" and note "About `absorption`"): `color * e^(-absorption * distance)` where
  distance "is either `microThickness` or `thickness`"; "If no thickness/distance is specified, the computed color
  follows ... `color * (1 - absorption)`"; artist parameterisation
  `absorption = -ln(transmittanceColor) / atDistance`.
- Thickness (section "Micro-thickness and thickness"): `thickness` = "thickness of solid objects in the direction of
  the normal ... should be provided per fragment (e.g.: as a texture) or at least per vertex"; `microThickness` =
  shell thickness used with `thin`; "In solid volumes, `thickness` will also affect how light rays are refracted";
  "Currently `thickness` is not used when `refractionType` is set to `thin`".
- `transmission` (section "Transmission"): "what ratio of diffuse light is transmitted"; at 1 "the diffuse component
  is not visible anymore, only the specular component is".
- Dispersion (section "Dispersion"): "specified as 20/Abbe number", only with solid/volume refraction.
- Roughness (IOR tip): rough refractive materials "scatter light, creating a diffusion effect ... frosted glass".
- Shader (source lines 482-577, 692-715):
  - solid: `rr = etaIR * r_in - (etaIR * NoR_in + sqrt(max(k, 0.0))) * n` with `k = 1 - etaIR² sin²θ`;
    `d = thickness * -dot(n, rr)`; `ray.position = shading_position + rr * d`; exit fudge
    `n1 = normalize(NoR * rr - n * 0.5); ray.direction = refract(rr, n1, etaRI)` (comment "Sphere fudge").
  - thin: `d = uThickness / max(-dot(n, refract(r, n, etaIR)), 0.001)`; `ray.position = shading_position + rr * d`
    (or the shading position when no microThickness), direction unchanged.
  - screen-space lookup: `p = clipFromWorld * ray.position; uv = uvToRenderTargetUV(p.xy * (0.5 / p.w) + 0.5);
    t = textureLod(sampler0_ssr, vec3(uv, 0.0), lod).rgb;` — only the exit POSITION is projected (the exit direction
    is used only in cubemap mode), matching the doc sentence about rays parallel to the view direction.
  - absorption: `T = saturate(exp(-pixel.absorption * ray.d)); t *= T;`
  - roughness: `perceptualRoughness = mix(perceptualRoughnessUnclamped, 0.0, saturate(etaIR * 3.0 - 2.0))` ("an IOR of
    1.0 means no microfacet refraction and an IOR of 1.5 has full microfacet refraction"); screen-space
    `lod = max(0.0, (2.0 * log2(perceptualRoughness) + frameUniforms.refractionLodOffset) * invLog2sqrt5)` with
    `invLog2sqrt5 = 0.8614`.
  - final: `Ft *= pixel.transmission; Fd *= (1.0 - pixel.transmission)` (lines 864-868).
  - dispersion (solid only, lines 579-679): comment "HIGH-FIDELITY SPECTRAL DISPERSION (N=4) ... sampling four
    optimized wavelengths"; four `refractedRaySolidSphere` calls with per-wavelength IOR and four `textureLod`
    taps of the screen-space buffer; absorption uses one ray's distance (`r1.d`).
  - There is no explicit off-screen or foreground-occluder test in this function: the fallback for a missing
    background is whatever the sampler's address mode returns (address mode not checked: UNVERIFIED). Filament's
    documentation does not describe a probe fallback for screen-space refraction.

### C.4 Cross-engine summary (facts above, no new claims)

| | exit-point model | absorption | rough refraction | missing background |
|-|-|-|-|-|
| glTF-Sample-Renderer | entry refraction, `thickness * modelScale` along ray | `c^(x/d)` | `log2(width) * rough * clamp(2 ior - 2)` on driver mips | CLAMP_TO_EDGE only |
| Unity HDRP | sphere (2 refractions) / box / thin 5 mm | `exp(-(-log(c)/d) * dist)` | `rough^1.3 * (lodCount-1)` on blurred pyramid | edge fade -> reflection probe -> sky -> black; foreground hit => unrefracted sample |
| Filament | tangent sphere of radius thickness / thin slab | `exp(-absorption * d)` | `(2 log2(rough) + offset) * 0.8614` | none in shader (UNVERIFIED sampler mode) |
| Unreal SLW | reads scene depth+colour below the surface, then distorts | coefficients in 1/m, formula not published | not documented | not documented |

## D. GPU particles

### D.1 Gareth Thomas (AMD), "Compute-Based GPU Particle Systems", GDC 2014

Slides: original URL http://twvideo01.ubm-us.net/o1/vault/GDC2014/Presentations/Gareth_Thomas_Compute-based_GPU_Particle.pdf
(now 403); read through the Internet Archive copy
https://web.archive.org/web/20201111234933id_/http://twvideo01.ubm-us.net/o1/vault/GDC2014/Presentations/Gareth_Thomas_Compute-based_GPU_Particle.pdf
(37 slides; slide numbers below are PDF pages). Companion source: AMD GPUParticles11 sample,
https://github.com/GPUOpen-LibrariesAndSDKs/GPUParticles11 at commit 1f2ef4f0cf2025238c7823eede0ec0db7346efab
(`gpuparticles11/src/Shaders/*.hlsl`).

- Stages: Emit, Simulate, Sort, Rendering (rasterization or tiled) (slide 4).
- Data structures (slide 5): a fixed "Particle Pool" (position, velocity, age, colour, ...), a "Dead List"
  (`uint index`) and a "Sort List" (`uint index; float distanceSq`).
- Dead/alive list management:
  - Emit (slide 6): "Initialize Particles from Dead List" — `ConsumeStructuredBuffer<uint>`,
    `uint index = g_DeadList.Consume();`. Sample: `[numthreads(1024,1,1)]`, guarded by
    `id.x < g_NumDeadParticles && id.x < g_MaxParticlesThisFrame`, random values read from a random TEXTURE
    (`ParticleEmit.hlsl` lines 25-26, 58-93).
  - Simulate (slide 7): "Update Particles. Add alive ones to Sort List, add dead ones to Dead List" —
    `g_DeadList.Append(index)`, `g_SortList.IncrementCounter()`. Sample: one thread per pool slot
    (`[numthreads(256,1,1)]`), dead when `m_Age <= 0 || killParticle`, then `g_DeadListToAddTo.Append(id.x)`
    else appended to the alive list (`ParticleSimulation.hlsl` lines 78-80, 252-260).
  - The slides say NOTHING about determinism, stable compaction, or the order in which append/consume buffers
    hand out indices. (Absence checked over all 37 slides.) That D3D11 append/consume order is unspecified across
    threads is the natural reading but UNVERIFIED here from the D3D documentation.
- Depth-buffer collision (slides 8-10): options listed are primitives, heightfield, voxel data, depth buffer
  ([Tchou11] Halo Reach). Method: "Project particle into screen space; Read Z from depth buffer; Compare view-space
  particle position vs view-space position of Z buffer value; Use thickness value". Response: "Use normal from
  G-buffer. Or take multiple taps a depth buffer — Watch out for depth discontinuities".
  - Sample code (`ParticleSimulation.hlsl` lines 140-184): "Only do depth buffer collisions if the particle is
    onscreen, otherwise assume no collisions" (NDC x,y within (-1,1)); collision iff
    `viewZ_particle > viewZ_depth && viewZ_particle < viewZ_depth + g_CollisionThickness`; normal from three depth
    taps (cross product) with the comment "Ideally, we would use the normals from the G-buffer as this would be more
    reliable"; response `velocity = 0.3 * reflect(velocity, normal)`; a per-particle collision counter and a sleep
    state (`m_CollisionCount > 10 && length(velocity) < 0.01`, lines 186-190).
  - Limits visible in the source: off-screen particles never collide; a particle further behind the depth surface
    than the thickness passes through; occluded geometry does not exist; the depth is the current camera's.
- Sorting (slides 11-18): "Sort for correct alpha blending. Additive blending just saturates the effect. Bitonic
  sort parallelizes well on GPU"; sort list = `float2` (index, distanceSq). Per-tile variant (slide 27): each
  tile's culled particles land in LDS "in arbitrary order — Need to sort — Only sorting particles in tile rather
  than global list".
- Rasterization path (slides 19-21): `DrawIndexedIndirectInstanced()` / `DrawIndirectInstanced()`, vertex id =
  particle index, billboard in VS or GS, "Depth fade for soft particles"; "Heavy overdraw on large particles";
  half-size buffer has "Sorting issues" and "Loss of fidelity".
- Tiled rendering (slides 22-30): bin particles like Forward+ lights; coarse cull into 8x8 bins with
  `InterlockedAdd()` counters; per-tile cull (`numthreads[32,32,1]`, "Culling 1024 particles in parallel"); per
  pixel blend front-to-back with early out when "accum alpha > threshold"; composite onto the scene.
- Numbers reported by the author (slides 32-33, "AMD Radeon R9 290X @ 1080p"): rasterization 4.86 ms vs tiled
  3.15 ms (simulation 0.39, coarse culling 0.06, tile culling 0.43, render 1.60); second case 25.0 ms vs 5.1 ms.
  These are 2014 desktop-GPU figures: they are NOT transferable to an Apple TBDR GPU.

### D.2 Unreal Engine Niagara

- GPU collision sources: "When used with GPU emitters, the module will either use the scene depth or the global
  distance field to find collision surfaces." (Collision module row,
  https://dev.epicgames.com/documentation/en-us/unreal-engine/particle-update-group-reference-for-niagara-effects-in-unreal-engine,
  section "Collision Modules").
- Depth-buffer limits stated by Epic: "Typically, most used the Depth Buffer option, which generates a simulation of
  the environment. This is a low-cost, but also low-accuracy solution. The shapes are not accurately portrayed, and
  if a particle goes off the screen it disappears immediately." Ray-traced alternative: works "whether the emitter
  and its particles are on-screen or off, or hidden behind an object", but "The calculation is asynchronous, so the
  Niagara collision will be one frame behind."
  (https://dev.epicgames.com/documentation/en-us/unreal-engine/gpu-raytracing-collisions-in-niagara-for-unreal-engine, intro).
- Older Cascade wording: "Since the module uses the Z-Depth buffer from the GPU, you automatically collide with any
  visible geometry."
  (https://dev.epicgames.com/documentation/en-us/unreal-engine/1.5---gpu-particles-with-scene-depth-collision?application_version=4.27).
- Determinism (emitter property): "This setting toggles whether the random number generator (RNG) will be
  deterministic or non-deterministic globally ... deterministic means that the RNG will return results for the same
  configuration of the emitter, as long as the delta time is not variable. Any changes to the emitter's individual
  scripts will adjust the results." "Random Seed: If the Determinism setting is enabled, this is an emitter-based
  seed". "Requires Persistent ID: ... all particles emitted will be assigned a persistent ID."
  (https://dev.epicgames.com/documentation/en-us/unreal-engine/emitter-settings-reference-for-niagara-effects-in-unreal-engine,
  "Emitter Properties Item"). Note the scope: Epic defines determinism of the RNG only, conditional on a fixed
  delta time; the page does not promise bit-identical GPU simulation, nor deterministic results with depth
  collision.
- Sorting (sprite/mesh renderer): Sort Mode = None / View Depth ("depth to the camera's near plane") / View
  Distance ("distance to the camera's origin") / Custom Ascending / Custom Descending (per-particle attribute);
  "Sort Only When Translucent"; emitter-level "Sort Order Hint"
  (https://dev.epicgames.com/documentation/unreal-engine/render-module-reference-for-niagara-effects-in-unreal-engine,
  "Sorting" rows).
- Not found in Epic's documentation: thickness parameter of the Niagara depth collision, dead/alive list or
  compaction scheme of GPU emitters. UNVERIFIED.

### D.3 Unity Visual Effect Graph (package com.unity.visualeffectgraph 17.0)

Base URL https://docs.unity3d.com/Packages/com.unity.visualeffectgraph@17.0/manual/
- `Block-CollideWithDepthBuffer.html`: "makes particles collide with a specific Camera's depth buffer. This is
  especially useful for fast moving particles like sparks or rain drops where precise collision is not as
  important." Settings: Camera (Main/Custom); "Surface Thickness": "Infinite: Sets the thickness of the colliding
  surface to be infinite" or Custom; Radius Mode (None / From Size / Custom); Rough Surface; inputs Bounce,
  Friction, Lifetime Loss. Limitation: "When using the Opaque blend mode, particles write to the depth buffer. In
  this scenario, this block will make the particles collide with their own depth, leading to an unstable behavior."
  The page does not describe off-screen behaviour (UNVERIFIED for Unity).
- `Context-OutputSharedSettings.html`:
  - Sort: "it uses an additional compute pass"; "Auto: ... Unity automatically sets sorting to On for the
    non-commutative blend modes Alpha and Premulitplied Alpha"; "Off: ... When you use this mode, enable Indirect
    Draw, and use the Alpha or Premultiplied Alpha blend mode, this causes a flickering effect. This is because the
    particle order for each frame is not deterministic."; "The more particles VFX Graph needs to sort, the more
    resources the sorting process uses"; enabling sorting enables Indirect Draw.
  - Sort Mode: Distance To Camera / Youngest in Front / Camera Depth / Custom (Sort Key).
  - Indirect Draw: "the system only outputs alive particles as opposed to outputting all particles and culling dead
    ones in the vertex shader".
  - Generate Motion Vectors: with a transparent output an Alpha Threshold port appears "because motion vectors
    cannot be blended".
  - "Exclude From TU And AA [HDRP]": "whether the render pipeline excludes particles from temporal upscalers (TU)
    and temporal anti-aliasing (AA). This is useful when particles look blurry when TAA is enabled and especially
    useful for fast moving particles."
- Seeds: "The Visual Effect Graph uses this value to initialize a random number generator per component. The system
  seed is generally constant but it can regenerate, if you enable Reseed on Play" (`Operator-SystemSeed.html`);
  per-particle `seed` attribute (`Operator-GetAttributeSeed.html`); "Random Seed" / "Reseed On Play" on the
  component (`VisualEffectComponent.html`). Fixed step: "Fixed Delta Time"; "Exact Fixed Time: ... update the
  visual effect multiple times per frame if the frame time is longer than the Fixed Time Step ... resource
  intensive" (`VisualEffectGraphAsset.html`).
- Unity's own statement is therefore: without sorting, the compacted (indirect) alive order is NOT deterministic
  frame to frame — order-dependent blending flickers. This is the primary-source basis for requiring either a sort
  or a stable (slot-ordered) compaction before alpha blending.

### D.4 What the sources do and do not establish

- Established: pool + dead list + alive/sort list; emission consumes dead indices; simulation re-appends; alpha
  blending needs a per-frame sort (bitonic in AMD's sample; a compute pass in Unity); depth collision = project,
  compare view depth with a thickness window, normal from G-buffer or depth taps, off-screen => no collision
  (AMD) or particle killed (Epic's description of UE); unsorted compacted order is non-deterministic (Unity).
- Not established by any source read: a "stable compaction" algorithm, bit-reproducible GPU simulation across
  runs/devices, behaviour under a jittered or dynamically-scaled depth buffer, behaviour when the depth buffer is
  reverse-Z/infinite far. These are design obligations for the plan, to be proven by tests.

## E. Deferred decals with a visibility buffer / clustered resolve

### E.1 id Software — "The devil is in the details: idTech 666" (Tiago Sousa, Jean Geffroy, SIGGRAPH 2016)

Source: https://advances.realtimerendering.com/s2016/Siggraph2016_idTech6.pptx (slide text + speaker notes, read
in memory; same deck as https://advances.realtimerendering.com/s2016/Siggraph2016_idTech6.pdf). Slide numbers =
deck slide numbers.

- Frame (slide 3): Pre-Z ~0.5 ms; "Opaque Forward Passes: Prepare cluster data; Textures composite, compute
  lighting; Output: L-Buffer, thin G-Buffer, feedback UAV" ~6.5 ms; deferred passes ~2.0 ms; "Transparency:
  Particles light caching, particles / VFX, glass" ~1.5 ms (authors' console numbers, "approximated").
- Cluster structure (slides 4-8): derived from Olsson12 / Persson13; "Just works: Transparent surfaces — No need for
  extra passes or work; Independent from depth buffer; No false positives across depth discontinuities". Built on
  the CPU, "1 job per depth slice", "Logarithmical depth distribution"; "An item can be: light, environment probe
  or a decal"; "Item shape is: OBB or a frustum (projector)"; refinement "N planes vs cell AABB" in clip space.
- Decal data per cluster (slide 7): "Offset list: 64 bits x Grid Dim X x Grid Dim Y x Grid Dim Z"; "Item list:
  32 bits x 256 x Worst case (...)"; per offset element "Offset into item list, and light / decal / probe count";
  per item element "12 bits: Index into light list; 12 bits: Index into decal list; 8 bits: Index into probe
  list"; "Grid resolution is fairly low res: 16 x 8 x 24"; "False positives: Early out mitigates".
  => limits implied by the bit widths: 4096 decal indices, 4096 light indices, 256 probe indices; "256" items per
  cell worst case as written on the slide.
- Hotspot quoted (slide 8): "~300 light sources, ~1.2k decals".
- Decals (slide 10): "Decals embedded with geometry rasterization"; "Just Works: Normal map blending; Linear correct
  blending for all channels; Mipmapping / Anisotropy *; Transparency; Sorting; 0 drawcalls"; "8k x 8k decal atlas;
  BC7". Speaker note for the asterisk: "Have to compute your own derivatives, but just works across geometry edges
  and depth discontinuities".
- Projection and atlas (slide 11): box projected with `MdecalProj = Mscale * Mdecal^-1` (OBB extents e0,e1,e2,
  position p); per-decal atlas scale & bias:
  `const float4 albedo = tex2Dgrad( decalsAtlas, uv.xy * scaleBias.xy + scaleBias.zw, uvDDX, uvDDY );`
  note: "we don't concatenate scale and bias into matrix, as we rely on normalized uv coordinates for fragment
  clipping".
- Limits and LOD (slide 12): "Manually placed by artists, including blending setup"; "Limited to 4k per view
  frustum; Generally 1k or less visible"; "Lodding: Art setups max view distance; player quality settings affect
  view distance"; "Works on dynamic non-deformable geometry: apply object transformation to decal".
- Shading loop (slide 17): `for each decal in cell { early out fragment check; Read textures; Blend results }` then
  `for each light in cell {...}` — decals modify surface parameters before lighting, in the same shader.
- Glass (slides 15, 22): "the haze / condensation / blood – is all decaling modifying surface properties";
  "Rough glass approximation: Top mip is half res, 4 mips total; Gaussian kernel (approximate GGX lobe); Blend mips
  based on surface smoothness; Refraction transfers limited to 2 per frame for performance; Surface
  parameterization / variation via decals".
- Particles (slides 23-24): "Decoupled Particle Lighting": render a quad per particle into a lighting atlas
  ("32x32, 16x16, 8x8" adaptive), "Final particle is still full res. Loads lighting result with a Bicubic kernel."
- NOT in the deck: the exact normal-blending formula (only "Normal map blending" and "Blend results"), the
  ordering rule between overlapping decals (only the word "Sorting"), how `uvDDX/uvDDY` are computed. UNVERIFIED.

### E.2 Drobot — "Improved Culling for Tiled and Clustered Rendering" (SIGGRAPH 2017, Call of Duty: Infinite Warfare)

Source: https://advances.realtimerendering.com/s2017/2017_Sig_Improved_Culling_final.pdf (page numbers) and the
speaker notes in https://advances.realtimerendering.com/s2017/2017_Sig_Improved_Culling_final.pptx.

- Scope: a culling/data-structure talk. Entities include "decals [SOU16], reflection probes [SOU16], volumetrics"
  (intro notes); "F+ shaders do all rendering: Lights, Probes, SSR, Shadows, Decals" (notes of the measurement
  slide, with "64 reflection probes in view, 256 lights in view").
- Flat bit array (PDF pp. 14-15): "Collection of bits – Nth bit representing visibility of Nth entity from global
  list; Simple traversal – iterate through bits; Memory / Entity bound – mostly used in per-frustum context";
  hierarchical containers make a wavefront "process entities multiple times if same entities are in different
  containers ... Ideally scalarize on entity level. This requires ordered containers - Flat Bit Arrays".
  "Flat Data Containers can be scalarized on stored entity level: Light / Probe / Decal idx" (p. 19).
  => iteration order through a bit array is the global entity index order: ordering between overlapping decals can
  be made deterministic by sorting the global list (inference from the data structure; Drobot states the ordered
  property for scalarization, not for decal blending order).
- Z-binning (PDF p. 30 and notes): CPU "Sort lights by Z; Set uniformly distributed bins over total possible depth
  range; Generate 2 x 16bit LUT with MIN / MAX light ID within each bin"; notes: "Index by linear depth; Bins have
  uniform width; Sort entities by distance to camera; ... MIN | MAX ID format; Value of MAX|0 marks an empty bin".
  Trade-off table (notes: "Different data structures have different pros and cons"): tiles suffer at depth
  discontinuities, clusters cost memory scaling with Z.
  Note the tension: Z-binning wants the global list sorted by view depth, whereas a stable decal blend order wants
  it sorted by an artist priority. The talk does not discuss this for decals.
- Conservative depth from derivatives (PDF p. 56): "Derivatives will most likely trigger WQM! Make sure your lane
  wide operations behave correctly".
- Future work (PDF p. 70): "Extend proxies to more rendering entities: Complex shape decals".
- The talk contains NOTHING on decal normal blending, decal mip selection or decal derivative artefacts (keyword
  search of slide text and notes). Any claim attributing such content to Drobot 2017 would be wrong.
- Performance numbers in the talk are PS4/GCN-specific (e.g. cluster rasterizer "0.90 ms ... 256 lights ...
  60x40x32 (PS4)", p. 57): not transferable.

### E.3 Visibility buffer notes (Wolfgang Engel / The Forge) and clustered decals (MJP)

- Engel, "Triangle Visibility Buffer" (2018-03),
  http://diaryofagraphicsprogrammer.blogspot.com/2018/03/triangle-visibility-buffer.html:
  - shading steps: "Get drawID/triangleID at screen-space pixel position; Load data for the 3 vertices from the IB
    and then the VB; Compute the partial derivatives of the barycentric coordinates – triangle gradients;
    Interpolate vertex attributes at pixel position using gradients"; derivatives from [Schied] Appendix A Eq. (4):
    `d = 1.0 / determinant(float2x2(v[2] - v[1], v[0] - v[1])); db_dx = float3(v[1].y - v[2].y, v[2].y - v[0].y,
    v[0].y - v[1].y) * d; db_dy = float3(v[2].x - v[1].x, v[0].x - v[2].x, v[1].x - v[0].x) * d;` — "calculated
    without intrinsics to preserve as much precision as possible".
  - section "How about Deferred Decals?": "the equivalent of Deferred Decals can be implemented after the
    Visibility Buffer fill, fetching triangle and normal data from the Visibility Buffer and applying the end result
    in the back-buffer similarly to a Deferred Decal system." (He first suggests "an async compute-driven texture
    synthesis system" instead.) No derivative, ordering or blending detail is given.
  - "For transparent objects, we still have to use traditional Forward+ by sorting draw calls back-to-front".
  - In the comments of the same post (author "MJP", 2018-03-31; a comment, not Engel's text): "you can also bin the
    decals (in tiles, clusters, or some other data structure) and apply them during your shading pass in the same
    way you would apply lights. Doing this requires either atlasing your decal textures or having bindless texture
    access ... it prevents you from having to write/blend your decal properties into a G-Buffer, since the blending
    is done in registers. You're also not restricted to fixed-function blending equations".
  - The Forge README (https://github.com/ConfettiFX/The-Forge/blob/master/README.md) has no decal notes (keyword
    search).
- Matt Pettineo (MJP), "Bindless Texturing for Deferred Rendering and Decals",
  https://therealmjp.github.io/posts/bindless-texturing-for-deferred-rendering-and-decals/ and sample
  https://github.com/TheRealMJP/DeferredTexturing/blob/20788a8f0f8a1406c01bbdb7ce18ef36bb5bf3b9/BindlessDeferred/Shading.hlsl:
  - gradients in deferred texturing: "you can't rely on automatic mip selection via screen-space UV gradients ...
    The gradients computed in a pixel shader will be wrong for quads that span multiple triangles, and in a compute
    shader they're not available at all"; reconstructing them from neighbours is "somewhat tricky ... You have to
    be careful not to 'walk off the triangle'"; "positional gradients ... can be useful for things like gobos,
    decals, filterable shadows"; he stores depth gradients to reconstruct position gradients (section before
    "Non-MSAA Shading").
  - clustered decals (section "Decals"): "You just need to build a per-cluster list of decals, iterate over the list
    in your shading pass, and apply the decal according to its projection"; blending "based on the alpha channel
    from the color texture"; "you can accumulate surface normals by reorienting the decal normals[19]" ([19] =
    Blending in Detail).
  - sample code (`Shading.hlsl` lines 152-222): cluster decal mask = `DecalElementsPerCluster` 32-bit words
    (`MaxDecals = 64`, `AppSettings.cs` lines 100-101), iterated with `firstbitlow`; decal UV gradients computed
    analytically from the SURFACE position gradients, not from screen-space differences of decal UVs:
    `positionNeighborX = PositionWS + PositionWS_DX` -> transform into decal space -> `uvDX = saturate(neighborUV)
    - decalUV` -> `SampleGrad(AnisoSampler, decalUV, uvDX, uvDY)`; blend `normalWS = lerp(normalWS, decalNormalWS,
    decalBlend)` (plain lerp in the sample).
  - author's cost numbers (GTX 970, ~11 decals covering most of the screen: deferred pass 1.50 -> 2.00 ms): not
    transferable.

### E.4 Unreal Engine — DBuffer decals

Sources: DM = https://dev.epicgames.com/documentation/en-us/unreal-engine/decal-materials-in-unreal-engine ,
DA = https://dev.epicgames.com/documentation/en-us/unreal-engine/decal-actors-in-unreal-engine (read 2026-11-18).

- Two methods (DM intro): "Accumulate all decals in the DBuffer, which stores the base color, normal, and roughness
  information before the BasePass. Then sample the DBuffer in BasePass materials." or "Blend decals directly to
  the GBuffer after the BasePass but before lighting." DBuffer is the UE5 default.
- Cost structure (DM "Performance Implications"): DBuffer decals "require depth prepass to be active"; "Each
  material which utilizes the DBuffer has additional code"; cost driven by "Screen coverage and material
  complexity".
- Blend (DM "Stain Blend Mode"): "DBuffer decals lerp between color values such that (OutputColor = SourceAlpha +
  Dest(1-Alpha))"; only Translucent / Alpha Composite blend modes (DM, material setup).
- Ordering (DM "Sort Order"): "Higher values will appear on top of lower values"; DA: "Setting too many sort values
  on too many different decals prevents those decals from being sorted via state, which can harm performance."
  With DBuffer material expressions: "DBuffer decals must be sorted, and only one can be displayed on the surface
  at any given time. Overlapping DBuffer decals do not blend together." (DM, "DBuffer Material Expressions" /
  legacy stain section).
- Receiver control (DM "Decal Response"): per receiving material — None / Color Normal Roughness / Color /
  Color Normal / Color Roughness / Normal / Normal Roughness / Roughness.
- Normals (DM "Normal Reprojection"): "DBuffer decals must reproject normals from the previous frame ... normals can
  only be written to or read from in a given frame, not both ... the DBuffer is sampled too early to sample
  anything but the prepass depth"; off by default (`r.Decal.NormalProjectionEnabled`); fallback "extracts the
  normal from the depth buffer"; artefact: "facetting".
- Emissive and AO "never use the DBuffer system but are implemented by additional draw calls" (DM).
- The 2x2 derivative artefact (DA "The 2x2 block artifacts fix"): "Decals may have 2x2 pixels block artifacts on
  edges"; fix: the "Decal Derivative" node "returns the derivatives on the X and Y axis of the decal's default
  texture coordinates necessary for anisotropic texture filtering, but computed differently than using the
  hardware's default and DDX/DDY nodes, to avoid this 2x2 pixel block artifact"; "must be used carefully as it has
  a very big performance impact"; "DecalMipmapLevel doesn't support custom UV". Epic does not publish HOW the node
  computes the derivatives (UNVERIFIED).
- Other limitations listed (DA "Current limitations", legacy text): "Normal blending is currently not wrapping
  around the object."
- Epic's docs give no per-cluster limit: UE decals are rasterised boxes ("The decal is rendered by rendering a box
  around the decal affecting area", DA), not clustered.

### E.5 The derivative artefact and its fixes, as stated by the primary sources

- Cause (MJP): hardware pixel-shader gradients are finite differences inside a 2x2 quad; they "will be wrong for
  quads that span multiple triangles" — at a depth discontinuity the reconstructed position, hence the projected
  decal UV, jumps between quad neighbours, which selects a tiny mip (the "2x2 pixels block artifacts on edges"
  named by Epic). The same happens at the decal's own border when UVs are clamped/wrapped or the atlas rect changes.
- Fixes documented:
  1. Compute your own derivatives and use `tex2Dgrad` / `SampleGrad` — idTech 666 (slide 10 note + slide 11 code),
     "works across geometry edges and depth discontinuities".
  2. Derive decal UV gradients analytically from the surface's own position gradients (MJP sample): the surface
     gradients come from the G-buffer pass (stored depth gradients) — in a visibility buffer they come from the
     triangle (Engel/Schied barycentric derivatives), so they never cross a depth discontinuity.
  3. A special derivative node at a "very big performance impact" (Unreal, method undisclosed).
- Not found in the primary sources read: explicit rules for clamping gradients at the decal box border, atlas
  gutter/padding sizes, or anisotropy limits inside an atlas. UNVERIFIED — design and test obligations.

## F. Normal blending for decals / detail normals

### F.1 Barré-Brisebois & Hill, "Blending in Detail" (2012-07-10)

Source: https://blog.selfshadow.com/publications/blending-in-detail/ (section names in parentheses). In all
snippets `n1` = base, `n2` = detail, both unpacked to [-1,1] unless noted; `r` is the result before repacking.

| method | formula as printed in the article | section |
|-|-|-|
| Linear | `r = normalize(n1 + n2)` | "Linear Blending" |
| Overlay | on PACKED [0,1] values: `r = n1 < 0.5 ? 2*n1*n2 : 1 - 2*(1 - n1)*(1 - n2); r = normalize(r*2 - 1)` | "Overlay Blending" |
| Partial derivative | `pd = n1.xy/n1.z + n2.xy/n2.z; r = normalize(float3(pd, 1))`; robust form `r = normalize(float3(n1.xy*n2.z + n2.xy*n1.z, n1.z*n2.z))`; for fading between materials `pd = lerp(n1.xy/n1.z, n2.xy/n2.z, blend)` | "Partial Derivative Blending" |
| Whiteout | `r = normalize(float3(n1.xy + n2.xy, n1.z*n2.z))` | "Whiteout Blending" |
| UDN | `r = normalize(float3(n1.xy + n2.xy, n1.z))` | "UDN Blending" |
| RNM | `t = base*float3(2,2,2) + float3(-1,-1,0); u = detail*float3(-2,-2,2) + float3(1,1,-1); r = t*dot(t,u)/t.z - u` (packed inputs); recommended normalised form `r = normalize(t*dot(t, u) - u*t.z)` | "The Nitty Gritty" |

- RNM derivation ("The Nitty Gritty"): rotate the detail normal u by the shortest-arc quaternion taking the
  geometric normal s = [0,0,1] onto the base normal t:
  `q = 1/sqrt(2(s·t + 1)) [s × t, s·t + 1]`; reduced form
  `r = t'/t'_z (t'·u') - u'` with `t' = [t_x, t_y, t_z + 1]`, `u' = [-u_x, -u_y, u_z]`.
- Stated properties wanted ("Detail Oriented"): "Logical: the operation has a clear mathematical basis"; "Handles
  identity: if one of the normal maps is flat, the output matches the other normal map"; "No flattening: the
  strength of both normal maps is preserved".
- Stated behaviour of each: Linear "'flattening' both the base orientations and the details ... when one of the
  inputs is flat ... we get a shift towards [0, 0, 1]"; Overlay "still processing the channels independently ...
  no rationale"; PD handles the flat case but "detail remains subdued over the surface of the cone", yet "it does
  work well when used to fade between materials"; Whiteout: "detail is more apparent ... flat normals still act
  intuitively"; UDN: cheaper, "leads to some detail reduction over flatter base normals".
- Caveats for RNM ("Devil in the Details"): the length of u is preserved only if t is unit length — "unlikely to
  hold true in practice due to quantisation, compression, mipmapping and filtering ... we recommend normalising";
  "there's a singularity when the z component of the base normal is -1"; "z should be >= 0, but this is not always
  true of the output of our method" (matters when re-encoding to two-component maps: "clamp z to 0 and
  renormalise").
- Cost table ("Start Your Engines", SM3.0 ALU instructions): Linear 5, Overlay 9, PD 7, Whiteout 7, UDN 5, RNM 8
  (6 without normalisation), Unity 8 — with the authors' own caveat that "Giving representative performance figures
  is an impossible task".
- Recommendation ("Conclusions"): "Linear and Overlay blending have no redeeming value when it comes to detail
  normal mapping. Even when GPU cycles are at a premium, UDN represents a better option"; "Whether you see any
  benefit from Whiteout over UDN could depend on your textures and shading model"; "RNM can make a difference in
  terms of retaining more detail, and at a similar instruction cost".
- Scope limit stated by the authors: they focus on "adding micro details to surfaces" (detail maps on the same UV
  unwrap) and "haven't covered fading strategies". The article does NOT treat projected decals whose tangent frame
  differs from the receiver's.

### F.2 Mikkelsen, "Surface Gradient–Based Bump Mapping Framework", JCGT 9(3), 2020

Source: https://jcgt.org/published/0009/03/04/ (paper PDF https://jcgt.org/published/0009/03/04/paper.pdf;
section/equation/listing numbers from the paper).

- Core equations: perturbed normal `n' = n - ∇_S H` (Eq. 5); surface gradient from a volume gradient
  `∇_S H = ∇H - n (n · ∇H)` (Eq. 6).
- Why it composes (Section 3): the surface gradient "is a linear operator" and "does not depend on the underlying
  parameterization"; `∇_S(s0 H0 + ... + sn Hn) = s0 ∇_S H0 + ... + sn ∇_S Hn` (Eqs. 13-14). Framework: "1. Bump
  scales are applied by scaling each surface gradient ... 2. All surface gradients are added together into a final
  surface gradient ... 3. Finally, a resolve is done by normalizing the difference between the initial unit length
  surface normal and the accumulated surface gradient".
- Listing 1: `float3 ResolveNormalFromSurfaceGradient(float3 surfGrad) { return normalize(nrmBaseNormal - surfGrad); }`
- Tangent-space normal -> derivative: `d = (-m_x/m_z, -m_y/m_z)` (Eq. 15); two-channel form
  `(-m_x, -m_y) / sqrt(max(ε, 1 - m_x² - m_y²))` (Eq. 16); Listing 2 `TspaceNormalToDerivative` clamps with
  `scale = 1.0/128.0`: `z_ma = max(abs(vM).z, scale*max(abs(vM).x, abs(vM).y)); return -float2(vM.x, s*vM.y)/z_ma;`
  — derivative range [-128,128], "a maximum angle of 89.55°". `gFlipVertDeriv` depends on whether (0,0) is the
  upper-left corner and what positive green means (text after Listing 2).
- Listing 8: `float3 SurfgradFromVolumeGradient(float3 grad) { return grad - dot(nrmBaseNormal, grad)*nrmBaseNormal; }`
- Decal projector (Section 4.5): "ideally processed as a volume bump map"; with projector frame x, y, z the volume
  gradient is `∇H = ∂H/∂u · x + ∂H/∂v · y`. Listing 15:
  `float3 SurfgradFromDecal(float2 deriv, float3 axisX, float3 axisY) { float3 grad = deriv.x*axisX + deriv.y*axisY; return SurfgradFromVolumeGradient(grad); }`
  with "axisX, axisY: X- and Y-axes of decal projector. Same space as normal"; for an upper-left texture origin
  "invert the second sampling coordinate and negate deriv.y".
- Combining several decals (Section 4.5): "just as the surface gradient is a linear operator, the same is true for
  the volume gradient. Thus, we do not have to perform the projection to the surface ... per decal. Instead, we can
  accumulate the volume gradient of each decal one by one and only project onto the surface at the very end ...
  particularly useful in a scenario where decals are processed prior to having access to the initial normal n, such
  as before running a G-buffer pass." Footnote 2: the projector's spatial falloff can be applied "as a bump scale
  applied to either the surface gradient or the volume gradient".
- Criticism of common practice (Section 4.5, Figure 6): "Today's game engines typically apply decal projectors by
  using the negated projector direction as the normal to be perturbed, then later blend the result with the normal
  of the embedded surface ... it leads to inferior quality when applied to a curved surface or when the projector
  direction is misaligned with the normal of the embedded surface".
- Relation to Blending in Detail (Section 4.2): PD, Whiteout and UDN "assume that both normal maps are assigned to
  the same unwrap"; Table 1 gives their surface-gradient variants (PD: a and b; WO: `(a_x, a_y, a_z·b_z)` and
  `(b_x, b_y, a_z·b_z)`; UDN: a and `(b_x, b_y, a_z)`), each converted with Listing 2, summed and resolved. "WO and
  UDN are empirical." RNM (Eq. 18) "corresponds directly to post-resolve bump mapping described in Section 4.6 ...
  unlike our post-resolve approach, the RNM method does not provide a solution that supports multiple unwraps,
  object-space normal maps, or volume bump maps. Despite these limitations, it is very efficient".
- Post-resolve bump mapping (Section 4.6): after one resolve, `nrmBaseNormal` is replaced by the resolved normal
  and a second set of bumps is applied — the order-dependent alternative to pure accumulation.
- What the paper does NOT give: an alpha-"replace" rule for decals that should override (not add to) the
  receiver's normal detail. Accumulation is additive by construction; attenuating the base surface gradient by
  (1 - decalAlpha) before adding the decal's is a design choice, UNVERIFIED against any primary source read here.

### F.3 Consequence for a clustered decal resolve (facts only)

- Blending in Detail's formulas are defined for two tangent-space maps on the SAME frame; a projected decal has its
  own frame, so RNM/Whiteout/UDN need the decal normal expressed in the receiver's tangent frame first (or use the
  surface-gradient route, which needs only the projector axes and the receiver normal — Mikkelsen Listing 15).
- A visibility-buffer resolve has the receiver's interpolated normal and world position available in the same
  shader that iterates the cluster's decals, which is the situation Mikkelsen's "accumulate ... and only project
  onto the surface at the very end" addresses.
- Shipping precedents read here: MJP's sample uses a plain `lerp` of world-space normals; idTech 666 only says
  "Normal map blending ... Linear correct blending for all channels"; Unreal DBuffer stores a world normal and
  lerps by alpha. None of them documents RNM or surface gradients for decals.

---

## Claims the plan must not make without measurement

Each item is something NOT established by the primary sources above (or established only for other hardware).

MetalFX / temporal
1. "A reactive-mask value of X removes particle/glass ghosting" — Apple gives the range and the meaning of 0 and 1
   only; no alpha rule, no 0.9 clamp (that is FSR's text), and warns against masks "tuned for another upscaler".
   Measure ghosting and aliasing per mask policy on the actual scaler version.
2. "The reactive mask is sampled at input (or output) resolution / in channel R / with format R8Unorm" — not
   stated in the SDK 27.2 header. Verify by API validation and a probe image.
3. "Setting the mask to 1.0 has no cost in aliasing" — DLSS documents "increased aliasing within the mask borders"
   for its equivalent; Apple documents nothing. Measure edge quality inside masked regions.
4. "Refracted pixels can keep the background's (or the glass surface's) motion vectors without artefacts" — only
   NVIDIA comments on this (background vectors are "sensible, but imperfect"); nothing from Apple. Measure with a
   moving camera and an animated refractor.
5. "transparencyOverlayTexture is premultiplied / input-resolution / jittered / composited after denoise" — Apple
   states only linear RGB in [0,inf), alpha in [0,1] = opacity, "only upscaled and not denoised". Everything else
   (premultiplication above all) must be probed; do not copy the DLSS-RR convention.
6. "Rendering particles after the upscale at output resolution is better/worse than before it" — Apple documents
   only the before-upscale model (+ reactive mask); cost, depth-test mismatch (jittered low-res depth vs
   output-res particles) and soft-particle quality must be measured on device.
7. Any millisecond cost of the temporal scaler with the reactive mask enabled, or of the denoised scaler with the
   overlay enabled (DLSS's "15-25%" figure is for a different feature on different hardware).
8. "macOS 26 and 27 behave the same" for `reactiveTextureUsage` vs `reactiveMaskTextureUsage` and for the new
   content-offset / jittered-MV / output-res-MV flags (27.0 only).

Refraction / transmission
9. "One mip chain of the opaque colour approximates GGX rough transmission" — the Khronos sample uses driver
   mipmaps and `log2(width) * roughness * clamp(2 ior - 2)`, HDRP uses `roughness^1.3 * (lods-1)` on a blurred
   pyramid, Filament a different log formula, idTech a 4-mip gaussian chain from half-res: three different
   empirical remaps. Pick one and validate against a reference (path tracer or multi-sample BTDF), per roughness.
10. "The pyramid costs N ms / M MiB" on a TBDR GPU (mip generation = extra render passes or compute; tile
    load/store behaviour) — no source gives Apple numbers. Measure with the per-pass GPU timers.
11. "Clamp-to-edge is an acceptable off-screen fallback" — it is what the Khronos sample does; HDRP instead fades
    to probes/sky. The visible seam must be judged on the real scenes (camera at grazing angles to water).
12. "No foreground leaking" — only HDRP documents a depth comparison that rejects hits in front of the refractor.
    Without it, objects in front of glass/water bleed into the refraction: needs an explicit test scene.
13. "Thickness-based absorption matches a ray-traced reference" — Khronos calls the thickness map "a lossy
    process"; the error versus the RT path already in the engine must be measured, not assumed small.
14. "Dispersion costs only 3 taps" — it is 3 refraction rays + 3 LOD computations + 3 samples in the Khronos
    sample (Filament uses 4 wavelengths); measure the shader cost, and the noise/aliasing under the upscaler.
15. "Transmissive objects seen through transmissive objects are handled" — every raster source read excludes them
    (Khronos minimum expectation, HDRP "won't be visible"); idTech limits "refraction transfers" to 2 per frame.
16. "Single-layer water with depth write is compatible with decals / Hi-Z / motion vectors in this engine" — the
    Unreal page describes the approach, not its interaction with a visibility buffer or a two-phase Hi-Z.

GPU particles
17. Any particle count / simulation ms / sort ms on Apple silicon — the only numbers read are R9 290X @ 1080p
    (2014). Bitonic-sort cost, and tiled-compute rendering versus rasterisation on a TBDR, must be measured
    (the "tiled is faster than rasterization" conclusion is for an immediate-mode desktop GPU).
18. "The simulation is deterministic" — Epic promises only a deterministic RNG under fixed delta time; Unity states
    that unsorted compacted order "is not deterministic". Determinism (same seed => same state hash across runs,
    across `--force-family apple9`, across thread-group sizes) is a property to be proven by a readback test.
19. "Compaction is stable" — no source describes a stable compaction; atomics-based append is order-free. If the
    design depends on stable order (for blending without a sort, or for reproducibility), prove it with a negative
    control (an order-perturbing variant must fail the check).
20. "Depth-buffer collision is robust" — sources state the limits: off-screen = no collision (AMD) or particle lost
    (UE), a thickness window is required, normals from depth taps break at discontinuities, particles that write
    depth collide with themselves (Unity). Behaviour with reverse-Z infinite far, jittered depth and dynamic
    resolution is not covered anywhere: test it.
21. "Half-resolution particles are free of artefacts" — AMD's slide lists "Sorting issues" and "Loss of fidelity";
    HDRP's Low Resolution pass disables depth write/motion vectors. Measure quality and the upsample cost.

Decals
22. "N decals per cluster cost X ms" — idTech (console, ~1.2k decals in a hotspot) and MJP (GTX 970, ~11 decals)
    numbers are not transferable; measure the resolve-pass delta on Sponza-class content with the pass timers.
23. "Analytic decal gradients remove all border artefacts" — the sources establish the cause and the direction of
    the fix (own derivatives + SampleGrad); atlas bleeding at rect borders, anisotropy in an atlas and gradient
    behaviour at the projector's box faces are not documented. Needs an image test with a negative control
    (hardware/implicit LOD must show the artefact).
24. "Cluster bit masks give a stable decal order" — true only if the global decal list order is itself stable and
    is not re-sorted by view depth every frame (Z-binning sorts by distance). State the sort key and test overlap.
25. "RNM (or surface-gradient accumulation) is visibly better than lerp/UDN for decals" — Blending in Detail's
    comparison is for same-UV detail maps and its cost table is SM3.0 instruction counts; Mikkelsen shows one
    figure. Compare on the engine's content; also check the RNM `t.z = -1` singularity and negative-z outputs.
26. "Decals work on transmissive / refractive surfaces and particles for free" — idTech claims it for a forward
    clustered renderer; in a visibility-buffer + separate transparency path each path must be shown to iterate the
    cluster list.
27. Memory of the decal atlas / bindless table and its residency cost under Metal 4's explicit residency model —
    no source covers it.

General
28. Any statement of the form "as in Unreal/Unity/DOOM, this costs ~N ms": all quoted figures are for other GPUs,
    APIs and years. Per project rule, hardware numbers come only from `bench/` and the report JSON.

---

## Source index (all read 2026-11-18)

Local
- `<MetalFX>/MTLFXTemporalScaler.h`, `MTLFXTemporalDenoisedScaler.h`, `MTLFXFrameInterpolator.h` (SDK 27.2)

Apple
- https://developer.apple.com/documentation/metalfx/mtlfxtemporalscalerbase/reactivemasktexture
- https://developer.apple.com/documentation/metalfx/mtlfxtemporaldenoisedscalerbase/transparencyoverlaytexture
- https://developer.apple.com/videos/play/wwdc2025/211/ , https://developer.apple.com/videos/play/wwdc2022/10103/

Khronos
- glTF extensions TR / VOL / IOR / DISP (URLs in A); glTF-Sample-Renderer @ ff403176

AMD / NVIDIA
- FidelityFX-SDK @ 7539ae8b `Kits/FidelityFX/docs/techniques/super-resolution-temporal.md`, `super-resolution-upscaler.md`
- NVIDIA/DLSS @ 9981c635 `doc/DLSS_Programming_Guide_Release.pdf` (rev 310.6.0), `doc/DLSS-RR Integration Guide.pdf`
- GDC 2014 slides (archive.org copy) and GPUOpen GPUParticles11 @ 1f2ef4f0

Engines
- Unreal: single-layer-water-shading-model, gpu-raytracing-collisions-in-niagara, particle-update-group-reference,
  emitter-settings-reference, render-module-reference, decal-materials, decal-actors (dev.epicgames.com URLs above)
- Unity HDRP 17.0 manual pages and Unity-Technologies/Graphics @ 0efc28ea (`Refraction.hlsl`, `VolumeRendering.hlsl`,
  `Lit.hlsl`); VFX Graph 17.0 manual pages
- Filament `Materials.md.html` and google/filament @ db806f90 `shaders/src/surface_light_indirect.fs`

Papers / talks / write-ups
- idTech 666 (SIGGRAPH 2016), Drobot (SIGGRAPH 2017), Engel "Triangle Visibility Buffer" (2018), MJP "Bindless
  Texturing for Deferred Rendering and Decals" + DeferredTexturing @ 20788a8f
- Barré-Brisebois & Hill "Blending in Detail" (2012); Mikkelsen JCGT 9(3) 2020

Sources that could NOT be read as primary text (stated so above): Unreal engine shader source (Single Layer Water
absorption formula, "Decal Derivative" node internals, Niagara depth-collision thickness); the D3D11 append/consume
ordering specification; Filament's screen-space refraction sampler address mode.
