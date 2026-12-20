```json plan-ticket
{
 "id": "14",
 "title": "Lens dirt: the dirt image loaded by the bloom stage constructor through context.memory() and the separate additive term of the bloom composite",
 "epic": "F17.1",
 "kind": "integration",
 "roadmap": [
  "F17.1"
 ],
 "blocked_by": [
  {
   "id": "13",
   "why": "the composite pass, the stage file and shaders/post_bloom_source.h that the dirt variant extends exist only after it"
  },
  {
   "id": "04",
   "why": "BloomSettings::dirtPath and dirtIntensity (post_settings.h) and GPUBloomParams::strength and dirtIntensity (post_chain_layout.h) are what the stage and the kernel read (rules R1, R2)"
  },
  {
   "id": "15",
   "why": "it commits the uniform dirt image tools/testdata/f17_dirt128.png that the smoke run of this ticket loads"
  },
  {
   "id": "09b",
   "why": "tools/f17_smoke.py runs the L2 gate of this ticket"
  },
  {
   "id": "02",
   "why": "its helper f17_add_doctest registers the ctest f17_14_doctest and its glob builds src/platform/metal/post_f17_bloom_dirt.cpp"
  }
 ],
 "needs": ["gpu-window"],
 "decisions": [
  "D04",
  "D13"
 ],
 "lane": "bloom",
 "owns": [
  "src/renderer/post/bloom_dirt_math.h",
  "shaders/post_bloom_dirt.metal",
  "src/platform/metal/post_f17_bloom_dirt.h",
  "src/platform/metal/post_f17_bloom_dirt.cpp",
  "src/platform/metal/post_f17_bloom.cpp",
  "tests/f17/test_bloom_dirt.cpp",
  "tests/f17/14.cmake"
 ],
 "shares": [
  "src/platform/metal/post_f17_bloom.cpp"
 ],
 "anchors": [
  {
   "file": "src/platform/metal/metal_texture_manager.cpp",
   "find": "u32 MetalTextureManager::createTexture(const u8* rgba, u32 width, u32 height, bool sRGB) {",
   "why": "the engine's texture path: descriptor, context.memory().newTexture, staging allocation, enqueued blit upload"
  },
  {
   "file": "src/scene/texture_manager.cpp",
   "find": "stbi_uc* pixels = stbi_load(path.c_str(), &w, &h, &channels, 4);",
   "why": "the existing decode of an image file to four 8-bit channels and its release (the implementation of stb_image is compiled in src/scene/gltf_loader.cpp)"
  },
  {
   "file": "shaders/decal_texture.h",
   "find": "struct DecalTextureFetch {",
   "why": "the existing MSL wrapper of a sampled texture passed to a shared function"
  },
  {
   "file": "src/platform/metal/metal_context.h",
   "find": "void flushUploads();",
   "why": "the call that submits the enqueued loading-time uploads: the stage constructor calls it so the image is on the GPU before the first frame"
  },
  {
   "file": "src/main.cpp",
   "find": "LOG_ERROR(\"Fatal: %s\", e.what());",
   "why": "the handler that turns the exception of the stage constructor into the log line with its message and exit status 1 (open item B14, closed by this source)"
  }
 ],
 "tests": [
  {
   "id": "F17 14: dirt term is bloom times dirt times intensity",
   "level": "L1",
   "mutant": "drop the bloom factor (return dirt * intensity): the result for bloom (0.5, 1, 2), dirt (1, 0.5, 0.25), intensity 2 is (2, 1, 0.5) instead of (1, 1, 1)"
  },
  {
   "id": "F17 14: dirt is added after the mix",
   "level": "L1",
   "mutant": "add the term to the bloom before the mix: the result is (2.5, 3, 3.5) instead of (3.5, 4, 4.5)"
  },
  {
   "id": "F17 14: zero intensity returns the plain composite",
   "level": "L1",
   "mutant": "ignore the intensity (multiply by 1): the result is (3.5, 4, 4.5) instead of (1.5, 2, 2.5)"
  },
  {
   "id": "F17 14: dirt scale crops the longer side of the image",
   "level": "L1",
   "mutant": "drop the min with 1 in bloomDirtScale: bloomDirtScale(8, 4, 4, 4) is 2 instead of 1 (second mutant: exchange texSize and texOther: bloomDirtScale(4, 4, 8, 2) is 1 instead of 0.25)"
  },
  {
   "id": "F17 14: dirt coordinate is the cover-fit of the pixel centre",
   "level": "L1",
   "mutant": "ignore the scale in bloomDirtCoord (the stretch of the 2026-12-13 draft): bloomDirtCoord(0, 4, 0.5) is 0.125 instead of 0.3125 (second mutant: drop the half pixel: bloomDirtCoord(0, 4, 1) is 0 instead of 0.125)"
  },
  {
   "id": "F17 14: dirt is active only with an image and a positive intensity",
   "level": "L1",
   "mutant": "return hasImage alone: bloomDirtActive(true, 0) is true instead of false"
  },
  {
   "id": "F17 14: dirt sources use the engine paths",
   "level": "L1",
   "mutant": "remove the stbi_image_free call: the string stbi_image_free( is found 0 times instead of once (second mutant: call the dirt encode in the up passes too: the string ->encode( is found twice in post_f17_bloom.cpp instead of once; third mutant: compute the dirt coordinate in the kernel as (gid + 0.5) / size instead of calling the header: the string bloomDirtCoord(gid.x, params.dstWidth, sx) is found 0 times in the shader instead of once; fourth mutant: exchange the texture extents in the sx call, bloomDirtScale(params.dstWidth, params.dstHeight, dirt.get_height(), dirt.get_width()): the literal sx call is found 0 times instead of once (review 14-r3, m1); fifth mutant: swap u and v in the sample call, dirt.sample(kDirtLinear, float2(v, u)): the literal dirt.sample(kDirtLinear, float2(u, v)) is found 0 times instead of once (minor-pass check m1))"
  }
 ],
 "gates": [
  {
   "id": "BLM-S3",
   "level": "L2",
   "metric": "smoke run of the bloom with the uniform dirt image at intensity 1, judged by tools/f17_smoke.py: exit status, API-validation log against the allowlist, pipeline failures",
   "threshold": "exit status 0 with the line EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with a dirt path that does not exist: the stage constructor throws, the log names the file and the process exits with status 1 (a missing image is an error, never a silent bloom without dirt)",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "impulse", "--bloom", "on", "--bloom-dirt-intensity", "1", "--bloom-dirt", "tools/testdata/f17_dirt128.png"],
   "expect_exit": 0,
   "expect_regex": "^EXIT 0$",
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "impulse", "--bloom", "on", "--bloom-dirt-intensity", "1", "--bloom-dirt", "tools/testdata/f17_no_such_dirt.png"],
   "control_expect_exit": 1,
   "control_expect_regex": "f17_no_such_dirt",
   "timeout": 600
  },
  {
   "id": "BLM-S5",
   "level": "L2",
   "metric": "smoke run of the bloom with the dirt image loaded at intensity 0 (the image is decoded and uploaded, the composite takes the kernel of ticket 13), judged by tools/f17_smoke.py: exit status, API-validation log against the allowlist, pipeline failures",
   "threshold": "exit status 0 with the line EXIT 0, no log line outside the allowlist, 0 pipeline failures",
   "control": "the same argv with --bloom-dirt CMakeLists.txt, a file that opens and is no image: the factory statement of ticket 13 lets it through, the constructor of BloomDirt throws, the log holds --bloom-dirt: cannot decode CMakeLists.txt and the process exits with status 1 (the one run that reaches the decode refusal; review 14-r2, M1). A decoder that does not check the result of stbi_load ends with status 0 and fails the control; a constructor that always refuses fails the gate",
   "argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "impulse", "--bloom", "on", "--bloom-dirt-intensity", "0", "--bloom-dirt", "tools/testdata/f17_dirt128.png"],
   "expect_exit": 0,
   "expect_regex": "^EXIT 0$",
   "control_argv": ["{APP}", "--scene", "procedural", "--bench", "2", "--render-path", "visibility", "--geometry-path", "mesh", "--rt", "off", "--shadows", "off", "--lighting", "legacy", "--gi", "off", "--reflections", "off", "--ao", "off", "--lighting-denoise", "off", "--post", "--upscaler", "native", "--resolution", "1280x720", "--frames", "4", "--warmup", "0", "--fixed-timestep", "--no-ui", "--no-vsync", "--offscreen", "--pipeline-sync", "--post-fixture", "impulse", "--bloom", "on", "--bloom-dirt-intensity", "0", "--bloom-dirt", "CMakeLists.txt"],
   "control_expect_exit": 1,
   "control_expect_regex": "cannot decode CMakeLists",
   "timeout": 600
  }
 ],
 "state": "reviewed"
}
```

## Objective
`--bloom-dirt <file> --bloom-dirt-intensity <v>` adds the lens-dirt term of decision D04 to the bloom composite: an image
loaded once by the stage constructor through the engine's texture path, multiplied by the bloom and added after the mix, absent
by default.

## Contracts
- Decision D04 as amended on 2026-12-13 and 2026-12-17: lens dirt is a separate additive term, off by default and excluded
  from the energy gate; the term added to the composite is `dirt(uv) · bloom · dirtIntensity` (confirmed by [R134]
  `Shaders/UberPost.compute` lines 202–210, research `.scratch/f17/research/bloom.md` B36). The texture is **cover-fit** to
  the output, as [R134] does (`HDRenderPipeline.PostProcess.cs` lines 5696–5709, B37): scaled uniformly so that it covers
  the whole output, centred, the excess of its longer side cropped; it is never stretched (the 2026-12-13 mapping, replaced
  by the 2026-12-17 amendment). An 8-bit file is decoded from sRGB to linear: a declared convention, which no source read
  addresses (B39). This ticket adds: a linear filter, clamp-to-edge addressing, no mip levels (a dirt image larger than the
  output on screen is minified by the linear filter alone; a candidate with mips is out of scope).
- Cover-fit, for a W×H output and a dirt image of `tw × th` texels. The fraction of the image's width that the output
  shows is `sx = min(1, (W · th) / (H · tw))`, of its height `sy = min(1, (H · tw) / (W · th))`: when the image is
  relatively wider than the output (`tw / th > W / H`) then `sx < 1` and `sy = 1`, otherwise `sx = 1` and `sy ≤ 1`, and
  `sx = sy = 1` when the aspect ratios are equal. The image coordinate of output pixel (x, y) is
  `u = ((x + 0.5) / W) · sx + (1 − sx) / 2`, `v = ((y + 0.5) / H) · sy + (1 − sy) / 2` (the screen coordinate scaled about
  the centre 0.5: the shown window is `[(1 − sx) / 2, (1 + sx) / 2]` of the image). This is [R134]'s
  `scale.x = screenRatio / dirtRatio; offset.x = (1 − scale.x) · 0.5` (symmetric in y), with `screenRatio = W / H` and
  `dirtRatio = tw / th`.
- Formula, for output pixel (x, y) with `scene`, `bloom` and `strength` as in ticket 11:
  `dirt = image(u, v).rgb` at `u = bloomDirtCoord(x, W, bloomDirtScale(W, H, tw, th))`,
  `v = bloomDirtCoord(y, H, bloomDirtScale(H, W, th, tw))`;
  `out = bloomComposite(scene, bloom, strength) + bloom * dirt * dirtIntensity`. The term does not pass through the mix, so
  the energy gates of the bloom (ticket 16, BLM-1 … BLM-3, BLM-7, BLM-8) are measured without dirt and BLM-5 measures the term
  alone. BLM-5 uses a uniform image, so it measures the term and the sRGB decode, not the mapping: the mapping is proven on
  the CPU by cases 4 and 5 below and held to the header by the sites case (the shader holds the four call expressions of Contracts below once
  each, with their argument order, and the sample call `dirt.sample(kDirtLinear, float2(u, v))` once, and computes no
  coordinate of its own; review 14-r3, m1; minor-pass check m1).
- How the path reaches the stage (conventions rule R1, open item B3): `BloomSettings::dirtPath` (ticket 04; filled by the
  parser of ticket 03a from `--bloom-dirt`) is read from the `const PostSettings &` argument of `makePostBloomStage`, so the
  image is loaded in the stage constructor, before the first frame (rule O7: no GPU allocation in a measured frame). Two refusals, both
  with the path in the message (conventions rule R8): a file that cannot be **opened** is refused by the first statement of
  the factory, which ticket 13 kept from the stub of ticket 07 and which this ticket does not touch (`--bloom-dirt: cannot
  read <path>`); a file that opens and cannot be **decoded** as an image makes the constructor of `BloomDirt` throw
  `--bloom-dirt: cannot decode <path>`. The handler at the fifth anchor logs either and the process exits with status 1.
- With an empty `dirtPath` nothing of this ticket runs: no image, no pipeline request, the composite pass uses the kernel of
  ticket 13 and the image is the bloom without dirt, bit-identical by construction: the callback takes the branch of
  ticket 13, the same kernel with the same arguments (the sites case holds the call of `encode` to one place of the stage
  file; no gate compares two captures for this). With a path and `dirtIntensity` 0 the image is loaded
  (so a wrong path is still an error) and the composite uses the kernel of ticket 13. The parser of ticket 03a refuses
  `--bloom-dirt-intensity` above 0 without `--bloom-dirt` (stated in ticket 04).

**`src/renderer/post/bloom_dirt_math.h`** (shared C++/MSL, includes `renderer/post/bloom_math.h`; functions `POST_FN`;
everything in `namespace phosphor` in both languages, ticket 05; the minimum is the prelude macro `POST_MIN`, never a bare
`min`):
- `float bloomDirtScale(u32 outSize, u32 outOther, u32 texSize, u32 texOther)` =
  `POST_MIN((float(outSize) * float(texOther)) / (float(outOther) * float(texSize)), 1.0f)`: the fraction of the image's
  extent along one axis that the output shows (`sx` = `bloomDirtScale(W, H, tw, th)`, `sy` = `bloomDirtScale(H, W, th, tw)`);
- `float bloomDirtCoord(u32 pixel, u32 size, float scale)` =
  `(float(pixel) + 0.5f) / float(size) * scale + (1.0f - scale) * 0.5f`;
- `post_f3 bloomDirtTerm(post_f3 bloom, post_f3 dirt, float intensity)` = `bloom * dirt * intensity` (component-wise);
- `post_f3 bloomCompositeDirt(post_f3 scene, post_f3 bloom, post_f3 dirt, float strength, float intensity)` =
  `bloomComposite(scene, bloom, strength) + bloomDirtTerm(bloom, dirt, intensity)`;
- `bool bloomDirtActive(bool hasImage, float intensity)` = `hasImage && intensity > 0.0f`.

Test literals: scene (1, 2, 3), bloom (2, 2, 2), dirt (1, 1, 1), strength 0.5, intensity 1 → (3.5, 4, 4.5); the mutant that
adds the term before the mix gives (2.5, 3, 3.5); intensity 0 → (1.5, 2, 2.5)
(`python3 -I -c "s=(1,2,3); b=2; print([c*0.5+b*0.5+b for c in s], [c*0.5+(b+b)*0.5 for c in s], [c*0.5+b*0.5 for c in s])"` →
`[3.5, 4.0, 4.5] [2.5, 3.0, 3.5] [1.5, 2.0, 2.5]`); `bloomDirtActive(true, 1)` is true, `(true, 0)` and `(false, 1)` are
false. Cover-fit literals (exact in binary floating point, compared with `==`), computed by
`python3 -I -c "S=lambda o,oo,t,to: min(o*to/(oo*t),1.0); C=lambda p,n,s:(p+0.5)/n*s+(1-s)*0.5; print(S(8,4,4,4), S(4,8,4,4), S(4,4,8,2), S(4,4,2,8), S(1920,1080,16,9), S(1080,1920,9,16)); print(C(0,4,0.5), C(3,4,0.5), C(0,4,0.25), C(3,4,0.25), C(0,4,1.0), C(3,4,1.0), 8*4/(4*4), 4*8/(4*2))"`
→ `1.0 0.5 0.25 1.0 1.0 1.0` and `0.3125 0.6875 0.40625 0.59375 0.125 0.875 2.0 4.0`:
- case 4 (scale): an 8×4 output with a 4×4 image shows the whole width (`bloomDirtScale(8, 4, 4, 4)` = 1) and half the
  height (`bloomDirtScale(4, 8, 4, 4)` = 0.5); a 4×4 output with an 8×2 image shows a quarter of the width
  (`bloomDirtScale(4, 4, 8, 2)` = 0.25) and the whole height (`bloomDirtScale(4, 4, 2, 8)` = 1); equal aspect ratios
  (1920×1080 with 16×9) give 1 on both axes. The mutant without the min gives 2.0 for the first; the one with texSize and
  texOther exchanged gives `min(4.0, 1)` = 1 for the third;
- case 5 (coordinate): `bloomDirtCoord(0, 4, 0.5)` = 0.3125 and `(3, 4, 0.5)` = 0.6875 (the 4 output rows read the middle
  half of the image, from 0.25 to 0.75); `bloomDirtCoord(0, 4, 0.25)` = 0.40625 and `(3, 4, 0.25)` = 0.59375;
  `bloomDirtCoord(0, 4, 1)` = 0.125 and `(3, 4, 1)` = 0.875 (no crop: the pixel centre over the size). The stretch mutant
  gives 0.125 for the first.
- For the device fixture (1280×720 or 1920×1080 output, the 4×4 image of ticket 15) the image shows its whole width and the
  middle 0.5625 of its height (`python3 -I -c "print(min(1080*4/(1920*4),1.0), min(720*4/(1280*4),1.0))"` →
  `0.5625 0.5625`); the image is uniform, so the value read is the same everywhere.

**`shaders/post_bloom_dirt.metal`** starts with the first lines of ticket 05, includes first and the two using-directives
after them (review 14-r2, m1): `#include <metal_stdlib>`, `#include "renderer/post/post_prelude.h"`,
`#include "renderer/post/post_common_math.h"`, then the file's own headers `renderer/post/bloom_dirt_math.h`,
`renderer/post/post_chain_layout.h` (ticket 04) and `post_bloom_source.h` (ticket 13, which spells its Metal names with
`metal::` and so compiles in that position), then `using namespace metal;` and `using namespace phosphor;`. After them: one
file-scope sampler `constexpr sampler kDirtLinear(filter::linear, address::clamp_to_edge);` (normalised coordinates) and
one kernel with this parameter list, in the form of the four kernels of ticket 13 (a buffer bound by reference is in the
MSL `constant` address space; a texture handed to `BloomTextureSource` is `texture2d<float>`):
`kernel void post_bloom_composite_dirt(constant GPUBloomLevelParams &params [[buffer(0)]], constant GPUBloomParams &bloom [[buffer(1)]], texture2d<float, access::read> scene [[texture(0)]], texture2d<float> lower [[texture(1)]], texture2d<float, access::write> target [[texture(2)]], texture2d<float> dirt [[texture(3)]], uint2 gid [[thread_position_in_grid]])`
(for the composite pass `params.dstWidth`, `params.dstHeight` are the output size W, H, ticket 12; `bloom` has the fields
`strength` and `dirtIntensity`; the names `params`, `dirt` and `gid` are part of the literals the sites case counts).
It returns first when the thread is outside the destination, then computes, one statement per line and with this exact
spelling of each call (the sites case counts the four call expressions and the sample expression
`dirt.sample(kDirtLinear, float2(u, v))` as literal strings):
`float sx = bloomDirtScale(params.dstWidth, params.dstHeight, dirt.get_width(), dirt.get_height());`,
`float sy = bloomDirtScale(params.dstHeight, params.dstWidth, dirt.get_height(), dirt.get_width());`,
`float u = bloomDirtCoord(gid.x, params.dstWidth, sx);`, `float v = bloomDirtCoord(gid.y, params.dstHeight, sy);`,
`float3 d = dirt.sample(kDirtLinear, float2(u, v)).rgb;` and writes
`target.write(float4(bloomCompositeDirt(scene.read(gid).rgb, bloomUpsample(BloomTextureSource{lower}, gid.x, gid.y,
params.corrupt), d, bloom.strength, bloom.dirtIntensity), 1.0f), gid);` (the body of `post_bloom_composite` of ticket 13 with
the dirt term; alpha 1). The image size comes from the texture itself: no parameter block carries it.

**`src/platform/metal/post_f17_bloom_dirt.h/.cpp`**: `class BloomDirt` with
- `BloomDirt(MetalContext &, PipelineCache &, const std::string &path)`: requests the pipeline `post_bloom_composite_dirt`,
  creates one argument table (2 buffers, 4 textures), then loads the file: `stbi_load(path, &w, &h, &channels, 4)` (second
  anchor), one `MTL::PixelFormatRGBA8Unorm_sRGB` texture of `w × h`, one mip level, usage shader read, private storage,
  through `context.memory().newTexture(descriptor, MemoryCategory::Textures, "Bloom lens dirt")`; the bytes go through
  `stagingAllocate` → `enqueueUpload` (a `copyFromBuffer` blit, as at the first anchor) → `flushUploads` (fourth anchor); the
  decoded pixels are freed with `stbi_image_free`. When `stbi_load` returns null the constructor throws
  `std::runtime_error("--bloom-dirt: cannot decode " + path)` (the factory has already refused a file that does not open,
  so this is a file that is no image);
- `bool ready() const` (the pipeline is final); `void encode(rg::PassContext &, const BloomPassIO &,
  const GPUBloomLevelParams &, u64 bloomParamsAddress)`: one dispatch of the dirt kernel over the output;
- the destructor releases the texture with `context.memory().release(texture, MemoryCategory::Textures)`.

**Hook in `src/platform/metal/post_f17_bloom.cpp`** (three places, nothing else changes): (1) the stage constructor creates
`std::unique_ptr<BloomDirt>` from `settings.bloom.dirtPath` when that string is not empty; the `std::ifstream` statement
that ticket 13 kept at the start of the factory stays as it is and runs first (the literal `"--bloom-dirt: cannot read "`
still occurs once in the stage file, as case 2 of ticket 13's sites test requires, and the literal
`"--bloom-dirt: cannot decode "` once in `post_f17_bloom_dirt.cpp`); (2) `present` also requires `dirt->ready()` when `bloomDirtActive(dirt != nullptr, settings.bloom.dirtIntensity)`;
(3) in the callback, for `BloomPassKind::Composite` with dirt active, it
calls `dirt->encode(...)` in place of its own dispatch. The pass name, the accesses and the count of passes do not change
(the dirt image is a persistent read-only texture outside the graph). The address of the `GPUBloomParams` block is
`io.blocks->bloom`, read through the kept pointer inside the callback (ticket 13 already binds it).

## Steps
### Step 1 — Maths header with stubs and the seven tests (red)
- **Do:** Write `src/renderer/post/bloom_dirt_math.h` with the five functions as stubs: `bloomDirtScale` and
  `bloomDirtCoord` return 0, `bloomDirtTerm` returns `bloom`, `bloomCompositeDirt` returns `scene`, `bloomDirtActive`
  returns false. Write `tests/f17/test_bloom_dirt.cpp` with the seven cases and `tests/f17/14.cmake` with
  `f17_add_doctest(14 test_bloom_dirt.cpp)`. Cases 4 and 5 compare with `==` (the literals are exact binary fractions).
  The last case reads the source files of this ticket as text (a file that cannot be opened counts as an empty text): the
  shader holds `bloomCompositeDirt(` once and each of the four call expressions of Contracts once:
  `bloomDirtScale(params.dstWidth, params.dstHeight, dirt.get_width(), dirt.get_height())`,
  `bloomDirtScale(params.dstHeight, params.dstWidth, dirt.get_height(), dirt.get_width())`,
  `bloomDirtCoord(gid.x, params.dstWidth, sx)` and `bloomDirtCoord(gid.y, params.dstHeight, sy)` (the argument order is
  part of the count: a call with the texture extents or `sx`/`sy` exchanged is found 0 times; review 14-r3, m1), and the
  sample expression `dirt.sample(kDirtLinear, float2(u, v))` once (a sample with `u` and `v` swapped is found 0 times:
  `python3 -I -c "lit='dirt.sample(kDirtLinear, float2(u, v))'; print('float3 d = dirt.sample(kDirtLinear, float2(u, v)).rgb;'.count(lit), 'float3 d = dirt.sample(kDirtLinear, float2(v, u)).rgb;'.count(lit))"`
  → `1 0`; minor-pass check m1);
  `post_f17_bloom_dirt.cpp` holds `memory().newTexture(`, `stagingAllocate(`,
  `enqueueUpload(`, `flushUploads(`, `stbi_load(`, `stbi_image_free(`, `std::runtime_error(`, `"--bloom-dirt: cannot decode "`
  and `memory().release(` once each, and no `device()->newTexture(`; `src/platform/metal/post_f17_bloom.cpp` holds
  `->encode(` once and `bloomDirtActive(` twice (in `present` and in the callback, the two places of the hook that depend
  on the dirt being active). In this step the stage file is still the one of ticket 13, so both counts are 0.
- **Red:** `{TESTS} -tc="F17 14:*"` builds and reports `test cases: 7 | 0 passed | 7 failed`.
- **Green:** the red run above, recorded before any function body is written.
- **Stop if:** `post_f3` of ticket 05 has no component-wise product of two vectors, or the prelude has no `POST_MIN`.

### Step 2 — Shared maths and the kernel
- **Do:** Replace the five stubs and write `shaders/post_bloom_dirt.metal` as in Contracts.
- **Green:** `{TESTS} -tc="F17 14:*"` reports `7 | 6 passed | 1 failed` (the sites case still fails on the two host files);
  the writer build compiles the shader (conventions rule R9).
- **Stop if:** the kernel needs a sampler or a struct that `shaders/post_bloom_source.h` does not provide for the lower level;
  or the Metal compiler rejects `post_bloom_source.h` before the using-directives (quote the diagnostic: ticket 13 owns that
  header).

### Step 3 — Loader and hook
- **Do:** Write `post_f17_bloom_dirt.h/.cpp` and the three changes of the hook.
- **Green:** `{TESTS} -tc="F17 14:*"` → `7 passed`; `{TESTS} -tc="F17 13:*"` still reports `3 passed` (the stage file still
  holds one `dispatchThreadgroups(` and one `"--bloom-dirt: cannot read "`); `{TESTS} -tc="F17 07:*"` still reports
  `2 passed` (the factory keeps its declared return type and first parameter; conventions rule R9); `{SYNTAX}` passes.
- **Stop if:** `BloomSettings` has no `dirtPath`, or `makePostBloomStage` does not receive `const PostSettings &` (rule R1 is
  not in the code: name what is missing; do not add a field or a call to a file of ticket 03a, 04 or 07); or `{SYNTAX}`
  cannot find `<stb_image.h>` for a file under `src/platform/metal/` (report it; do not copy a decoder).

### Step 4 — Smoke on the device
- **Do:** `{PY} tools/f17_smoke.py plan --ticket 14 --argv-json build/f17-args/14.json`, `{ARGS} build/f17-args/14.json`
  (two entries, one per gate: the smoke plan lists gate commands only, ticket 09b); then the orchestrator at merge:
  `{PY} tools/f17_smoke.py run --ticket 14 --wait-lock`.
- **Green:** `ACCEPT BLM-S3` and `ACCEPT BLM-S5`; at merge `pass BLM-S3`, `pass BLM-S5`, `SMOKE PASS`. The smoke runs the two gate commands only; the two controls (the missing file of BLM-S3, the text file
  `CMakeLists.txt` of BLM-S5 that reaches `--bloom-dirt: cannot decode CMakeLists.txt`) run with the manifest rows of
  ticket 00b, not at merge (ticket 09b; review 14-r2, m2).
- **Stop if:** `{ARGS}` refuses an entry (quote the message); or a smoke run fails on a validation message or a pipeline
  failure (report the log line; do not change a gate).

**Unverified until the device, and the run that verifies each** (review 14-r2, M1: a check that only prose describes is
not a check):
1. the decode refusal on the device: the control of BLM-S5 (manifest row of ticket 00b), status 1 and the line
   `cannot decode CMakeLists`;
2. that the dirt texture and its staging memory are released (no leak) and that loading it allocates nothing in a measured
   frame (rule O7): no gate of this lane runs `leaks`, and a `leaks` argv cannot be a gate of this ticket (a device gate
   argv starts with `{APP}`, or with `{PY}`/`{NPY}` and a runner script). The `leaks` command of ticket 90b and
   the allocation row of ticket 94 (key `budget-memory` of ticket 93b) check both with every F17 effect on, once their
   option lists carry `--bloom-dirt tools/testdata/f17_dirt128.png --bloom-dirt-intensity 1` (request of this lane,
   round-2 note, to the closure lane);
3. the value of the term on the device: gate BLM-5 of ticket 16.

## Done when
ctest `f17_14_doctest` passes (`{TESTS} -tc="F17 14:*"` → `7 passed`), ctest `f17_13_doctest` and ctest `f17_07_doctest`
still pass after the hook, and `{SYNTAX}` and the `{ARGS}` command of step 4 exit 0 (writer, L0 and L1).
Orchestrator, L2: `SMOKE PASS` for ticket 14 (gates BLM-S3 and BLM-S5; their controls are run with the manifest rows of
ticket 00b). The value of the term on the device is gate BLM-5 of ticket 16.

## Out of scope
A dirt image with mip levels, a mapping other than the cover-fit of D04 as amended on 2026-12-17 (stretch, fit inside,
tiling), or a dirt term driven by anything other than the bloom (candidates).
The engine `TextureManager` and the bindless table (the dirt image is not a material texture). The runner key (ticket 15).
The dirt term in the level view (the pass `Post debug view` of ticket 13 shows a down level, which holds no dirt).

## Cold-read answer key
- Files touched: the seven files of `owns` (one of them the stage file of ticket 13, three places).
- First red test: `F17 14: dirt term is bloom times dirt times intensity`, which builds and fails by value in step 1 because
  the stub returns `bloom` unchanged ((0.5, 1, 2), not (1, 1, 1)); all seven cases fail.
- Command that proves the ticket is written: `{TESTS} -tc="F17 14:*"` reporting 7 passed, then `{SYNTAX}` and `{ARGS}`.
- How the dirt is mapped: cover-fit (`bloomDirtScale` per axis, then `bloomDirtCoord` about the centre), never stretched.
- Which refusal is whose: a file that does not open → the factory statement kept by ticket 13 (`cannot read`, control of
  BLM-S3); a file that is no image → the constructor of `BloomDirt` (`cannot decode`, control of BLM-S5).
- Stops: no vector product or no `POST_MIN` in the prelude; a missing wrapper in `post_bloom_source.h` or that header
  rejected before the using-directives; `dirtPath` or the factory argument missing, or `<stb_image.h>` not found by the
  syntax check; an argv refused by `{ARGS}`; a validation message or pipeline failure in a smoke run.
