```json plan-ticket
{
 "id": "23",
 "title": "Depth-of-field passes in the graph: dof_rules.h declares the five passes and the optional Post debug view, their transients and the parameter block, tested on the CPU",
 "epic": "F17.2",
 "kind": "integration",
 "roadmap": [
  "F17.2"
 ],
 "blocked_by": [
  {
   "id": "02",
   "why": "tests/f17/23.cmake registers the ctest f17_23_doctest through the helper f17_add_doctest that ticket 02 adds"
  },
  {
   "id": "22",
   "why": "the size rules (half size, mip levels, padding, tiles, reach, sample count), the corruption and view ids and GPUDofParams, which this header fills (rule R2), are defined there"
  },
  {
   "id": "04",
   "why": "DofSettings (enabled, maxRadiusPx) of post_settings.h is the input of dofPlan"
  },
  {
   "id": "03a",
   "why": "the pass-name constants of f17_names.h (the five depth-of-field names and kDebugView) and the enum PostDebugView are read from there; the seven corruption names this header maps are frozen in its closed list (rule R3)"
  }
 ],
 "needs": [],
 "decisions": [
  "D01",
  "D07",
  "D18"
 ],
 "lane": "dof",
 "owns": [
  "src/renderer/post/dof_rules.h",
  "tests/f17/test_dof_rules.cpp",
  "tests/f17/23.cmake"
 ],
 "anchors": [
  {
   "file": "src/renderer/opaque_pyramid_rules.h",
   "find": "inline rg::TextureRef addOpaquePyramidPass(",
   "why": "the existing portable declaration of a compute pass that writes a mip chain and reads its own lower levels"
  },
  {
   "file": "src/rendergraph/render_graph.h",
   "find": "TextureRef createTexture(const std::string& name, const TextureDesc& desc);",
   "why": "the builder call that creates each transient of the stage"
  },
  {
   "file": "src/rendergraph/render_graph.h",
   "find": "void setProfileShaders(const std::string& functions);",
   "why": "the builder call that names the kernels of each pass for the pass report"
  }
 ],
 "tests": [
  {
   "id": "F17 23: depth of field off declares nothing",
   "level": "L1",
   "mutant": "ignore DofSettings::enabled in dofPlan: the graph holds 5 passes instead of 0"
  },
  {
   "id": "F17 23: five passes in order",
   "level": "L1",
   "mutant": "declare the near tiles after the gather: the pass at index 2 is Post DoF gather instead of Post DoF near tiles"
  },
  {
   "id": "F17 23: transient sizes, formats and mip counts at 1920x1080",
   "level": "L1",
   "mutant": "create the layer textures at the half size without padding: their height is 540 instead of 544"
  },
  {
   "id": "F17 23: odd sizes round up",
   "level": "L1",
   "mutant": "compute the half size with size >> 1: the 1001x563 blur textures are 500x281 instead of 501x282"
  },
  {
   "id": "F17 23: accesses are dispatch-stage shader accesses and the graph compiles",
   "level": "L1",
   "mutant": "omit the read of the tile texture in the gather: Post DoF gather has three reads instead of four"
  },
  {
   "id": "F17 23: input and depth sizes are checked",
   "level": "L1",
   "mutant": "remove the depth size check: a 1280x720 depth with a 1920x1080 render size no longer throws std::invalid_argument"
  },
  {
   "id": "F17 23: parameter block",
   "level": "L1",
   "mutant": "fill sampleCount with 8 * rings: 24 instead of 49"
  },
  {
   "id": "F17 23: transient bytes",
   "level": "L1",
   "mutant": "count the radii texture at 8 bytes per texel: the 1920x1080 total is 45680880 instead of 42906480"
  },
  {
   "id": "F17 23: corruption names",
   "level": "L1",
   "mutant": "map dof-near-bleed to DOF_CORRUPT_FAR_BLEED: dofCorruptFromName returns 4 instead of 3"
  },
  {
   "id": "F17 23: only the three depth-of-field views select a view mode",
   "level": "L1",
   "mutant": "cast the enum without testing its value: dofViewMode(PostDebugView::BlurTiles) returns 5 instead of 0"
  },
  {
   "id": "F17 23: the debug view is a sixth pass with an output-sized RGBA16Float texture",
   "level": "L1",
   "mutant": "return the view texture as the stage output: with the view Coc, output is the view instead of the composite"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
A portable header declares the whole depth-of-field stage into the frame graph (five pass names plus `Post debug view` when
it is requested, the transients with their sizes, formats and mip counts, every access with its stage, the condition of
presence, the parameter block of rule R2), and CPU tests prove the declaration without a GPU.

## Contracts
- Decisions implemented: D01 (the stage is the first of the chain: it receives the pre-exposed reconstructed radiance at the
  output size, and depth at the render size), D07 as amended on 2026-12-13 (half-resolution layers **with a mip chain**, tile
  maximum, gather, full-resolution composite), D18 (half-float intermediates).
- Pattern: the first anchor. The header is portable (no Metal or Apple header), header-only, every function `inline`, in
  `namespace phosphor`. It includes `renderer/post/dof_math.h` (ticket 22), `renderer/post/post_settings.h` (ticket 04),
  `renderer/f17_names.h` (ticket 03a) and `rendergraph/render_graph.h`. The graph class is `rg::RenderGraph`.
- Pass names come from `phosphor::f17::pass` (`kCoc`, `kDofPrefilter`, `kDofNearTiles`, `kDofGather`, `kDofComposite`, and
  `kDebugView`, whose value is `Post debug view`); this header types no pass-name string. The **test** types the six expected strings: `Post CoC`, `Post DoF prefilter`,
  `Post DoF near tiles`, `Post DoF gather`, `Post DoF composite`, `Post debug view`.
- Rule R2: this header fills `GPUDofParams` of ticket 22 (`dofParams`). It fills nothing of a ticket-04 block: the frame
  jitter, the sizes of the image and the lens reach the kernels through `GPUPostChainParams` and `GPULensParams`, which
  ticket 06 fills.
- Rule R3 (open item E12): every capture source is an output-sized RGBA16Float texture. Signal 22 (`post-dof`) reads the
  composite output. Signal 25 (`post-coc`) reads the view texture of the pass `Post debug view` in its view `coc` (ticket
  03a, table of capture signals), because the radius texture is R16Float, a format the linear capture accepts only in
  scalar mode; the encoding of that view is stated in ticket 22 (`r = (red − green) · maxRadiusPx`). The stage adds
  `Post debug view` only when one of the views `coc`, `dof-near`, `dof-far` is requested. Ticket 03a folds the two requests
  into one value, `f17EffectiveDebugView`: the view of `--debug-post-view`, or `coc` when only capture signal 25 asks for
  it. Rule 10 of ticket 07: the view pass changes neither the stage output nor any other texture; putting the view on
  screen is the chain host's step (ticket 07a), not the stage's. The request is `DofPlan::viewMode`: it is fixed for a
  run, and it reaches the graph key through the chain plan and the chain configuration, not through the stage's version
  (ticket 24, `version()`: 1 when the seven pipelines are final, else 0, independent of the plan).

Types and functions:
- `struct DofPlan { bool present; u32 width, height, renderWidth, renderHeight; u32 halfWidth, halfHeight, paddedWidth,
  paddedHeight; u32 mipLevels, rings, sampleCount, tileReach, tilesX, tilesY; u32 viewMode; float maxRadiusPx; }` (all zero or false by default).
- `u32 dofViewMode(PostDebugView view)`: `DOF_VIEW_COC`, `DOF_VIEW_NEAR`, `DOF_VIEW_FAR` for `PostDebugView::Coc`,
  `DofNear`, `DofFar`; `DOF_VIEW_NONE` for every other value (the views of other stages select nothing here).
- `DofPlan dofPlan(const DofSettings &settings, u32 width, u32 height, u32 renderWidth, u32 renderHeight, u32 rings,
  PostDebugView view)`: `present = settings.enabled`; when present: `viewMode = dofViewMode(view)`,
  `halfWidth = dofHalfSize(width)` (same for the height),
  `mipLevels = dofMipLevels(settings.maxRadiusPx, rings)`, `paddedWidth = dofPaddedSize(halfWidth, mipLevels)` (same for the
  height), `sampleCount = dofSampleCount(rings)`, `tileReach = dofTileReach(settings.maxRadiusPx)`,
  `tilesX = dofTileCount(halfWidth)`, `tilesY = dofTileCount(halfHeight)`, the rest copied. When absent every field is zero
  or false. `rings` outside `kDofMinRings … kDofMaxRings` throws `std::invalid_argument`.
- `u32 dofPassCount(const DofPlan &)`: the number of passes `addDofPasses` declares: 0 when absent; 5 when present with
  `viewMode == DOF_VIEW_NONE`; otherwise 6.
- `GPUDofParams dofParams(const DofPlan &plan, u32 level, u32 corrupt)`: the ten size fields from the plan, `corrupt` and
  `level` copied, `viewMode = plan.viewMode`, `pad` 0.
- `u64 dofTransientBytes(const DofPlan &)`: the sum of the table below (bytes per texel × texels over every mip; the view
  row only when `viewMode != DOF_VIEW_NONE`); 0 when absent.
- `u32 dofCorruptFromName(std::string_view name)`: `"coc-sign"` → `DOF_CORRUPT_COC_SIGN`, `"dof-radius-half"` →
  `DOF_CORRUPT_RADIUS_HALF`, `"dof-near-bleed"` → `DOF_CORRUPT_NEAR_BLEED`, `"dof-far-bleed"` → `DOF_CORRUPT_FAR_BLEED`,
  `"dof-unnormalised"` → `DOF_CORRUPT_UNNORMALISED`, `"dof-radius-quantise"` → `DOF_CORRUPT_RADIUS_QUANTISE`,
  `"dof-depth-jitter"` → `DOF_CORRUPT_DEPTH_JITTER`, any other string → `DOF_CORRUPT_NONE`. The seven names are the table of
  ticket 22; ticket 03a holds them in the closed list of `--debug-post-corrupt` and refuses every unknown name at parse time
  (rule R3), so "any other string" is only the empty string or the name of another effect's corruption (for example
  `bloom-weights`), which must select nothing here.
- `enum class DofPassKind : u32 { Coc, Prefilter, NearTiles, Gather, Composite, View }`.
- `struct DofGraph { rg::TextureRef output, composite, view, coc, farLayer, nearLayer, radii, tiles, farBlur, nearBlur; }`.
- `using DofExecute = std::function<void(rg::PassContext &, DofPassKind, const DofGraph &)>;`
- `DofGraph addDofPasses(rg::RenderGraph &graph, const DofPlan &plan, rg::TextureRef input, rg::TextureRef depth,
  DofExecute execute)`.

`addDofPasses`:
- Absent plan: declares nothing, returns `output = input` and the other refs invalid.
- Preconditions, checked before any pass is added, each throwing `std::invalid_argument` that names what was found: the
  descriptor of `input` is `rg::Format::RGBA16Float` at `plan.width × plan.height`; the descriptor of `depth` is at least
  `plan.renderWidth × plan.renderHeight` (ticket 07: the valid region is the top-left render size and the texture may be
  larger; its format is not checked: the scene depth is Depth32Float, the fixture depth R32Float).
- Transients (`{format, width, height, 1, mipLevels}`):

| Member | Name | Format | Size | Mips | Bytes per texel |
|---|---|---|---|---|---|
| `coc` | `Post DoF radius` | `R16Float` | width × height | 1 | 2 |
| `farLayer` | `Post DoF far layer` | `RGBA16Float` | padded | L | 8 |
| `nearLayer` | `Post DoF near layer` | `RGBA16Float` | padded | L | 8 |
| `radii` | `Post DoF layer radii` | `RG16Float` | padded | L | 4 |
| `tiles` | `Post DoF near tile` | `R16Float` | tilesX × tilesY | 1 | 2 |
| `farBlur` | `Post DoF far blur` | `RGBA16Float` | half | 1 | 8 |
| `nearBlur` | `Post DoF near blur` | `RGBA16Float` | half | 1 | 8 |
| `composite` | `Post DoF output` | `RGBA16Float` | width × height | 1 | 8 |
| `view` (only when `viewMode != 0`) | `Post DoF view` | `RGBA16Float` | width × height | 1 | 8 |

  Why padding: the padded size is a multiple of `2^(L−1)`, so every mip texel has exactly four parents and the box
  reduction needs no edge case; texels beyond the image hold zero, which is also what a sample outside the image must read.
- Passes, in this order, each `rg::PassType::Compute`, reads `rg::Usage::ShaderRead` and writes `rg::Usage::ShaderWrite`
  at `rg::StageDispatch`, each with one execute callback that calls `execute(ctx, kind, graph)`:

| Pass | Reads | Writes | Profile shaders |
|---|---|---|---|
| `Post CoC` | `depth` | `coc` | `post_dof_coc` |
| `Post DoF prefilter` | `input`, `coc`, and its own three layer textures (the mip loop, as at the first anchor) | `farLayer`, `nearLayer`, `radii` | `post_dof_prefilter,post_dof_reduce` |
| `Post DoF near tiles` | `coc` | `tiles` | `post_dof_near_tiles` |
| `Post DoF gather` | `farLayer`, `nearLayer`, `radii`, `tiles` | `farBlur`, `nearBlur` | `post_dof_gather` |
| `Post DoF composite` | `input`, `coc`, `farBlur`, `nearBlur` | `composite` | `post_dof_composite` |
| `Post debug view` (only when `viewMode != 0`) | `coc`, `farBlur`, `nearBlur` | `view` | `post_dof_view` |

- What the stage returns, `output`: always `composite` (rule 10 of ticket 07: the view never replaces the stage output;
  the chain host of ticket 07a shows it when `--debug-post-view` asks for it, by reading
  `captureSource(kPostDebugViewQuery)`). `Post debug view` calls `setSideEffect()`: when only capture signal 25 asks for
  it, its one reader is the linear capture attached after the chain (ticket 07b), and the pass must exist in every frame
  of the run. No other pass calls `setSideEffect()`. When the host shows the view and depth of field is the last stage,
  nothing reads `composite` and the graph compiler removes `Post DoF composite` like any unread pass.
- Capture sources (wired by ticket 24): signal 22 → `composite`, signal 25 → `view`.

Expected values of the tests (commands that computed them, run again on 2026-12-13 after rule R2 and rule R3 changed the
block and added the view texture):
- `python3 -c "
def plan(W,H,L):
    w2,h2=(W+1)//2,(H+1)//2; pad=lambda e:((e+(1<<(L-1))-1)>>(L-1))<<(L-1); wp,hp=pad(w2),pad(h2)
    chain=sum((wp>>l)*(hp>>l) for l in range(L)); tx,ty=(w2+15)//16,(h2+15)//16
    b=W*H*2+chain*20+tx*ty*2+w2*h2*16+W*H*8
    return (w2,h2,wp,hp,chain,tx,ty,b,b+chain*4,b+W*H*8)
print(plan(1920,1080,4)); print(plan(1001,563,4)); print(plan(1920,1080,5))"`
  → `(960, 540, 960, 544, 693600, 60, 34, 42906480, 45680880, 59495280)`,
  `(501, 282, 504, 288, 192780, 32, 18, 11752894, 12524014, 16261398)`,
  `(960, 540, 960, 544, 695640, 60, 34, 42947280, 45729840, 59536080)`: half size, padded size, texels of one mip chain,
  tiles, bytes without the view, the mutant bytes, bytes with the view.
- Plan at 1920 × 1080, maximum radius 32 (the default of ticket 04), three rings: 4 mip levels, 49 samples, reach 1.
  With maximum radius 64: 5 mip levels, reach 2, bytes 42947280 (third line).
- Parameter block of that plan built with the view `Coc`, for `level` 2 and `corrupt` 3: `halfWidth` 960, `halfHeight` 540,
  `paddedWidth` 960, `paddedHeight` 544, `mipLevels` 4, `rings` 3, `sampleCount` 49, `tileReach` 1, `tilesX` 60,
  `tilesY` 34, `corrupt` 3, `viewMode` 1, `level` 2, `pad` 0.
- View mode: `dofViewMode` of `None`, `Coc`, `DofNear`, `DofFar`, `BlurVector`, `BlurTiles`, `BloomLevel` → 0, 1, 2, 3, 0,
  0, 0. A plan built with the view `BlurTiles` has `viewMode` 0.
- Stage output: with the view `Coc`, `output` is `composite` (the same ref), `view` is another valid ref and
  `Post debug view` has the side effect; with the view `None` → five passes, `view` invalid.
- Corruption names: the seven rows of the table of ticket 22 give 1 … 7; `""` and `"bloom-weights"` give 0.

## Steps
### Step 1 — Stubs and tests
- **Do:** Write `src/renderer/post/dof_rules.h` with the types of Contracts and every function as a stub: `dofViewMode`,
  `dofPassCount`, `dofCorruptFromName` return 0 (the view-mode case also asserts the three non-zero modes); `dofTransientBytes` returns 0; `dofPlan` returns `DofPlan{}`; `dofParams`
  returns `GPUDofParams{}`; `addDofPasses` declares nothing, checks nothing and returns a `DofGraph` whose `output` is
  `input`. Write `tests/f17/23.cmake` with the line `f17_add_doctest(23 test_dof_rules.cpp)` (helper of ticket 02: ctest
  `f17_23_doctest`) and `tests/f17/test_dof_rules.cpp` with the eleven cases of the JSON block. Each case builds its own
  `rg::RenderGraph`, imports `Test dof input` (RGBA16Float, output size) and `Test dof depth` (render size) with
  `importTexture(name, desc, rg::ImportContentsDefined | rg::ImportPerFrame)` (without `ImportContentsDefined` the
  graph refuses every read of an import that no pass wrote, `src/rendergraph/render_graph.cpp`: "read before anything
  wrote it", and the compile cases of step 3 could never be green), calls `addDofPasses` with an empty callback and inspects
  `graph.passes()` and `graph.resources()`. The case `depth of field off declares nothing` also asserts, for the same
  arguments with `enabled` true, that `dofPlan(…).present` is true and `dofPassCount` is 5 (so that it cannot pass against
  a stub that never declares anything).
- **Red:** the writer build succeeds and `{TESTS} -tc="F17 23:*"` reports `test cases: 11 | 0 passed | 11 failed`.
- **Green:** after step 3, `{TESTS} -tc="F17 23:*"` reports `test cases: 11 | 11 passed | 0 failed`.
- **Stop if:** `src/renderer/f17_names.h` lacks one of the six pass-name constants named in Contracts (report the names it
  has; do not type a string in the header).

### Step 2 — Plan, view mode, parameters, bytes, names of the corruptions
- **Do:** Replace the stubs of `dofViewMode`, `dofPlan`, `dofPassCount`, `dofParams`, `dofTransientBytes`,
  `dofCorruptFromName`.
- **Green:** five cases pass (`test cases: 11 | 5 passed | 6 failed`): `parameter block`, `transient bytes`,
  `corruption names`, `only the three depth-of-field views select a view mode`, and `depth of field off declares
  nothing` — its assertions are on `dofPlan` and `dofPassCount`, now real, and on a disabled plan, for which the stub
  `addDofPasses` (declares nothing, returns `input`) is already the correct behaviour.
- **Stop if:** `DofSettings` of ticket 04 does not have the fields `enabled` and `maxRadiusPx`; or `GPUDofParams` of
  ticket 22 as merged is not the 56-byte block of fourteen `u32` this ticket fills (name the difference).

### Step 3 — Declaration into the graph
- **Do:** Replace the stub of `addDofPasses` exactly as the two tables and the two paragraphs after them in Contracts.
- **Green:** `{TESTS} -tc="F17 23:*"` reports `test cases: 11 | 11 passed | 0 failed`; in the case `accesses are
  dispatch-stage…`, `rg::compile(graph).ok` is true for a graph where a final test pass reads `output` and has a side
  effect, once without a view and once with the view `Coc`; and for a graph with the view `Coc` where the final test
  pass reads `view` and nothing reads `output` (the host showing the view of the last stage).
- **Stop if:** `rg::compile` reports an error for a pass that reads and writes the same mip-chain texture (quote its
  message: the first anchor declares exactly this for the opaque pyramid); or it reports an error because `Post DoF
  composite` has no reader in the third graph (quote it: the composite then needs `setSideEffect()` in that case, which
  is a change of this ticket's Contracts to report, not to improvise).

## Done when
ctest `f17_23_doctest` passes (`{TESTS} -tc="F17 23:*"` → `11 passed`, `0 failed`; writer, L1). Nothing in this ticket runs
on the device.

## Out of scope
Pipelines, samplers, argument tables, dispatches and the stage object (ticket 24). The chain order, the fill of the
ticket-04 blocks and the graph key (tickets 06, 07, 07b). Choosing the ring count (`kDofDefaultRings` of ticket 22, open on
spike S3). Registering the corruption names in the option parser (ticket 03a, rule R3).

## Cold-read answer key
- Files touched: the three files of `owns`.
- First red test: `F17 23: depth of field off declares nothing`; the build succeeds and the stub plan of an enabled setting
  has `present` false where true is expected. Red count: 11 failed.
- Why the layer textures are 960 × 544 at 1080p: the half height 540 padded to a multiple of 2^(4−1) = 8.
- When `Post debug view` exists: when the effective view of the run is `coc`, `dof-near` or `dof-far` (capture signal 25
  alone gives `coc`); never otherwise. It never replaces the stage output.
- Why signal 25 does not read the radius texture: it is R16Float; a capture source must be output-sized RGBA16Float (R3).
- Command that proves the ticket is written: `{TESTS} -tc="F17 23:*"` reporting 11 passed.
- Stops: a missing pass-name constant; a missing field of `DofSettings`; a different `GPUDofParams`; a
  compile error of the graph for the mip-chain pass or for the unread composite.
