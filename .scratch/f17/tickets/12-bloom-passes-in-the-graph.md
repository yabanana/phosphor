```json plan-ticket
{
 "id": "12",
 "title": "Bloom passes in the graph: bloom_rules.h declares the down, up and composite passes, tested on the CPU",
 "epic": "F17.1",
 "kind": "integration",
 "roadmap": [
  "F17.1"
 ],
 "blocked_by": [
  {
   "id": "11",
   "why": "the level size rule, the mix weights, the corruption constants and GPUBloomLevelParams this header fills are defined there"
  },
  {
   "id": "04",
   "why": "BloomSettings (enabled, levels) of src/renderer/post/post_settings.h is the input of bloomPlan"
  },
  {
   "id": "03a",
   "why": "the pass names f17::pass::kBloomDown, kBloomUp and kBloomComposite of src/renderer/f17_names.h are the only source of the names this header gives to its passes, and its closed list must hold the three corruption names"
  },
  {
   "id": "02",
   "why": "its helper f17_add_doctest registers the ctest f17_12_doctest"
  }
 ],
 "needs": [],
 "decisions": [
  "D02",
  "D04",
  "D18"
 ],
 "lane": "bloom",
 "owns": [
  "src/renderer/post/bloom_rules.h",
  "tests/f17/test_bloom_rules.cpp",
  "tests/f17/12.cmake"
 ],
 "anchors": [
  {
   "file": "src/renderer/opaque_pyramid_rules.h",
   "find": "inline rg::TextureRef addOpaquePyramidPass(",
   "why": "the existing portable declaration of a compute pass with its transient, its accesses and its execute callback"
  },
  {
   "file": "src/rendergraph/render_graph.h",
   "find": "TextureRef createTexture(const std::string& name, const TextureDesc& desc);",
   "why": "the builder call (a method of rg::PassBuilder, made inside the setup of the pass that first writes the texture) that creates each level as a transient of the graph"
  },
  {
   "file": "src/rendergraph/render_graph.h",
   "find": "void setProfileShaders(const std::string& functions);",
   "why": "the builder call that names the kernel of each pass for the pass report"
  }
 ],
 "tests": [
  {
   "id": "F17 12: bloom off declares nothing",
   "level": "L1",
   "mutant": "ignore BloomSettings::enabled in bloomPlan: the graph holds 12 passes instead of 0"
  },
  {
   "id": "F17 12: six levels declare twelve passes in order",
   "level": "L1",
   "mutant": "start the up loop at level L - 1 instead of L - 2: a pass named Post bloom up 5 appears and the graph holds 13 passes"
  },
  {
   "id": "F17 12: level textures follow the ceil rule",
   "level": "L1",
   "mutant": "create level n with width >> (n + 1): level 0 of the 1001x563 case is 500x281 instead of 501x282"
  },
  {
   "id": "F17 12: small images get fewer levels",
   "level": "L1",
   "mutant": "use the requested level count instead of bloomLevelCount: the 64x64 case declares 16 passes instead of 10"
  },
  {
   "id": "F17 12: accesses are dispatch-stage shader accesses and the graph compiles",
   "level": "L1",
   "mutant": "omit the read of the down level in an up pass: Post bloom up 0 has one read instead of two"
  },
  {
   "id": "F17 12: input must be RGBA16Float at the output size",
   "level": "L1",
   "mutant": "remove the format check: an RGBA32Float input no longer throws std::invalid_argument"
  },
  {
   "id": "F17 12: pass parameters",
   "level": "L1",
   "mutant": "pass bloomMixWeight(level + 1, levels) to the up pass: Post bloom up 2 of six levels gets 2/3 instead of 3/4"
  },
  {
   "id": "F17 12: transient bytes",
   "level": "L1",
   "mutant": "count an up texture for level L - 1 too: the 1920x1080 six-level total is 27646560 instead of 27642480"
  },
  {
   "id": "F17 12: corruption names",
   "level": "L1",
   "mutant": "map bloom-phase to BLOOM_CORRUPT_BORDER: bloomCorruptFromName returns 2 instead of 3"
  },
  {
   "id": "F17 12: level view adds one pass that reads the chosen level",
   "level": "L1",
   "mutant": "read down level 0 whatever the view level: with view level 2 the pass Post debug view reads Post bloom down level 0 (960x540) instead of level 2 (240x135)"
  }
 ],
 "gates": [],
 "state": "reviewed"
}
```

## Objective
A portable header declares the whole bloom stage into the frame graph (pass names, transients with their sizes and formats,
every access with its stage, the condition of presence, the parameter word of each pass, the level view), and CPU tests prove
the declaration without a GPU.

## Contracts
- Decisions implemented: D02 (the bloom stage receives the output of motion blur and feeds the display operators), D04 (levels
  and their sizes), D18 (every bloom texture is RGBA16Float and holds pre-exposed radiance).
- Pattern: the anchor in `src/renderer/opaque_pyramid_rules.h`. The header is portable (no Metal or Apple header), header-only
  (conventions rule R6), every function `inline`, in `namespace phosphor`. It includes `renderer/post/bloom_math.h`
  (ticket 11), `renderer/post/post_settings.h` (ticket 04), `renderer/f17_names.h` (ticket 03a) and
  `rendergraph/render_graph.h`. The graph class is `rg::RenderGraph` (rule R1).
- Pass names are taken from `f17::pass::kBloomDown[n]`, `f17::pass::kBloomUp[n]`, `f17::pass::kBloomComposite` and
  `f17::pass::kDebugView` of `src/renderer/f17_names.h` (ticket 03a); this header types no pass-name string. The **test**
  types the expected strings: `Post bloom down <n>`, `Post bloom up <n>`, `Post bloom composite`, `Post debug view`.
- Debug view (rule 10 of the stage interface of ticket 07; open item B8): the stage that owns a view adds, after its other
  passes, exactly one more pass named `Post debug view` that writes the view into a texture it creates in that pass
  (RGBA16Float, output size, alpha 1); the pass changes neither the stage output nor any other texture.
- The input a stage receives is the chain colour (ticket 06): RGBA16Float at the output size.
- A transient is created with `rg::PassBuilder::createTexture` inside the setup lambda of the pass that writes it first, then
  written with `b.write(ref, rg::Usage::ShaderWrite, rg::StageDispatch)`, as at the first anchor.

Types and functions:
- `inline constexpr u32 kBloomNoView = 0xFFFFFFFFu;`
- `struct BloomPlan { u32 levels; u32 width, height; u32 viewLevel; u32 levelWidth[kBloomMaxLevels];
  u32 levelHeight[kBloomMaxLevels]; }` (all zero by default except `viewLevel = kBloomNoView`). The plan holds no strength:
  the composite kernel reads it from `GPUBloomParams` of ticket 04 (rule R2: a field has one home).
- `BloomPlan bloomPlan(const BloomSettings &settings, u32 width, u32 height, u32 viewLevel)`: `levels` = 0 when
  `!settings.enabled`, else `bloomLevelCount(width, height, settings.levels)`; `levelWidth[n] = bloomLevelSize(width, n)`, the
  same for the height, for n < `levels`; `plan.viewLevel` = `kBloomNoView` when the argument
  is `kBloomNoView` or `levels` is 0, else `min(viewLevel, levels − 1)` (the parser of ticket 03a refuses a view level at or
  above `--bloom-levels`; a small image can still have fewer levels than requested, hence the clamp).
- `u32 bloomPassCount(const BloomPlan &)`: 0 when `levels` is 0; else `2 · levels` (`levels` down passes, `levels − 1` up
  passes, one composite), plus 1 when a view level is set.
- `enum class BloomPassKind : u32 { Down, Up, Composite, View }` and
  `struct BloomPassIO { BloomPassKind kind; u32 level; rg::TextureRef first; rg::TextureRef second; rg::TextureRef target; }`.
- `GPUBloomLevelParams bloomPassParams(const BloomPlan &plan, BloomPassKind kind, u32 level, u32 corrupt)`.
- `u64 bloomTransientBytes(const BloomPlan &)`: 8 bytes per texel summed over the down textures (levels 0 … L − 1), the up
  textures (levels 0 … L − 2) and the output texture, plus the view texture (`width · height · 8`) when a view level is
  set; 0 when `levels` is 0.
- `u32 bloomCorruptFromName(std::string_view name)`: `"bloom-weights"` → `BLOOM_CORRUPT_WEIGHTS`, `"bloom-border-clamp"` →
  `BLOOM_CORRUPT_BORDER`, `"bloom-phase"` → `BLOOM_CORRUPT_PHASE`, any other string → `BLOOM_CORRUPT_NONE` (a name of another
  effect reaches every stage and must select nothing here; an unknown name never arrives: the parser refuses it, rule R3).
- `using BloomExecute = std::function<void(rg::PassContext &, const BloomPassIO &)>;`
- `struct BloomGraph { rg::TextureRef output; rg::TextureRef view; rg::TextureRef down[kBloomMaxLevels];
  rg::TextureRef up[kBloomMaxLevels]; }` (`view` is invalid without a view level).
- `BloomGraph addBloomPasses(rg::RenderGraph &graph, const BloomPlan &plan, rg::TextureRef input, BloomExecute execute)`.

`addBloomPasses`, for L = `plan.levels`:
- L = 0: declares nothing and returns `output = input`.
- Precondition (checked before any pass is added; the zero border of D05 is exact only when the texture ends where the image
  ends): the descriptor of `input` in `graph.resources()` must be `rg::Format::RGBA16Float` with `width == plan.width` and
  `height == plan.height`; otherwise it throws `std::invalid_argument` naming the format and the size found.
- Transients, each `{rg::Format::RGBA16Float, w, h, 1, 1}`: `Post bloom down level <n>` (n = 0 … L − 1) and
  `Post bloom up level <n>` (n = 0 … L − 2) at the size of level n; `Post bloom output` at `plan.width × plan.height`. Separate
  textures, not mips of one texture: each pass then reads and writes whole resources and the graph can alias them.
- Passes, in this order, each `rg::PassType::Compute`, reads `rg::Usage::ShaderRead` and writes `rg::Usage::ShaderWrite` at
  `rg::StageDispatch`, each with one execute callback that calls `execute(ctx, io)`:

| Pass | `first` (read) | `second` (read) | `target` (write) | profile shader |
|---|---|---|---|---|
| `Post bloom down n`, n = 0 … L − 1 | `input` for n = 0, else down level n − 1 | — (invalid ref) | down level n | `post_bloom_down` |
| `Post bloom up n`, n = L − 2 … 0 | down level n | up level n + 1, or down level L − 1 when n = L − 2 | up level n | `post_bloom_up` |
| `Post bloom composite` | `input` | up level 0, or down level 0 when L = 1 | `Post bloom output` | `post_bloom_composite` |

- **With a view level v** (`plan.viewLevel != kBloomNoView`): the passes above are declared unchanged, and after
  `Post bloom composite` one more pass named `f17::pass::kDebugView`, kind `View`, level v: `first` (read) = down level v,
  `second` invalid, `target` (write) = a new transient `Post bloom view`, `{rg::Format::RGBA16Float, plan.width,
  plan.height, 1, 1}`, profile shader `post_bloom_view`. Its kernel writes that level stretched over the output
  (`bloomLevelView` of ticket 11) with alpha 1. `BloomGraph::view` is the written version of that texture; the stage
  output stays `Post bloom output`.
- No pass calls `setSideEffect()`: the stage output is consumed by the next stage or by the display pass, so the stage is
  culled with it; the view pass is culled when nothing reads the view (the chain reads it for the screen or a capture,
  tickets 07a and 07b). Returns `output` = the written version of `Post bloom output`, and the refs that were declared.

`bloomPassParams` (source = the texture that is filtered; destination = the texture written):

| Kind | `srcWidth, srcHeight` | `dstWidth, dstHeight` | `mixWeight` | `level` |
|---|---|---|---|---|
| Down n | size of level n − 1 (`plan.width, plan.height` for n = 0) | size of level n | 0 | n |
| Up n | size of level n + 1 | size of level n | `bloomMixWeight(n, L)` | n |
| Composite | size of level 0 | `plan.width, plan.height` | 0 | 0 |
| View v | size of level v | `plan.width, plan.height` | 0 | v |

`corrupt` is copied; `pad` is 0.

Expected values of the tests (typed as literals; commands that computed them):
- `python3 -I -c "f=lambda s,n: -(-s//2**(n+1)); print([(f(1001,n),f(563,n)) for n in range(6)], [(f(3,n),f(3,n)) for n in range(2)], [(f(2,n),f(2,n)) for n in range(1)], 1001>>1, 563>>1)"`
  → 1001×563: (501, 282), (251, 141), (126, 71), (63, 36), (32, 18), (16, 9); 3×3: (2, 2) then (1, 1), so one level and two
  passes (`Post bloom down 0`, `Post bloom composite`, whose `second` is down level 0); 2×2: (1, 1), so no level, no pass,
  `output == input`.
- 64×64 with 8 requested: 5 levels (sizes in ticket 10), 10 passes.
- Six levels at 1920×1080, order of the 12 names: `Post bloom down 0` … `Post bloom down 5`, `Post bloom up 4` …
  `Post bloom up 0`, `Post bloom composite`.
- Parameters at 1920×1080, six levels: Down 3 → src (240, 135), dst (120, 68), mix 0; Up 2 → src (120, 68),
  dst (240, 135), mix 0.75; Composite → src (960, 540), dst (1920, 1080), mix 0.
- View level 2 of the same plan: 13 passes, the twelve above in the same order and then `Post debug view`, whose one read
  is `Post bloom down level 2` (240 × 135) and whose write is `Post bloom view` (1920 × 1080); its word is src (240, 135),
  dst (1920, 1080), `level` 2; `BloomGraph::output` is still `Post bloom output` and `bloomPassCount` is 13. `bloomPlan`
  with view level 7 and six levels gives `viewLevel` 5; with bloom off it gives `kBloomNoView`.
- `python3 -I -c "f=lambda s,n: -(-s//2**(n+1)); d=[f(1920,n)*f(1080,n)*8 for n in range(6)]; print(sum(d), sum(d[:5]), 1920*1080*8, sum(d)+sum(d[:5])+1920*1080*8, 2*sum(d)+1920*1080*8)"`
  → `5528880 5524800 16588800 27642480 27646560`: the transient bytes are 27642480 (the mutant value is 27646560); with a
  view level one more output-sized texture, 27642480 + 16588800 = 44231280
  (`python3 -I -c "print(27642480 + 1920*1080*8)"`).

## Steps
### Step 1 — Header with stubs and the ten tests (red)
- **Do:** Write `src/renderer/post/bloom_rules.h` with the types of Contracts complete and every function as a stub:
  `bloomPlan` returns `BloomPlan{}`, `bloomPassCount` and `bloomTransientBytes` return 0, `bloomPassParams` returns
  `GPUBloomLevelParams{}`, `bloomCorruptFromName` returns `BLOOM_CORRUPT_NONE`, `addBloomPasses` declares nothing and returns
  a `BloomGraph` whose `output` is `input`. Write `tests/f17/test_bloom_rules.cpp` with the ten cases of the JSON block and
  `tests/f17/12.cmake` with `f17_add_doctest(12 test_bloom_rules.cpp)`. Each case builds its own `rg::RenderGraph`, imports
  one texture named `Test bloom input` with `importTexture(name, desc, rg::ImportContentsDefined | rg::ImportPerFrame)`
  (both flags: `RenderGraph::addRead` in `src/rendergraph/render_graph.cpp` records a read of version 0 only for an
  import with `ImportContentsDefined` and stores the error `read before anything wrote it` otherwise, which makes
  `rg::compile(graph).ok` false; `tests/test_barrier_plan.cpp` imports a buffer with the same two flags), calls
  `addBloomPasses` with an empty callback and inspects `graph.passes()` and `graph.resources()`. The graph of a case holds only what the case
  declared, so its pass count is the count of this ticket alone.
- **Red:** `{TESTS} -tc="F17 12:*"` builds and reports `test cases: 10 | 1 passed | 9 failed` (the case `bloom off declares
  nothing` passes: a stub declares nothing either).
- **Green:** the red run above, recorded before any function body is written.
- **Stop if:** `f17::pass::kBloomDown` or `f17::pass::kBloomUp` has fewer than `kBloomMaxLevels` elements (the header
  would have to type a name: report to the planner, do not type it).

### Step 2 — Plan, parameters, bytes, names of the corruptions
- **Do:** Replace the stubs of `bloomPlan`, `bloomPassCount`, `bloomPassParams`, `bloomTransientBytes`,
  `bloomCorruptFromName`.
- **Green:** `{TESTS} -tc="F17 12:*"` reports `10 | 4 passed | 6 failed`: `pass parameters`, `transient bytes` and
  `corruption names` now pass.
- **Stop if:** `BloomSettings` of ticket 04 does not have the fields `enabled` and `levels`; or the closed list of
  corruption names in `src/renderer/f17_names.h` (ticket 03a) lacks one of the three names of this ticket (report it; do not
  edit that file).

### Step 3 — Declaration into the graph
- **Do:** Replace the stub of `addBloomPasses` exactly as the tables of Contracts.
- **Green:** `{TESTS} -tc="F17 12:*"` reports `test cases: 10 | 10 passed`; in the case `accesses are dispatch-stage shader
  accesses and the graph compiles`, `rg::compile(graph).ok` is true for a graph where a final test pass reads the output and
  has a side effect.
- **Stop if:** `rg::compile` reports an error for the declared accesses (quote its message); or the lint of the graph rejects
  a compute pass without a side effect whose output is read later.

## Done when
ctest `f17_12_doctest` passes (`{TESTS} -tc="F17 12:*"` → `10 passed`; writer, L1). Nothing in this ticket runs on the device.

## Out of scope
Pipelines, argument tables, dispatches and the stage object (ticket 13). The chain order and the graph key (tickets 06, 07,
07b). The dirt variant of the composite (ticket 14). Translating `PostStageIO::debugView` into the view level, the kernel
`post_bloom_view` and `captureSource(kPostDebugViewQuery)` (ticket 13).

## Cold-read answer key
- Files touched: the three files of `owns`.
- First red test: `F17 12: six levels declare twelve passes in order`, which builds and fails by value in step 1 because the
  stub `addBloomPasses` declares 0 passes instead of 12; nine cases fail and one passes.
- Command that proves the ticket is written: `{TESTS} -tc="F17 12:*"` reporting 10 passed.
- Stops: a pass-name array shorter than `kBloomMaxLevels`; a missing field of `BloomSettings`; a corruption name missing from
  the closed list; a compile error of the graph for the declared accesses.
