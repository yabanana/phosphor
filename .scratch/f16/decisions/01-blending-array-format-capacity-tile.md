# 01: Blending-array format, capacity check and tile size

Type: prototype (F16-S1, F16-S2, F16-S3)
Status: resolved (owner items A1–A3 in `00-owner-batch.md`); timings
provisional until the quiet-machine run recorded in `docs/opt-log.md`
Blocked by: none

## Question

How many rows fit in tile memory next to the real attachments, in which
format, with which tile size; how is a capacity violation detected before it
silently drops the pass; what syntax and ordering rules apply?

## Facts (M5 Max, macOS 27.x, `bench/f16_spike`, `bench/results/f16-spike/`)

- **Capacity (F16-S1, 315 cases + 45 aliasing cases, every pixel verified).**
  Max explicit bytes that run correctly, tile 32×32 / 32×16 / 16×16:
  RGBA16F 24 / 56 / 56; RGBA32F 16 / 48 / 48; RGBA32F + R8 8 / 40 / 40; the
  same + Depth32F 8 / 40 / 40 (depth costs nothing); RGBA16F + RGBA32F
  8 / 40 / 40; hold-outs RGBA8 and R8 + R8 24 / 56 / 56.
- **Predicate, 0 mismatches in 315 cases (hold-outs included):**
  `sample = explicit + roundUp8(sum of colour attachment bytes)`;
  fits iff `sample <= 64` and `tileW · tileH · sample <= 32768`.
  `imageblockSampleLength` is the same for the tile kernel and both fragment
  functions; `imageblockMemoryLength = tile pixels × sample`.
- **Failure mode:** above the limit no creation error, no command-buffer error;
  the kernel, the update fragment and the resolve fragment all run on 0 of
  4 194 304 pixels. Identical to B-15's kernel case.
- **Aliasing:** `[[alias_implicit_imageblock_color(n)]]` compiles and runs; the
  aliased attachment must exist in the pipeline and must not be declared by the
  function; capacity becomes `8 + max(explicit, 16)` in the tested set.
- **Ordering syntax (F16-S1, F16-S2):** the raster order group must be on each
  member of the master struct; omitting it does not compile; `T a[K]
  [[raster_order_group(0)]]` does not compile, `T a [[raster_order_group(0)]] [K]`
  compiles and ordered correctly in F16-S2 (skewed-cost case bit-identical); a
  group on a nested struct compiles but does NOT order draws (75–100 % of
  pixels read the pre-update value).
- **Accuracy (F16-S2):** `half4` colour + transmittance and `float` depth, K = 4:
  exact to the half rounding floor and bit-identical across submission orders
  up to 4 fragments per pixel; half depth is order dependent; 2 rows err from
  the third fragment; `rgb9e5` colour is unsigned and coarser.
- **Cost (F16-S3, 1080p, colour loaded and stored):** K = 4 at 32×16
  0.022 ms per full-screen plane, fixed (clear + resolve) 0.045 ms; at 16×16
  0.026 / 0.056 ms; fixed-function blending is 2.6× more expensive per plane at
  16×16 than at 32×32.

## Answer

1. Rows: `half4` (premultiplied colour, transmittance) + `float` depth, K = 4,
   48 bytes, declared as **eight named members** `c0..c3`, `z0..z3`, each with
   `[[raster_order_group(0)]]` (no arrays, no nested structs: the one form both
   spikes verified without ambiguity).
2. Pass attachments: one RGBA16F accumulation target (8 bytes) + the scene
   depth (free): sample 56 of 64. Tile 32×16 (fits: 32·16·56 = 28 672).
3. `imageblockFits` (the predicate above) lives in `src/renderer/oit_layout.h`
   (portable, doctested against the 315 measured cases exported from the S1
   JSON); the render graph refuses a pass and `PipelineCache` refuses a request
   that fails it, with the sizes in the error; the graph declares the pass's
   explicit length (pass descriptors are built at graph compile, before any
   pipeline exists) and the executor sets `imageblockSampleLength` from that
   declaration; the cache refuses a pipeline whose reported length differs. Colour
   formats outside the measured set are refused until measured.
4. Aliasing is not used (no attachment to give up).
5. An engine fixture repeats the two ordering facts on the frozen struct:
   skewed fragment cost must stay bit-identical; a build with the group moved
   to a nested struct is the negative control (must fail).
