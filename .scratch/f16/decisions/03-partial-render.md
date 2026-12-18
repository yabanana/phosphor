# 03: Partial render in the Transparency pass

Type: prototype (F16-S4)
Status: resolved with a declared limit (owner item K3)
Blocked by: 01

## Question

When the parameter buffer fills in the middle of the Transparency pass, what
happens to the rows held in the explicit imageblock?

## Facts

- Apple documents that a full tiled vertex buffer splits the pass (WWDC20
  10602) but not what happens to explicit imageblock data
  (`research/apple-tile-memory.md` 4.1–4.2). B-12 measured a timing knee at
  ~23.7 M triangles with 16 float4 varyings on a pass with ordinary
  attachments.
- F16-S4 (commit ec23c220, tile 16×16, 48-byte explicit imageblock of twelve
  scalar members, RGBA16F, 2048²): a full-screen draw stores a value, a burst
  of N small triangles with 16 or 28 float4 varyings follows, a second draw
  combines, a resolve writes; the CPU knows the exact image.
  - Every execution at every N reproduced the image exactly (0 differing
    pixels) for the main, burst-first and colour-only variants, up to 40 M
    triangles × 16 varyings (213 ms) and 26 M × 28 varyings (436 ms).
  - No timing knee (4.9 → 5.3 ns/triangle flat; 16.4 → 16.8 with 28
    varyings): B-12's knee is not reproduced in this configuration, so no
    flush was demonstrated and the question is not answered directly.
  - 44 M and 48 M × 16 varyings and 28 M × 28 varyings fail deterministically
    with `MTL4CommandQueueErrorDomain error 1` (a hard failure, not a graceful
    partial render), about 0.7 G float4 varying-vertices.
  - Negative control: skipping the store makes every pixel differ.

## Answer

- No loss of imageblock contents was observed in any executed case; the
  undocumented flush case remains unverified (declared in the support table).
- The Transparency pass is bounded far below every measured region: the
  transparent geometry of one pass (blended and raster-transport triangles
  drawn, plus two triangles per particle of the pool capacity reserved up
  front, since the particle kernels run after the candidate builder) is
  counted by the candidate builder and capped at **4 M triangles** (10× below the largest verified
  burst; a 1 048 576-particle pool uses 2 M). Above the cap the excess
  transparent instances are not drawn, counted per frame in the report, and
  the pass stays correct for what it draws. No timing-based detection.
- Engine fixture of the partial-render ticket: the S4 sequence rebuilt on the
  frozen struct inside the Transparency pass at the cap (4 M triangles of
  16-varying geometry), image equal to the CPU result; negative control: the
  same with the store draw skipped.
- If a future OS shows loss of contents (fixture fails), the fallback is a
  lower cap; the fixture is part of the final battery.
