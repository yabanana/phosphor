# 02: Ordering guarantees and determinism of the blending array

Type: prototype (F16-S2) + research
Status: resolved (owner items in `00-owner-batch.md`)
Blocked by: 01

## Question

Is the per-pixel result correct with interpenetrating surfaces and reversed
submission, what does the GPU guarantee about the order of overlapping
fragments, how much does the overflow approximation depend on the order, and
which submission order does the engine guarantee?

## Facts

- MSL requires `raster_order_group` on every member of an explicit imageblock
  used by a fragment function; overlapping fragments of different primitives
  then run "in the same order as the geometry is submitted"
  (`research/apple-tile-memory.md` 2.9). The engine relies on this for the lobe
  guide, with a fixture that fails 20/20 without the group under skewed
  fragment cost (`shaders/forward_surface.inc:257-267`,
  `.scratch/f15/issues/06-lobe-guide-producers.md` status line).
- MLAB is order independent only while the fragments of a pixel do not exceed
  the rows ("weakly order-dependent" beyond); a stream sorted front to back or
  back to front is composited exactly with one row; published advice for
  particles next to meshes is to sort them and draw them after the meshes
  (`research/oit-algorithms.md` 1.4, 3.6).
- F16-S2 (commit d9ed1073, `bench/results/f16-spike/f16-s2-mlab.json`, 512×512,
  HDR colours in [0, 4], 7 submission orders, provisional machine):
  - rows `half4 colour + float depth`, K = 4: with 1..4 interpenetrating
    full-screen planes the maximum absolute error against the sorted CPU
    reference is 0.0012–0.0022 (the half-float rounding floor of the test
    target is 9.8e-4) and the 7 orders are bit-identical;
  - beyond K: maximum error 0.025 (6 planes), 0.25 (8), 0.37 (16), and the
    orders differ by as much;
  - half-float depth is not order independent even within K (ties below about
    5e-4): rejected;
  - 64 random quads, up to 22 fragments per pixel: random order gives a maximum
    error of 0.28 (28 953 of 262 144 pixels above 0.05); back-to-front and
    front-to-back submission give 0.004–0.006;
  - skewed fragment cost (2000 extra iterations on two planes) leaves the image
    bit-identical;
  - omitting the raster order group does not compile (`field must have
    'raster_order_group' attribute`);
  - a discarded fragment leaves the pixel's rows unchanged (100 % of probed
    cells);
  - with a depth attachment and depth writes off, fragments behind the opaque
    depth do not reach the rows; `[[early_fragment_tests]]` is not required;
  - the negative control (reference composited in submission order) differs by
    up to 0.47.

## Answer

1. Rows store depth as float32; equal depths resolve by submission order
   ("a new fragment with an equal depth goes in front", R57), which is fixed.
2. The GPU's guarantee is the specification's; the engine's fixture for it is
   the skewed-cost case (it must stay bit-identical), not an attribute-removal
   control, because the attribute cannot be omitted.
3. Within K fragments per pixel the image does not depend on the submission
   order: gate OIT-2 (0 ULP across orders).
4. Beyond K the image depends on the order, so the order is part of the
   contract: blended and raster-transport surfaces are submitted back to
   front by instance (view depth of the bounding-sphere centre, ties by
   scene-store slot), then particles back to front by depth slice (decision
   08). A coherent stream keeps the overflow error at the level measured for
   sorted input. The order is produced by a stable sort from scene data, so
   the same scene, camera and seed give the same image.
5. Overflow is counted per pixel and reported every frame; the report and the
   support table name the approximation.

Owner items: instance ordering of blended surfaces on by default (recommended)
or slot order only; the overflow fallback if the declared error is not
accepted (weighted blended OIT for the tail is the measured alternative named
by the roadmap risk note).

## Comments

- The equal-depth rule differs between the paper ("in front") and the spike
  ("behind"); the engine follows the paper and the reference models it; the
  depth-tie band of decision 12 keeps both readings out of the gates.
