# Correctness review of the 27 merge b88b0525 (2026-12-02, independent Opus reviewer, read-only)

Scope: `git diff b88b0525^1 b88b0525` (engine side of ticket 27: raster transport through volumes). No defect in the engine code: exit-point
maths, matrix order, uv mapping, facing rule and identity paths check out against the ticket and `tools/f16_raster_reference.py` shade()
step 4.

## Findings

1. PLAUSIBLE, low-medium (device risk for 27a1's `ras-volume-slab@mirrored` "0 px" claim): `shaders/raster_transport.h:53` (V and P from the
   interpolated `in.worldPos`). Mirroring the box in local X keeps vertex positions bit-identical but turns `generateCube`'s BL-TR face
   diagonals (`src/scene/procedural*.cpp:190-200`) into BR-TL, including the camera-facing +Z face; the interpolated `worldPos` can differ by
   a ULP, which the volume arm turns into an exit-uv shift; the sampler's 1/256 fixed-point bilinear weights can flip on checker edges (step
   ~0.004 x contrast, survives half rounding). FOR 27a1: judge `@mirrored` with the RAS-1 thresholds against the reference fed by its own
   opaque capture, or keep 0 px but treat a failure as explained by the triangulation before calling it a defect; run it early in the battery.
2. CONFIRMED, low (test): M4's "control" cannot bite (`tests/test_raster_transport_volume.cpp:323-325`: `flip = rasterTransportClipUv(1, 1, 1)`
   repeats `topRight` (`:313`); `CHECK(flip.v != 1.0f)` is weaker than `:315`). FIX in the next brief editing that file (27b): an asymmetric
   case only the y flip gets right, e.g. (0, 0.5, 1) -> v 0.25 (unflipped 0.75).
3. CONFIRMED, low (declared R9): the `-V` fallback of `rasterTransportDirection` (`src/renderer/raster_transport_math.h:114`) is never
   exercised (only a NaN normal reaches it). Optional: an M2 line with a NaN normal expecting -V (27b).
4. Informational: the brief's identity table says `cost-glass-pane/volume=1` loses its back face; the pane only produces front-face
   fragments (`transparency_validation.cpp:812-819`, camera z = 5): the discard changes nothing for it; what changes is the volume arm (exit
   sample instead of bg0), which does not affect 45's row 6 (it measures "Opaque depth copy", `issues/45:81`). Double-sided volume boundaries
   stay in cull class 2 (no cone cull): back faces rasterised then discarded before `shadeSurface` (small cost, no correctness effect).

## Checked clean
Exit point: `i = -V`, N faces the viewer, eta = 1/max(ior, 1), normalised step; thickness in world units (factor x texture.g x `volumeScale`,
`material_shading.h:870`, minimum column norm written by all four vertex / mesh stages) = the reference's `thickness_w`. viewProjection loaded
as columns like `loadMatrix` (MR_FRAME = 0). uv `(x/w)(0.5, -0.5) + 0.5` = `reflection_common.h:248` and the reference; `own` pixel centre
= `rasterTransportThin`; clipW guard and clamp = R8's interim. Normals front-corrected (`surfaceNormal` sign-corrected cofactor for mirrored
instances). Facing discard identical in six bodies; constant 28 = 9 folds it false; feature bits from `featureMask`; 24's single-sided route
glass unaffected; cull-mirrored control still bites. Identity: thin arm text unchanged, `levels == 0` outermost, the constant-28 = 9 early
return first, merge's second parent changes no shader. LOD reused (R10), explicit level, clamp-to-edge. Tests M1-M3 closed form within
1e-6; P1-P3 canaries bite; T3 keeps 26's, 17's, 14a's canaries biting. GPU safety / Apple9 fine.
