# 05: Independent blending-array reference
Roadmap: F16.1   Blocked by: 04 — the rigs, their snapshots and the runner hooks   Blocks: 09 (OIT-1, OIT-2), 10 (OIT-3, OIT-4, OIT-5)
Status: ready after 04 — nothing written yet.

Objective: `tools/f16_reference.py blend` computes, from a rig's exported snapshot and the engine's capture of the opaque scene, the
exactly sorted composite of the blended primitives per pixel centre in double precision, the fragment count per pixel and the named
negative controls; it is proven by analytic unit tests and by one engine check that needs no F16 rendering code: with every alpha
forced to 1 the reference equals the engine's opaque render of the same primitives.

Contracts touched:
- New `tools/f16_reference.py` (numpy only, no Mitsuba) and `tools/test_f16_reference.py`, on the structure of `tools/f15_reference.py`
  (written from the specification, `:1-11`; command-line entry `:3404-3429`) and `tools/test_f15_reference.py:1-11,63` (expected values
  from identities, never from re-running the formula). Registered with the `uv` environment of `tests/CMakeLists.txt:152-155`.
- Inputs it reads, all existing: `scene.json` of `--export-reference` — camera `position`, `direction`, `up`, `fov_y_radians`, `width`,
  `height`, `jitter_pixels` (`src/renderer/offline_reference.cpp:218-221`; a jittered camera is refused as `tools/f15_reference.py:2515-2516`
  does), materials `base`, `emissive`, `alpha_cutoff`, `flags` (`:237-242`; bit 4 = `MATERIAL_FLAG_BLEND` of ticket 02, bit 2 = unlit),
  `meshes` as `mesh_<k>.ply` (`:248-249`, `REFERENCE_MESH_VERSION` 2, `src/renderer/offline_reference.h:50`; reader `read_ply`,
  `tools/f15_reference.py:2552`), instances `slot`, `mesh`, `material`, `world` (`:250-254`); floats are printed with `max_digits10`
  (`:215`). PFM: 32-bit linear RGB, bottom-to-top rows (`src/renderer/offline_reference.h:76-78`).
- `tools/f16_check.py` (ticket 04): the evaluation functions of the kinds `oit-exact`, `oit-orders`, `oit-count`, `oit-absorbers`,
  `oit-overflow`; the OIT keys stay `pending` (their engine side lands with 09 and 10).
- No engine source. Consumers: tickets 09, 10, 11 (reported unsorted error), 13 (forced-overflow image against the same reference), 46.

Model (decision 12 "Blending array"; spec "Blending array" and "Composition order"):
1. Ray per pixel: origin = camera position; direction through the pixel centre (x + 0.5, y + 0.5), y down, with the pinhole construction of
   `tools/f15_reference.py:2517-2528` (`scale = height / (2·tan(fov_y/2))`).
2. Fragments: every intersection of the ray with a triangle of an instance whose material has the blend flag (both faces: the rigs are
   double sided), in float64 (Möller–Trumbore on world-space vertices = `world` × PLY positions). A fragment = view depth (distance along
   the camera direction), colour = the unlit material's displayed colour, alpha = `base[3]`. A lit blended material is refused (exit 2):
   lighting belongs to LIT-1…3.
3. Opaque depth: the nearest intersection with the non-blended instances along the same ray; fragments farther than it are dropped
   (spec: rejected by the depth test before they reach the rows).
4. Tie band: a pixel is excluded when two fragment depths, or a fragment depth and the opaque depth, differ by less than 1e-5 relative.
   Edge guard: the tool exits 2 if a pixel centre lies within 1/64 px of the screen-space edge of a blended primitive (the rigs put
   edges on 16-px boundaries or off screen, so coverage needs no band).
5. Composite: sort far to near; `C = background`; for each fragment `C = alpha·colour + (1 − alpha)·C`. Background = the engine's linear
   capture of the `/bg=1` twin. Result written as float32 PFM; also `count.npy` (fragments per pixel), `tie.npy`, `summary.json`
   (pixels with 1…K fragments, pixels with more than K, K = `--rows`, default 4; excluded fraction).
6. Named controls (each a separate output): `submission-order` (composite in instance slot order instead of depth order: OIT-1),
   `rows-minus-one` (overflow count with K − 1: OIT-3), `absorber-skipped` (the first absorber by slot removed: OIT-4), `alpha-one`
   (every alpha 1: the validation below), `farthest-wins` (alpha 1, farthest fragment kept: the control of the validation).
The tool never models the row merge: beyond K it is still the exact composite (decision 12: the overflow error is measured against it).

F16 path matrix: this ticket is a CPU tool plus four engine captures on existing code. Meshlet — the captures use `--geometry-path mesh`;
indexed overflow — N/A here (13 compares its forced-overflow capture with this reference); forced Apple9 — N/A (the reference has no
device path; 09 runs its captures with `--family apple9`); `--rt on/off` — off (unlit rigs); reconstruction — native, the reference
refuses a jittered camera; fog/atmosphere/clouds — N/A (17 extends the reference with the fog closed form); mirrored instances — unit
test: a mirrored instance (negative determinant) gives the same fragments; runtime activation, partial render, async-compute and
graph-transients — N/A (no engine code); scenes without the feature — a snapshot without a blended instance returns the background
unchanged (unit test, 0 ULP).

Reference (of this reference): deterministic, no noise. Float64 arithmetic; the float32 output rounding (6e-8 relative) is four orders of
magnitude below one third of the tightest gate (0.1 %). Modelled approximations: none below K; the tie band and the ROI rule of decision 12.
Independent validation: the `alpha-one` equality with the engine's opaque render (decision 12), on existing engine code.

Gates:
- [ ] Unit tests (no GPU), expected values analytic: one full-screen plane of alpha a over a constant background gives a·c + (1 − a)·b at
      every pixel; two interpenetrating planes swap order across their intersection line, whose pixels are in the tie band; three
      overlapping pixel-aligned rectangles give the analytic areas of the 1-, 2-, 3-fragment regions; an opaque rectangle removes the
      fragments behind it; a shuffled instance list gives a bit-identical output; PFM rows round-trip bottom to top — negative control
      `submission-order`: for two planes listed nearest first it must differ from the sorted composite by more than 0.5 % on the overlap.
- [ ] Reference validity (decision 12: "with every alpha set to 1 its image must equal the engine's opaque render of the same
      primitives") on `oit-planes-4`, `oit-quads`, `oit-occluded`: `alpha-one` over the `/bg=1` capture against the capture of the same rig
      with `--transparency off` (blended materials drawn opaque as in F15), tie band excluded, ROI at least 90 % of the pixels. Decision 12
      gives no number for "equal": see Proposed additions — negative control `farthest-wins`: must differ from the engine's opaque capture
      on every pixel with two or more fragments of different colour.
- [ ] Counts: for `oit-quads` the reference's maximum is 15 fragments per pixel, 43.6 % of the pixels above 4; for `oit-absorbers` 8 and
      10.1 % (the numbers computed for ticket 04 on 16-px blocks; the reference must reproduce them from the snapshot alone) — negative
      control `rows-minus-one`: the overflow count with K = 3 must be larger.
- [ ] The excluded fraction (tie band) is at most 10 % on every rig; expected about 1 % for four planes and 5 % for eight.

Feasibility: unlit surfaces display their base colour exactly (F15 measured "centre value = base colour with error 0.00000",
`tools/f15_corpus_notes.json:190`), the rigs' colours are exact in float32, and with alpha 1 every covered pixel is one constant colour,
so the validity check is an equality of constants plus coverage; coverage is unambiguous by construction (edges 0.5 px from every pixel
centre). The only ambiguity is depth order near intersection lines, removed by the tie band.
Identity: N/A for images (no engine change); resolve module of the four captures: fast (the rigs have no material feature).
Determinism: bit-reproducible: no random numbers, fixed summation order per pixel; the unit test runs the tool twice and compares bytes.
Cost: no engine cost. CPU: 921 600 rays × at most 128 triangles in numpy, under 30 s per rig. GPU: 5 captures of about 5 s.
Commands:
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/test_f16_reference.py` (under 1 min, no GPU).
- Captures (through the runner of ticket 04, which holds the GPU lock; `--pipeline-sync` and the fallback-draw check are its defaults):
  `python3 -I tools/f16_check.py --run --expect red --out build/f16-check/t05 --only oit-backdrop --only oit-occluded/bg=1 --only
  oit-planes-4 --only oit-quads --only oit-occluded --extra=--transparency --extra=off` (5 captures; the `--extra` pair replaces the
  runner's `--transparency on`).
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_reference.py blend build/f16-check/t05/oit-quads/snapshot
  --background build/f16-check/t05/oit-backdrop/engine.pfm --out build/f16-check/t05/oit-quads/reference --controls alpha-one
  farthest-wins submission-order rows-minus-one` and the same for the two other rigs (`oit-occluded` with its own background).
- Battery: `python3 tools/battery_pause.py --status` before the captures; no rest needed (25 s of GPU).
Timebox and fallback: one day. If the validity check fails on pixels outside the tie band, the difference is first localised (coverage,
depth order or colour) with the per-pixel `count.npy`; a reference that cannot be made equal is not used: the ticket stays open and
09 does not start (no threshold or band is widened).
Out of this ticket: fog on transparents (17), lit surfaces (14–16), the raster-transport reference (25), the particle raster reference
(33), decal projection (36); the engine-side overflow count (10); the numeric reading of the row merge (not modelled, by decision).

## Findings recorded while writing

1. Decision 12 defines the reference for "planes and screen-aligned quads" and says its validation "must equal" the engine's opaque
   render, without a metric, a tolerance or a band; every other row of the decision has them.
2. The reference needs the opaque scene twice: as an image (background) and as a depth (to drop occluded fragments). No linear depth
   capture exists (`--capture-linear-signal`, `src/core/launch_options.cpp:737-748`), so the opaque depth is computed from the snapshot
   geometry; a rig whose opaque geometry is not in the snapshot cannot be referenced.
3. The colour of an unlit material is read from the snapshot's GPU material (the lowering of `KHR_materials_unlit` onto emission,
   `src/renderer/gpu_types.h:68-70`), not from an independent description of the rig; the `alpha-one` check is what validates that reading.

## Proposed additions (for the planner)

- Numeric reading of "must equal" for the validity check: proposed 0 ULP on the float32 PFM outside the tie band (constants only), with
  the ROI rule of decision 12 (at least 90 % of the pixels kept).
- Whether `rows` beyond 4 and the weighted-blended fallback of owner item A5 need a second model in this tool (not written here).
