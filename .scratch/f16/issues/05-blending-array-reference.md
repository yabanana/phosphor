# 05: Independent blending-array reference
Roadmap: F16.1   Blocked by: 04 — the rigs, their snapshots, the runner hooks (`tools/f16_check.py`, which holds the GPU lock) and the coverage numbers it pins; 01a — `tools/gpu_lock.py`, imported by the runner for the five validation captures   Blocks: 09b, 10, 11, 12, 13b, 17, 19, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device (wave 6, 2026-11-25: 9d302494; residues W5-R2, W6-R1, W6-R6): the Python and doctest gates are green on the merged tree; no box is ticked — the t05-on / t05-off captures, the validity check on device snapshots and the evaluation kinds on real captures wait for the final battery. The intra-instance submission-order gate line cannot be observed as written (W6-R1). Planning status before writing: ready (round 3 corrected) — nothing written yet. One agent-day. Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): 18.05.c1-c6 PASS (blend reference with its five controls on `oit-planes-4`, `oit-quads`, `oit-occluded`; validity against the `--transparency off` captures), 18.05.d1-d8 PASS (snapshot counts reproduced: quads max 15 fragments, 401 920 px above 4 = 43.6 %, covered 812 544 = 88.2 %, absorbers 8 and 92 928 px = 10.1 %, tie band 0 / 0 / 36 / 36 / 188 / 370 px, exact-tie 0 px on planes 1-4), 18.05.b exits 3 as designed, 11 `oit-blend` keys and 1 `oit-count` key met in 18.1; ctest 182/182; verified on M5 for its gates

Objective: `tools/f16_reference.py blend` computes, from a rig's exported snapshot and the engine's capture of the opaque scene, the
exactly sorted composite of the blended primitives per pixel centre in double precision, the fragment count per pixel, the tie and
exact-tie masks and the named negative controls; it is proven by analytic unit tests and by the validity check of decision 12, which
needs no F16 rendering code: with every alpha forced to 1 the reference equals the engine's opaque render of the same primitives, 0 ULP
outside the depth-tie band.

Contracts touched:
- New `tools/f16_reference.py` (numpy only, no Mitsuba) and `tools/test_f16_reference.py`, on the structure of `tools/f15_reference.py`
  (written from the specification, `:1-11`; command-line entry `:3404-3429`) and `tools/test_f15_reference.py:1-11,63` (expected values
  from identities, never from re-running the formula). `tools/test_f16_reference.py` is registered in ctest by THIS ticket (directive
  R27) as `f16_reference_python`, in the `foreach` of F16 numpy tests that ticket 04 adds to the uv block of `tests/CMakeLists.txt:150-160`. Later
  tickets add subcommands to the same file: `fog` (17), `decal` (38b1, 39, 40); this ticket owns `blend` and the shared snapshot readers.
- Inputs it reads, all existing: `scene.json` of `--export-reference` — camera `position`, `direction`, `up`, `fov_y_radians`, `width`,
  `height`, `jitter_pixels` (`src/renderer/offline_reference.cpp:218-221`; a jittered camera is refused as `tools/f15_reference.py:2515-2516`
  does), materials `base`, `emissive`, `alpha_cutoff`, `flags` (`:237-242`; bit 4 = `MATERIAL_FLAG_BLEND` of ticket 02, bit 2 = unlit),
  `meshes` as `mesh_<k>.ply` (`:248-249`, `REFERENCE_MESH_VERSION` 2, `src/renderer/offline_reference.h:50`; reader `read_ply`,
  `tools/f15_reference.py:2552`), instances `slot`, `mesh`, `material`, `world` (`:250-254`); floats with `max_digits10` (`:215`). PFM:
  32-bit linear RGB, bottom-to-top rows (`src/renderer/offline_reference.h:76-78`).
- `tools/f16_check.py` (ticket 04): the evaluation functions of the kinds `oit-exact` (OIT-1, per-key control), `oit-orders` (OIT-2 with
  the exact-tie precondition), `oit-count` (OIT-3), `oit-absorbers` (OIT-4), `oit-overflow` (OIT-5); the OIT keys stay `pending` (their
  engine side lands with 09b and 10).
- No engine source. Consumers: 09b, 10, 11 (the unsorted error reported next to OIT-5), 12 (two planes at N = 0), 13b (forced-overflow
  captures against the same reference), 46.

Model (decision 12 "Blending array"; spec "Blending array" and "Composition order"):
1. Ray per pixel: origin = camera position; direction through the pixel centre (x + 0.5, y + 0.5), y down, with the pinhole construction
   of `tools/f15_reference.py:2517-2528` (`scale = height / (2·tan(fov_y/2))`).
2. Fragments: every intersection of the ray with a triangle of an instance whose material has the blend flag (both faces: the rigs are
   double sided; a single-sided blended material keeps only front faces, the engine's fragment rule of 09b, `front = frontFacing !=
   mirrored`), in float64 (Möller–Trumbore on world-space vertices = `world` × PLY positions). A fragment = view depth (distance along the
   camera direction), colour = the unlit material's displayed colour (the lowered emission, `src/renderer/gpu_types.h:68-70`), alpha =
   `base[3]`. A lit blended material is refused (exit 2): lighting belongs to LIT-1…3.
3. Opaque depth: the nearest intersection with the non-blended instances along the same ray; fragments farther than it are dropped (spec:
   rejected by the depth test before they reach the rows).
4. Tie band: a pixel is excluded when two fragment depths, or a fragment depth and the opaque depth, differ by less than 1e-5 relative.
   Exact-tie candidates (review m2): pixels where two fragment depths differ by less than 2^-22 relative (two float32 rasteriser depths
   could be equal, so "equal goes in front" would make the image order dependent); written as `exact_tie.npy` and counted in the
   summary. Edge guard: the tool exits 2 if a pixel centre lies within 1/64 px of the screen-space edge of a blended primitive (the rigs
   put edges on 16-px boundaries or off screen, so coverage needs no band).
5. Composite: sort far to near; `C = background`; for each fragment `C = alpha·colour + (1 − alpha)·C`. Background = the engine's linear
   capture of the `/bg=1` twin. Result as float32 PFM; also `count.npy` (fragments per pixel), `tie.npy`, `exact_tie.npy`,
   `summary.json` (covered pixels, pixels with 1…K fragments, pixels with more than K, K = `--rows`, default 4; excluded fraction).
6. Named controls (each a separate output): `submission-order` (composite in submission order instead of depth order: OIT-1 on rigs
   with two or more interpenetrating planes; OIT review m6: **submission order = (instance slot, authored triangle index)** — instances
   in slot order and, within one instance, triangles in the order of its index buffer (the PLY face order, `read_ply`), so two fragments
   of ONE instance, e.g. two faces of 19's cube, also have a defined submission order), `not-premultiplied` (`C = colour + (1 − alpha)·C`: OIT-1 on `oit-planes-1`, where
   submission order equals depth order, review M4), `rows-minus-one` (overflow count with K − 1: OIT-3), `absorber-skipped` (the first
   absorber by slot removed: OIT-4), `alpha-one` (every alpha 1: the validation below), `farthest-wins` (alpha 1, farthest fragment kept:
   the control of the validation).
The tool never models the row merge: beyond K it is still the exact composite (decision 12: the overflow error is measured against it).

F16 path matrix: this ticket is a CPU tool plus five engine captures on existing code. Meshlet — the captures use `--geometry-path mesh`;
indexed overflow — N/A here (13b compares its forced-overflow capture with this reference); forced Apple9 — N/A (the reference has no
device path; 09b runs its captures with `--family apple9`); `--rt on/off` — off (unlit rigs); reconstruction — native; the reference
refuses a jittered camera (MetalFX temporal captures are judged by 20's clips, MetalFX denoised is excluded by owner B3); fog/atmosphere/
clouds — N/A (17 adds `fog`); mirrored instances — unit test: a mirrored instance (negative determinant) gives the same fragments, and a
single-sided mirrored instance keeps the faces the 09b rule keeps; runtime activation, partial render, async-compute and graph-transients
— N/A (no engine code); scenes without the feature — a snapshot without a blended instance returns the background unchanged (unit test,
0 ULP).

Reference (of this reference): deterministic, no noise. Float64 arithmetic; the float32 output rounding (6e-8 relative) is four orders of
magnitude below one third of the tightest gate (0.1 %). Modelled approximations: none below K; the tie band and the ROI rule of decision
12. Independent validation: the `alpha-one` equality with the engine's opaque render (decision 12), on existing engine code.

Gates:
- [x] Unit tests (no GPU), expected values analytic: one full-screen plane of alpha a over a constant background gives a·c + (1 − a)·b at
      every pixel; two interpenetrating planes swap order across their intersection line, whose pixels are in the tie band; three
      overlapping pixel-aligned rectangles give the analytic areas of the 1-, 2-, 3-fragment regions; an opaque rectangle removes the
      fragments behind it; a shuffled instance list gives a bit-identical output; PFM rows round-trip bottom to top — negative controls:
      `submission-order` for two planes listed nearest first must differ from the sorted composite by more than 0.5 % on the overlap;
      `not-premultiplied` for one plane of colour 4, alpha 0.25 over background 0.125 must differ by more than 0.5 %; intra-instance
      tie (m6): a closed box of one instance whose far face comes LATER in the index buffer than its near face gives a
      `submission-order` composite that differs from the sorted one by more than 0.5 % on the overlap, and the same box with the face
      order swapped gives the sorted composite exactly.
- [x] Reference validity (decision 12, verbatim: "with every alpha set to 1 its image must equal the engine's opaque render of the same
      primitives: 0 ULP outside the depth-tie band, ROI rule as above") on `oit-planes-4`, `oit-quads`, `oit-occluded`: `alpha-one` over
      the `/bg=1` capture against the capture of the same rig with `--transparency off` (blended materials drawn opaque as in F15), ROI at
      least 90 % of the pixels — negative control `farthest-wins`: must differ from the engine's opaque capture on every pixel with two
      or more fragments of different colour.
- [x] Counts reproduced from the snapshot alone (the numbers pinned by ticket 04): `oit-quads` maximum 15 fragments per pixel, 43.6 % of
      the pixels above 4, 88.2 % covered; `oit-absorbers` 8 and 10.1 %; covered pixels 821 520 (`oit-planes-1`) and 921 600
      (`oit-planes-2…4`); tie band 0 / 0 / 36 / 36 / 188 / 370 px for 1 / 2 / 3 / 4 / 6 / 8 planes; exact-tie candidates 0 px for
      `oit-planes-1…4` (the OIT-2 precondition) — negative control `rows-minus-one`: the overflow count with K = 3 must be larger.
- [x] The excluded fraction (tie band) is at most 10 % on every rig (the ROI rule); the computed values are below 0.05 %.

Feasibility: unlit surfaces display their base colour exactly (F15 measured "centre value = base colour with error 0.00000",
`tools/f15_corpus_notes.json:190`), the rigs' colours are exact in float32 and half (the RGBA16F chain of 04), and with alpha 1 every
covered pixel is one constant colour, so the validity check is an equality of constants plus coverage; coverage is unambiguous by
construction (edges 0.5 px from every pixel centre). The only ambiguity is depth order near intersection lines, removed by the tie band.
Identity: N/A for images (no engine change). Resolve module of the five captures: the rigs' unlit materials carry the SpecularIor feature
bit after `lowerUnlit` (`src/renderer/material_description.cpp:30-33,66-69`; writer finding C-M8), so they are feature scenes; every
comparison of this ticket is between captures of the same binary and rig family, hence of the same module (module named in the summary).
Determinism: bit-reproducible: no random numbers, fixed summation order per pixel; the unit test runs the tool twice and compares bytes.
Cost: no engine cost. CPU: 921 600 rays × at most 128 triangles in numpy, under 30 s per rig. GPU: 5 captures of about 5 s.
Commands:
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/test_f16_reference.py` (under 1 min, no GPU; also `ctest -R
  f16_reference_python`).
- Captures (through the runner of ticket 04, which holds the GPU lock; `--pipeline-sync` and the fallback-draw check are its defaults):
  `python3 -I tools/f16_check.py --run --expect red --out build/f16-check/t05 --only oit-backdrop --only oit-occluded/bg=1 --only
  oit-planes-4 --only oit-quads --only oit-occluded --extra=--transparency --extra=off` (5 captures; the `--extra` pair replaces the
  runner's `--transparency on`).
- `uv run --offline --no-project --python 3.13 --with numpy python -I tools/f16_reference.py blend build/f16-check/t05/oit-quads/snapshot
  --background build/f16-check/t05/oit-backdrop/engine.pfm --out build/f16-check/t05/oit-quads/reference --controls alpha-one
  farthest-wins submission-order not-premultiplied rows-minus-one` and the same for the two other rigs (`oit-occluded` with its own
  background); the count check on the snapshots of `oit-planes-1…8` and `oit-absorbers` (CPU only).
- Battery: `python3 tools/battery_pause.py --status` before the captures; no rest needed (25 s of GPU).
Timebox and fallback: one day. If the validity check fails on pixels outside the tie band, the difference is first localised (coverage,
depth order or colour) with `count.npy`; a reference that cannot be made equal is not used: the ticket stays open and 09b does not start
(no threshold or band is widened).
Out of this ticket: fog on transparents (17), lit surfaces (14–16), the raster-transport reference (25), the particle raster reference
(33b), decal projection (38b1, 39, 40); the engine-side overflow count (10); the numeric reading of the row merge (not modelled, by decision).

## Findings recorded while writing

1. The reference needs the opaque scene twice: as an image (background) and as a depth (to drop occluded fragments). The opaque depth is
   computed from the snapshot geometry; a rig whose opaque geometry is not in the snapshot cannot be referenced.
2. The colour of an unlit material is read from the snapshot's GPU material (the lowering of `KHR_materials_unlit` onto emission), not
   from an independent description of the rig; the `alpha-one` check is what validates that reading.

## Proposed additions (for the planner)

- A second model for owner item A5 (weighted blended OIT, the declared fallback) is not written; it is needed only if A5 triggers.

## Round 1 changes

- OIT lane: M4 (`not-premultiplied` control for the single-fragment rig; per-key controls), m2 (exact-tie candidates counted: the OIT-2
  precondition), m1 (coverage and tie numbers of 04 reproduced; expected tie fractions corrected from "1 % / 5 %" to the computed
  values), m4 (decision 12 now gives the validity metric: 0 ULP outside the tie band; the proposed addition removed); the "fast module"
  statement corrected (writer finding C-M8, 09b finding).
- Dependencies (N17): blocked by 01 and 04.

## Round 2 changes

- OIT review: 05 passed the precision checklist; no item of the round-2 reviews targets it. Status updated.
- Directive R27: `tools/test_f16_reference.py` registered in ctest by this ticket (`f16_reference_python`).
- Directive R6: "01" split; the only real need is 01a's `tools/gpu_lock.py` (through the runner); the base references of 01b are not
  read by this ticket (every comparison is between captures of the new binary), so 01b is not a blocker.
- Directive R19: the five captures are ticket 04's capture command (checked there against `src/core/launch_options.cpp`) plus
  `--transparency off`, a value 03 accepts on the visibility path.
- Consumers named for the split tickets (13b uses this reference on the indexed path; 11 for the generated-order OIT-5; 19 reads the
  exact composite, never a merge model — OIT review m4 is 19's fix).

## Round 3 changes

- OIT review m6: the `submission-order` control defines the intra-instance order (authored triangle index within the instance's index
  buffer, after the slot order), so it is defined on 19's single-instance cube; unit test added with both face orders.
- PR-1 (directive S2) uses this tool on 12's `/bursts=0` snapshot: listed among the consumers (12's line names 05 already).
- Directive S13: Blocks regenerated as the reverse of the Blocked-by lines (17, 19, 46 added).
