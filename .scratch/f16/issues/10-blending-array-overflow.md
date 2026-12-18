# 10: Blending-array overflow: mark, counters, debug view, report (OIT-3, OIT-4, OIT-5)
Roadmap: F16.1   Blocked by: 09b — the insertion with the merge rule (`shaders/oit_rows.h`) and the resolve; 05 — the reference's counts and controls; 03 — `--oit-debug overflow` and the report fields; 02 — `TF_COUNTERS`, `GPUTransparencyParams::debugMode`; 04 — rigs and runner; 01a — lock; 01b — base references   Blocks: 13b, 43, 45, 46 (the reverse of the Blocked-by lines in 00-index.md, round 4)
Status: written and merged, NOT verified on the device before the final battery (merges: 77b6eb99, 10b 290abf33; status corrected by 46b, 2026-12-03, from the git log). Final battery: attempt 6 (final binary a2eb6287 / sha256 6861463b, 2026-12-05): OIT-3 4/4 keys met (4/4 controls fail), OIT-4 6/6 (6/6), OIT-5 `oit-quads/order=sorted` 2/2 (its unsorted control is ticket 11's `oit-quads@unsorted`, which fails the gate), 15/15 keys; 18.10.d2-d13, 18.10b.c1-c6 and 22.10.e1 / e2 PASS, the conditional miscount fallback 26.10.g2 was not triggered; PARTIAL: device gates met; open boxes: '0 ULP against 09b's captures' not measured literally. Planning status before writing: ready (round 3 corrected) — nothing written yet. One agent-day.

Objective: a pixel whose rows were merged at least once carries the overflow mark (sign bit of `z3`, the last row's depth) to the resolve,
which counts covered and overflow pixels into a per-frame device counter that reaches `report.transparency.covered_pixels_last`,
`overflow_pixels_last`, `overflow_pixels_max`; `--oit-debug overflow` shows the marked pixels; OIT-3, OIT-4 and OIT-5 pass on the frozen
rigs, which also verifies the merge formula landed by 09b.

Contracts touched:
- `shaders/oit_rows.h` (09b): `oitInsert` sets the mark whenever it merges (`ib.z3 = -abs(ib.z3)`; depths of real fragments are > 0 with
  reverse-Z infinite projection, so a set sign bit is unambiguous and needs no extra byte — spec "Blending array"); every depth comparison
  reads `abs(z)`; a shift that moves a row into `z3` keeps the mark (sticky: `mark = signbit(z3) || merged`). The empty row keeps `z = +0`.
  `bool oitMarked(OitBlendingArray ib)` = `signbit(ib.z3)`. All on the eight named members (decision 01). The portable twin
  `src/renderer/oit_rows_ref.h` (09b) gains the same mark.
- `shaders/transparency.metal` `transparency_resolve_fs` (09a): `covered = T < 1`, `marked = oitMarked(ib)`; per-SIMD-group reduction
  `simd_sum` and one `atomic_fetch_add_explicit(…, memory_order_relaxed)` per group and counter into `device atomic_uint* counters
  [[buffer(TF_COUNTERS)]]` (slot 16 of ticket 02's table; words: covered, overflow, 2 reserved); `p.debugMode == 2` (`--oit-debug
  overflow`): output `(1, 0, 1, 0)` on marked pixels and `(0, 0, 0, 0)` elsewhere (with the composite of 09a the HDR becomes the mask:
  exactly 1.0 / 0.0 values, countable in the PFM).
- `src/platform/metal/transparency_passes.{h,cpp}`: one persistent 16-byte device buffer "Transparency counters" (zero at creation,
  through `context.memory()`) and per frame slot a 16-byte shared "Transparency counters readback", both created by the module's first
  `requestAll` (09a's allocation rule, OIT review m11: at declaration — scene load, outside measured frames — or at the first activation;
  never at module construction, so a featureless visibility run allocates nothing for transparency, as 22's absence check requires; O7:
  no allocation in a measured frame of a declared scene). The
  resolve accumulates into the persistent buffer; thread (0, 0) of "Transparency composite" (which binds it at `TF_COUNTERS` and the
  readback at `TF_COUNTERS_READBACK` of ticket 02's composite table) copies it to the slot's readback buffer and
  zeroes it, so the next frame starts from 0 without a clear pass (a fragment-stage clear inside the encoder would be a fragment producer;
  a separate fill pass would add an encoder; writer finding C-m12). Graph: the persistent buffer is an import without `ImportPerFrame`
  (its first access waits for the previous frame, CLAUDE.md render-graph rules), written `ShaderWrite` at `StageFragment` by
  "Transparency" (no consumer inside the encoder) and read / written at `StageDispatch` by the composite (Fragment → Dispatch across a
  queue barrier: legal); the readback buffer is imported `ImportPerFrame | ImportOutput` (pattern `atmosphere_passes.cpp:361`). Readback
  after the frame's shared-event value (pattern `checkSlot`, `atmosphere_passes.cpp:432-438`): `coveredLast`, `overflowLast`, `overflowMax`
  into `TransparencyReport` (ticket 03 fields).
- `GPUTransparencyParams::debugMode` (ticket 02, offset 92): 0 off, 1 rows (09a), 2 overflow (this ticket).
- Runner (`tools/f16_check.py`, ticket 04): evaluation kinds `oit-count`, `oit-absorbers`, `oit-overflow` (written by 05) switch from
  pending to active for OIT-3, OIT-4, OIT-5; `oit-count` reads both the report counter and the `--oit-debug overflow` capture.
- No new pipeline descriptor (the resolve keeps its key: the counter binding is in the existing function; constants unchanged). No GPU
  struct growth.

F16 path matrix:
- meshlet: gates below. indexed overflow: N/A until 13b (13b reruns OIT-3 and OIT-4 with forced overflow; the count must not change).
- forced Apple9: OIT-3 and OIT-4 with `--force-family apple9 --pipeline-sync` (unlit rigs: no preset-dependent pass, directive N2).
- `--rt on/off`: gates at `--rt off`; counters identical with `--rt on`.
- reconstruction: native = gates; MetalFX temporal (unlit chain): counters unchanged (the resolve is before the upscale), not gated;
  MetalFX denoised: excluded (owner B3).
- fog/atmosphere/clouds: N/A (17 adds fog; the mark does not depend on it).
- mirrored instances: N/A (rigs double sided; 19).
- runtime activation: N/A (22). partial render: N/A (12 reports the counters on its fixture).
- async-compute and graph-transients: `oit-quads` counter and capture identical with each flag; split encoding N/A.
- scenes without the feature: pass absent, `covered_pixels_last == overflow_pixels_last == 0`, report keys present (ticket 03).

Fixtures (ticket 04, frozen): `oit-quads` (64 screen-aligned quads, edges on 16-px multiples, distances `3.0 + 0.05·π(q)` m, at most 15
fragments per pixel, 43.6 % of the pixels above 4, 88.2 % covered), `oit-quads/order=sorted` (back to front), `oit-quads/order=front`,
`oit-absorbers` (Q0…Q31 with colour 0, at most 8 fragments, 10.1 % above 4) and its `/order=sorted`, `/order=front` twins (review m10:
"any order"), `oit-planes-1…4`, `oit-planes-6`, `oit-planes-8` (every pixel overflows), background `oit-backdrop`; 1280×720, 8 frames,
frame 7, seed 1, `--pipeline-sync`, no lighting flag; `--oit-debug overflow` twins of `oit-quads` and `oit-planes-6`.

Reference: `tools/f16_reference.py blend` (05): exact composite and per-pixel fragment counts (`count.npy`), controls `rows-minus-one` and
`absorber-skipped`; deterministic; validated by 05's `alpha-one` check. The quads rig has distinct depths everywhere (tie band empty), so
the scalar report counter is comparable to the reference count without a band.

Gates (decision 12, frozen 2026-11-18; copied verbatim):
- [x] OIT-3 overflow counted — number of pixels with more than K fragments, tie band excluded, on the quad rig: engine count == reference
      count (exact); key `oit-quads@count`; the engine count is both `overflow_pixels_last` and the number of magenta pixels of the
      `--oit-debug overflow` capture — negative control: K lowered by one in the reference (`rows-minus-one`, count must differ: larger
      than 43.6 % of the pixels).
- [x] OIT-4 background weight — fixture of pure absorbers (zero colour), 1..8 fragments per pixel, any order: max <= 0.5 %; keys
      `oit-absorbers`, `oit-absorbers/order=sorted`, `oit-absorbers/order=front` — negative control: one absorber skipped in the
      reference (`absorber-skipped`).
- [x] OIT-5 overflow error — `e` over overflow pixels, coherent submission (sorted): p99 <= 0.5 % (a sorted stream is exact with one row);
      key `oit-quads/order=sorted` — control: unsorted submission of the same fixture reported next to it (declared, not gated; F16-S2
      measured 0.28 max error for random order vs 0.004–0.006 sorted): `oit-quads` as generated if ticket 11 has not landed, `oit-quads`
      with `--debug-transparency-corrupt unsorted` if it has (11 sorts the generated order; the two tickets are independent since round 2,
      directive R5). The OIT-5 ROI is the reference's overflow mask (`count.npy` > K), not the engine mark.
Ticket acceptance:
- [x] `oit-planes-6` and `oit-planes-8`: every pixel is marked in the `--oit-debug overflow` capture and `overflow_pixels_last == 921 600`
      (ticket 04: at least 5 fragments on every pixel; a tie changes the order of two rows, never the count).
- [x] Review m1: `oit-planes-1…4`: `overflow_pixels_last == 0`; `covered_pixels_last` == the reference's covered count — 821 520 for
      `oit-planes-1` (P0 is behind the backdrop on 100 080 px), 921 600 for `-2`, `-3`, `-4` (ticket 04's numbers; plane–backdrop ties: 0 px).
- [ ] OIT-1 and OIT-2 of 09b still pass (the mark must not change a non-overflowing image: 0 ULP against 09b's captures). — open at the final battery (attempt 6): '0 ULP against 09b's captures' not measured literally: OIT-1 12 / 12 and OIT-2 2 / 2 keys met on the final binary and 18.13b.b6-b16 hold the non-overflow captures at 0 ULP against the pre-13b build, but no step compares with 09b's own captures
- [x] p99 and max of OIT-5 both reported (thin margin, ticket 04 finding 3).
- [x] Doctest on `oit_rows_ref.h`: the equal-depth rule ("a new fragment with an equal depth goes in front", R57; decision 02 comment) and
      the sticky mark through a shift — the rule is invisible to the gates (tie band), so the doctest pins it (writer finding C-m13).

Feasibility: OIT-3 is integer counting on a rig without depth ties and with pixel-aligned edges (no coverage ambiguity, ticket 04); OIT-4:
transmittance-only rows multiply exactly-representable `1 − a` (dyadic alphas, `(1 + r(15))/16`) in half precision, one rounding per merge,
worst case n·2⁻¹¹ = 0.39 % for 8 fragments, plus at most 2^-12 relative for the RGBA16F HDR store: < 0.5 % in every order; OIT-5: a
back-to-front stream merges the two farthest rows, which is the exact under-composite; F16-S2 sorted streams of up to 22 fragments: max
0.004–0.006 absolute on values of order 1, so p99 below 0.5 % is plausible but thin (merges accumulate half rounding).
Identity: images of non-overflowing pixels unchanged (0 ULP against 09b on OIT-1 / OIT-2 rigs); scenes without blended materials: 0 px,
descriptors byte-identical.
Determinism: counters are integer sums (order-free); images bit-reproducible for a fixed submission order; beyond K weakly order dependent
(declared, support id `beyond_4_farthest_rows_merged_weakly_order_dependent_counted`, ticket 03).
Cost: one `simd_sum` + at most two atomics per SIMD-group in the resolve; worst case (`oit-planes-8`, every pixel marked) measured and
reported; estimate < 0.02 ms at 1080p. 16 B per frame slot. D2 band not required: the pass is absent on Sponza and only F16 shaders change
(`PIPELINES` counts of D2 equal the base, `tools/f16_exact.sh` byte-identical).
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); `python3 -I tools/f16_check.py
--run --expect green --only oit-quads@count --only oit-absorbers --only oit-absorbers/order=sorted --only oit-absorbers/order=front --only
oit-quads/order=sorted --only oit-quads --only oit-planes-1 --only oit-planes-2 --only oit-planes-3 --only oit-planes-4 --only oit-planes-6
--only oit-planes-8 --out build/f16-check/t10` (≈3 min GPU; lock, `--pipeline-sync` and the fallback-draw refusal by the runner);
`--family apple9` rerun (≈2 min); `--extra=--debug-async-compute` and `--extra=--debug-graph-transients` reruns of `oit-quads` (≈30 s);
`visual_check` ×4 (plain and `EXTRA_ARGS=` each graph debug flag: `--debug-async-compute`, `--debug-graph-transients`, `--debug-split-encoding`, decision 12 "Regression"; ≈12 min). Battery: status before, `--rest 120 --low 40 --high 60` after.
Timebox and fallback: one day. If `simd_sum` in the fragment stage miscounts (helper lanes or partial SIMD-groups), the resolve uses one
atomic per marked pixel (measured cost reported). If OIT-5 fails (OIT review M6, directive R9), the first test is the mesh-order pair of
13b on the same rig (`oit-quads/order=sorted` meshlet capture vs its `--variant overflow` capture, 0 ULP): if the pair differs, the cause
is mesh-shader primitive order and the fixed fallback is the indexed path every frame (09b / 13b), never A5; only if the indexed capture
also fails OIT-5 is it reported to the owner with p99 / max, with owner item A5 (weighted blended OIT for the tail) as the declared
fallback. No threshold change.
Out of this ticket: instance order (11), which turns the generated `oit-quads` order into a coherent stream; overflow in particles (33a);
the indexed path (13b).

## Findings recorded while writing

1. Decision 02 measured the spike's equal-depth rule "behind" while the spec follows the paper ("in front"); the tie band keeps both out of
   OIT-1…5, so the doctest on the portable twin pins the engine's choice.
2. The spec's overflow counter has no clear rule in its text; this ticket clears it in the composite (copy-and-zero), which keeps the pass
   list of the spec unchanged.

## Round 1 changes

- OIT lane: m1 (`covered_pixels_last` compared with the reference's covered count, 821 520 / 921 600, not the screen area), m10 (OIT-4 in
  three orders), M1 (mark and test on the named member `z3`), M8 (counter slot `TF_COUNTERS` of ticket 02), M4 (OIT-5 unsorted arm moves
  to 03's switch after 11).
- Dependencies (N17): blocked by 01, 03, 04, 05, 09b.

## Round 2 changes

- OIT review M6 / directive R9: an OIT-5 failure is first tested against 13b's mesh-vs-indexed pair on `oit-quads/order=sorted`; a
  mesh-order failure takes the indexed-every-frame fallback, not A5.
- Directive R5 / OIT review m3: 11 no longer depends on this ticket (its OIT-5 ROI is the reference's `count.npy`); the unsorted arm of
  OIT-5 is the generated order or 03's `unsorted` switch, whichever exists when this ticket lands. Blocks: 11 removed.
- Blocked by adds 02 (slot and field) and is split into 01a / 01b (R6). Directive R19: every capture is 04's capture command plus
  `--oit-debug overflow`, `--rt on`, `--force-family apple9` or a graph debug flag, accepted on the environment-0 unlit rig (`--oit-debug`
  needs the visibility path and transparency on, both given).
- Planner decision 4 (round 2): the counter readback is bound at 02's composite-table slot `TF_COUNTERS_READBACK`.

## Round 3 changes

- OIT review m11: the counter and readback buffers are created at the module's first `requestAll` (declaration or first activation, 09a /
  22's allocation rule), not with the module, so featureless runs allocate nothing for transparency.
- Directive S13: Blocks regenerated as the reverse of the Blocked-by lines (43, 46 added).

## Round 3 late additions (planner)

- Allocation timing (22's allocation check): the covered / overflow counters and their readback are allocated at the first presence or
  declaration of a blended material (with 09a's `requestAll`), never at module construction; a scene without blended materials allocates
  nothing (`memory.categories` equal to a `--transparency off` run).
