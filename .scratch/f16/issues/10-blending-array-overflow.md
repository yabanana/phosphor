# 10: Blending-array overflow: mark, counters, debug view, report (OIT-3, OIT-4, OIT-5)
Roadmap: F16.1   Blocked by: 09b — the insertion with the merge rule (`shaders/oit_rows.h`) and the resolve; 05 — the reference's counts and controls   Blocks: 11 (its gate is OIT-5 on the generated order), 45
Status: ready after 09b — nothing written yet.

Objective: a pixel whose rows were merged at least once carries the overflow mark (sign bit of the last row's depth) to the resolve,
which counts covered and overflow pixels into a per-frame device counter that reaches `report.transparency.covered_pixels_last`,
`overflow_pixels_last`, `overflow_pixels_max`; `--oit-debug overflow` shows the marked pixels; OIT-3, OIT-4 and OIT-5 pass on the
frozen rigs, which also verifies the merge formula landed by 09b.

Contracts touched:
- `shaders/oit_rows.h` (09b): `oitInsert` sets the mark whenever it merges (`z[3] = -abs(z[3])`; depths of real fragments are > 0 with
  reverse-Z infinite projection, so a set sign bit is unambiguous and needs no extra byte — spec "Blending array"); every depth
  comparison reads `abs(z)`; a shift that moves the last row keeps the mark (sticky: `mark = signbit(z[3]) || merged`). The empty row
  keeps `z = +0`. `oitMarked(ib)`: `signbit(ib.z[OIT_ROWS - 1])`.
- `shaders/transparency.metal` `transparency_resolve_fs` (09a): `covered = T < 1`, `marked = oitMarked(ib)`; per-SIMD-group reduction
  `simd_sum` and one `atomic_fetch_add_explicit(…, memory_order_relaxed)` per group and counter into `device atomic_uint* counters
  [[buffer(16)]]` (two words: covered, overflow); `p.debugMode == 2` (`--oit-debug overflow`): output `(1, 0, 1, 0)` on marked pixels and
  `(0, 0, 0, 0)` elsewhere (with the composite of 09a the HDR becomes the mask: exactly 1.0/0.0 values, countable in the PFM).
- `src/platform/metal/transparency_passes.{h,cpp}`: one persistent 16-byte device buffer "Transparency counters" (zero at creation,
  through `context.memory()`, allocated with the module: O7) and per frame slot a 16-byte shared "Transparency counters readback". The
  resolve accumulates into the persistent buffer; thread (0, 0) of "Transparency composite" copies it to the slot's readback buffer
  and zeroes it, so the next frame starts from 0 without a clear pass (a fragment-stage clear inside the encoder would be a fragment
  producer; a separate fill pass would add an encoder). Graph: the persistent buffer is an import without `ImportPerFrame` (its first
  access waits for the previous frame, CLAUDE.md render-graph rules), written `ShaderWrite` at `StageFragment` by "Transparency" (no
  consumer inside the encoder) and read/written at `StageDispatch` by the composite (Fragment → Dispatch across a queue barrier:
  legal); the readback buffer is imported `ImportPerFrame | ImportOutput` (pattern `atmosphere_passes.cpp:361`). Readback after the
  frame's shared-event value (pattern `checkSlot`, `atmosphere_passes.cpp:432-438`): `coveredLast`, `overflowLast`, `overflowMax` into
  `TransparencyReport` (ticket 03 keys).
- `GPUTransparencyParams::debugMode` (ticket 02, offset 92): 0 off, 1 rows (09a), 2 overflow (this ticket).
- Runner (`tools/f16_check.py`, ticket 04): evaluation kinds `oit-count`, `oit-absorbers`, `oit-overflow` (ticket 05 wrote them) switch
  from pending to active for OIT-3, OIT-4, OIT-5; `oit-count` reads both the report counter and the `--oit-debug overflow` capture.
- No new pipeline descriptor (the resolve keeps its key: the counter binding is in the existing function); the archive entry of the
  resolve is re-harvested only if its function constants change (they do not). No GPU struct growth.

F16 path matrix:
- meshlet: gates below. indexed overflow: N/A until 13 (13 reruns OIT-3 with forced overflow, the count must not change).
- forced Apple9: OIT-3 and OIT-4 with `--force-family apple9 --pipeline-sync`.
- `--rt on/off`: gates at `--rt off`; counters identical with `--rt on`.
- reconstruction: native = gates; MetalFX temporal and denoised: counters unchanged (the resolve is before the upscale), not gated.
- fog/atmosphere/clouds: N/A (17 adds fog; the mark does not depend on it).
- mirrored instances: N/A (rigs double sided; 19).
- runtime activation: N/A (22). partial render: N/A (12 reruns OIT-3 on its fixture).
- async-compute and graph-transients: `oit-quads` counter and capture identical with each flag.
- scenes without the feature: pass absent, `covered_pixels_last == overflow_pixels_last == 0`, report keys present (ticket 03).

Fixtures (ticket 04, frozen): `oit-quads` (64 screen-aligned quads, edges on 16-px multiples, distances `3.0 + 0.05·π(q)` m, at most 15
fragments per pixel, 43.6 % of the pixels above 4, 88.2 % covered), `oit-quads/order=sorted` (back to front), `oit-quads/order=front`,
`oit-absorbers` (Q0…Q31 with colour 0, at most 8 fragments, 10.1 % above 4), `oit-planes-6`, `oit-planes-8` (every pixel overflows),
backgrounds `oit-backdrop`; 1280×720, 8 frames, frame 7, seed 1, `--pipeline-sync`; `--oit-debug overflow` twins of `oit-quads` and
`oit-planes-6`.

Reference: `tools/f16_reference.py blend` (05): exact composite and per-pixel fragment counts (`count.npy`), controls `rows-minus-one`
and `absorber-skipped`; deterministic; validated by 05's `alpha-one` check. The quads rig has distinct depths everywhere (tie band
empty), so the scalar report counter is comparable to the reference count without a band.

Gates (decision 12, frozen 2026-11-18; copied verbatim):
- [ ] OIT-3 overflow counted — number of pixels with more than K fragments, tie band excluded: engine count == reference count (exact);
      key `oit-quads@count`; the engine count is both `overflow_pixels_last` and the number of magenta pixels of the `--oit-debug
      overflow` capture — negative control: K lowered by one in the reference (`rows-minus-one`, count must differ: 43.6 % → larger).
- [ ] OIT-4 background weight — fixture of pure absorbers (zero colour), any fragment count and order: max <= 0.5 %; key
      `oit-absorbers` — negative control: one absorber skipped in the reference (`absorber-skipped`).
- [ ] OIT-5 overflow error — `e` over overflow pixels, coherent submission (sorted): p99 <= 0.5 % (a sorted stream is exact with one
      row); key `oit-quads/order=sorted` — control: unsorted submission of the same fixture reported next to it (`oit-quads` as
      generated: declared, not gated; F16-S2 measured 0.28 max error for random order vs 0.004–0.006 sorted).
Ticket acceptance:
- [ ] `oit-planes-6` and `oit-planes-8`: every active-region pixel outside the reference's tie band is marked in the `--oit-debug
      overflow` capture (exact), and `overflow_pixels_last` (which includes the tie band) is reported next to that count.
- [ ] `oit-planes-1…4`: `overflow_pixels_last == 0`; `covered_pixels_last` == active-region pixel count (planes cover the screen).
- [ ] OIT-1 and OIT-2 of 09b still pass (the mark must not change a non-overflowing image: 0 ULP against 09b's captures).
- [ ] p99 and max of OIT-5 both reported (ticket 04 finding 3: thin margin).

Feasibility: OIT-3 is integer counting on a rig without depth ties and with pixel-aligned edges (no coverage ambiguity, ticket 04);
OIT-4: transmittance-only rows multiply exactly-representable `1 − a` (dyadic alphas, `(1 + r(15))/16`) in half precision, one rounding
per merge, worst case n·2⁻¹¹ = 0.39 % for 8 fragments (ticket 04 finding 2) < 0.5 %; OIT-5: a back-to-front stream merges the two
farthest rows, which is the exact under-composite; F16-S2 sorted streams of up to 22 fragments: max 0.004–0.006 absolute on values of
order 1, so p99 of `e` below 0.5 % is plausible but thin (merges accumulate half rounding).
Identity: images of non-overflowing pixels unchanged (0 ULP against 09b on OIT-1/OIT-2 rigs); scenes without blended materials: 0 px,
descriptors byte-identical.
Determinism: counters are integer sums (order-free); images bit-reproducible for a fixed submission order; beyond K weakly order
dependent (declared, support table `beyond_4_farthest_rows_merged_weakly_order_dependent_counted`).
Cost: one `simd_sum` + at most two atomics per SIMD-group in the resolve; worst case (`oit-planes-8`, every pixel marked) measured and
reported; estimate < 0.02 ms at 1080p. 16 B per frame slot. D2 band: not required (pass absent on Sponza; only F16 shaders change) —
`PIPELINES` counts of D2 equal the base.
Commands: `cmake --build build/release -j 8 && ctest --test-dir build/release --output-on-failure` (≈3 min); `python3 -I
tools/f16_check.py --run --expect green --only oit-quads@count --only oit-absorbers --only oit-quads/order=sorted --only oit-quads --only
oit-planes-6 --only oit-planes-8 --out build/f16-check/t10` (≈2 min GPU; lock, `--pipeline-sync` and the fallback-draw refusal by the
runner); `--family apple9` rerun (≈2 min); `--extra=--debug-async-compute` and `--extra=--debug-graph-transients` reruns of `oit-quads`
(≈30 s); `visual_check` ×3 (≈9 min). Battery: status before, rest 120 s after.
Timebox and fallback: one day. If `simd_sum` in the fragment stage miscounts (helper lanes or partial SIMD-groups), the resolve uses one
atomic per marked pixel (measured cost reported). If OIT-5 fails, it is reported to the owner with p99/max; no threshold change; owner
item A5 (weighted blended OIT for the tail) is the declared fallback.
Out of this ticket: instance order (11), which turns the generated `oit-quads` order into a coherent stream; overflow in particles (33);
the indexed path (13).

## Findings recorded while writing

1. Decision 02 measured the spike's equal-depth rule "behind" while the spec follows the paper ("in front"); the tie band keeps both out
   of OIT-1…5, so the engine's choice is not observable by any gate — a doctest in `tests/` on a portable C++ twin of `oitInsert` (same
   header compiled for the host, as `cull_math.h`) pins it.
2. The spec says the resolve "increments the frame's blending-array overflow counter (a device buffer)" but no rule clears it; this
   ticket clears it in the composite (copy-and-zero), which keeps the pass list of the spec unchanged.
