# Review of draft briefs 27b / 27b1 (2026-11-28) and orchestrator decisions

Reviewed drafts: `.scratch/f16/briefs/27b.md`, `27b1.md` (committed a24854ba). Reviewer checked 26's merged names (53531b4d): all hold.

## Decision: keep 27b / 27b1 as DESIGN drafts
Re-draft the launchable text after 27 and 27a1 merge (fresh probe tree, pin-replica run on the merged tree). The design is frozen as below.

## Binding decisions for the re-draft
1. Rename 27b's member `TransparencyDrawRefs::opaqueDepth` to `rg::TextureRef depthCopy;` (`draw.depthCopy`, `depthCopyRef_`): 17's `TransparencyFogRefs::opaqueDepth` (17.md H1) would make P4's whitespace-free needle occur twice. Re-count every T1 `eachOnce` / `once` needle on the merged tree.
2. R14 rewritten: no BLEND-gate term because the ticket's toggle acceptance requires `opaque_depth_deferred_frames_total > 0` and one compile when the copy's pipeline becomes final (not a "deadlock"). ADOPT a load prewarm for declared routed-volume scenes to keep decision 11 R7 / 26 R10 ("a declared scene never defers"): `OpaqueDepthCopy::prewarm(bool loading)` + `pipelinesFinal()` mirroring 26's H6 (`opaque_pyramid.cpp:53-60`), one load line in `loadF16TransparentList` keyed on the routed-volume count (pattern `engine_f16_oit.cpp:126`); `engine_f16_oit.cpp` and `opaque_depth_copy.{h,cpp}` leave 27B-PRODUCERS-UNCHANGED and the stop list. The toggle rig declares no routed volume at load, so its acceptance is unchanged.
3. Launch checklist completed: T1 pin texts quoting other tickets' merged text (P1 body, P2 ARM / FALLBACK / head needles, P3 suffix, P4 26 / 17 needles), gate expected strings (27B-INCLUDERS, 27B-PRODUCERS-UNCHANGED, 27B-BASE-AIR skip list), step 0's quoted 27 call line. Fix "read at 4e811766" numbers and the `World` fixture range (`tests/test_transmission_route.cpp:192-251`).
4. 27b1 B4: own argument parser and own `F16_ACTIVATION_SCRIPT` read (22's `parse_arguments` rejects unknown rigs / controls, `f16_activation_gate.py:638-655`); `f16_check.validation_problems(folder, None)`.
5. 27b1 RB7: `switches <= compiles <= switches + 1`.
6. 27b1 deferral budget: state per-run cost estimate or build references with the archive if bit-identical; restore 33b1's "`subprocess.run` always with `timeout=`".
7. 27b1 RB8 wording: the pass is present, only the draw is skipped; equality with `/state=absent` from the composite's early return (`shaders/transparency.metal:107`); device expectation.
8. 27b1 `ras_depth`: ROI-restricted maximum (ticket: "every ROI pixel"); full-image maximum published.
9. Under F4 (ii) `ras1_exit` / `ras5_fallback` give a distinct not-applicable verdict (report-only), not `pass False`; count comment: all 15 keys capture their own image.

Clean areas (reviewer): R15 graph read, R16 dummy texture, R12 counts, barrier, reverse-Z test numbers, L_env / fade / RAS-5, T3 coverage, gate controls, Common rules (except the timeout bullet), 27b1 bench numbers.
