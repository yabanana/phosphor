# Review of draft briefs 14b / 14b1 (2026-11-27, Opus, independent) — apply AFTER 22 merges (both share files with 22)

Probe files: scratchpad/review14b-r1/. Merge order: 12 (merged) -> 22 -> 14b / 14b1 -> 15a / 15a1. 14b1 edits the bench
src/testbench/transparency_validation.{h,cpp}, which 22 also edits, so 14b1 also waits for 22.

ORCHESTRATOR DECISIONS (binding for the applier):

14b F1 BLOCKER: the new module includes renderer/transparent_candidates.h -> tests/test_transmission_route.cpp:1167-1184 (24-HEADER-SCOPE
includers list) turns red. Per brief 24's interface (24.md:767-769): add the file to allow, allow_test_change for the list line (1181-1182),
add "transparency_lit_vc.metal" in sorted order, keep the case name and canary, drop the file from 14B-PRODUCERS-UNCHANGED, add it to
14B-DELETED-LINES (1), name it in "Existing test lines that change" and the stop rule.
14b F2 HIGH: re-anchor after 12: S1's transparency_vs_vc carries 12's `admitted [[buffer(8)]]` parameter and the admitted reject
(transparency_draw.metal:166, :194-197) — P3 requires it; drop the "if your base differs" hedge for 12; update R13 and all anchors.
14b F3 HIGH: after 22 merges, bind the 22 amendments as text (not conditional R12 prose): deleted-line values lit 3 / passes.h 3 / lane 4
(verify against 22's MERGED code), tests/test_blend_gate.cpp needles naming store_->featureUnion() (G10 (c) two, (f) one, plus (f)'s canary)
in allow_test_change and the gate count; P6 still holds.
14b F4: R4 precedent = 12's burst pipeline (object from transparency_draw.metal, mesh from transparency_burst.metal, payload copy pinned
test_partial_render.cpp:813-814); tie the ledger item to 12's device check; the W10-R5 metal-tt aspect is 14b's own (module includes
material_shading.h).
14b F5: R14 / interface: 15a does not edit transparency_lit.metal; 15a's RT descriptors derive from transparencyLit*Desc, so the RT pair
inherits the _vc names automatically (15a needs only the MSL twin); list H1 (c)'s context line shared with 15a's H1.
14b F6: Common rules verbatim from 41b (add the plain-commands sentence).
14b1 F7: co-editors of tests/test_transparency_validation.cpp and the bench: 15a1 (+6, insert after :776, same bench spots,
tools/f16_lit_compare.py) and 12b (future); 12, 22, 22b, 18b1, 41b do not edit the count line; serial merges, the later one re-anchors and
recomputes the count.
14b1 F8 DECISION: follow 04's definition of /bg=1 (omits every blended primitive): the background twin is opaque, no alphaMode, plane=False
(reviewer's sha256 of scene_text("unlit", None, None, False) = b39067bf3ee2af3c5714a43044dc5a94bf44884f4e07f0fc9d61855f4cc298b4 —
recompute).
14b1 F9 DECISION: tools/f16_keys/04.py stays FROZEN (12, 13b1, 14a1 precedents): no edit; the `vc-unlit-blend/bg=1` placeholder stays
ticket 19's (14a1 RB7); 14b1 registers the captures it needs as its own keys in its own module (siblings, 11.py / 12b pattern);
`vc-unlit-blend/alpha=0.5` only if 14b's acceptance needs it, else leave to 19.
14b1 F10: count comment "six bench captures" (6 support + 3 evaluation = 9).
14b1 F11: re-anchor after 12 and 22 (transparency_validation.{h,cpp}, material_validation.cpp lines).
14b1 F12: step 2 ctest filter `-L python` (or the full consumer list).

Clean per reviewer: ticket coverage; V1-V4 values; composition and identity (mask 0 -> servedDesc == withMaterialFeatures); consumers of the
old call; T3 ranges (9 deleted lines); red step; validator; controls; generator hashes; mask counts; checker bytes; GPU-process set; bounds.
