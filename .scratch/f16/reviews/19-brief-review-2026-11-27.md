# Review of draft briefs 19 / 19b (2026-11-27, Opus, independent) — apply at launch (19 after 15b and 16; 19b serial on the runner doctest)

Reviewer copies: scratchpad/review19-1795816166/. ORCHESTRATOR DECISIONS (binding for the applier):

ORDER: 19 merges AFTER 15b and 16 (fewer amendments to unmerged briefs); at launch the applier takes the fragment list with
`rg -c '    const bool front = frontFacing != \(in.mirrored != 0u\);' shaders/` (16 may split that line — pin its split string) and fills
allow, kFragmentFiles, tests, the 19-SHADER-FILES excludes and the 19-FACING-DIFF counts from it (expected: lit, lit_vc, rt, rt_vc,
csm, csm_vc, draw, burst ... — count at launch). Drop variant B (launch before 15a) — 15a is merged.
F1 HIGH: C6 upload counts: untextured uploads.size() == 4 (createDefaultTextures: white, normal, black, metal-roughness,
texture_manager.cpp:56-68), textured == 5 with the normal map at [4] (precedents test_transparency_validation.cpp:1176, :1111-1112).
F2 HIGH: step 0 / "Code at the base": the other winding / cull-mode calls at mesh_renderer.cpp:728, :732, reflection_passes.cpp:341,
:344, shadow_passes.cpp:487 are expected and out of scope (C8 scans transparency_passes*.cpp and encodeIcb only).
F3 HIGH: shared files: 20a, 25b, 16b edit src/testbench/transparency_validation.{h,cpp} (20a inserts after TinyQuadSize = 19's H5
anchor) — serial, the later re-anchors by name; 19b: count = value at its base + 31, insert after the then-last benchBases.insert line,
allow_test_change re-anchored at launch (25b form).
F4: 19b R9: preset_dependent False only for scenes starting with cull-classes or cull-mixed-overflow (13 keys); cull-lit keys keep the
default (13b / 14a precedent); test_a_registry's typed 20 drops the 7 cull-lit keys.
F5: edge band counts toward the void rule: domain0 = count range; roi = domain0 & ~tie & ~band; void = roi.sum() / domain0.sum() <
roi_min_fraction; keep publishing band_pixels.
EDGE BAND DECISION: keep 19b R1's edge band (with F5) — nudging cannot fix the rotated cube's edges and would add a fixture departure;
it is a reference-model change for two cull keys only -> record in the owner-report list (W10-R6 class).
F6: 19b tests / step 2 regex: add the f16_reference importers (decal_attach, decal_check, decal_overflow, decal_shade, decal_texture,
route_check, reference_decal) and the registry loaders (absence, activation_gate, blend_ray, clip_decal, decal_mask_check,
depth_copy_check, guide_capture_check, particle_*, pyramid_check) — re-derive at launch.
F7: 19b Common rules = the runner variant (12b / 33b1): Stop commit `19b: WIP (blocked)`; "floats compared exactly where the item says
exact"; Python bullets (stdlib at module level; no FAIL / ERROR prints; kinds write only under their own folder; shutil in tests ok);
"eleven pinned lines in seven files".
F8: 19b R5: OVF-1 lit ROI from snapshot coverage `ref.analyse(snapshot, allow_lit=True, edge_guard=False).count > 0`
(test_f16_reference.py:493 precedent), not the rig-vs-background difference.
F10: 19b R3 cites 14a1 RB7 (14a1.md:230-232) and 14b1 (14b1.md:938) for the re-owned 04 rows.
F11: 19 R5: explain why the toggle image is identical (SceneStore hole reuse scene_store.h:85-86; Q5 overlaps nothing; blending within
K order-independent); optional C7 check Q5's slot at update 120 equals the plain rig's.
F12: cites engine_f16_oit.cpp:156, transparency_pass_rules.h:194, material_shading.h:956 (re-check at launch); <memory> include in
test_cull_classes.cpp; 19b "two functions" (_edge_band_centres, edge_band); note 128 frames vs the ticket's --frames 8 for cull-classes.
Clean per reviewer: facing expression; render state (ICB inherits cull / winding); SceneStore toggle mechanism; order and cap across
classes; fixture numbers; doctest count 117 at base 86; the seven pinned test files necessary; gate controls; live-derived pins.
