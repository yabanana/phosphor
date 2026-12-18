# Correctness review of the 19 merge a64bc9b9 (2026-12-01, independent Opus reviewer, read-only)

Scope: `git diff a64bc9b9^1 a64bc9b9` (engine side of ticket 19: cull-mirrored control on the facing line of the eight transparent
fragments, the four cull rigs of the bench, doctests C1-C8). No gate-level defect. Merge clean (second parent brings only `.scratch` briefs).

## Findings

1. CONFIRMED (read in the code; effect GPU only): on the meshlet path the `cull-mirrored` control can only REMOVE faces, never reveal
   them; Q4 never appears. The object stage `transparency_object` (`shaders/transparency_draw.metal:100-103`) runs the meshlet cone
   test on every single-sided candidate (class != 2) before the fragment; `MESHLET_CULL_CONE` is on for any `--meshlet-cull` other than
   off (`src/platform/metal/mesh_renderer.cpp:333`; default TwoPhase, `launch_options.h:421`). Q4 (single-sided, mirrored, normal -z)
   has the camera behind its exact cone in mesh space (`meshlet_cull_math.h:155-180`), so its meshlet is culled and the fragment never
   sees `p.corrupt`. The indexed path (`transparency_vs`, raster cull none) rasterises Q4 and keeps it under the control.
   Consequences: the ticket's expectation "Q3 disappears and Q4 appears, e ~ 100 % on both" (ticket `:112`) is false on the default
   meshlet path; so are brief `19.md:547` ("with the control: Q1, Q4, ...") and C3's title / `keptControl == {1,0,0,1,...}`
   (`tests/test_cull_classes.cpp:484, 497, 501`). The control is path-dependent (meshlet: no Q4; indexed overflow: Q4). Gate controls
   still bite: OIT-1 through Q3's disappearance, OIT-5 through M2 (camera-facing, not cone-culled), LIT-1 through L2. Normal frames stay
   identical (the cone agrees with the facing rule).
   Disposition: no engine change (19-NO-ENGINE). Fold into brief 19b at its launch (merge-review fix item; add `tests/test_cull_classes.cpp`
   to 19b's `allow` with `allow_test_change` lines): C3 models the object stage (Q4 kept only on the indexed path) or is retitled
   "removes Q3; Q4 stays cone-culled on the meshlet path"; 19b's keys must not judge the control on a Q4 ROI and must not pair meshlet
   and overflow captures taken with the control. Ticket text and brief line corrected by an Orchestrator note in ticket 19.
   OWNER-REPORT item: the ticket's "Q4 appears" acceptance sentence is false on the default path (declared, not a defect).
2. CONFIRMED, low: C8's raw-text scan canary cannot fail (`tests/test_cull_classes.cpp:691-693` damages a copy of
   `transparency_draw.metal` and counts the needle it just inserted; never goes through `shaderTexts()` or the loop at `:687-689`).
   Disposition: 19b fix item — build `shaderTexts()`, replace the draw entry with the damaged text, CHECK that "at least one match"
   becomes true.
3. PLAUSIBLE, low (test gap): C2 / C6 do not pin the floor and wall materials (cull-classes: unlit, opaque, double-sided — the resolve
   module identity between the rig and `/bg=1` depends on it; cull-lit: lit, single-sided, roughness 1). Code correct.
   Disposition: 19b fix item (pins only).
4. Informative, pre-existing (same pattern as 22 / 24): `teardown` resets `cullToggle_` (`transparency_validation.cpp:1985`) but not
   `updates_` / `toggleEvent_`; a second `/toggle=1` setup after a bench switch does not restart the schedule. Does not affect the
   ticket's single runs. No action.

## Checked clean
Facing line in all eight fragments only (`particle_fs` out of scope, `transparency_unlit_fs` unreferenced); `p` always bound (TF_PARAMS on
`rasterTable_` / `indexedTable_`, `transparency_passes.cpp:151, :276`); `in.mirrored` written by every vertex / mesh stage feeding the
eight fragments, RT / CSM pairs and the ICB overflow reuse them; identity by construction without the control. Render state: the CCW -> CW
bracket covers the meshlet draw and `encodeIndexedDraw`; ICB descriptors inherit cull and winding (`gpu_scene_buffers.cpp:132-133,
163-164`). Corrupt value 9 collides with nothing (`gpu_types.h:1571-1585`; launcher has no constraint case for 9; copied unfiltered at
`engine_f16_oit.cpp:176`). `INSTANCE_FLAG_MIRRORED` from `negDet` in SceneStore (`scene_store.cpp:28, :608-610, :820`). Toggle through
mutable `getComponent` (frames 29 / 59 / 89 / 119; slot returns at 60 / 120). Q7 / Q8 overlap 32.6 x 58.8 px recomputed; cube unit.
cull-mixed-overflow forces OIT row overflow (6 > K = 4 in M4's box); indexed overflow comes from `--variant overflow`. Lit rigs: sun
normalised, point light (2, 1.2, -1.5) / 15 / 8, normal texture linear. Existing rigs: every new branch opens only for `cull-*` bases.
Doctests C1, C2, C5, C6, C7 go through SceneStore and the real order / cap references; C4 conservative boxes; C8's render-state canaries
and the two facing canaries bite.
