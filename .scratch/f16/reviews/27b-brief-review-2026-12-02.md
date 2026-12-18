# Independent review of the RE-DRAFTED brief 27b (engine side) (2026-12-02, Opus reviewer, at a44620b0; nothing edited)

No blocker. Decision (orchestrator): every finding accepted; the drafter applies them (finding 9: adopt the suggested suffix).

1. MEDIUM — R3 leaves class (b) identity (blended / non-volume lit pipelines) without a CPU gate although one is feasible (brief :42-43,
   item 2 :49-53, R3 :863-869). The 26c review rejected "BLEND identity by reasoning only" and added 26C-BLEND-AIR. The drafter's own
   normalized IR (`redraft27b-1/ir/transparency_lit-{base,tree}.n2`) differs only in: the `define` line (one extra `_texture_2d_t ...
   readnone` argument), the argument metadata (`!"opaqueDepth", !"air.arg_unused"`), the source path, one moved `extractelement <4 x float>
   %N, i64 2`. A function-constant-keyed argument would not help (one AIR module for constants 9 / 11 / 15). Correction: a weight-1 gate
   `27B-BLEND-IR` in 26C-BLEND-AIR's form (`.scratch/f16/briefs/26c.md:1017-1025`): patch `kTransparency` to 9 in a copy of the generated
   header; in the BASE tree only, replace `transparency_shading.h:64` with E3 a's macro line (awk exact-line replace, exit 3 unless exactly
   one match); `-S -emit-llvm` of the four lit modules at both revisions in one `$d/tree` (paths match); normalize value / label / metadata
   numbers as the probe did; `sort`; `cmp`. Control: the same command with constant 11 (volume arm live) must differ.
2. MEDIUM — battery step (1) claims to check R16's slot-8 rebinding on `particles-soft`, but that rig has no surface draw (only an unlit
   opaque floor, `src/testbench/particle_validation.cpp:567-569`; all particle-rig materials opaque, `:325-351`, `:573-632`), so
   `drawEncoded()` is false and `bindDepthCopy` never runs (`transparency_passes.cpp:160-162`). R16 assumes MTL4 argument tables are
   snapshotted at each draw; no repo evidence (`.scratch/f16/briefs/33b-report.md:44` lists it unverified; `docs/opt-log.md:1372` only shows
   ICB commands inheriting the encoder's table). If wrong, a frame with a routed volume and a non-soft emitter makes the volume fragments read
   35b's 1x1 R32Float stand-in (`transparency_passes_particles.cpp:72-78`). Correction: drop the R16 clause from the `particles-soft` run;
   state the snapshot assumption explicitly in R16 and "What you cannot check"; the Orchestrator procedure asks 27b1 for one
   validation-plus-RAS-1 run combining a routed volume with a non-soft emitter (e.g. `ras-foreground` plus one 33a emitter), else the
   ledger records it uncovered.
3. LOW — `rasterTransportEdgeWeight`'s guard `if (clipW <= 1e-6f) return 0.0f;` returns NaN for a NaN clipW (E1 c :258-262; P1 needle
   :655). Use `if (!(clipW > 1e-6f)) return 0.0f;` (as `raster_transport_math.h:120`, `reflection_common.h:248`); update E1 b's comment, P1's
   needle (`if(!(clipW>1e-6f))return0.0f;...`), the red stub; add M1 `rasterTransportEdgeWeight(0.5f, 0.5f, std::nanf("")) == 0.0f`.
4. LOW — H5 a's header-comment line (:470-471, "wording yours") can break 27B-DELETED-LINES if an existing line of `:1-5` is edited:
   "insert one new `//` line right after line 5; no existing line changes".
5. LOW — 26c's frozen gate 26C-BLEND-AIR turns red by design after 27b (texture-8 signature; it compares 510072eb with HEAD at constant 9,
   `26c.md:1020`). Ledger line: "26C-BLEND-AIR retired by 27b (expected red after 27b's merge); any re-run pins HEAD to the pre-27b commit."
6. LOW — hard constraint 6 (:65-66 "No new ... GPU struct or struct member") contradicts H1 b / H2 d / H7 (host members) and item 2 (:51
   "two constant-buffer loads"): write "GPU struct or GPU struct member" and "constant-buffer loads already made for `shadeSurface`".
7. LOW — parallel-brief lists (:1041-1046, :75) omit 46a (disjoint: `tools/f16_battery.*`, `tests/f16/46a.cmake`); note that 46a3-46a5's
   per-brief manifests must carry 27b's battery rows (1)-(7).
8. LOW — R14 (:927-929) overstates: `ready_` changes only in `prepareFrame` (`opaque_depth_copy.cpp:55-56`, `rules.h:48`), and the
   RasterVolume bit is set in the same frame for a declared routed-volume scene, so readiness never precedes a consumer within a frame; reword:
   "the copy's pipeline is final from load; 34 / 35b readiness can only come earlier, and only without `--pipeline-sync`".
9. LOW (adopt) — P3's suffix starting at `,fogOn,fogLT,` forces 28 to re-anchor; start it at
   `,opaqueDepth,in.position.z,rasterTransportFallback(p),in.worldPos,rasterTransportView(frame));` (still pins 27b's arguments; the canary
   — 27's suffix — still bites); drop interface flag (3) accordingly.
10. LOW — S2's control (:630-632) cannot fail (absence of `..._0_01;` holds for 03's table regardless): drop the label or exercise the
    predicate on a damaged copy.

Checked clean (reviewer): decisions 1-3 applied (4-9 are 27b1's); decision 11 R7 via H9 after the gate-open sync (`engine.cpp:1334-1342`);
R2 (no file shared with 27a1, 19b, 35b1, 46a); R5 (= ticket 25 step 7, reference `tools/f16_raster_reference.py:533-552`); R6 / L_env
(`material_shading.h:1212-1217`, `:1306`, `:1342`); R16 dummy format (RGBA16Float `litColour_`, ShaderRead, valid for `texture2d<float>`
sample, already bound at 1, 2, 7); R17 / F4 (ii) (texture 8 read only inside the thick arm behind `levels == 0u`); ICB (battery step 1 runs
`--debug-transparency-indexed` and forced overflow under validation); graph (one Fragment read, sound de-duplication, legal Dispatch ->
Fragment barrier, keyed on graph-key versions, no other binder of slot 8); G1; maths (every typed value in binary32, edge cases); M4; S1;
T3 (13 entries exact at a44620b0; deleted-line counts consistent); item code vs pins; earlier pins; gates and controls; red step; Common
rules; trio rule; interface flags for 28 / 28a1 / 29; metal-cpp citations.
