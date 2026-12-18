# Independent review of DRAFT briefs 29 / 29a1 (2026-12-02, Opus reviewer, at 8c218ba2; nothing edited)

Decisions (orchestrator): every finding accepted. Finding 1 -> option (a) (per-channel paths, one shared depth read; the tickets bind);
finding 2 -> 28's P3 changed to the suffix form inside brief 28 (told to 28's drafter), 29's (u) re-typed on it; finding 5 -> the
29-ROUTED-ZERO-IR gate ADOPTED.

1. MEDIUM-HIGH — 29.md R6 (770-775), E3 c/d (460-479): the dispersive-liquid design (green `liquidPath` for every channel) departs from
   ticket 28:60 ("a liquid with dispersion > 0 evaluates its path per channel ior (three x, three exit points)") and ticket 29 ("the
   per-channel liquid path is written by whichever lands second"); 03's `green_channel_decides_path…` does not force green (for volumes the
   path is the hint, equal for every channel). DECISION (a): pass per-channel thicknesses (R / B) into `rasterTransportDispersive`:
   `volumeThickness` for volumes, per-channel `rasterTransportLiquidThickness` / path for liquids, ONE depth read shared by the three channels,
   absorption on green (28's statement unchanged). Re-type TAP_HEAD / TAP_BODY, P2, the T2 unit, 29a1 B3(b).
2. MEDIUM — 29.md T3 (u) (713-718), E4 (499-502): 28's draft P3 counts `,fogLT,in.normal,opaqueDepth,in.position.z,` (canary from-text
   `,fogLT,in.normal,opaqueDepth,`); E4's argument between `fogLT,` and `in.normal` kills both. DECISION: 28's P3 becomes the suffix form
   `,in.normal,opaqueDepth,in.position.z,rasterTransportFallback(p),in.worldPos,rasterTransportView(frame));`, canary `,in.normal,opaqueDepth,`
   -> `,in.worldPos,opaqueDepth,` (in brief 28); fix E4's sentence and (u); add 28's count needles to 29's pre-launch re-count.
3. MEDIUM — 29a1 B2(f) (168-171) vs B2(g) (172-177): "with `single-ior` in the context's controls, `ior_c = ior`" makes the oracle follow the
   control (`oracle(rig, ms)` takes no controls today, `tools/f16_raster_reference.py:821`; controls reach only `ctx.render`, `:806-807`).
   Delete the clause: the oracle is always per channel.
4. MEDIUM — 29a1 B4 key 4 (201-202), 29.md procedure (3) (1015-1017): `ras-dispersion@apple9` misstates 26's rule (26's `@apple9` key carries
   `--force-family apple9` in its own `extra` and needs `@opaque-apple9`, `tools/f16_keys/26.py:62`; the evaluation context has no family
   field, `tools/f16_check.py:739`). Add support key `ras-dispersion@opaque-apple9` (R11_EXTRA + `--force-family apple9` +
   `--capture-linear-signal opaque`); key 4 = R11_EXTRA + `VARIANT_EXTRA["@apple9"]`, need = the new support key; 26's
   `hardware.effective_capabilities` evidence on both reports; procedure (3) and the count delta (+1).
5. MEDIUM — 29.md R4 (752-761), hard constraint 5 (81-84): reasoning right (no existing specialisation; a new constant-28 bit means an 02
   amendment + host key / prewarm / archive work; index 30 stays free), but after inlining E3 b's `transparencyFallbackRadiance(...)` and
   `lodG = rasterTransportLod(...)` compute what 27b's / 28's arms compute; LLVM may hoist / CSE across arms, changing use counts and fast-math
   FMA formation in the non-dispersive arms (0 ULP risk). ADOPTED: gate 29-ROUTED-ZERO-IR at constants 11 and 15 (29-BLEND-IR's command; on
   rev `$2` only, awk the exact line `<50 sp>rasterTransportDispersion(frame, materials[in.materialIndex]),` -> `<50 sp>0.0f,` (six
   replacements, else exit 3); expect BLEND-IR-IDENTICAL; control: unpatched at 11 differs). Name the remedy if class (c) fails on device: the
   constant-28 bit via an 02 amendment and planner approval, never index 30.
6. MEDIUM — 29a1 `tests` (384-398) miss the registry consumers: copy 28a1's list (~49 incl. `f16_battery_python`, `f16_keys_{09b..19,27b,30,31a}
   _python`, `f16_clip_*`, `f16_decal_*`, `f16_particle_*`, `f16_raster_toggle_check_python`, `f16_reactive_check_python`,
   `f16_guide_capture_check_python`) and add `f16_keys_29_python`.
7. MEDIUM-LOW — 29a1 Common rules by reference to 29's (which forbid `tools/` and lack the plan-mode form): copy 28a1's runner Common rules
   verbatim with 29a1 names.
8. LOW — 29.md K1 (319-325), L1 (316-317), R11: non-finite glTF values reach the GPU (`Reader::number` casts double -> float,
   `gltf_material_extensions.cpp:52`: 1e39 -> +inf; validate only warns); with ior 1, halfSpread = 0 * inf = NaN. Fix:
   `r.dispersion = std::isfinite(vo.dispersion) && vo.dispersion > 0.0f ? vo.dispersion : 0.0f;` plus a T1 D3 row (inf, NaN, -1 -> word 0).
9. LOW — 29.md S1(a) (334): the encoding is reported for a volume without transmission (`featureActive(Volume)` is thickness > 0 only,
   `material_description.cpp:44`; the shader reads the word only for TRANSMISSION + VOLUME, `material_shading.h:854`): add
   `featureActive(desc, MaterialFeature::Transmission)` and a D4 control.
10. LOW — 29a1 B4 `ras6-dispersion` (235): name the result keys `.routing == "ok"` and `.raster_transport_instances` (27.py:225 form); RB2's
    backdrop-miss check: add `misses == 0` to the pass formula.
11. LOW — 29a1 B3(b) (184-186): the refusal without `--dispersion` also applies to 28a1's `liquid` subcommand.
12. LOW — 29.md "Interface consumed" stale numbers: `PHOSPHOR_RAS_MAX` :37 / :46 (not :32 / :40); `rasterTransportLod` :66-71 (not :59-64);
    27's math functions :109-142 (not :111-135); the macro's `frame` `transparency_shading.h:56` (not :53); `engine_f16_glass.cpp:130` (not :128).
13. LOW — 29.md T3 (s) (708-709), checklist 6 (1051-1053): the split note is wrong (a split still deletes one line; no column limit,
    `test_raster_transport.cpp:560` is 1764 columns): drop both notes.
14. LOW — 29.md Form V checklist 9 (1059-1066): also drop step 0's `'^28: merge'` check and the 28 names in the stop rule.

Checked clean (reviewer): maths = KHR implementation note (`.scratch/f15/research/khr-materials.md:416`; A.1:292-293) incl. the red clamp,
binary32 values confirmed, C++ -O3 without fast math; record word 17 = offset 68; loader / I/O lines exact at 8c218ba2; pin hygiene (26, 26c,
27, 27b, 17, 14a needles stay at 1); gates and control ranges; Common rules verbatim; trio rule; R5; RB4 / RB7; the RT key frame options;
the 300 s self-test budget (low risk: report the `selftest time` line).
