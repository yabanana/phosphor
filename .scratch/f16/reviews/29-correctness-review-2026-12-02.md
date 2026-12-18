# Correctness review of the 29 merge aa9b4f76 (2026-12-02, independent Opus reviewer, read-only)

No confirmed engine defect. Two small confirmed issues, one plausible device-only risk.

## Findings
1. PLAUSIBLE, low: "dispersion 0 renders identically" for routed glass (class (c)) cannot be proven on the CPU
   (`shaders/transparency_shading.h:179-192`; 29-ROUTED-ZERO-IR folds the arm away with the literal 0.0f, so it cannot see the live-arm
   case). Low risk: `transparencyFallbackRadiance` and `rasterTransportLod` were already shared by the liquid / thick / thin arms; the
   dispersive-liquid branch reuses whole sub-expressions. Keep the class (c) 0-ULP check in the final device battery; remedy if it fails:
   a constant-28 bit via an 02 amendment (R4), never index 30.
2. CONFIRMED, low: support report vs packed GPU word disagree for an infinite dispersion (`src/renderer/material_support.cpp:368` tests
   `dispersion > 0.0f`; `src/renderer/material_extension_pack.cpp:91` writes 0 for non-finite): a glTF `"dispersion": 1e39` (-> +inf via
   `Reader::number`, `gltf_material_extensions.cpp:54`; validate only warns) is reported `dispersion: approximated` with transport `raster`
   for a material rendered without dispersion. Correction: the pack's predicate `std::isfinite(d) && d > 0.0f` (one shared helper), plus a
   D4 control with inf. -> ORCHESTRATOR: small follow-up (29a1 if its gates allow a renderer file, else a micro-brief 29b).
3. CONFIRMED, cosmetic (test): `tests/test_gltf_loader.cpp:525` is still named "a required extension whose feature is not rendered refuses
   the asset" but now exercises `KHR_texture_basisu` / "not understood by this loader": rename (same follow-up).
4. Informational: P1-P3 are verbatim text pins; nothing checks `rasterTransportDispersive` behaviour on the CPU (MSL only); P2's
   `normalize(view.eye-worldPos)` count forces the `eyeOffset * rsqrt(dot(...))` spelling of V (fast-math equivalent).
   Withdrawn: ior < 1 with large dispersion never reaches the arm (`material_shading.h:1311` requires `lobeIor >= 1`).

## Checked clean
IOR formula = KHR note (`raster_transport_math.h:201-205`), channel order r/g/b; record read (`MATERIAL_EXT_RECORDS` = 4 per extended
material, record 1 always packed, same address as `shadeSurface`, `material_shading.h:863`; guard = `routedVolume`, so 27c's
`surfaceReadsDepth` holds); `rasterTransportDispersive` (green decides exit / on-screen / foreground / w; `!(w > 0)` before red / blue work;
NaN-safe clip guards; per-channel LOD; blend = 27b's); dispersive liquids (shared `liquidDepth`, green = `liquidPath`, absorption once;
`levels == 0` -> first arm); loader / description / packing (dropped without a volume block, validate, writer omits 0, pack writes 0 for
inf / NaN / negative); identity (dispersion 0 or non-boundary -> `dispersive` false; word 17 stays 0 for existing assets; RT / probes never
read it); tests (M1 typed, D1 via the real loader, D3 / D4 controls can fail, P4's canary removes a real argument).
