# Wave 3 pre-mortem (02, 44c) — 2026-11-20

1. **Red evidence impossible for new declarations (02).** Tests that name a new struct or constant do not compile before the change, and
   the ready script refuses red evidence when the build fails (B0 finding). Check (brief 02): the red commit asserts only changes of
   EXISTING symbols that compile today and fail (`MAX_FUNCTION_CONSTANTS == 12`, the 13th constant throws, `sizeof(FrameConstants) == 200`,
   `sizeof(GPUMeshletCullParams) == 288`, `GPUMaterialExt1` offset 68 is `dispersion`… as `offsetof` on a member that exists today is
   not possible, use sizes and value asserts only); the per-field tests of new structs land with the code commit.
2. **Identity broken by a compiled-MSL change (02).** Grown structs and new `SurfaceInput` members change the compiled MSL; a byte of
   difference in an exactness PFM would block every later ticket. Check (Opus gates): `pipelines.mtl4-json` unchanged vs 06750122,
   `visual_check` 0 px on the 01b references (plain and with the three graph debug flags), `f16_exact.sh` PFM byte-identical to
   `build/f16-baseline/exact` and `exact-apple9`, archive and hitch checks; if a PFM differs, the ticket's own fallback applies (the
   `SurfaceInput` members move to 38b1), nothing else is absorbed.
3. **The 44c fixture passing on the unfixed tree.** If `roughness-extremes` does not show the defect above 2e-3, the fixture is not a
   failing-first fixture. Check (Opus): the script runs on the frozen base binary first and must FAIL before the slot's fix is judged; the
   ticket says redesign the fixture (larger environment), never the bound.
