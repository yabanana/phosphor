# 14b1 report: status written (ready script GREEN at 8625b8c9b6)

## Step 0 (no commit)
Anchors found (lines drifted slightly after 40 merged). `1e03a4e1` ancestor of base. 14b and 15a1 NOT merged (tip 7b86268e). Doctest: `litScenarios()` loop :776, `CHECK(withScene == 65)` :790 (base value 65, now 74). 04.py placeholder :80 untouched.

## Steps and commits
- Step 1 red: 55885dff. Doctests `F16 14b1*`: 3 cases failed (R4 `REQUIRE( 0 == 4 )`; R5 / R6 threw "Unknown transparency validation scenario: lit-features-alpha1" / "lit-textured-alpha1"). Python test: `ModuleNotFoundError: No module named 'f16_vc_assets'`. `--red` recorded 2 failing tests (phosphor_tests, f16_keys_14b_python).
- Step 2 tools (G1, G2, M1, K1): 3947789a (committed as `14b1: WIP (blocked)` because `f16_keys_14a_python` failed on `tools/test_f16_keys_14a.py:87` before amendment A1; kept in history, no amend). `test_f16_keys_14b.py`: 27 tests OK. Plan mode (`--only vc-lit-blend --only vc-unlit-blend --only lit-textured-tt`; `--report-only --only lit-features --only lit-textured`): every key active or support.
- Step 3 bench B2 (a)-(h) plus 14a test line 87 (A1: `["lit-grid", "vc-lit-blend"]`): 8625b8c9. `-tc="F16 14b1*,F16 14a1*,F16 04*"`: 26 cases, 2397 assertions, all pass.
- Step 4 ready script: GREEN at 8625b8c9b6 (lint, tidy, build release + asan, ctest release + asan, shaders syntax). Report commit follows.

## Counts
Runner doctest 65 -> 74 (one line inserted after the litScenarios loop; count line changed with its comment extended). ctest -L python before A1: 38/39 (only 14a failing, fixed by A1).

## Deviations
- The WIP commit sits between red and bench (A1 handling), history otherwise as the brief.
- `SpecularBlock::specularColor` is `std::array<float, 3>` at this base: assigned directly as the brief's code.

## Not sure of
Nothing found. Capture-line, hashes and mask counts matched the brief exactly.

## Needs the GPU (orchestrator's final battery after 14b merges)
All capture outcomes of the 17 keys: LIT-1 on vc-lit-blend (p99 <= 1 %, max <= 3 %, kept >= 0.9) with controls sun / nocolor; vc-unlit-blend (<= 0.004, control > 0.1); lit-textured-tt twin (<= 2e-3) and plain control; report-only lit-features / lit-textured stats; apple9, `--rt on`, async / transients reruns, validation; that the scene viewer loads each asset with one instance and the engine projection matches `plane_mask` / `grid_mask`.

## Frozen for the battery and 19
Keys (17): gltf-scene: vc-lit-blend-opaque, vc-lit-blend-alpha1, vc-lit-blend-alpha1@sun, vc-lit-blend-nocolor, vc-unlit-blend@alpha1, vc-unlit-blend-nocolor; vc-lit-pair: vc-lit-blend (LIT-1); vc-unlit: vc-unlit-blend; support: lit-features-opaque, lit-features-alpha1, lit-textured-opaque, lit-textured-alpha1, lit-textured-alpha1/tt-twin=1, lit-textured-alpha1/tt-plain=1; lit-stats: lit-features, lit-textured; tt-twin: lit-textured-tt. 04's `vc-unlit-blend/bg=1` stays an unactivated placeholder.
Ticket 19 documents (scene_text): `scene_text("unlit", "blend", 0.5)` 2870cbe2f2f84848339014b07047e5c5975b543db63fc57b70a455e7a9c65650; `scene_text("unlit", None, None, False)` b39067bf3ee2af3c5714a43044dc5a94bf44884f4e07f0fc9d61855f4cc298b4.
Assets (build/f16-assets/14b/<sanitized key>/plane.gltf) sha256: vc-lit-blend-opaque 57ab05a7...9b9e; vc-lit-blend-alpha1 and @sun 1fdb8206e1f252f86c4dd3114c5bbf27ca2f0c4924ba414d723d235e8f9f40b7; vc-lit-blend-nocolor 16a67dab...baebb; vc-unlit-blend@alpha1 e0b645a1...e139be28; vc-unlit-blend-nocolor 8688404f...e6fe58288 (full values in tools/test_f16_keys_14b.py ASSET_HASHES, verified by test).
Battery commands: `python3 -I tools/f16_vc_assets.py`, then `--run --expect green --only vc-lit-blend --only vc-unlit-blend --only lit-textured-tt`, `--report-only --only lit-features --only lit-textured`, apple9 / rt / async / transients / validate reruns as in the brief.

## Rules
No rule broken; no GPU process run; the generator's command line was never started.
