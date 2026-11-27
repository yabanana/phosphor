# Brief 14a report — status: BLOCKED (ready script red at scope, brief defect)

## Blocker
`f16_ticket_ready.py 14a` stops at step 1 (scope): `tests/test_transmission_route.cpp:685-701 (base lines): existing test lines
changed outside allow_test_change`. Cause: the brief's `allow_test_change` lists two separate ranges, `685-693` and `695-701`
(brief lines 2333-2335), but the checker (`tools/f16_ticket_ready.py:215-219`) takes the hunks of `git diff -U0 <base>..HEAD` and
requires each hunk to lie inside ONE range. T4's replacement (nine lines for 685-693, seven for 695-701, line 694 blank kept)
is applied exactly as written, yet git's diff does not match the single blank line 694 between the two blocks (xdiff discards the
very frequent blank line) and emits ONE hunk 685-701 (17 removed / 17 added), which is in neither range. The brief's own
deleted-line count for this file (22 = 9 + 7 + 2 + 3 + the blank) confirms the brief's reference copy produced the same single
hunk. Fix needed from the orchestrator: allow `685-701` as one range (or change the text so git splits the hunk). I did not
improvise.

## Steps and commits
- Step 0: all anchors as the brief states (base ancestor ok, line 27 ok, the rg listing identical, `newBuffer(`/`if (loading)` at :68/:73,
  `transparency_lit` absent, helpers at the stated lines). `tools/f16_keys/24.py` does NOT exist at the base (R29).
- Step 1 red: `5ce008a0` ("14a: red ..."); `--red` recorded "2 failing tests at 5ce008a03b" (phosphor_tests, f16_14a_msl_transparency_lit).
  Doctest at red: 16 cases failed / 0 passed (L1-L4, P1-P8, S1-S4), 68 failed assertions. Messages: L1 `CHECK( d.kind == pipe::PipelineKind::Mesh ) is NOT correct! values: CHECK( 0 == 2 )`;
  P7 `REQUIRE( code.find("voidTransparencyPasses::bindLitSlots(") != std::string::npos ) is NOT correct!`;
  S2 `REQUIRE( selectTransparentLights(lights, glm::vec3(0.0f), 8, 5u, false, out, sunOut) ) is NOT correct! values: REQUIRE( false )`.
- Step 2 portable (H1, H2 and ALL of T4's test lines): `54420584`. Deviation: T4's source-scan lines (09b2 D7 b', 13b P2 b/c, 24 R11(c))
  were applied in this commit rather than step 3 (they sit in files that also hold step-2 lines); they are green only after step 3.
  `-tc="F16 14a L*,F16 14a S*,F16 09a*,F16 13b I*,F16 24 R5*"`: 35 cases, 901 assertions, all passed.
- Step 3 shaders / module / host / lane (S1, S2, H3-H10): `4fc1b6c5`. `-tc="F16 14a*,F16 09b*,F16 10 *,F16 13b*,F16 24*"`: 103 cases passed,
  0 failed (P1-P8 green). ctest `f16_14a_msl_transparency_lit|f16_09a_msl_transparency|f16_09b_msl_transparency_draw`: 3/3 passed.
  `f16_build.sh f16-writer --target phosphor` exit 0 (app, new TU, metallib). Deleted-line counts vs 1865e01c:
  test_transparency_draw 14, test_transparency_pass 1, test_overflow_indexed 14, test_transmission_route 22 (all as the brief).
- Step 4: not reached (ready script: scope red, see above). No full ready output exists.

## Deviations
1. T4 source-scan test lines applied in the step-2 commit (above).
2. Nothing else; all file texts applied as given. No rule broken.

## Unsure
Nothing in the code; the only open point is the scope-check range above.

## For 14a1 / 14b / 15a / 16 / 17 / 22 / 24b1 (as implemented)
`TRANSPARENCY_FRAGMENT_ARGS(StageIn)` (shaders/transparency_shading.h); `transparencyLitMeshDesc(u32 union, u32 listBits = 1)` label
"Transparency lit", functions {transparency_object, transparency_mesh, transparency_lit_fs}; `transparencyLitIndexedDesc` label
"Transparency lit indexed", {transparency_vs, transparency_lit_fs, ""}; constant 28 = bits | 8 (9 / 11 / 15); constant 22 = lobe union.
`setListBits` stores only; `requestLit(loading, union)` after every `requestAll` (two lane sites) requests the (union, bits) pair
with the caller's flag and waits when loading; `litReady()` = both pipelines final + dummies. `--debug-transparency-corrupt sun`
drops the sun record (`sunIn` if it indexes the list, else the first directional light). No option, report field, struct or graph
access was added. `tools/f16_keys/24.py` did not exist at the base.

## Needs the GPU (T6)
Lit mesh/indexed pipelines compiling and linking across the two modules for bits 9/11/15; ICB commands seeing texture bindings 1-6;
13b1 `ovf-pair` keys through the lit fragment; LIT-1 (p99 <= 1 %, max <= 3 %) and its control; lit-limit-12 == lit-limit-8ref 0 ULP
and != lit-limit-7ref; 09b OIT rigs through the lit fragment; raster-order gate `--debug-oit-skew 2000`; forced Apple9, `--rt on`,
async-compute, graph-transients identity; validation 0 messages, fallbackDraws 0, GPU allocations 0; dummies' residency; absence
(memory.categories); identity of non-blended scenes; archive update / F7-F8 hazard (R21); D2 band; R18 pre-measurement.
