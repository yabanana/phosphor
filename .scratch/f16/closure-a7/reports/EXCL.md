# EXCL report (closure round attempt 7, branch `closure/a7-excl`)

**Scope**: close the rows.json `exclusions` of rows 18, 19 and 22, give the backend keys their row-19 (Apple9) and row-22 (validate) forms, and make row 23 judge every report.
Device: M5 Max, build/release 309366b7 (metallib eaeeec4a, the same as attempt 6), 2026-12-06/07. Left in rows.json: `reactive-pane-denoised` (rows 18/19/22: judged on the denoised-factory variant, below) `lit-shadow@csm` (18, held for the CSM work package; green here with the D11 tolerance e3eabef3), and the six row-18 `particles-lit-*`, judged by 46c.PAR5-35a-p5k1.

**Tasks 1-4**: c0917545 (`--family` / `--extra` reach the backend keys through the ForwardedBinary wrapper; family folders `<out>/family-apple9/`). 900b72fe + c0917545 (late fallback rule on judged frames, report field `pipelines.lastFallbackFrame`). 08aedf42 (31a captures frame 599).
`route-background@overflow`, `ras-budget-pane/bg=1@absence` and the four ras-dispersion keys are GREEN. 582ebaec lifted the closed exclusions.
**CSM**: dropped by the orchestrator. The clamp patch is deleted (7206cdd4). No EXCL verdict or test used it: every device run here used the reverted shader (eaeeec4a).

**Row 22 (decision 2 + D1)**: cd819a2d (`--validate` reaches the backends), 547723b5 (selector), 6202ea6a (strip-all rigs out: 227 validate keys), 42437224 (D1 wrapper: RT keeps shader validation, `--pipeline-sync` unless `async` + `async_why`, which are validation-only; tests pin the RT and non-RT tokens).
cdc99d42 switches 22.1 to `capture-and-backend-rest`: 190 + 50 `.api` + 49 `.sv` captures, plus 226 backend keys. Row-22 exclusion `reactive-pane-denoised`.
Sample (44 keys, one f16_check each): 40 GREEN. shd1-coverage@rt reran under D1 (shader mode, 0 messages). dec-equal-clustered was green on its retry; its first run was invalid because a foreign renderer process ran. 3 strip-all rigs gave exit 6 and are no longer selected. reactive-pane-denoised: exit 6. ras-volume-toggle@deferral ran API-only, as its backend sets it (activation-gate environment).

**Row 19 (decision 3)**: 3c4babf9: 19.1 = 240 captures + 242 script + 4 self-check keys (486), `--family apple9 --extra=--no-pipeline-archive`.
The 270 active script keys break down as 242 in 19.1, 27 self-forced in 18.1, and reactive-pane-denoised. Phase 2 (the 32-key stratified subset): 31 GREEN; a9s-007 reactive-pane-denoised was void (no factory in build/release). activation-matrix@overflow under `--validate`: GREEN.
`EXCL.a9-forward` on the phase-2 folders: `31 script keys of 19.1, 31 with forwarded Apple9 renderer processes`, exit 0. Empty-folder control: exit 1, all 31 listed.
**reactive-pane-denoised**: on a build of this tree with `-DPHOSPHOR_METALFX_DENOISED_FACTORY=ON` (52d275cc): native GREEN; `--family apple9` GREEN (4 processes forwarded,
effective apple9, 11 denoised frames, control exit 1). New steps `EXCL.denoised-a9` (row 19, a patch-run with the 20a patch; it supersedes `selector:19:...`) and
`EXCL.denoised-validate` (row 22, a command patch-run, because a patch-run's f16-run refuses validate). The row-22 exclusion names the second step.
**`--validate` is RED (exit 6), so this step is OPEN for your decision**. The gate and its control pass, but each process logs 22 shader-validation `Invalid load ... offset 12672` errors in MetalFX's
own `Conv3x3Stride1U8`, on a 12672-byte buffer that MetalFX allocates itself (`UBFNet`), plus 66 `Redundant call to setComputePipelineState` from MetalFX's encoder: 576 messages, all inside the framework.

**Row 23 (O7)**: a1af3e6f (first-use window twins of the script keys), e00fbf58 (a warming command keeps its timeline), c0520986 (23.1 reads the newest 23.2 run of any verdict).
49c4806f: every non-zero report is judged by its twin, deduplicated by command. NO-TWIN-F15 is gone; anything without a twin is O7-MISSING unless named in rows.json `o7_listed` (the 44a base-binary runs).
5b912ceb: capture reports are twinned by their own recorded command; rows.json `o7_binaries` names the marker and F15 base builds.
Proof on attempt 6: 1035 jobs (184 script, 835 command, 16 listed) covering 1863 reports: NO-FIELD 174, PASS 95, O7-WINDOW 1460, O7-LISTED 105, O7-ACTIVATION 16, O7-LATE 13, MISSING 0, NOTRACE 0.
Measured job time: 47 min (script 23, command 24). Attempt 7 adds the 19.1/22.1 backend reports, about 280 more script twins at a6's ratios (about 35 min), so 23.2 is about 1.5 h.
One harness artefact was fixed: my prune deleted three 6 MB `--debug-meshlets` twin reports (O7-MISSING); after a rerun they are O7-WINDOW.
The 98 covering twins that exit non-zero reproduce their originals: corruption controls exit 1, voids exit 3.
**O7-LATE (engine findings, not tool faults)**:
- depth-copy family (9 reports): frame 3 `Opaque depth copy check copy/depth`.
- decal-mask-64-resize: frames 20/40/60 resize reallocations (Hi-Z, Meshlet check, tile masks, offscreen target, Transient heap).
- activation-sequence@declared: frame 119 `Transient heap`.
- activation-sequence@cold/control-gate-off (2 reports, a negative control): frame 119 transparency resources outside the listing, and frame 121 `Transient heap`. ORCHESTRATOR DECISION: should a control's O7-LATE be an expected class?

**Findings**: `fog-pane@csm-fog` misses `transparency_lit_csm_fs` in the archive, on this build and on a6 (rows run `--no-pipeline-archive`). route-pair's twins differ in their glass/twin images under `--warmup 0` (exit 1). Row 23 does not judge images.
test_f16_closure_merge RealTree fails on the LINUX/MARK/STEPS fragment headings and a stale 46c.md, the same at HEAD.
**Outside my ownership**: tools/f16_battery.py (+ tests), tools/f16_o7_shim.py, the particle backends (+ tests), tools/f16_keys/27b/31a/32/33b/34/35b/37b, src (pipeline_registry, pipeline_cache.h, engine.cpp, test_pipeline_registry.cpp).
