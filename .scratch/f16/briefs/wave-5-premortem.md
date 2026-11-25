# Wave 5 pre-mortem (04, 07) — 2026-11-25

Schedule: slot A writes 04 (bench, runner, clip and activation skeletons), slot B writes 07 (explicit imageblocks). Both briefs
share one base. They overlap in `src/app/engine.cpp` and `src/app/engine.h` only (04: the toggle event in the frame loop; 07:
three hook lines for the probe); Opus merges 07 first, then 04, keeping both hunks.

Owner constraint of 2026-11-25 ("prove alla fine … il meno possibile", memory `f16-tests-at-end`): no GPU gate, no identity
battery and no milestone regression runs at this wave boundary. Tickets are merged as **written, not verified**; their GPU gates
(ticket text) move to the final battery of 45 / 46. This deviates from writer-protocol §7 row 1 ("waves 1–5: immediately") by
the owner's word; recorded as residue W5-R2. The pre-mortem therefore asks: what can go wrong that the CPU can still see now?

1. **04's runner is wrong and nobody notices until 50 tickets depend on it.** With the GPU run deferred, a runner that builds a
   refused command line, or a bench whose scene is not the frozen one, would surface only at the end. Checks that stay on the
   CPU now (brief 04): the ticket's capture command is typed twice from the ticket text — once as a literal argv in a doctest
   that feeds it to the real `parseLaunchOptions` for every OIT rig, order and the `/light=1` field set (accepted; control: the
   same argv with `--bench 2` removed is refused), once as the expected list in `tools/test_f16_check.py` against the runner's
   `capture_command`; the bench is built on a CPU `SceneStore` and its coverage / tie / slot numbers are pinned by doctests
   against the ticket's literals, which were computed independently (double precision, pixel centres).
2. **07's capacity rule passes its doctests but the probe never runs, so a wrong `setImageblockSampleLength` call or a wrong
   pipeline check ships unseen.** The probe is the only user of the API until 09a. Checks now (brief 07): the predicate rows of
   F16-S1 and ticket 02 through the real graph compiler (not through `imageblockFits` alone), with the `predicate-no-rounding`
   control; `metal_syntax_check` emulation on the executor / cache / probe sources; the probe shader compiled by the writer
   build with Metal `-Werror`; an MSL-side `static_assert` on `sizeof(OitBlendingArray)`. The device-only part (declared ==
   reported length, N = 48 / 52 / 60) is stated as open in the report and run first in the final battery, before any 09a / 09b
   gate, because 09a / 09b are written on top of it (risk accepted with the owner's constraint: if the probe then fails, the
   fix is in 07's files and 09a / 09b keep their declarations).
3. **The two tickets silently change an existing image or key.** 04 edits the engine loop and `MaterialValidation`; 07 edits the
   graph compiler, the executor and the pipeline key. Checks now: `git diff <base> -- shaders/` shows only the new probe file
   for 07 and nothing for 04; `shaders/pipelines.mtl4-json` untouched; the existing pipeline-key literals
   (`tests/test_pipeline_key.cpp`) and golden hashes unchanged and still green; a doctest that every group of the existing
   graph shapes keeps `sampleLength == 0`; `MaterialValidation::scenarios().size() == 95`; `tools/f15_check.py` plan mode gives
   the same commands as on the base (CPU only, run by Opus at merge). The 0 px proof on the device (visual_check ×4,
   `f16_exact.sh`) is deferred to the final battery.
