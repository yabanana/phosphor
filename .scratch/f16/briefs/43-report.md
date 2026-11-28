# Report brief 43 (slot D, branch f16/43)

Status: written (ready script GREEN at b40287c467).

## Commits
- c0937d1f step 1 red: tests/f16/43.cmake, tools/test_f16_corpus.py (92 cases), item-4 changes of tools/test_f15_corpus.py, inert tools/f16_corpus.py.
- b4f31dae step 2 code: audit_model alpha_modes, tools/f16_corpus.py (all modes except --page / --report-md bodies; refusals for them present).
- b40287c4 step 3: notes (four models), --page and --report-md.
- this report commit (step 4).

## Red (ready --red recorded 2 failing tests at c0937d1faa)
- f15_corpus_python: 2 errors, `KeyError: 'alpha_modes'` (test_static_audit_reads_the_gltf_only, test_static_audit_returns_the_alpha_mode_of_every_material).
- f16_corpus_python: 92 tests, 87 errors + 1 failure = 88 (the 4 passing ones are pure-constant/no-call cases). Messages: `NotImplementedError: ticket 43 red stub` (e.g. AttributionTest.test_components_in_row_major_order); `FAIL test_the_four_notes_are_in_their_models` (notes strings absent); `ERROR test_no_current_source_tool_or_note_says_the_old_phrase` (stub).
- Green counts: test_f16_corpus 92 OK, test_f15_corpus 19 OK, test_f15_transport_check 14 OK.

## Numbers
No typed number turned out wrong. Tests print no measurements.

## Interface names I chose (the brief left them open)
`folder_models(folder, selected, failing=None, record_missing=None)`, `folder_command(folder, model, out, binary, base_binary, corpus_dir) -> (argv, env)`, `FOLDERS` (dict folder -> spec), `evaluate(args, family, judged=None)`, `column_folders`, `plan_captures`. PLAN line: `PLAN <folder> <model> [env K=V ...] <argv>` with the literal word `env` before the pairs. Capture order is folder-major; a9-base-c0 is last among a9 folders. Summary file names `summary-native.json`, `summary-apple9.json`, `summary-validate.json`; each summary gate carries `models` (per-model status) and `capture_problems`.

## Deviations / interpretations
- Step 0: `fd 'f16_corpus|^43.cmake'` is not empty: it matches the pre-existing `tools/f16_corpus_freeze.sh` (01a, unrelated). No f16_corpus.py / test / 43.cmake existed.
- PATH-CHECKS, A9-FAMILY and VALIDATE-* treat a not-ok `process` as a FAIL reason (`<folder>-process` / `process`), a missing folder as CAPTURE problem; all other gates treat not-ok process as capture problem (exit 6).
- Paths of the runner (out, binary, corpus) are made absolute but symlinks are not resolved (so PLAN prints the --out as given); protected checks use resolve().
- `--c3-override TransmissionTest=` file missing is refused in --evaluate too (when c3 is judged), not only in --run.
- Page gate lines per model come from the per-model map of the summary gates; the addendum table lists only models present in a summary capture.
- Capture problems in details print `<model>:capture-missing` / `capture-<process>` (the folder is in the summary `capture_problems`).
- Step 3's build + ctest of the five python tests was covered by the ready script only (not run separately).

## Not sure
- tools/f16_corpus.py `Evaluation.evaluate`: the exit rule for a PASS gate whose control is NOT_RUN uses the gate->control map only for gates actually judged.
- `matrix_cell` / page content is only smoke-tested (labels, header, row prefix).

## Needs the GPU
Everything of "What you cannot check" in the brief: all captures, real decode time, alpha-zero override acceptance by the engine, rows-mask vs covered count on real images, static facts on the real corpus (CPU gate 43-STATIC-FACTS by the orchestrator).

## Ready script output
```
f16_ticket_ready: lint, tidy, build f16-writer, build f16-writer-asan, ctest release, ctest asan, shaders
f16_ticket_ready 43: GREEN at b40287c467
```

## Rules
No rule broken that I know of. I read the red output files under build/f16-ready with rg/Read (read-only) and printed a whole JSON with jq once.
