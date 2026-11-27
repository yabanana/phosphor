# Report 20a1

Status: written (ready script GREEN at d65ebd16b1).

## Steps
- Step 0 (no commit): both ancestors (9f5ba83d, 6b925c78) exit 0; 25b's module NOT in the base (`fd 25b tools/f16_keys` empty); anchors in f16_check.py (OVERFLOW_ARGS :61, fallback_draws :388, overflow_problems :399, run_script :526, plan print :770), f16_particles_reference.py and f16_particle_image_check.py found. `fd "reactive_check|20a"` over tools and tests/f16 found only the pre-existing `tools/f15_reactive_check.py` (F15's file, name matches the pattern; nothing of 20a1). Not treated as a stop.
- Step 1 red: cb76069d (items 6-9 and an inert backend). `--red` recorded 1 failing test (`f16_reactive_check_python`) at cb76069d78. I did not run the Python test on the red commit, so the count and the three messages of failing cases are not recorded (the Registry cases are green by design).
- Step 2 code: d65ebd16 (items 1-5 real bodies). Python test 24 tests OK; the 28-test ctest line (all registry consumers + reactive_check) 100% pass (`keys_25b` not added, 25b not in base); doctest `F16 04: the bench and the runner registry*` 91/91 assertions; plan prints `# reactive-pane: active (ticket 20a, gate None)` and `# particles-image-sparse@temporal: active (ticket 20a, gate None)`.
- Step 3: ready script GREEN at d65ebd16b1 (output below); this report committed after it.

## Label counts (R12)
Test `test_label_counts` and `test_labels_at_six_pixels` passed against the typed values (849317 / 44035 / 15131 / 13117 within 4, band 6670 within 16, outside-band 846957 / 41788 / 14060 / 12125 within 4, six pixels). I did not print the exact counts of `pane_labels`.

## Deviations
- Process problems in `capture_pair` / the particle rig are prefixed ("candidate: ", "background: ", "plain: ", "image: "); the denoised "void: ..." reasons are unprefixed and come first so a reason starts with "void".
- Additions to the test beyond the brief: `test_pane_apple9_needs_the_family_in_the_report`, `test_a_busy_gpu_is_an_invalid_run`, `test_native_judge`'s control-less met check, `summary["labels"]` assertion (18/18/0/0 on the 6 x 10 fixture).
- Rig-level extras: the particle background also fails when `report.particles.effective` is True; the pane-apple9 effective-capabilities check is applied to both runs by `"--force-family" in extra`.

## Not sure
- tools/f16_reactive_check.py `run_rig`: `kind == "equal"` plain run goes to `OUTDIR/plain`; the forced-overflow detection is `extra == OVERFLOW_ARGS` in `capture_pair`.

## Orchestrator device commands
The ticket-level gates of the brief (20A1-PANE, 20A1-DENOISED, 20A1-PARTICLES) on a build with 20a and 33b merged; controls through `python3 tools/gpu_lock.py zsh tools/f16_reactive_check.sh build/f16-reference/phosphor <dir> <rig> --control <name>`.

## Needs the GPU
Every key on the device and its controls failing; denoised readiness on this machine; the engine's capture extent / R replication under `--upscaler temporal`; the final graph dump; the jitter inside the 2 px band; the particle snapshot's jitter convention.

## Ready output
```
f16_ticket_ready: lint, tidy, build f16-writer, build f16-writer-asan, ctest release, ctest asan, shaders
f16_ticket_ready 20a1: GREEN at d65ebd16b1
```
Rules broken: none known.
