# EXCL: the backend keys under forced Apple9 and validation (closure attempt 7)

Procedure text of the step in `EXCL.json`.  Report: `.scratch/f16/closure-a7/reports/EXCL.md`.

#### Orchestrator procedure

Row 19.1 selects `capture-and-backend-rest`: every capture key of the rest selector plus every active script and self-check key that does not
force the family itself (`f16_battery.backend_rest`).  With `--family apple9`, f16_check hands each script backend a wrapper of the binary
(ForwardedBinary).  The wrapper appends `--no-pipeline-archive --force-family apple9` to every renderer process and records the processes and
tokens in `{CHECK}/family-apple9/<key>@apple9/script-result.json` (`forward`).  f16_check refuses a run with no wrapped process or with a
report that is not effective apple9 (family_problems), so a green 19.1 already implies the forward.  The step below counts it once more,
so attempt 7 shows the number.  Row 22.1 uses the same selector under `--validate`, with the strip-all rigs left out
(`VALIDATION_STRIPPED`).  f16_check judges each backend key's validation itself: the decision-D1 wrapper, the recorded modes and the shared
allowlist.  `reactive-pane-denoised` is excluded from 19.1 and 22.1; the two variant-binary steps below judge its two forms.

#### 19: every script key of 19.1 ran its renderer processes under forced Apple9

`EXCL.a9-forward` runs after 19.1.  It resolves 19.1's keys from the manifest (the same `resolve_partitions` the battery uses), keeps the
script keys and reads each one's `script-result.json`.  It requires `renderer_processes >= 1` and tokens ending in `--force-family apple9`,
then prints `EXCL-A9-FORWARD N script keys of 19.1, N with forwarded Apple9 renderer processes`.  On the merged tree N is 242.  Together
with the other forms, all 270 active script keys run under Apple9:
- 242 forwarded in 19.1;
- 25 that force the family themselves (`@apple9` / `-apple9`) in 18.1;
- `particles-lit-sun@apple9` and `particles-lit-gi@apple9` in 46c.PAR5-35a-p5k1;
- `reactive-pane-denoised`, excluded from row 19 because the f16-reference preset has no denoised factory (on that binary its forced-Apple9
  run is void: WP EXCL phase-2 item a9s-007, f16_check exit 6).  `EXCL.denoised-a9` below runs its forced-Apple9 form on the variant binary.

A missing folder, a run with no wrapped process, or tokens without the family fail the step and are listed by name.  WP EXCL device check
(phase-2 folders of the 31 script keys of the stratified subset, linked into one `{CHECK}`): `EXCL-A9-FORWARD 31 script keys of 19.1, 31
with forwarded Apple9 renderer processes`, exit 0.  The negative control (an empty `{CHECK}`, no `script-result.json`): exit 1 with all 31
keys listed.

#### 19: `reactive-pane-denoised` under forced Apple9 on the denoised-factory variant binary

The key's MetalFX denoised scaler exists only with `PHOSPHOR_METALFX_DENOISED_FACTORY` (`cmake/App.cmake:519`, OFF in the f16-reference
preset), so 19.1 excludes it and 46c.STEPS2-20a-gate judges its native form on the variant binary.  `EXCL.denoised-a9` is the same
patch-run (the root plus `tools/f16_battery/patches/20a-denoised-factory.patch`, the same patch tree) with the row-19 form:
`f16_check --run --expect green --family apple9 --extra=--no-pipeline-archive --only reactive-pane-denoised`.  The runner forwards
`--no-pipeline-archive --force-family apple9` to every renderer process of the backend (ForwardedBinary), refuses a report that is not
effective apple9, and runs the key's control `reactive-off`, which must fail the gate.  A void run (scaler not Ready) is exit 6, never a
pass.  It takes the key from row 19's selector (`supersedes`), so rows.json's row-19 exclusion names it.  WP EXCL device run (this tree built with `-DPHOSPHOR_METALFX_DENOISED_FACTORY=ON`, binary 52d275cc, 2026-12-07): GREEN.  The 4
renderer processes were forwarded with `--no-pipeline-archive --force-family apple9`; the report shows effective apple9,
`denoise_effective` metalfx and 11 encoded frames; the control `reactive-off` exits 1.  The native form on the same binary is GREEN too.

#### 22: `reactive-pane-denoised` under --validate on the denoised-factory variant binary

`EXCL.denoised-validate` runs `f16_check --run --expect green --validate --metalfx-defect-allowlist --only reactive-pane-denoised` on the
same variant binary.  The backend gets VALIDATE_ENV and the decision-D1 wrapper: shader validation for every renderer process, RT
included, plus `--no-pipeline-archive` and `--pipeline-sync` (the key is not `async`).  Each process's validation mode is recorded, and any
validation message outside the shared allowlist fails the key.  It is a `command` patch-run because a patch-run's f16-run refuses
`validate` (`tools/f16_battery.py`).  So it cannot take the key from the selector mechanically: rows.json's row-22 exclusion names this
step in its reason.

**MetalFX framework defect (orchestrator decision 1, 2026-12-07), like F8.4's MetalFX self-reference.**  Without the option the step is
RED (exit 6), although the gate and its control pass.  Every message outside the allowlist comes from inside MetalFX 41.1:
- shader validation: `Invalid load in 'device' or 'constant' address space at offset 12672, executing compute function:
  "Conv3x3Stride1U8"`, on a 12672-byte MTLBuffer allocated by MetalFX itself (`-[Conv3x3Stride1 createBuffers]` under
  `-[UBFNet setupModelWithLibrary:]`, from `-[MTLFXTemporalDenoisedScalerDescriptor newTemporalDenoisedScalerWithDevice:compiler:]` on a
  PipelineCache worker).  The engine passes nothing that sizes that buffer;
- API layer: `Redundant call to setComputePipelineState`, with no encoder label.  `PHOSPHOR_METALFX_ENCODE_MARKERS=1` (set only by the
  option) makes the engine print `METALFX-ENCODE begin/end denoised thread T` around `encodeToCommandBuffer`.  Every warning lies
  between the two markers on thread T, so it is logged inside MetalFX's encode call;
- MetalFX's own `[MetalFX] UBFNet / dBFNet fused-MXU path ACTIVE (Metal4; NHWC-native)` lines (a third form, found when the filter was
  written: informational, with MetalFX's tag in the message).

`--metalfx-defect-allowlist` (f16_check `metalfx_defect_filter`) applies only to this step.  f16_check refuses it without `--validate` or
for any other key, and it applies only on the MetalFX versions `metalfx_lifetime` verifies (40.9, 41.1): on any other `CFBundleVersion`
the step is red with "unverified MetalFX version X" and every message counts.  It removes only these three forms, each with its
identifiers: the invalid load at offset 12672 on the `MTLBuffer: <no label>, length:12672` buffer with the function name and both MetalFX
allocation frames, the warning inside an open marker bracket of its own thread (brackets are tracked per thread id, so interleaved
brackets of two threads are not an error), and the exact info text.  Any other message, a form missing its identifiers, or an unbalanced
marker keeps the key red.  `script-result.json` (`validation.metalfx_defect`) records the counts per process and the MetalFX
`CFBundleVersion`, the key `metalfx_lifetime` reads.  Device (2026-12-07, M5 Max, MetalFX 41.1, the variant binary of this tree):
- **API-only twin** of the step (the same backend and control, 4 processes, API layer only): before the filter, only the redundant warnings
  (33 per process, all inside the markers), the markers and the info lines; after it, nothing.
- **The step**: GREEN (exit 0).  Per process: 11 invalid loads, 33 redundant warnings, 2 info lines and 11 encode brackets (22 + 66 per
  two-process run).  The control `reactive-off` exits 1 with 0 remaining messages, and every report has `denoise_effective` metalfx with
  11 encoded frames.  Re-run after review 4 on the variant rebuilt from the tree rebased onto phase/f16: GREEN, the same counts per
  process (MetalFX 41.1), the control `reactive-off` exits 1 with 0 remaining messages.
Tests: a doctored log with one extra non-MetalFX message fails, and so does every form stripped of its identifiers; another MetalFX
version, another offset or buffer length fail; interleaved brackets of two threads pass, a warning after its own thread's end fails.
