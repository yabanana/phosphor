# 22c report

Status: written (ready script GREEN at 7cd866ef00).

## Steps and commits
- Step 0: the four merges (1e03a4e1, daa5d68c, fbc71606, 072b2155) are ancestors of HEAD. Every anchor was found by name. No moved anchor beyond line numbers (overflow_skip.cpp `request` is at :103, `serve`'s `lastBase_ = base;` at :111; retarget at :47, prewarm at :80, readyFor at :89; engine.cpp `if (!acquired)` at :1652; engine.h noteF16BlendSync :147; test_blend_gate.cpp last lines as the brief).
- Step 1 red: 3e7bd8ce (inert TransparentKernelSets + include + appended block). `--red` recorded "1 failing tests" (ctest granularity, one test binary). I did not run the doctest binary at red, so I have no per-case message list.
- Step 2: 4eb807ae (real header bodies, item 3). C0, C1, C2 plus `F16 22 *`, `F16 13a*`, `F16 24*` ran with no failure (C3, C4 excluded by -tce).
- Step 3: 7cd866ef (items 2, 4). `f16_build.sh f16-writer --target phosphor` built with no warning. The step-3 filter list ran with no failure or error line.
- Step 4: ready script GREEN at 7cd866ef00 (lint, tidy, build release and asan, ctest release and asan, shaders syntax check). Report commit follows.

## Output
- Red: `f16_ticket_ready --red: recorded 1 failing tests at 3e7bd8ce7a`.
- Ready: `f16_ticket_ready 22c: GREEN at 7cd866ef00`.

## Deviations
- None to code, literals or counts. engine.cpp has exactly one added line (one hunk). The doctest runs used `-r=compact`; the output was noise from the app logger, so I judged pass or fail by the absence of error / FAILED lines and the exit status of the later ready run.
- The red-failure messages (three requested in the task) are not available: only the ready script's count of 1.

## Not sure about
- Nothing in the code. The doctest numbers (held frames {1}, {1,5,9}; 12 entries) all matched the typed values (C1 green).

## Rules
- No rule broken known to me. I used `tail` and `rg -c` on logs only after completion, never as waits.

## What needs the GPU
- Route-toggle re-run: no FrameHeldBlend row at the second and third BLEND flips; `applies` equals the held activations.
- Declared rig first frame: no held frame with a BLEND edit on frame 0 (requires every other readiness member final on frame 0).
- Unacquired-drawable path cannot be forced; CPU evidence C3 only.
