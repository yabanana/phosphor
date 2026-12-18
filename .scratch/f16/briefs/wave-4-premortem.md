# Wave 4 pre-mortem (03, 36, 30) — 2026-11-23

Schedule: slot A writes 03; slot B writes 36, then 30 (both portable, they share `src/scene/components.h` and the root
`CMakeLists.txt` source list, so one slot runs them in sequence; 30 does not touch `src/app/engine.cpp`, the overlap probe's
03/30 edge came from 30's consumer note). All three briefs share base de862d97; Opus merges after both slots are idle (writer
protocol §8.5: the phase worktree stays unchanged while writers run) and resolves the 36 / 30 conflicts in `components.h` and
`CMakeLists.txt` by keeping both additions.

1. **03 moves an image through its engine edits.** 03 is the first wave-4 ticket that edits `src/app/engine.cpp` (report assembly,
   memory sampling, `TestBenchParams`, the capture guard for ids 13–20). A misplaced hook (e.g. sampling that reads a buffer, a capture
   branch that changes the selected texture for ids 0–12) would change pixels or captures. Check (brief 03 gates): `git diff
   --exit-code <base> -- shaders/` (no shader change, hence no metallib change), `visual_check` 0 px on `build/reference-f16-base` plain
   and with each graph debug flag, `f16_exact.sh` PFMs `cmp`-identical to `build/f16-baseline/exact` (the linear-capture path of id 0),
   the pipeline script unchanged; the capture guard is checked at run time (`resolve-normal` exits 1 naming the signal and writes no
   file).
2. **30's bit-exactness contract is vacuous on one build.** Two runs of the same CPU build are byte-identical even if clang contracts
   `a*b+c` into an FMA; the GPU twin of 31a would then diverge from a CPU path that was never strict. Check (brief 30): every function
   of `particle_math.h` begins with `PHOSPHOR_FP_STRICT` (doctest on the header text, with the comment-stripping scanner the ticket
   already requires, negative control: a function without it fails); the header passes `xcrun metal -fsyntax-only -x metal` (Opus
   reruns it), so the MSL side of the pragmas compiles before 31a includes it.
3. **36 / 30 merge leaves one side out, or 03's literal tables drift from the ticket.** A conflict resolution that drops a struct from
   `components.h` or a source from `phosphor_core` still compiles if the tests of the dropped side are dropped too; 03's 77-id and
   option literal lists could be copied from the code instead of the ticket. Check: after the merges Opus runs the full ctest of the
   f16-writer and f16-writer-asan builds and greps the junit for every test case named in the three reports (count equal to the
   writers' runs); brief 03 requires the literal lists to be typed from the ticket tables (ids, options, values, refusals) with the
   independent completeness check of the ticket (every literal id in exactly one entry, no table id missing) and its `missing-id`
   control.
