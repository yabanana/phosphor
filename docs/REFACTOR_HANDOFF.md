# Refactor handoff · 2026-12-29

Resume from the merged `main` tree in a clean checkout. Record its full SHA before
opening a ticket. This is a restart point. General acceptance remains open and F17
is suspended.

## Integration update of 2026-12-30

The [F17 integration notes](../.scratch/f17/map.md) cover the material from `81d38a9c` and `06591082` on top of
the scene verification and mesh/probe changes through `a053e855`. The original pause still applies to new development.
Device acceptance of M01/M02 and F17 remains open.

## What is already in the tree

- PRs [#140](https://github.com/yabanana/phosphor/pull/140) and
  [#141](https://github.com/yabanana/phosphor/pull/141) end at `3e0d9993`.
  This is the comparison base for the additional testbench changes.
- The ten governance changes through `4d530258` include the evidence checks,
  Claude hook, read-only consultations, isolated Sol workers and offline cache.
  See [orchestration](../runbooks/orchestrazione.md) and [quality](../runbooks/qualita.md).
- Four testbench changes were replayed in order. `0cd60aa3`, `41cd2516`,
  `c6e96f61`, `5b217a71` became `5468cb04`, `be4e2879`, `1393998f`, `c17f937e`.
  They cover scenario names, bench 8 parameters, scripted cameras and bench
  steps/events. `aaf884c3` updates the F16 ordering test and both 34.c controls.
  Do not repeat these steps from the old testbench plan.
- The old DI reservoir packing and noise variants changed device results and were
  reverted. The cache and reset experiments were superseded. Preserve the current
  implementations when comparing historical branches.

## First checks after the pause

The four testbench changes have not received device acceptance. Rebase the
remaining `deep-testbench-2` plan and its controls on the new tree. Preserve
the old evidence under its original revision. The scratch prototype and draft
assignments are not product changes. Check for overlap with the ordering test
and 34.c fixes before applying any further work.

1. Reconcile the static review of `lighting_validation.cpp` and
   `reflection_validation.cpp`. The metrics parser recovers at member function
   pointers and their invocation. Review the affected paths against the compiler.
2. When device work resumes, compare against `3e0d9993` with fixed steps, UI off
   and synchronous pipelines. Cover bench switching with API and shader validation,
   scripted cameras and cuts, toggle and pause events, late emitters, and material,
   decal, glass and particle fixtures. Compare images, log levels and text,
   report fields and trace events. Keep timing separate.
3. Check 46c controls 34-c-fixture, 34-c and 31c-e against their declared outcomes.
   Five other patches already failed a direct applicability check on the comparison
   base (`20a-denoised-factory`, `26.d2`, `26a1.d`, `28.f1`, `28a1.b`).
   Check their intended base and prerequisites before drawing conclusions.

## Next review

The independent review target is at least 9/10 **on each axis**. Record the
evidence for each score. Missing evidence stays unassessed. A lower score needs
a named follow-up even if its cause is understood.

| Axis | Evidence to bring |
| --- | --- |
| Useful reduction | Compare cyclomatic and cognitive complexity, nesting and calls across the full path, including helpers, tables and callers. |
| Duplication | Identify each repeated rule and where its single definition now lives. |
| Minimal state | For each remaining distinction, exhibit two inputs with different observable results. |
| Readability | Have a second reader predict edge cases before execution. |
| Architecture and API | Compare dependencies, public surface and caller obligations. |
| Verifiability | Exercise decisions through a portable interface with explicit invariants and domain. |
| Evidence | Show failing counterexamples, detected mutations, parity and coverage limits. Separate proofs from sampled tests. |
| Workflow efficiency | Record reusable results, repeated work, waits and coordination cost. |

The `deep-options-rules` pilot is integrated. The 170 rules between launch options are in
`applyImplications` (the only one of the three that writes options), `brokenRule` and
`brokenTransparencyRule`; `launch_options_f16` is gone. The first error, its text and the
final state are the ones of `69486cc3`, checked with
[tools/launch_options_parity](../tools/launch_options_parity/README.md). The whole option
module has about 5% fewer decisions. Most of the lower peak comes from the split, and
`brokenRule` is still a long list of rules, so its grades stay open. A new rule needs one
line in the test "launch options: each rule between options keeps its text and its place".

Other review targets include `SceneStore::Impl::verify`, the transparency and
terrain parsers, `Engine::frame` with both renderers' `prepareFrame`, offline
reference validation, reflection preparation and graph ordering, lint and aliasing.
Remeasure on the actual restart revision before prioritizing.
