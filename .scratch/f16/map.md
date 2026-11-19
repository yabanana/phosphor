# F16 — On-tile transparency, particles, VFX (wayfinder map)

## Destination

An approved, gap-free F16 plan: `docs/plans/F16.md` rewritten, a spec
(`.scratch/f16/spec.md`), an audit of inherited residues and of the code
(`.scratch/f16/audit.md`), decision tickets resolved with cited evidence
(`.scratch/f16/decisions/`), implementation tickets that each pass the
precision checklist (`.scratch/f16/issues/`), at least three adversarial
refinement rounds (`.scratch/f16/reviews/`), and the owner's decisions recorded
before any F16 product code, shader, test or runner is written.

## Notes

- **2026-11-19, owner:** part B runs under `writer-protocol.md` (Sonnet writers only, one brief per ticket,
  guardrail hooks, sanitizer / clang-tidy / compile-time contracts set up in step B0, verification immediate for waves 1–5 and the
  design-forking tickets, at the end of the wave for waves 6–15). The local model is not used. Part B still waits for "Sì, implementa".
- **PAUSED on 2026-11-16 by the owner: planning restarts when F15 is finished
  and merged into `main`.** Banked so far: this map and the four raw code maps
  in `research/code-map/` (subagent sweeps of the F15 tip, not yet verified
  line by line, to be rechecked after the merge). Not started: audit, grilling,
  decision tickets, spec, implementation tickets, refinement rounds, the owner
  decision batch. The three primary-source research sweeps (Apple tile memory,
  OIT algorithms, raster refraction / MetalFX / particles / decals) were stopped
  before they wrote anything and must be relaunched.
- `docs/F15_HANDOFF.md` predates the F15 round-2 closure; the ticket status
  lines in `.scratch/f15/issues/` were the current source on 2026-11-16 (smooth
  glass passes F13.6, rough glass <= 0.3 out of the gate by owner decision,
  multiple-scattering compensation on by default, mirror chain default 3,
  RtPayload pinned at 128 bytes, COLOR_0 / unlit / punctual lights / per-slot
  texture transforms added).
- Roadmap tasks F16.1–F16.4 (`docs/ROADMAP.md:716-722`); F16.5 stays a
  candidate unless the owner promotes it. F17 and later are not authorised.
- Base: `phase/f16` was cut from the F15 tip (`cl/f15-plan-c38b51`, `00b68a1`, fast-forwarded to `e0f6ea0`),
  because F15 was not on `main` on 2026-11-16 (`main` = c8ca350, F15 433
  commits ahead). Every `file:line` in this tracker refers to `00b68a1` and is
  rechecked after the F15 merge (ticket 00 of the implementation graph).
- While the F15 closure runs (its agents hold the GPU lock) this effort writes
  documents only: no build, no test, no GPU process. Measured prototypes are
  specified with a frozen protocol and run when the GPU is free.
- Skills: `grilling` + `domain-modeling` self-answered from code, documents and
  research (owner-level choices go to the owner in one batched question),
  `research` (primary sources, `.scratch/f16/research/`), `prototype` for
  measured spikes (quiet machine, one GPU process, negative control, timebox,
  record in `docs/perf-log.md` / `docs/opt-log.md`).
- Product lighting path = visibility buffer + F13 lighting; the on-tile
  material resolve already runs as a tile kernel with an implicit imageblock
  (`src/platform/metal/visibility_renderer.cpp:466-487`), and the render graph
  already carries a per-pass tile size (`src/rendergraph/tbdr_passes.cpp:116`).
- Track Studio stays out (ADR-0001) unless the owner decides otherwise.

## Decisions so far

<!-- one line per resolved decision ticket -->

## Not yet specified

<!-- in-scope fog that cannot be ticketed yet -->

## Out of scope

- F16.5 (simulated volumetric smoke and fire) unless promoted by the owner.
- F17 and later phases; any OPT task not selected by a measured need.
- Track Studio work (ADR-0001).
