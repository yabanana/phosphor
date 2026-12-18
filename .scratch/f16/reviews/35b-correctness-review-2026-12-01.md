# Correctness review of the 35b merge fefca4f9 (2026-12-01, independent Opus reviewer, read-only)

Scope: `git diff fefca4f9^1 fefca4f9` (engine side of ticket 35b: fog on particles, soft fade against the opaque depth copy, reseed
control). No defect that changes a rendered pixel, a binding, a barrier or the frame-0 hold. Merge clean (no file changed on both sides).

## Findings

1. CONFIRMED (frozen claim for 35b1, not a rendering bug): "reseed leaves the pool dump byte-identical" holds for `pool-<F>.bin` only.
   `params.corrupt = corruptOption` every frame (`src/platform/metal/particle_passes.cpp:333`) -> `lastParams` (`:338`) -> `info.params`
   (`:681`) -> `params_words` of `pool-<F>.json` (`src/renderer/particle_check.cpp:183-184`, `:209`): `lit-reseed` and its twin differ at
   `params_words[43]` (`corrupt`, offset 172: 5 vs 0).
   FOR 35b1's LAUNCH: state "`pool-<F>.bin` byte-identical; `pool-<F>.json` identical except `params_words[43]`" (or mask word 43 in the
   judge); never compare the whole dump pair.
2. PLAUSIBLE (low): `src/renderer/particle_fog_math.h:3-4` says the doctests "run the arithmetic the shader compiles"; the Metal library is
   built with fast math (`PHOSPHOR_FP_STRICT` only disables contraction / reassociation), so the divisions of `particleFogPixel` (`:35`)
   and `particleSoftFade` (`:45`) can be approximate on the GPU and the NaN contracts (M2 / M3) hold on the CPU only. Effect far below
   PAR-6 / PAR-7's 1 % (froxel blend continuous; `fogLookup` clamps columns).
   FOR 35b1's LAUNCH: its reference allows a one-pixel / few-ulp difference at pixel boundaries (never exact equality on the fog pixel);
   the comment is softened by the next brief that edits the header (no fix round for a comment).
3. Informational: the 1 x 1 stand-in at `TF_TEX_OPAQUE_DEPTH` (`transparency_passes_particles.cpp:33-37`) is read only when
   `in.soft.x > 0`, which never happens while it is bound. No action.

## Checked clean
Fog transform C T + I / C T against 17's surface rule (tw = 0); fog pixel / depth mapping in render size with the y flip and clamps; the
fog bit and the zeroed 464-byte stand-in (no read past index 0); `rasterTable_` bindings never reach a surface draw (`bindLitSlots`
re-binds 23-25); soft fade sign, units, guards, `near` through `params_words[27]`; copy size = accumulation, no MSAA; stand-in format /
usage fits the declaration; `executor.texture` only when the read was declared; finding 12 (stale pointer never read) confirmed; render
graph: one Dispatch -> Object|Mesh|Fragment barrier on the froxel buffers (G1 on the real compiler), the copy read behind a queue barrier,
graph key monotone; frame-0 hold exactly frame 0 (loaded soft scene) / frame 60 (`soft-late`); reseed changes the drawn centre only,
refused with `--particles off` / `--transparency off`; `particleSpawnPosition` statement-for-statement with S1 bit equality on the CPU;
identity for emitter-free scenes and hard unfogged emitters; `ParticleVertexOut` 64 B; the R10 move under `graphLightRt`. Test gaps (not
defects): P1-P4 are source pins only; no `static_assert(sizeof(ParticleVertexOut) == 64)`; no runtime test of stand-in vs copy selection.
