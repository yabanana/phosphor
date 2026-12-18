# bench/f16_spike — F16 spikes, measurement tool, not engine code

Results live in `bench/results/f16-spike/`; the record of every spike
(hypothesis, method, measurements, decision) is in `docs/opt-log.md`,
"F16 — Spike". Spikes only inform the choices the F16 plan leaves open
(`.scratch/f16/decisions/`, `docs/plans/F16.md`); a spike result never replaces
the measurement on the engine's own workloads. Same rules as `bench/soc`
(`bench/soc/harness.h`): GPU objects only through `soc::Context`, output only
through `ctx.log()`, every spike sets a negative control that can fail, one GPU
process at a time.

Runner: `bench/soc/soc_bench.cpp` (`--list`, `--only F16-S1`, `--runs N`,
`--quick`, `--validate`, `--force-family apple9`, `--out`).

```bash
cmake --build build/release --target f16_spike
./build/release/f16_spike --list
```

| id | question | decision ticket |
|---|---|---|
| F16-S1 | explicit imageblock capacity next to the real attachments, per tile size; a-priori check | `.scratch/f16/decisions/01` |
| F16-S2 | MLAB on the tile: correctness against a sorted CPU reference, order independence, raster order groups | `.scratch/f16/decisions/02` |
| F16-S3 | cost of the on-tile pass per layer count, layer format and tile size, against fixed-function blending | `.scratch/f16/decisions/01` |
| F16-S4 | partial render in the middle of the transparent pass: what happens to the imageblock | `.scratch/f16/decisions/03` |
| F16-S5 | fragment-stage lighting lookups: shadow ray, DDGI irradiance, froxel fog (feasibility and cost) | `.scratch/f16/decisions/06` |
| F16-D1 | MSL `os_log` through a `MTL::LogState` on MTL4 command buffers (shader logging for diagnostics) | `.scratch/f16/b0-spec.md` §7–§8 |
| F16-D2 | per-pipeline shader validation (`MTL4::PipelineOptions::setShaderValidation`) vs the global layer | `.scratch/f16/b0-spec.md` §2.4, §8 |
| F16-D3 | API validation layer in abort mode (`MTL_DEBUG_LAYER_ERROR_MODE=assert`), runner `d3_debug_layer.sh` | `.scratch/f16/b0-spec.md` §2.4, §8 |
| F16-D5a | MLAB in the explicit imageblock from a MESH pipeline: raster order, exactness, order independence | `.scratch/f16/issues/09b`, `33b` |
| F16-D5b | mesh pipeline with the explicit imageblock and a linked alpha-test intersection function (shadow ray) | `.scratch/f16/issues/33b`, decision 10 |
