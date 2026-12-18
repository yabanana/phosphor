## 2026-12-06 -- F16 closure round 7: reported costs of tickets 9a, 12 and 13b

- 09a no-draw window (`cost-quad64`, every instance culled by `--cull-min-pixels 1000000`, 1080p): `Transparency` + `Transparency composite` present with no draw cost <PAIR_P50> ms p50 together (limit 0.40 ms), memory delta <MEM> MiB (step `STEPS.09a-nodraw`, `STEPS.09a-nodraw-mem`).
- 12 `oit-partial-render@cap` (4 194 304 triangles, 40 measured frames, battery 24.12.d): Transparency unit at the cap p50 3.568 ms, composite p50 0.020 ms, frame p50 4.238 ms, frame max 4.722 ms (step `STEPS.12-unit`).
- 13b `oit-quads` every-frame ICB (`--debug-transparency-indexed`) against the meshlet draw, Transparency unit p50: meshlet <M> ms, every-frame ICB <I> ms, delta <D> ms (step `STEPS.13b-icb-cost`; 0 allocations in the measured frames of both arms).
- 13b `oit-planes-4` empty ICB execution (marker at-13b against pre-13b), Transparency unit p50: pre13b <P> ms, at13b <A> ms, delta <D2> ms against the 0.01 ms limit (step `STEPS.13b-icb-empty`).
