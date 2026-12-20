# Ticket consequences of the decision amendments of 2026-12-17 (research P03)

The round-2 reviewers read the tickets before these amendments (commit 119b6bcb). The round-2 fix pass applies each row to the
named tickets in addition to the round-2 findings. Source of every value: the research note and key named in the amendment.

| decision | change | tickets to edit |
|---|---|---|
| D09 | `R` (`--motion-blur-max-radius`) is the half-spread; vector clamped to `2R`; half-spread floored at 0.5 px (not zeroed); tile = `R`; weights of [R122] slide 64 (depth weights sum to 1); remove relative soft depth 0.05, the `closer` pair and `min(…, 1)`; each constant names its source; spike S7 measures cost only | 30, 32, 33, 34, 38, 38b, 20 (prose), 03a/03b/04/06 only where they state the radius meaning |
| D11 (1) | default lookup tetrahedral, computed in the kernel, CPU reference the same; hardware trilinear only a candidate of spike S1 | 40, 42, 45, P09, 20/22 (prose) |
| D11 (2) | shaper clamps each component to `0.18 · 2^e_min` before `log2` | 40, 42, 45, 51, 53, 54 |
| D11 (3) | parser accepts table values outside the domain (rule 6 removed); domain bounds the input only | 41, 40, 53 |
| D12 grain | amplitude `L · (1 − r · sqrt(L))`, `r = 0.8`; parabola and `POST_GRAIN_MAX_AMPLITUDE = 0.25` removed | 40b, 43, 46 |
| D12 CA | 0.01 stays as a declared look parameter (no source); name it so in the ticket | 40b, 42 |
| D04 dirt | dirt cover-fit (uniform scale to cover, centred, excess cropped), not stretched; equal 1/L stays, declared | 10, 11, 13, 14, 15 |
| D05 | zero padding stays, declared departure from HDRP clamp | 10, 11 (prose) |
| D01 / D02 / D10 | no ticket change; cite the amendment where a ticket justifies the position, the order or the 0.5 default | 24, 25, 34 (prose only) |
| DOF-9 | round-2 finding 29 B1 / 27 M1: rotation 10°, control 46° (a pentagon at 0° is symmetric about x) | 27, 29 |
