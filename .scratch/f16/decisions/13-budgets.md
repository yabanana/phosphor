# 13: Cost budgets

Type: prototype numbers + grilling (owner)
Status: FROZEN by the owner on 2026-11-19 (`00-owner-batch.md` H1–H3). A budget that a ticket misses makes the ticket partial and
goes back to the owner; it is never widened after the measurement.
Blocked by: 01, 06

## Question

Which regression band and which per-feature budgets does F16 accept, on which
fixtures, measured how?

## Measurement method

- The versioned band tool of the first ticket (the F15 rotation, quiet gate and
  lock helper preserved in `research/f15-d2-scripts/`): paired rotation of 5
  replicas, order reversed every replica, the band statistic is the median of
  the per-replica GPU p95 deltas, `--gpu-timing-serial --no-vsync`,
  one GPU process under the shared lock, a quiet gate that marks a window
  disturbed. A disturbed window is void: the run is repeated, not interpreted.
- Sponza D2 command: `--scene assets/sponza/Sponza.gltf --bench 4 --render-path
  visibility --geometry-path mesh --rt on --shadows rt --lighting restir --gi
  ddgi --gi-grid 16x8x16 --gi-rays 64 --reflections rt --ao rtao
  --lighting-denoise custom --atmosphere on --fog on --clouds on --post
  --upscaler native --temporal-script --fixed-timestep --offscreen --no-ui
  --no-vsync --resolution 1920x1080 --frames 256 --warmup 128
  --gpu-timing-serial --day-length 64`.
- Feature budgets: the feature's own fixture at 1920×1080 against its twin
  without the transparent, particle or decal objects (`/bg` twin: a
  `--transparency off` arm would draw the same surfaces opaque), same
  rotation, GPU p50 delta; memory from the per-category accounting exported
  in the report (`memory.categories`, ticket 03).

## Proposed budgets

| item | budget | basis |
|---|---|---|
| Sponza D2 regression band | 5-replica paired rotation, median of the per-replica GPU p95 deltas <= 0.10 ms against main 06750122; absolute GPU p95 <= 16.67 ms; 0 GPU allocations in measured frames | F15 decision 11; F15 left 15.35 ms in a disturbed window (`docs/F15_HANDOFF.md:181`) |
| Transparency pass present, negligible coverage (one 64×64 px blended quad) | <= 0.40 ms, <= 20 MiB | initial clear + resolve 0.04–0.08 ms measured (F16-S3), composite and encoder overhead estimated |
| Lit blended coverage, per full-screen-equivalent pane at 1080p (RT sun, DDGI, fog) | <= 1.2 ms | lookups 0.56 ms (procedural) to 0.79 ms (Sponza) measured (F16-S5, quiet run) + row insertion 0.022 ms (F16-S3, quiet run) + BSDF estimated |
| Fixture "four panes" (4 lit blended panes, each 50 % of the screen) | <= 2.8 ms | 2 pane-equivalents + fixed cost |
| Opaque colour pyramid at 1080p | <= 0.50 ms, <= 24 MiB | estimate (5 compute downsamples of an RGBA16F image; 21.1 MiB counted by ticket 23); measured by its ticket |
| Opaque depth copy at 1080p (R32F) | <= 0.05 ms, <= 8 MiB | 7.9 MiB counted; present only when a consumer needs it |
| Raster glass fixture (one pane, 50 % of the screen, with pyramid) | <= 1.6 ms | pyramid + half a lit layer + two pyramid taps |
| Particles, 65 536 alive, mean 4×4 px, lit, ordered | simulation + ordering + lighting <= 0.8 ms; raster + rows <= 1.5 ms; <= 12 MiB | estimates; the 1 048 576 case is measured and reported, not gated |
| Decals, 64 decals covering 25 % of the screen | resolve + guides delta <= 0.6 ms; tile mask <= 0.05 ms; <= 1 MiB | estimates |
| Pipeline archive | <= +8 % descriptors (2663 → <= 2876); last CI slice offset < 3.8 GB | `docs/F15_HANDOFF.md:190`, commit 06750122 |
| Struct and payload growth | none on `GPUMaterial`, `GPUDISurface`, `RtPayload`, `RtPayloadLite` | decision 11 |

Estimates are marked as such; each ticket replaces its estimate with a
measurement and compares it with the budget frozen here.

## Comments

- The lit-pane budget dominates: a transparent fragment pays one shadow ray,
  one DDGI lookup and one fog lookup. A scene that covers the screen with four
  lit blended panes would spend about 4.8 ms and does not fit a 60 fps frame
  next to the D2 workload (1.3 ms of headroom): this is the declared cost
  model, not a defect.
