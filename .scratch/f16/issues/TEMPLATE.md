# Ticket model and precision checklist (F16)

Every file `issues/NN-name.md` follows this model with every field filled.
"N/A" is allowed only with its reason. Tickets are written in English; the
status line is updated in the same commit as the work it describes.

```
# NN: <title>
Roadmap: F16.<n>   Blocked by: <ticket — reason>   Blocks: <tickets>
Status: <ready | in-progress | resolved | partial — detail>

Objective: <one verifiable result>
Contracts touched: <file:line; structs/layouts (+static_assert); imageblock format and tile size;
                    function constants and the meaning of the undefined value; pipeline descriptors and
                    the targeted archive update; graph passes and barriers; consumers of the changed data>
F16 path matrix: meshlet | indexed overflow | forced Apple9 | --rt on/off | reconstruction mode
                 (native, MetalFX temporal, MetalFX denoised) and reactive mask | fog/atmosphere/clouds |
                 mirrored instances | runtime activation | partial render | async-compute and
                 graph-transients (split encoding: N/A, it acts only on the indexed Forward pass) |
                 scenes without the feature (pass absent, 0 px, 0 ms) — each: test, or N/A + reason
Reference: <tool/version, parameters, measured noise, modelled approximations, independent validation>
Gates (frozen before measurement; ids from decisions/12):
- [ ] <metric, ROI, threshold, absolute floor> — negative control: <name, expected failing value>
Feasibility: <why the gate is reachable>
Identity: <0 px 8 bit | 0 ULP | new baseline decided by the owner>, resolve module named
Determinism: <bit-reproducible with the same seed and order | declared statistical>
Cost: <estimate; D2 band A/B/A; budget on the fixture in ms and MiB; struct or payload growth>
Commands: <exact commands, duration, GPU and battery cost>
Timebox and fallback: <or N/A>
Out of this ticket: <what it does not cover, and where it is covered>
```

## Precision checklist (every round, every ticket)

- [ ] One verifiable result, about one agent-day, one contract owner. Otherwise split.
- [ ] Every file and function to change is named with `file:line`; every consumer of changed data is listed.
- [ ] Fixture fully specified: scene, camera, lights, resolution, frames, seed, number and order of rows /
      fragments, number of particles, number of decals.
- [ ] Reference specified: tool and version, parameters, measured noise below one third of the gate, the
      same declared approximations, validated by an independent check.
- [ ] Gate complete: metric, ROI, numeric threshold with an absolute floor, frozen before measurement.
- [ ] Negative control with a name and an expected value that must fail.
- [ ] Feasibility argued: the gate does not fail by construction.
- [ ] F16 path matrix filled.
- [ ] Effect defined on `visual_check`, the F13/F14 corpus, `f15_check` and scenes without F16 features:
      0 px, or a new baseline decided by the owner.
- [ ] Cost estimated, A/B/A band on D2, budget on the fixture (ms and MiB), struct or payload growth flagged.
- [ ] Exact verification commands with expected duration and GPU / battery cost.
- [ ] Timebox and declared fallback when the ticket is risky.
- [ ] Only real dependencies, each with its reason.
