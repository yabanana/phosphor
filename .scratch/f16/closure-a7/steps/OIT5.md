# OIT5: procedure text of the step fragments `OIT5.json` (ticket 11, closure round attempt 7)

Boxes closed: 11:80 (OIT-5 overflow error, coherent submission, `oit-quads` generated: p99 <= 0.5 % on the indexed overflow path) and
11:92 ("OIT-2 still varies the submission: the 7 transparent lists of `oit-planes-4` differ (self-check dump)").

Engine change (commit on `closure/a7-oit5`): on an overflow frame the Transparency pass no longer executes the F5 ICB in its
(class, bucket, slot) order.  `transparent_order_write` (shaders/meshlet_transparent_order.metal) rewrites, every frame, one command
per scene-store slot of the frame slot's transparent order ICB: on an overflow frame command i draws ordered pair i (back to front;
slot order above the sort limit or with `unsorted`) when the 4 M cap admitted it, every other command is reset.  The indexed overflow
draw executes commands [0, slotCount) of that ICB (identity visible list, base instance = slot); directive S7's every-frame ICB is
unchanged.  The R9 control `oit-quads@generated` (tools/f16_keys/13b.py) now carries `--debug-transparency-corrupt unsorted`: without it
the generated quads are sorted on the overflow path too and the control would equal the rig.

### OIT-5 on the indexed overflow path (OIT5.a, OIT5.b)

The forced-overflow run of the generated quads (`--variant overflow` appends `--debug-meshlets 1 --debug-meshlets-corrupt count`, every
frame overflows and draws through the indexed path) with its control and the same-sequence key:

    f16_check.py --run --binary <BIN> --out <STEP> --variant overflow --expect green --extra=--no-pipeline-archive
      --only oit-quads --only oit-backdrop --only oit-quads@unsorted --only oit-quads@same-sequence

- `oit-quads@overflow`: OIT-5 (05's `oit-blend` over the overflow pixels) p99 <= 0.5 %; phase binary (attempt 6, a2eb6287):
  p99 0.0766, FAIL (its capture is byte-identical to the slot-order `oit-quads@unsorted` capture); closure/a7-oit5 9cc079cd: p99 0.000787.
- control `oit-quads@unsorted@overflow` (slot order on the same path) must exceed the gate.
- `oit-quads@same-sequence@overflow`: the generated, `/order=sorted` and `/order=front` overflow captures are one byte sequence.

OIT5.b: the indexed overflow capture of the generated quads equals row 18's meshlet capture byte for byte (the overflow path is exact
for the sorted stream, as directive R9 already shows for `/order=sorted`).

### The seven transparent lists of oit-planes-4 (OIT5.c)

    f16_check.py --run --binary <BIN> --out <STEP> --expect green --extra=--no-pipeline-archive --only oit-planes-4@lists

Key `oit-planes-4@lists` (tools/f16_keys/11.py): the seven `--debug-oit-order` values of OIT-2 (generated, reversed, shuffle:1..5)
on `oit-planes-4` with `--debug-meshlets 1`; each capture's self-check passes and prints the dump
`MESHLET transparent list | instances N | materials fnv1a H | slot:material,...` (src/renderer/meshlet_check.cpp) of the GPU list
it compared, one list per capture; the seven material sequences must be pairwise distinct.  Control `sorted-keys`: the same rule on
`oit-quads` under the generated and reversed orders must fail (distinct keys sort both to one sequence).  Phase binary: no dump line,
the key fails.  Row 18.1's rest selector also runs this key (it is a live plain key).

### Validation (OIT5.d)

    f16_check.py --run --binary <BIN> --out <STEP> --variant overflow --validate --expect green --only oit-quads --only oit-backdrop
      --only oit-quads/order=front --only lit-shadow-half@rt

API + shader validation on the order ICB's draws: the unlit quads (generated and front) and the RT sun-ray rig `lit-shadow-half@rt`
(the order ICB is created with ray tracing support when the sun ray is on), every capture valid (no validation message).  The OIT-5
evaluation of `oit-quads` reads the `oit-backdrop` capture (selected).  The battery splits the RT capture into an API-only part
(`OIT5.d.api`, as row 22.2); the device check also ran it under shader validation: valid.
