"""F16 ticket 31b (runner side, brief 31c): the runner keys of the particle readback check (registry schema: tools/f16_keys/04.py).

Nine `script` keys, one per rig of the ticket; the backend is tools/f16_particle_check.sh (stdlib Python tools/f16_particle_check.py),
which runs ONE renderer process of the rig (`--debug-particles` with the dump of every check frame) and at most two
`particle_resim_cli` runs, and judges the `PARTICLES` lines, the report fields and the dumps against the CPU pools byte for byte.
This module is named after the ticket that owns the keys (31b), so its ACTIVATES retires 04's placeholder `pending:PAR-1:31b`.

Gate PAR-1 (threshold par1, bit for bit) holds on the base key and on the five path-matrix keys (forced overflow, forced Apple9, RT on,
async compute, graph transients).  The base key carries the three controls of the ticket, `order`, `seed` and `drop`: the runner runs
each as `particles-pool/control-<name>` and requires the gate to fail in the field the engine's corrupt switch breaks.  The late, pause
and no-emitter keys are acceptance keys without a gate id.  No number appears here: the backend owns the check frames, the steps and
the rig sizes.
"""

# f16-keys begin
KEYS = {
    "particles-pool": {"gate": "PAR-1", "kind": "script", "owner": "31b", "threshold": "par1", "controls": ["order", "seed", "drop"], "scene": None, "gated": True, "script": "tools/f16_particle_check.sh", "rig": "pool"},
    "particles-pool@overflow": {"gate": "PAR-1", "kind": "script", "owner": "31b", "threshold": "par1", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_check.sh", "rig": "overflow"},
    "particles-pool@apple9": {"gate": "PAR-1", "kind": "script", "owner": "31b", "threshold": "par1", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_check.sh", "rig": "apple9"},
    "particles-pool@rt": {"gate": "PAR-1", "kind": "script", "owner": "31b", "threshold": "par1", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_check.sh", "rig": "rt"},
    "particles-pool@async": {"gate": "PAR-1", "kind": "script", "owner": "31b", "threshold": "par1", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_check.sh", "rig": "async"},
    "particles-pool@transients": {"gate": "PAR-1", "kind": "script", "owner": "31b", "threshold": "par1", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_check.sh", "rig": "transients"},
    "particles-pool-late": {"gate": None, "kind": "script", "owner": "31b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_check.sh", "rig": "late"},
    "particles-pool-pause": {"gate": None, "kind": "script", "owner": "31b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_check.sh", "rig": "pause"},
    "particles-check@no-emitter": {"gate": None, "kind": "script", "owner": "31b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_check.sh", "rig": "no-emitter"},
}
# f16-keys end

ACTIVATES = [*KEYS, "pending:PAR-1:31b"]
