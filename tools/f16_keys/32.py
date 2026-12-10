"""F16 ticket 32 (runner side, brief 32b): the runner keys of the particle depth ordering (registry schema: tools/f16_keys/04.py).

Twelve `script` keys, one per rig of the ticket's path matrix and runtime activation, plus `--particle-sort off` and the default run
(no ordering until ticket 33b).  The backend is tools/f16_particle_order_check.sh (stdlib Python tools/f16_particle_order_check.py): it
runs ONE renderer process per rig (two for `particles-pool-orbit@rt` and `@overflow`, whose order lists must equal the plain orbit run's)
and judges the `PARTICLES` lines with their `sort` field, the report fields of ticket 03, the order dump and, for the two rigs without
ordering, the graph dump.  The built-in control `reference-front-to-back` is judged inside every Sorted check (the GPU list must differ
from the front-to-back reference whenever more than one slice is occupied); the control `no-clear` is the ticket's local patch on
`particles-pool-orbit@still` (the orchestrator's, recorded, not committed).  Ticket 32 owns no decision-12 gate, so no key carries a
gate id, and no number appears here: the backend owns the check frames and the counts.
"""

# f16-keys begin
KEYS = {
    "particles-pool-orbit": {"gate": None, "kind": "script", "owner": "32", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_order_check.sh", "rig": "orbit"},
    "particles-pool-orbit@still": {"gate": None, "kind": "script", "owner": "32", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_order_check.sh", "rig": "still"},
    "particles-pool-orbit@overflow": {"gate": None, "kind": "script", "owner": "32", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_order_check.sh", "rig": "overflow"},
    "particles-pool-orbit@apple9": {"gate": None, "kind": "script", "owner": "32", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_order_check.sh", "rig": "apple9"},
    "particles-pool-orbit@rt": {"gate": None, "kind": "script", "owner": "32", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_order_check.sh", "rig": "rt"},
    "particles-pool-orbit@async": {"gate": None, "kind": "script", "owner": "32", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_order_check.sh", "rig": "async"},
    "particles-pool-orbit@transients": {"gate": None, "kind": "script", "owner": "32", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_order_check.sh", "rig": "transients"},
    "particles-pool-late@sort": {"gate": None, "kind": "script", "owner": "32", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_order_check.sh", "rig": "late"},
    "particles-pool-late@sort-async-compile": {"gate": None, "kind": "script", "owner": "32", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_order_check.sh", "rig": "late-async", "async": True, "async_why": "rig late-async removes --pipeline-sync: it asserts the sorted pool from the first step with the pipelines compiled asynchronously"},
    "particles-budget@sort": {"gate": None, "kind": "script", "owner": "32", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_order_check.sh", "rig": "budget"},
    "particles-pool@sort-off": {"gate": None, "kind": "script", "owner": "32", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_order_check.sh", "rig": "sort-off"},
    "particles-pool@sort-default": {"gate": None, "kind": "script", "owner": "32", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_order_check.sh", "rig": "default"},
}
# f16-keys end

ACTIVATES = list(KEYS)
