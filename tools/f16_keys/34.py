"""F16 ticket 34 (brief 34b): the runner keys of the particle depth collision (registry schema: tools/f16_keys/04.py).

Fourteen `script` keys; the backend is tools/f16_particle_collision_check.sh (stdlib Python tools/f16_particle_collision_check.py), which
runs the renderer rig of the key (two runs for the byte-identity rows) and, for the PAR-3 rigs, `particle_resim_cli --plane-collider 0
--dump-steps`, the declared scheme against the analytic plane.  Nine keys carry gate PAR-3 (threshold `par3`): `particles-bounce` and
`particles-bounce-lit` with the negative control `restitution-1` (the reference runs with restitution 1 and must miss the bound), and
the path matrix (forced overflow, forced Apple9, frustum culling, MetalFX temporal, mirrored floor, late emitter, late emitter without
`--pipeline-sync`).  Five acceptance keys carry no gate: the off-screen rig (control `onscreen`), fog / async compute / graph transients
(dumps byte-identical to the plain lit run) and `--transparency off` (no particle pass, no copy in the graph).  The resting-contact bound
(the contract's tolerance, read from src/renderer/gpu_types.h) is part of the `particles-bounce` evaluation; its negative control
`rest-strict` is a local patch of the engine that the orchestrator records, not a key.  ACTIVATES retires the placeholder
`pending:PAR-3:34` (owner 34 = this file's stem).  No number appears here: the backend owns the frames, the steps and the bounds.
"""

# f16-keys begin
KEYS = {
    "particles-bounce": {"gate": "PAR-3", "kind": "script", "owner": "34", "threshold": "par3", "controls": ["restitution-1"], "scene": None, "gated": True, "script": "tools/f16_particle_collision_check.sh", "rig": "bounce"},
    "particles-bounce-lit": {"gate": "PAR-3", "kind": "script", "owner": "34", "threshold": "par3", "controls": ["restitution-1"], "scene": None, "gated": True, "script": "tools/f16_particle_collision_check.sh", "rig": "lit"},
    "particles-bounce@overflow": {"gate": "PAR-3", "kind": "script", "owner": "34", "threshold": "par3", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_collision_check.sh", "rig": "overflow"},
    "particles-bounce@apple9": {"gate": "PAR-3", "kind": "script", "owner": "34", "threshold": "par3", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_collision_check.sh", "rig": "apple9"},
    "particles-bounce@frustum": {"gate": "PAR-3", "kind": "script", "owner": "34", "threshold": "par3", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_collision_check.sh", "rig": "frustum"},
    "particles-bounce@temporal": {"gate": "PAR-3", "kind": "script", "owner": "34", "threshold": "par3", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_collision_check.sh", "rig": "temporal"},
    "particles-bounce@mirrored": {"gate": "PAR-3", "kind": "script", "owner": "34", "threshold": "par3", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_collision_check.sh", "rig": "mirrored"},
    "particles-bounce-late": {"gate": "PAR-3", "kind": "script", "owner": "34", "threshold": "par3", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_collision_check.sh", "rig": "late"},
    "particles-bounce-late@async-compile": {"gate": "PAR-3", "kind": "script", "owner": "34", "threshold": "par3", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_collision_check.sh", "rig": "late-async", "async": True, "async_why": "rig late-async omits --pipeline-sync: it asserts the collision pool's run-time readiness with the pipelines compiled asynchronously"},
    "particles-bounce-offscreen": {"gate": None, "kind": "script", "owner": "34", "threshold": None, "controls": ["onscreen"], "scene": None, "gated": True, "script": "tools/f16_particle_collision_check.sh", "rig": "offscreen"},
    "particles-bounce-lit@fog": {"gate": None, "kind": "script", "owner": "34", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_collision_check.sh", "rig": "lit-fog"},
    "particles-bounce-lit@async": {"gate": None, "kind": "script", "owner": "34", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_collision_check.sh", "rig": "lit-async"},
    "particles-bounce-lit@transients": {"gate": None, "kind": "script", "owner": "34", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_collision_check.sh", "rig": "lit-transients"},
    "particles-bounce@transparency-off": {"gate": None, "kind": "script", "owner": "34", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_collision_check.sh", "rig": "transparency-off"},
}
# f16-keys end

ACTIVATES = [*KEYS, "pending:PAR-3:34"]
