"""F16 ticket 33a (runner side, brief 33a1): the PAR-4 and PAR-4b keys, PENDING until ticket 33b draws particles.

Three `script` keys on tools/f16_particle_image_check.sh (numpy, through uv): particles-image-sparse and
particles-image-dense (PAR-4: the linear capture against tools/f16_particles_reference.py rendered from the run's own
pool / order dump, snapshot and `--particles off` background; control pool-order) and particles-budget@count (PAR-4b:
particles.drawn_last against the reference count of the run's dump; control skip-group).  Their owner is ticket 33b,
which owns the placeholders pending:PAR-4:33b and pending:PAR-4b:33b of tools/f16_keys/04.py: a module may only activate
keys whose owner is its file stem, so 33b's module activates these three keys and retires both placeholders.  Until then
the runner reports them pending (red) and starts no backend for them.  No number here: the thresholds are par4 / par4b
of tools/f16_thresholds.json.
"""

# f16-keys begin
KEYS = {
    "particles-image-sparse": {"gate": "PAR-4", "kind": "script", "owner": "33b", "threshold": "par4", "controls": ["pool-order"], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "sparse"},
    "particles-image-dense": {"gate": "PAR-4", "kind": "script", "owner": "33b", "threshold": "par4", "controls": ["pool-order"], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "dense"},
    "particles-budget@count": {"gate": "PAR-4b", "kind": "script", "owner": "33b", "threshold": "par4b", "controls": ["skip-group"], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "budget-count"},
}
# f16-keys end

ACTIVATES = []
