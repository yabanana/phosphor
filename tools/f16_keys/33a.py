"""F16 ticket 33a (runner side, brief 33a1): the PAR-4 and PAR-4b keys.

Three `script` keys on tools/f16_particle_image_check.sh (numpy, through uv): particles-image-sparse and
particles-image-dense (PAR-4: the linear capture against tools/f16_particles_reference.py rendered from the run's own
pool / order dump, snapshot and `--particles off` background; control pool-order) and particles-budget@count (PAR-4b:
particles.drawn_last against the reference count of the run's dump; control skip-group).  No number here: the thresholds are par4 / par4b
of tools/f16_thresholds.json.
"""

# f16-keys begin
KEYS = {
    "particles-image-sparse": {"gate": "PAR-4", "kind": "script", "threshold": "par4", "controls": ["pool-order"], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "sparse"},
    "particles-image-dense": {"gate": "PAR-4", "kind": "script", "threshold": "par4", "controls": ["pool-order"], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "dense"},
    "particles-budget@count": {"gate": "PAR-4b", "kind": "script", "threshold": "par4b", "controls": ["skip-group"], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "budget-count"},
}
# f16-keys end
