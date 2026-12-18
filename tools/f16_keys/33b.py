"""F16 ticket 33b (runner side, brief 33b1): activates the PAR-4 / PAR-4b keys of tools/f16_keys/33a.py and retires the placeholders
pending:PAR-4:33b and pending:PAR-4b:33b of tools/f16_keys/04.py (owner 33b: a module may only activate keys of its file stem), and adds
the keys of ticket 33b's path matrix and acceptance, all on tools/f16_particle_image_check.sh (numpy, through uv):
  particles-cap@count                PAR-4b on the cap rig (oit-partial-render/particles=1): drawn_last == the reference count; skip-group
  particles-cap@surfaces             acceptance: ticket 12's suffix rule under the static reservation (the backend's typed counts)
  particles-cap@overflow             the cap counts and drawn_last with --debug-meshlets 1 --debug-meshlets-corrupt count (exit 1 by design)
  particles-budget/n=1048576@count   acceptance: drawn_last == the reference count with 1 048 576 particles (the 2D grid)
  particles-budget@repeat            partial render: two plain captures of the budget count command (no check), byte-identical (and the n=1048576 twin)
  particles-image-sparse@overflow    PAR-4 on the forced-overflow run against its own background; dumps byte-identical to the plain run
  particles-image-sparse@apple9      PAR-4 under --force-family apple9; 0 px (8 bit) against the plain capture
  particles-image-sparse@rt / @async / @transients   0 px (8 bit) against the plain capture
  particles-image-dense@sort-off     declared: PAR-4's metric with --particle-sort off (reported, not gated)
  particles-image-late               the late activation: deferred frames, the CLI's pool at the run's step, PAR-4 on its own dump
The @temporal reactive item is ticket 20a's (it needs 20a's composite rule).  No number here: thresholds are par4 / par4b of
tools/f16_thresholds.json; the counts and frames live in the backend.
"""

# f16-keys begin
KEYS = {
    "particles-cap@count": {"gate": "PAR-4b", "kind": "script", "owner": "33b", "threshold": "par4b", "controls": ["skip-group"], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "cap-count"},
    "particles-cap@surfaces": {"gate": None, "kind": "script", "owner": "33b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "cap-surfaces"},
    "particles-cap@overflow": {"gate": None, "kind": "script", "owner": "33b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "cap-overflow"},
    "particles-budget/n=1048576@count": {"gate": None, "kind": "script", "owner": "33b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "budget-big-count"},
    "particles-budget@repeat": {"gate": None, "kind": "script", "owner": "33b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "budget-repeat"},
    "particles-budget/n=1048576@repeat": {"gate": None, "kind": "script", "owner": "33b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "budget-big-repeat"},
    "particles-image-sparse@overflow": {"gate": None, "kind": "script", "owner": "33b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "sparse-overflow"},
    "particles-image-sparse@apple9": {"gate": None, "kind": "script", "owner": "33b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "sparse-apple9"},
    "particles-image-sparse@rt": {"gate": None, "kind": "script", "owner": "33b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "sparse-rt"},
    "particles-image-sparse@async": {"gate": None, "kind": "script", "owner": "33b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "sparse-async"},
    "particles-image-sparse@transients": {"gate": None, "kind": "script", "owner": "33b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "sparse-transients"},
    "particles-image-dense@sort-off": {"gate": None, "kind": "script", "owner": "33b", "threshold": None, "controls": [], "scene": None, "gated": False, "script": "tools/f16_particle_image_check.sh", "rig": "dense-sort-off"},
    "particles-image-late": {"gate": None, "kind": "script", "owner": "33b", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_image_check.sh", "rig": "late", "async": True, "async_why": "the late run is ticket 33b's only run without --pipeline-sync: it asserts the run-time readiness of the image emitter's pipelines"},
}
# f16-keys end

ACTIVATES = ["particles-image-sparse", "particles-image-dense", "particles-budget@count", "pending:PAR-4:33b", "pending:PAR-4b:33b",
             *KEYS]
