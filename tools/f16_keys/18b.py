"""F16 ticket 18b (runner side, brief 18b1): the SHD-2 keys and the acceptance keys of the CSM rules of blended casters, all `script` keys of
tools/f16_blend_ray_check.sh (backend tools/f16_blend_ray.py; the rig and its controls are the backend's table).

SHD-2 is judged on the capture of tools/f15_check.py's key `coverage-shadow-panes-sun@csm` by f15's own evaluator, natively
(`shd2-coverage@csm`) and with the static cache (`shd2-coverage@csm-cache`, both gate SHD-2 as the ticket's gate text says); forced Apple9,
async-compute and graph-transients are the ticket's path-matrix rows; `blend-ghost@csm` is the ticket's acceptance, 0 ULP against
`blend-ghost-none` with the `caster-opaque` control (brief 18b R7), in the CSM set with F14 off (battery attempt 4 decision D12: the F14
clock sun never reaches the room, so the control was 0 ULP).  Every key has `"scene": None`.  No number appears here.
"""

# f16-keys begin
KEYS = {
    "shd2-coverage@csm": {"gate": "SHD-2", "kind": "script", "scene": None, "owner": "18b", "threshold": "shd2", "controls": ["caster-opaque"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "coverage-csm"},
    "shd2-coverage@csm-cache": {"gate": "SHD-2", "kind": "script", "scene": None, "owner": "18b", "threshold": "shd2", "controls": ["caster-opaque"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "coverage-csm-cache"},
    "shd2-coverage@csm-apple9": {"gate": None, "kind": "script", "scene": None, "owner": "18b", "threshold": None, "controls": ["caster-opaque"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "coverage-csm-apple9"},
    "coverage-csm-async": {"gate": None, "kind": "script", "scene": None, "owner": "18b", "threshold": None, "controls": ["caster-opaque"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "coverage-csm-async"},
    "coverage-csm-transients": {"gate": None, "kind": "script", "scene": None, "owner": "18b", "threshold": None, "controls": ["caster-opaque"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "coverage-csm-transients"},
    "blend-ghost@csm": {"gate": None, "kind": "script", "scene": None, "owner": "18b", "threshold": None, "controls": ["caster-opaque"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "ghost-csm"},
}
# f16-keys end

ACTIVATES = list(KEYS) + ["pending:SHD-2:18b"]
