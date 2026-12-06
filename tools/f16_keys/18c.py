"""F16 closure round (attempt 7), ticket 18b's coverage gap of battery decision D12: the CSM froxel source with a ghost pane.

`blend-ghost@csm` (tools/f16_keys/18b.py) runs the blend-ghost CSM set with F14 OFF, because inside the ghost room the F14 clock sun lies behind the
back wall and never reaches the froxels the pane could shadow; the ticket's row "fog / atmosphere / clouds: blend-ghost CSM set (CSM froxel source)"
was therefore not exercised.  This key runs the same acceptance on the open scenes `blend-ghost-open` / `blend-ghost-open-none` (the ghost rig
without the room: src/testbench/transmissive_shadow_validation.cpp) with F14 ON (`--atmosphere on --atmo-freeze-clock --fog on --clouds off`,
`--rt off --shadows csm`): the invisible pane (base alpha 0) must leave the froxel fog and everything else 0 ULP against the pane-free scene, and the
control `caster-opaque` (the pane back in the CSM depth maps the froxel fog reads, shaders/fog.metal:11-17) must change more than 1 % of the pixels,
which proves the rig can see a pane through the froxel fog.  A script key of the backend of tools/f16_blend_ray_check.sh (rig `ghost-csm-fog`).
No number appears here.
"""

# f16-keys begin
KEYS = {
    "blend-ghost@csm-fog": {"gate": None, "kind": "script", "scene": None, "owner": "18c", "threshold": None, "controls": ["caster-opaque"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "ghost-csm-fog"},
}
# f16-keys end

ACTIVATES = list(KEYS)
