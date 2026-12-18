"""F16 ticket 35a (runner side, brief 35a1): activates the PAR-5 placeholder pending:PAR-5:35a of tools/f16_keys/04.py (owner 35a) and adds
the keys of ticket 35a's gates, path matrix and acceptance, all on tools/f16_particle_light_check.sh (numpy, through uv):
  particles-lit-sun              PAR-5 on the sun fixture: (a) the lit records against the model, (b) the composite; control lit-forced-unlit
  particles-lit-gi               PAR-5 in the open DDGI furnace (a) and (b), the furnace pre-check reported; control lit-forced-unlit
  particles-lit-sun@overflow     the lit dump (and pool / order dumps) of the forced-overflow run byte-identical to the meshlet run's
  particles-lit-sun@apple9       PAR-5 (a) and (b) under --force-family apple9 against the model (N2: no comparison with the native run);
                                 control lit-forced-unlit (F16 closure attempt 7)
  particles-lit-gi@apple9        the same in the furnace, control lit-forced-unlit
  particles-lit-sun@rt-off       PAR-5 (a) and (b) against the declared V = 1 model (--rt off --shadows csm --lighting legacy)
  particles-lit-sun@atmosphere   PAR-5 (a) and (b) with the sun irradiance and the environment read from the dump (--atmosphere on)
  particles-lit-sun@clouds       --atmosphere on --clouds on: a clean run, finite lit records, the image published (not judged)
  particles-lit-sun-late         run-time activation: activation lines, held frames, the CLI's pool by step index, the first lit dump equal
                                 to the model, gpu_allocations == 0
  particles-lit-sun-late@async-compile
                                 (closure round, coverage gap D9) the late run without --pipeline-sync: the lit kernels compile in the background
                                 and the lit pass is held (particles.deferred_frames_total >= 1), the first lit frame equal to the model; control
                                 pipeline-sync (the flag kept: no held frame) must fail
  particles-lit-sun@async        0 px (8 bit) and byte-identical lit dump against the plain run (--debug-async-compute)
  particles-lit-sun@transients   the same with --debug-graph-transients
No number here: the threshold is par5 of tools/f16_thresholds.json; frames, tokens and model constants live in the backend.
"""

# f16-keys begin
KEYS = {
    "particles-lit-sun": {"gate": "PAR-5", "kind": "script", "owner": "35a", "threshold": "par5", "controls": ["lit-forced-unlit"], "scene": None, "gated": True, "script": "tools/f16_particle_light_check.sh", "rig": "sun"},
    "particles-lit-gi": {"gate": "PAR-5", "kind": "script", "owner": "35a", "threshold": "par5", "controls": ["lit-forced-unlit"], "scene": None, "gated": True, "script": "tools/f16_particle_light_check.sh", "rig": "gi"},
    "particles-lit-sun@overflow": {"gate": None, "kind": "script", "owner": "35a", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_light_check.sh", "rig": "sun-overflow"},
    "particles-lit-sun@apple9": {"gate": "PAR-5", "kind": "script", "owner": "35a", "threshold": "par5", "controls": ["lit-forced-unlit"], "scene": None, "gated": True, "script": "tools/f16_particle_light_check.sh", "rig": "sun-apple9"},
    "particles-lit-gi@apple9": {"gate": "PAR-5", "kind": "script", "owner": "35a", "threshold": "par5", "controls": ["lit-forced-unlit"], "scene": None, "gated": True, "script": "tools/f16_particle_light_check.sh", "rig": "gi-apple9"},
    "particles-lit-sun@rt-off": {"gate": "PAR-5", "kind": "script", "owner": "35a", "threshold": "par5", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_light_check.sh", "rig": "sun-rt-off"},
    "particles-lit-sun@atmosphere": {"gate": "PAR-5", "kind": "script", "owner": "35a", "threshold": "par5", "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_light_check.sh", "rig": "sun-atmosphere"},
    "particles-lit-sun@clouds": {"gate": None, "kind": "script", "owner": "35a", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_light_check.sh", "rig": "sun-clouds"},
    "particles-lit-sun-late": {"gate": None, "kind": "script", "owner": "35a", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_light_check.sh", "rig": "sun-late"},
    "particles-lit-sun-late@async-compile": {"gate": None, "kind": "script", "owner": "35a", "threshold": None, "controls": ["pipeline-sync"], "scene": None, "gated": True, "script": "tools/f16_particle_light_check.sh", "rig": "sun-late-async", "async": True, "async_why": "rig sun-late-async omits --pipeline-sync: it asserts the held lit frame (deferred_frames_total >= 1) with the lit kernels compiled asynchronously"},
    "particles-lit-sun@async": {"gate": None, "kind": "script", "owner": "35a", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_light_check.sh", "rig": "sun-async"},
    "particles-lit-sun@transients": {"gate": None, "kind": "script", "owner": "35a", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_particle_light_check.sh", "rig": "sun-transients"},
}
# f16-keys end

ACTIVATES = ["pending:PAR-5:35a", *KEYS]
