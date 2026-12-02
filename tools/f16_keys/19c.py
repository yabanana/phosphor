"""F16 ticket 19 (runner side, brief 19c): the lit OVF-1 reruns of ticket 19 (R5) on the rigs of 15b (`lit-shadow-half@csm`), 16
(`gi-room-half@gi`, the ticket's `gi-room/alpha=0.5`) and 17 (`fog-pane@fog`), each with its ticket's flag set.  Retires
`pending:OVF-1:19c` of tools/f16_keys/19.py.

Every rerun is a key of 19's `ovf-lit` kind (tools/f16_keys/19.py `ovf_lit`; this module registers no kind): in a `--variant overflow`
run, the forced-overflow capture of the rig against the rig's meshlet capture of a run without the variant into the same --out (mean
|difference| <= ovf1.lit_mean_abs over the frame and over each blended-object ROI); the control `overflow-opaque` (the rig's flags plus
`--debug-transparency-corrupt overflow-opaque`) must exceed the bound on a ROI; the background's own frame mean is reported.  The needs
are, in order, the rig (its owner's key), the control and the background: 15b's and 16's rigs take `/bg=1`
(src/testbench/transparency_validation.cpp, the lit-shadow and gi-room parse); the fog rigs take no field, so the fog background is 17's
`fog-pane-bg@fog` (the ticket's `fog-pane-bg`, brief 19c R3).
The flag sets are copies of CSM_EXTRA (tools/f16_keys/15b.py), GI_EXTRA (tools/f16_keys/16.py), FOG_EXTRA and FOG_FOLDER
(tools/f16_keys/17.py); tools/test_f16_keys_19c.py compares them with their sources.  `fog-pane` keeps `--debug-lighting 1` (the launcher
requires it with `--fog-homogeneous`, src/core/launch_options.cpp:1355-1356); 16's set has none (brief 19c R5).
Module level imports nothing; no number appears in KEYS.  The module is named after the placeholder's owner: the runner lets a module
activate only keys whose owner is its stem.
"""

CSM_EXTRA = ["--rt", "off", "--shadows", "csm", "--shadow-map-size", "8192", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]
GI_EXTRA = ["--rt", "on", "--lighting", "clustered", "--gi", "ddgi", "--gi-grid", "16x8x16", "--gi-rays", "64", "--frames", "256", "--capture-linear-frame", "255", "--export-reference-frame", "255", "--lighting-seed", "1", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]
FOG_EXTRA = ["--rt", "on", "--shadows", "rt", "--lighting", "brute", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"]
FOG_FOLDER = ["--volume-oracle", "oracle", "--export-fog", "fog"]
OVERFLOW_OPAQUE = ["--debug-transparency-corrupt", "overflow-opaque"]  # 13a's control (src/core/launch_options_f16.cpp:101)

# f16-keys begin
KEYS = {
    # --- OVF-1, lit rigs of 15b, 16 and 17 (19's ovf-lit kind): needs = [the rig, its overflow-opaque control, its background] ---------
    "lit-shadow-half@csm@ovf": {"gate": "OVF-1", "kind": "ovf-lit", "owner": "19c", "threshold": "ovf1", "controls": ["overflow-opaque"], "scene": "lit-shadow-half", "gated": True, "own_capture": False, "needs": ["lit-shadow-half@csm", "lit-shadow-half@csm@overflow-opaque", "lit-shadow-half/bg=1@csm"]},
    "lit-shadow-half@csm@overflow-opaque": {"gate": None, "kind": "support", "owner": "19c", "threshold": None, "controls": [], "scene": "lit-shadow-half", "gated": False, "extra": CSM_EXTRA + OVERFLOW_OPAQUE},
    "lit-shadow-half/bg=1@csm": {"gate": None, "kind": "support", "owner": "19c", "threshold": None, "controls": [], "scene": "lit-shadow-half/bg=1", "gated": False, "extra": CSM_EXTRA},
    "gi-room-half@gi@ovf": {"gate": "OVF-1", "kind": "ovf-lit", "owner": "19c", "threshold": "ovf1", "controls": ["overflow-opaque"], "scene": "gi-room-half", "gated": True, "own_capture": False, "needs": ["gi-room-half@gi", "gi-room-half@gi@overflow-opaque", "gi-room-half/bg=1@gi"]},
    "gi-room-half@gi@overflow-opaque": {"gate": None, "kind": "support", "owner": "19c", "threshold": None, "controls": [], "scene": "gi-room-half", "gated": False, "extra": GI_EXTRA + OVERFLOW_OPAQUE},
    "gi-room-half/bg=1@gi": {"gate": None, "kind": "support", "owner": "19c", "threshold": None, "controls": [], "scene": "gi-room-half/bg=1", "gated": False, "extra": GI_EXTRA},
    "fog-pane@fog@ovf": {"gate": "OVF-1", "kind": "ovf-lit", "owner": "19c", "threshold": "ovf1", "controls": ["overflow-opaque"], "scene": "fog-pane", "gated": True, "own_capture": False, "needs": ["fog-pane@fog", "fog-pane@fog@overflow-opaque", "fog-pane-bg@fog"]},
    "fog-pane@fog@overflow-opaque": {"gate": None, "kind": "support", "owner": "19c", "threshold": None, "controls": [], "scene": "fog-pane", "gated": False, "extra": FOG_EXTRA + OVERFLOW_OPAQUE, "folder_extra": FOG_FOLDER},
}
# f16-keys end

ACTIVATES = ["pending:OVF-1:19c", "lit-shadow-half@csm@ovf", "gi-room-half@gi@ovf", "fog-pane@fog@ovf"]
