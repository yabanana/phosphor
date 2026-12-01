"""F16 ticket 17 (runner side, brief 17b): the FOG-1 / FOG-2 keys over the fog-pane rigs of ticket 04's bench
(`TransparencyValidation::fogScenarios()`), the CSM froxel-source rerun of FOG-1 and the report-only fog-pane-400 capture set.

Kinds (evaluated over the captures of the key's needs, which sit next to the key's folder):
  fog1           FOG-1: the fogged blended pane against the closed form of decision 05 read from the engine's own froxel buffers
  fog2           FOG-2: the same pane against the analytic homogeneous medium of the oracle
  fog-ap-report  the aerial-perspective term the blended row omits, reported on the far pane (report only, never asserted)
(F16 ticket 17 (red stub): the evaluators return a failing result until the green commit of brief 17b.)
"""

FOG_EXTRA = ["--rt", "on", "--shadows", "rt", "--lighting", "brute", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"]
FOG_CSM_EXTRA = ["--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"]
FOG_FOLDER = ["--volume-oracle", "oracle", "--export-fog", "fog"]
FOG_ORACLE = "oracle/frame-000127-view-0.json"
AP_EXTRA_12 = ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "off", "--clouds", "off", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127"]
AP_EXTRA_7 = ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "7", "--fog", "off", "--clouds", "off", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127"]

# f16-keys begin
KEYS = {
    "fog-pane@fog": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane", "gated": False, "extra": ["--rt", "on", "--shadows", "rt", "--lighting", "brute", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"], "folder_extra": ["--volume-oracle", "oracle", "--export-fog", "fog"]},
    "fog-pane-bg@fog": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-bg", "gated": False, "extra": ["--rt", "on", "--shadows", "rt", "--lighting", "brute", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"], "folder_extra": ["--volume-oracle", "oracle", "--export-fog", "fog"]},
    "fog-pane-black@fog": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-black", "gated": False, "extra": ["--rt", "on", "--shadows", "rt", "--lighting", "brute", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"], "folder_extra": ["--volume-oracle", "oracle", "--export-fog", "fog"]},
    "fog-pane@fog@fog-opaque-depth": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane", "gated": False, "extra": ["--rt", "on", "--shadows", "rt", "--lighting", "brute", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--debug-transparency-corrupt", "fog-opaque-depth"], "folder_extra": ["--volume-oracle", "oracle", "--export-fog", "fog"]},
    "fog-pane": {"gate": "FOG-1", "kind": "fog1", "owner": "17", "threshold": "fog1", "controls": ["fog-opaque-depth"], "scene": "fog-pane", "gated": True, "own_capture": False, "needs": ["fog-pane@fog", "fog-pane-bg@fog", "fog-pane-black@fog", "fog-pane@fog@fog-opaque-depth"]},
    "fog-pane@fog2": {"gate": "FOG-2", "kind": "fog2", "owner": "17", "threshold": "fog2", "controls": ["extinction-doubled"], "scene": "fog-pane", "gated": True, "own_capture": False, "needs": ["fog-pane@fog", "fog-pane-bg@fog"]},
    "fog-pane@csm-fog": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane", "gated": False, "extra": ["--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"], "folder_extra": ["--volume-oracle", "oracle", "--export-fog", "fog"]},
    "fog-pane-bg@csm-fog": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-bg", "gated": False, "extra": ["--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"], "folder_extra": ["--volume-oracle", "oracle", "--export-fog", "fog"]},
    "fog-pane-black@csm-fog": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-black", "gated": False, "extra": ["--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1"], "folder_extra": ["--volume-oracle", "oracle", "--export-fog", "fog"]},
    "fog-pane@csm-fog@fog-opaque-depth": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane", "gated": False, "extra": ["--rt", "off", "--shadows", "csm", "--lighting", "legacy", "--gi", "off", "--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "on", "--clouds", "off", "--fog-homogeneous", "--debug-lighting", "1", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--debug-transparency-corrupt", "fog-opaque-depth"], "folder_extra": ["--volume-oracle", "oracle", "--export-fog", "fog"]},
    "fog-pane-csm": {"gate": "FOG-1", "kind": "fog1", "owner": "17", "threshold": "fog1", "controls": ["fog-opaque-depth"], "scene": "fog-pane", "gated": True, "own_capture": False, "needs": ["fog-pane@csm-fog", "fog-pane-bg@csm-fog", "fog-pane-black@csm-fog", "fog-pane@csm-fog@fog-opaque-depth"]},
    "fog-pane-400@h12": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-400", "gated": False, "extra": ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "off", "--clouds", "off", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127"]},
    "fog-pane-400/opaque=1@h12": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-400/opaque=1", "gated": False, "extra": ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "12", "--fog", "off", "--clouds", "off", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127"]},
    "fog-pane-400@h7": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-400", "gated": False, "extra": ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "7", "--fog", "off", "--clouds", "off", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127"]},
    "fog-pane-400/opaque=1@h7": {"gate": None, "kind": "support", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-400/opaque=1", "gated": False, "extra": ["--atmosphere", "on", "--atmo-freeze-clock", "--start-hour", "7", "--fog", "off", "--clouds", "off", "--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127"]},
    "fog-pane-400": {"gate": None, "kind": "fog-ap-report", "owner": "17", "threshold": None, "controls": [], "scene": "fog-pane-400", "gated": False, "own_capture": False, "needs": ["fog-pane-400@h12", "fog-pane-400/opaque=1@h12", "fog-pane-400@h7", "fog-pane-400/opaque=1@h7"]},
}
# f16-keys end

ACTIVATES = ["fog-pane", "fog-pane@fog2", "fog-pane-csm", "fog-pane-400", "pending:FOG-1:17", "pending:FOG-2:17"]


def fog1(context, name, spec, folder):
    return {"pass": False, "reason": "F16 ticket 17 (red stub)", "controls": {}}


def fog2(context, name, spec, folder):
    return {"pass": False, "reason": "F16 ticket 17 (red stub)", "controls": {}}


def fog_ap_report(context, name, spec, folder):
    return {"pass": False, "reason": "F16 ticket 17 (red stub)"}


KINDS = {"fog1": fog1, "fog2": fog2, "fog-ap-report": fog_ap_report}
