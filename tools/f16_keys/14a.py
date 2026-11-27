"""F16 ticket 14a (runner side, brief 14a1): the LIT-1 key and the light-limit key of the lit blended surfaces, with the seven
lit rigs of ticket 04's bench (`TransparencyValidation::litScenarios()`).  STUB of the red commit: the evaluators fail.
"""

LIT_EXTRA = ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]

# f16-keys begin
KEYS = {
    "lit-grid-opaque": {"gate": None, "kind": "support", "owner": "14a", "threshold": None, "controls": [], "scene": "lit-grid-opaque", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-grid-alpha1": {"gate": None, "kind": "support", "owner": "14a", "threshold": None, "controls": [], "scene": "lit-grid-alpha1", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-grid-alpha1@sun": {"gate": None, "kind": "support", "owner": "14a", "threshold": None, "controls": [], "scene": "lit-grid-alpha1", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off", "--debug-transparency-corrupt", "sun"]},
    "lit-grid": {"gate": "LIT-1", "kind": "lit-pair", "owner": "14a", "threshold": "lit1", "controls": ["sun"], "scene": "lit-grid-alpha1", "gated": True, "own_capture": False, "needs": ["lit-grid-opaque", "lit-grid-alpha1", "lit-grid-alpha1@sun"]},
    "lit-limit-12": {"gate": None, "kind": "support", "owner": "14a", "threshold": None, "controls": [], "scene": "lit-limit-12", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-limit-8ref": {"gate": None, "kind": "support", "owner": "14a", "threshold": None, "controls": [], "scene": "lit-limit-8ref", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-limit-7ref": {"gate": None, "kind": "support", "owner": "14a", "threshold": None, "controls": [], "scene": "lit-limit-7ref", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
    "lit-limit": {"gate": None, "kind": "lit-limit", "owner": "14a", "threshold": None, "controls": ["7ref"], "scene": "lit-limit-12", "gated": True, "own_capture": False, "needs": ["lit-limit-12", "lit-limit-8ref", "lit-limit-7ref"]},
    "lit-grid-half": {"gate": None, "kind": "support", "owner": "14a", "threshold": None, "controls": [], "scene": "lit-grid-half", "gated": False, "extra": ["--frames", "128", "--capture-linear-frame", "127", "--export-reference-frame", "127", "--lighting-seed", "1", "--specular-ms", "on", "--atmosphere", "off", "--fog", "off", "--clouds", "off"]},
}
# f16-keys end

ACTIVATES = ["lit-grid", "lit-limit", "pending:LIT-1:14a"]


def lit_pair(context, name, spec, folder):
    return {"pass": False, "reason": "stub", "controls": {}}


def lit_limit(context, name, spec, folder):
    return {"pass": False, "reason": "stub", "controls": {}}


KINDS = {"lit-pair": lit_pair, "lit-limit": lit_limit}
