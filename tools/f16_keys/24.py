"""F16 ticket 24 (brief 24b1): the runner keys of the transmission routing to the raster draw path (registry schema: tools/f16_keys/04.py).

Eleven `script` keys, one per rig of the ticket's path matrix: `route-pair` (the routed glass against its unrouted-lobe twin), the
forced-overflow, Apple9, mirrored, async-compute and graph-transient variants, `route-background@overflow` (the route backdrop alone),
`route-glass@overflow-drawn`, `route-mixed`, `route-glass@rt` and `route-support`.  The backend is tools/f16_route_check.sh (stdlib
Python tools/f16_route_check.py): it runs the renderer on the `route-glass` / `route-twin-blend` / `route-mixed` fixtures of brief 24 and
judges byte-identical image pairs, the report counts, the `LIGHTING` lines, the probe lines and the materials JSON.  The key `route-pair`
carries the control `route-off` (`--debug-transmission-route off`: the glass is F15 glass in the visibility buffer, so the pair must
differ).  No number appears here: the backend owns the counts and the regions.

`route-glass@overflow-drawn` is evaluated only together with `route-background@overflow`: a failed background key means the
overflow-drawn result is not evaluated (13b1's rule: localise and report).

RB3 (14a R29), case (a): these five keys are report-only on a tree with ticket 14a (the lit fragment shades the glass and the twin
differently); they are judged on the `f16-battery/pre-14a` build at the final battery.  The five are `route-pair`, `route-pair@overflow`,
`route-pair@apple9`, `route-pair@mirror` and `route-glass@overflow-drawn`; the six others hold on any build with ticket 24.
"""

# f16-keys begin
KEYS = {
    # RB3 (14a R29): the entries with gated False are report-only on this tree; judged on the f16-battery/pre-14a build at the final battery
    "route-pair": {"gate": None, "kind": "script", "owner": "24", "threshold": None, "controls": ["route-off"], "scene": None, "gated": False, "script": "tools/f16_route_check.sh", "rig": "meshlet"},
    "route-pair@overflow": {"gate": None, "kind": "script", "owner": "24", "threshold": None, "controls": [], "scene": None, "gated": False, "script": "tools/f16_route_check.sh", "rig": "overflow"},
    "route-background@overflow": {"gate": None, "kind": "script", "owner": "24", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_route_check.sh", "rig": "overflow-background"},
    "route-glass@overflow-drawn": {"gate": None, "kind": "script", "owner": "24", "threshold": None, "controls": [], "scene": None, "gated": False, "script": "tools/f16_route_check.sh", "rig": "overflow-drawn"},
    "route-pair@apple9": {"gate": None, "kind": "script", "owner": "24", "threshold": None, "controls": [], "scene": None, "gated": False, "script": "tools/f16_route_check.sh", "rig": "apple9"},
    "route-pair@mirror": {"gate": None, "kind": "script", "owner": "24", "threshold": None, "controls": [], "scene": None, "gated": False, "script": "tools/f16_route_check.sh", "rig": "mirror"},
    "route-glass@async": {"gate": None, "kind": "script", "owner": "24", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_route_check.sh", "rig": "async"},
    "route-glass@transients": {"gate": None, "kind": "script", "owner": "24", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_route_check.sh", "rig": "transients"},
    "route-mixed": {"gate": None, "kind": "script", "owner": "24", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_route_check.sh", "rig": "mixed"},
    "route-glass@rt": {"gate": None, "kind": "script", "owner": "24", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_route_check.sh", "rig": "rt"},
    "route-support": {"gate": None, "kind": "script", "owner": "24", "threshold": None, "controls": [], "scene": None, "gated": True, "script": "tools/f16_route_check.sh", "rig": "support"},
}
# f16-keys end

ACTIVATES = list(KEYS)
