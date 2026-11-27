"""F16 ticket 18a (runner side, brief 18a1): the SHD-1 and SHD-3 keys and the acceptance keys of the ray and light-list rules of blended
instances, all `script` keys of tools/f16_blend_ray_check.sh (backend tools/f16_blend_ray.py; the rig and its controls are the backend's table).

SHD-1 is judged on the capture of tools/f15_check.py's key `coverage-shadow-panes-sun@rt` by f15's own evaluator, natively
(`shd1-coverage@rt`) and under forced Apple9 (`shd1-coverage@rt-apple9`, the ticket's path-matrix row).  SHD-3 is the ghost identity of the
three lighting modes (`shd3-ghost@A|B|C`).  Every key has `"scene": None` (no capture of the runner's own).  `opaque_alpha_tests` is
published in the summaries of `coverage-rt-checks` and `blend-ghost-rt-checks@A`, never asserted.  No number appears here: thresholds come
from tools/f16_thresholds.json inside the backend.
"""

# f16-keys begin
KEYS = {
    "shd1-coverage@rt": {"gate": "SHD-1", "kind": "script", "scene": None, "owner": "18a", "threshold": "shd1", "controls": ["caster-opaque"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "coverage-rt"},
    "shd1-coverage@rt-apple9": {"gate": None, "kind": "script", "scene": None, "owner": "18a", "threshold": None, "controls": ["caster-opaque"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "coverage-rt-apple9"},
    "shd3-ghost@A": {"gate": "SHD-3", "kind": "script", "scene": None, "owner": "18a", "threshold": "shd3", "controls": ["tlas-opaque"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "ghost-A"},
    "shd3-ghost@B": {"gate": "SHD-3", "kind": "script", "scene": None, "owner": "18a", "threshold": "shd3", "controls": ["tlas-opaque"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "ghost-B"},
    "shd3-ghost@C": {"gate": "SHD-3", "kind": "script", "scene": None, "owner": "18a", "threshold": "shd3", "controls": ["tlas-opaque"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "ghost-C"},
    "blend-ghost-overflow@A": {"gate": None, "kind": "script", "scene": None, "owner": "18a", "threshold": None, "controls": ["tlas-opaque"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "ghost-A-overflow"},
    "blend-ghost-apple9@A": {"gate": None, "kind": "script", "scene": None, "owner": "18a", "threshold": None, "controls": ["tlas-opaque"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "ghost-A-apple9"},
    "blend-ghost-async@A": {"gate": None, "kind": "script", "scene": None, "owner": "18a", "threshold": None, "controls": ["tlas-opaque"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "ghost-A-async"},
    "blend-ghost-transients@A": {"gate": None, "kind": "script", "scene": None, "owner": "18a", "threshold": None, "controls": ["tlas-opaque"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "ghost-A-transients"},
    "blend-ghost-lights@A": {"gate": None, "kind": "script", "scene": None, "owner": "18a", "threshold": None, "controls": ["transparency-off"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "ghost-lights"},
    "blend-ghost-rt-checks@A": {"gate": None, "kind": "script", "scene": None, "owner": "18a", "threshold": None, "controls": [], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "ghost-checks"},
    "coverage-rt-checks": {"gate": None, "kind": "script", "scene": None, "owner": "18a", "threshold": None, "controls": ["rt-corrupt-transform", "rt-corrupt-mask", "rt-corrupt-blas"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "coverage-checks"},
    "coverage-opaque-twin": {"gate": None, "kind": "script", "scene": None, "owner": "18a", "threshold": None, "controls": ["shadows-off"], "gated": True, "script": "tools/f16_blend_ray_check.sh", "rig": "coverage-twin"},
}
# f16-keys end

ACTIVATES = list(KEYS) + ["pending:SHD-1:18a", "pending:SHD-3:18a"]
