r"""The cross rules of the parser as a finite model, decided exactly by backtracking over the options each rule reads.

usage: model.py facts.tsv TREE out_dir
A variable is one option: None (not written) or one word of its domain.  Every constant the rules compare with has a
value on each side in the domain, so the domain keeps every distinction a rule makes.  A rule is a predicate on the
variables; it reads them through \`v\`, which raises when a variable is not decided yet, and the solver then branches on
it.  The search is complete: no answer depends on a bound.  parity.cpp checks the model against the oracle build of the
parser (the same conditions, executed by the parser itself).
"""
import itertools, json, multiprocessing, pathlib, re, sys

facts = [l.split("\t") for l in pathlib.Path(sys.argv[1]).read_text().split("\n") if l]
tree = pathlib.Path(sys.argv[2]) / "src/options"
out = pathlib.Path(sys.argv[3])

rows = {f[1]: (f[2], int(f[3])) for f in facts if f[0] == "row"}   # name -> (value placeholder, needs)
signals = {f[1]: int(f[2]) for f in facts if f[0] == "signal"}

# one material scenario for every class the rules can tell apart
materials = {}
for f in facts:
    if f[0] != "material":
        continue
    name, family, env, toggle, grid = f[1], int(f[2]), f[3] == "1", f[4] == "1", f[5] == "1"
    family = family if family in (2, 3, 4) else 0                  # Chess, Transmission, Transparency, other
    materials.setdefault((family, env, toggle, grid), name)
facts_of = {name: key for key, name in materials.items()}

ON = ["on", "off"]
def words(name):
    return rows[name][0].split("|")

F = [""]                                                            # a flag: written
N = ["0", "2"]                                                      # a cadence: zero, positive
T = ["f", ""]                                                       # a text option accepts an empty word
P = ["f"]
D = {
    "--bench": ["1", "2", "4", "6"], "--frames": ["1", "23", "24", "30"], "--warmup": ["0"], "--fixed-timestep": F,
    "--switch-every": ["0", "5"], "--switch-sequence": ["1", "2", "6,1"],
    "--memory-stress": N, "--transient-test": F,
    "--capture": T, "--report": T, "--report-frames": T, "--frame-trace": T, "--dump-graph": T,
    "--harvest-pipelines": T, "--export-class-manifest": T, "--capture-sequence": T,
    "--no-gpu-timing": F, "--offscreen": F, "--pipeline-sync": F,
    "--debug-pipeline-delay": N, "--debug-pipeline-delay-scope": words("--debug-pipeline-delay-scope"),
    "--debug-motion-corrupt": F, "--debug-exposure-corrupt": F, "--debug-guide-corrupt": F, "--debug-history-corrupt": F,
    "--debug-visibility": F,
    "--debug-metalfx-worker-crash": N, "--debug-metalfx-worker-delay-ms": N,
    "--upscaler": ["native", "temporal"], "--metalfx-mode": ["isolated", "direct"],
    "--reference-scale": ["1", "2"], "--dynamic-resolution": F, "--resolution-script": ["0", "4"],
    "--temporal-views": ["1", "2"], "--settled-reference": ["16"], "--render-scale": ["1", "0.5"],
    "--debug-post-curves": F, "--debug-post-curves-corrupt": F, "--post": F, "--sharpen": ["0.5"],
    "--render-path": ["forward", "visibility"], "--geometry-path": ["indexed", "mesh"],
    "--debug-shader-log": F, "--debug-hot-reload": T, "--shader-dir": T,
    "--gpu-driven": ["off", "on"], "--hiz-path": ["compute", "sampler"], "--force-family": ["apple9"],
    "--material-binning": ON, "--tile-resolve": F, "--adaptive-shading": F, "--debug-adaptive-no-history": F,
    "--graph-scenario": ["0"], "--atmosphere": ON, "--fog": ON, "--clouds": ON,
    "--volume-oracle": P, "--debug-volume-corrupt": words("--debug-volume-corrupt"), "--fog-homogeneous": F,
    "--atmo-freeze-clock": F, "--cloud-full-rate": F, "--fog-history": ON, "--fog-height-fixture": ["0.5"],
    "--fog-density": ["0.5"], "--fog-height-falloff": ["0.5"], "--fog-far": ["100"], "--fog-local-samples": ["4"],
    "--fog-grid": ["8x8x8"],
    "--camera-climb": ["0", "1"], "--camera-pitch": ["0"], "--camera-yaw-rate": ["0", "5"], "--camera-aim-sun": ["3"],
    "--planet-camera-height": ["100"], "--cloud-march-steps": ["8"],
    "--capture-linear": P, "--capture-linear-sequence": P, "--capture-linear-signal": list(signals),
    "--capture-linear-accumulate": ["1", "8", "9"], "--capture-linear-frame": ["7", "120", "121", "1000"],
    "--export-reference": P, "--export-reference-frame": ["0", "120", "121", "1000"],
    "--debug-reflection-corrupt": words("--debug-reflection-corrupt"), "--debug-lighting": N,
    "--reflections": words("--reflections"), "--ao": words("--ao"), "--lighting-denoise": words("--lighting-denoise"),
    "--lighting-denoise-energy": ON, "--lighting": words("--lighting"), "--gi": words("--gi"),
    "--shadows": words("--shadows"), "--rt": ["off", "on"],
    "--atmo-scattering-scale": ["1", "2"], "--atmo-ozone-scale": ["1", "2"], "--atmo-mie-g": ["0.5"],
    "--atmo-ground-albedo": ["0.5"],
    "--reflection-probe": P, "--reflection-capture-probe": F, "--debug-probe-no-parallax": F, "--legacy-environment": F,
    "--material-scenario": list(materials.values()), "--reflection-scene": ["ao-temporal-wall", "mirror"],
    "--lighting-scene": [next(f[1] for f in facts if f[0] == "lighting")],
    "--ao-radius": ["2", "1"], "--corpus-rig": ["30,20"], "--scene": ["f.gltf", "procedural", ""],
    "--material-overrides": P, "--transmission-motion": F, "--material-toggle-every": ["0", "3"],
    "--gi-probe-anchor": ["1,2,3"], "--gi-spacing": ["2"], "--gi-grid": ["4x4x4"],
    "--debug-transmittance-map": ON, "--debug-receiver-own": ON, "--debug-csm-plane": ON,
    "--debug-transmittance-dedup": ON, "--debug-transmittance-inject": F,
    "--debug-gi-no-visibility": F, "--debug-gi-corrupt": words("--debug-gi-corrupt"),
    "--debug-rt-deform": F, "--debug-lighting-corrupt": words("--debug-lighting-corrupt"),
    "--contact-shadows": ["off", "on"], "--shadow-map-size": ["64", "100", "128", "1000", "8192", "16384"],
    "--lighting-candidates": ["0", "1", "8", "9"], "--lighting-spatial-samples": ["4", "5"], "--gi-rays": ["7", "8", "512", "513"],
    "--lighting-preset": ["full", "reduced"],
    "--debug-transmission-both-branches": F, "--debug-lobe-guide": N, "--debug-lobe-guide-corrupt": F,
    "--debug-lobe-guide-no-rog": F, "--debug-lobe-guide-delay": F, "--debug-lobe-guide-dump": P,
    "--rt-tlas-rebuild-every": ["0"], "--rt-probe": ["shadow"], "--debug-rt": N,
    "--debug-rt-corrupt": words("--debug-rt-corrupt"), "--debug-rt-proxy-transition": words("--debug-rt-proxy-transition"),
    "--rt-proxy": ["off", "manifest"], "--rt-proxy-manifest": P, "--debug-view": words("--debug-view"),
    "--scene-static-touch": F, "--scene-static-hierarchy": F, "--scene-burst-motion": F, "--scene-burst": ["0", "4"],
    "--scene-burst-count": ["1", "2"], "--scene-burst-every": ["0", "3"],
    "--debug-meshlets": N, "--debug-meshlets-corrupt": words("--debug-meshlets-corrupt"),
    "--debug-gpu-scene": N, "--debug-gpu-scene-corrupt": words("--debug-gpu-scene-corrupt"),
    "--transparency": ON, "--transmission": words("--transmission"), "--debug-transmission-route": ON,
    "--oit-debug": words("--oit-debug"), "--debug-oit-order": ["forward", "reversed", "shuffle:7"],
    "--debug-oit-skew": ["1"], "--debug-oit-burst": F, "--debug-imageblock": ["16"],
    "--debug-transparency-indexed": F, "--debug-transparency-corrupt": words("--debug-transparency-corrupt"),
    "--debug-opaque-pyramid": F, "--debug-opaque-pyramid-corrupt": ["box"],
    "--debug-opaque-depth": N, "--debug-opaque-depth-corrupt": ["meshlet-depth"],
    "--particles": ON, "--particle-capacity": ["64"], "--particle-sort": ON, "--debug-particles": N,
    "--debug-particles-corrupt": words("--debug-particles-corrupt"), "--debug-particles-dump": P,
    "--decals": ON, "--debug-decals": N, "--debug-decals-corrupt": words("--debug-decals-corrupt"),
    "--capture-linear-level": ["0", "2"], "--export-fog": P,
}
# the remaining rows that turn the post chain on or need --rt: they change which name a refusal prints
for name, (value, needs) in rows.items():
    if needs == 1 and name not in D:
        D[name] = F if not value else [{"--drs-budget": "14", "--tone-white": "4", "--output": "sdr", "--tonemap": "aces"}[name]]


class Need(Exception):
    pass


class Env:
    def __init__(self):
        self.a = {}

    def __call__(self, name):
        if name not in self.a:
            if name not in D:
                raise KeyError(name)
            raise Need(name)
        return self.a[name]


# ---- what the parser derives from the options ---------------------------------------------------------------------------
def given(v, n): return v(n) is not None
def on(v, n): return v(n) == "on"
def num(v, n, default): return default if v(n) is None else float(v(n))
def word(v, n, default): return default if v(n) is None else v(n)
def text(v, n): return "" if v(n) is None else v(n)
def bench(v): return None if v("--bench") is None else int(v("--bench")) - 1
def benchmark(v): return num(v, "--frames", 0) > 0
def total(v): return num(v, "--warmup", 120) + num(v, "--frames", 0)
def rt(v): return on(v, "--rt")
def shadows(v): return word(v, "--shadows", "off")
def lighting(v): return word(v, "--lighting", "legacy")
def gi(v): return word(v, "--gi", "off")
def refl(v): return word(v, "--reflections", "off")
def ao(v): return word(v, "--ao", "off")
def denoise(v): return word(v, "--lighting-denoise", "off")
def atmosphere(v): return on(v, "--atmosphere")
def fog(v): return on(v, "--fog")
def clouds(v): return on(v, "--clouds")
def f14(v): return atmosphere(v) or fog(v) or clouds(v)
def temporal(v): return word(v, "--upscaler", "native") == "temporal"
def signal(v): return signals[word(v, "--capture-linear-signal", "hdr")]
def scenario(v): return facts_of.get(v("--material-scenario"), (0, False, False, False))
def mesh_written(v): return v("--geometry-path") == "mesh"
def needs_dl(v): return lighting(v) != "legacy" or gi(v) != "off" or refl(v) != "off" or ao(v) != "off" or denoise(v) != "off" or fog(v)
def receivers(v): return needs_dl(v) or shadows(v) != "off" or atmosphere(v) or clouds(v)

POST_ROWS = [n for n, (_, needs) in rows.items() if needs == 1]
RT_ROWS = [n for n, (_, needs) in rows.items() if needs == 2]
def anyof(v, names):
    # look at what is already decided first, so that one written option settles the answer without branching
    if any(v.a.get(n) is not None for n in names):
        return True
    return any(v(n) is not None for n in names)
def post(v): return f14(v) or anyof(v, POST_ROWS)
def unbinned(v): return given(v, "--tile-resolve") or given(v, "--adaptive-shading")
def user(v): return unbinned(v) or given(v, "--debug-visibility") or post(v)
def forward(v): return v("--render-path") == "forward"
def visibility(v):                      # after the implication of line "if (user) out.visibility = true"
    if v("--render-path") == "visibility":
        return True
    return user(v)
def path_mesh(v):                       # after "if (out.visibility) out.geometryPath = Mesh"
    return mesh_written(v) or visibility(v)

# ---- the rules, in the order the parser evaluates them ------------------------------------------------------------------
RULES = []   # (file, line, variant, group, predicate)
def R(line, group, pred, file="launch_options.cpp", variant=""):
    RULES.append((file, line, variant, group, pred))

def build_main():
    src = (tree / "launch_options.cpp").read_text().split("\n")
    start = next(i for i, l in enumerate(src) if "given.push_back(option);" in l)
    delegate = next(i for i, l in enumerate(src) if "validateF16Options(out, given, error)" in l)
    before = [i + 1 for i in range(start, delegate) if "return false;" in src[i]]
    after = [i + 1 for i in range(delegate + 1, len(src)) if "return false;" in src[i]]
    return before, after

g = "debug controls of the temporal/visibility checks"
gp = "pipeline and MetalFX diagnostics"
gr = "references, captures and reports of a benchmark run"
gv = "visibility path and its implications"
ga = "atmosphere, fog, clouds and camera (F14)"
gl = "lighting, shadows and GI (F10-F12)"
gf = "reflections, AO and denoise (F13)"
gs = "scenes, benches and fixtures"
gt = "materials and lobe guide (F15)"
gx = "ray tracing (F9)"
gb = "bench 8 population"
gm = "mesh path and GPU scene (F5/F6)"

MAIN = [
    (g, lambda v: any(given(v, n) for n in ("--debug-motion-corrupt", "--debug-exposure-corrupt", "--debug-guide-corrupt", "--debug-history-corrupt")) and not given(v, "--debug-visibility")),
    (gp, lambda v: (num(v, "--debug-metalfx-worker-crash", 0) or num(v, "--debug-metalfx-worker-delay-ms", 0)) != 0 and (not temporal(v) or word(v, "--metalfx-mode", "direct") != "isolated")),
    (gr, lambda v: text(v, "--capture-sequence") != "" and text(v, "--capture") != ""),
    (gr, lambda v: given(v, "--offscreen") and not benchmark(v)),
    (gr, lambda v: not benchmark(v) and (text(v, "--report") != "" or text(v, "--report-frames") != "" or text(v, "--frame-trace") != "")),
    (gp, lambda v: num(v, "--debug-pipeline-delay", 0) != 0 and given(v, "--pipeline-sync")),
    (gp, lambda v: v("--debug-pipeline-delay-scope") == "union" and num(v, "--debug-pipeline-delay", 0) == 0),
    (gr, lambda v: num(v, "--reference-scale", 1) > 1 and (temporal(v) or given(v, "--dynamic-resolution") or num(v, "--resolution-script", 0) != 0)),
    (gr, lambda v: num(v, "--settled-reference", 1) > 1 and (not given(v, "--fixed-timestep") or num(v, "--warmup", 120) != 0 or given(v, "--dynamic-resolution") or num(v, "--resolution-script", 0) != 0 or num(v, "--temporal-views", 1) != 1 or not benchmark(v))),
    (gv, lambda v: forward(v) and user(v)),
    (gv, lambda v: v("--geometry-path") == "indexed" and visibility(v)),
    (gv, lambda v: on(v, "--material-binning") and unbinned(v)),
    (g, lambda v: given(v, "--debug-post-curves-corrupt") and not given(v, "--debug-post-curves")),
    (gv, lambda v: given(v, "--tile-resolve") and given(v, "--adaptive-shading")),
    (gv, lambda v: given(v, "--debug-adaptive-no-history") and not given(v, "--adaptive-shading")),
    (gv, lambda v: given(v, "--graph-scenario") and visibility(v)),
    (gl, lambda v: receivers(v) and (not visibility(v) or unbinned(v) or given(v, "--graph-scenario") or num(v, "--memory-stress", 0) != 0 or given(v, "--transient-test"))),
    (ga, lambda v: (text(v, "--volume-oracle") != "" or given(v, "--debug-volume-corrupt")) and (not f14(v) or num(v, "--debug-lighting", 0) == 0)),
    (ga, lambda v: given(v, "--fog-homogeneous") and (not fog(v) or not given(v, "--volume-oracle"))),
    (ga, lambda v: v("--debug-volume-corrupt") == "history" and not fog(v) and (not clouds(v) or given(v, "--cloud-full-rate"))),
    (ga, lambda v: given(v, "--atmo-freeze-clock") and not f14(v)),
    (ga, lambda v: v("--debug-volume-corrupt") == "history" and (not given(v, "--atmo-freeze-clock") or given(v, "--fog-homogeneous"))),
    (ga, lambda v: v("--debug-volume-corrupt") == "light" and not fog(v)),
    (ga, lambda v: v("--debug-volume-corrupt") == "moon" and not atmosphere(v)),
    (ga, lambda v: v("--debug-volume-corrupt") == "stale-fog" and (not fog(v) or v("--fog-history") == "off" or given(v, "--fog-homogeneous") or given(v, "--fog-height-fixture"))),
    (ga, lambda v: v("--debug-volume-corrupt") == "cloud-edge" and (not clouds(v) or given(v, "--cloud-full-rate"))),
    (ga, lambda v: given(v, "--fog-height-fixture") and (given(v, "--fog-homogeneous") or not fog(v) or not given(v, "--volume-oracle"))),
    (ga, lambda v: (given(v, "--fog-density") or given(v, "--fog-height-falloff") or given(v, "--fog-far") or v("--fog-history") == "off" or given(v, "--fog-local-samples") or given(v, "--fog-grid")) and not fog(v)),
    (ga, lambda v: (num(v, "--camera-climb", 0) != 0 or given(v, "--camera-pitch") or num(v, "--camera-yaw-rate", 0) != 0 or given(v, "--camera-aim-sun")) and (not benchmark(v) or not f14(v))),
    (ga, lambda v: num(v, "--camera-climb", 0) != 0 and not given(v, "--planet-camera-height")),
    (ga, lambda v: given(v, "--camera-aim-sun") and (given(v, "--camera-pitch") or not atmosphere(v))),
    (gr, lambda v: signal(v) == 11 and (not clouds(v) or (text(v, "--capture-linear-sequence") == "" and text(v, "--capture-linear") == ""))),
    (gf, lambda v: given(v, "--debug-reflection-corrupt") and (num(v, "--debug-lighting", 0) == 0 or not (refl(v) != "off" or ao(v) != "off" or denoise(v) != "off"))),
    (gf, lambda v: v("--debug-reflection-corrupt") == "history" and (denoise(v) != "custom" or not (refl(v) != "off" or ao(v) != "off" or lighting(v) != "legacy" or gi(v) != "off"))),
    (gp, lambda v: given(v, "--debug-shader-log") and (text(v, "--debug-hot-reload") != "" or text(v, "--shader-dir") != "")),
    (ga, lambda v: given(v, "--cloud-full-rate") and not clouds(v)),
    (ga, lambda v: num(v, "--cloud-march-steps", 0) != 0 and not clouds(v)),
    (gl, lambda v: receivers(v) and temporal(v)),
    (ga, lambda v: given(v, "--planet-camera-height") and not atmosphere(v) and not fog(v) and not clouds(v)),
    (ga, lambda v: (num(v, "--atmo-scattering-scale", 1) != 1 or num(v, "--atmo-ozone-scale", 1) != 1 or given(v, "--atmo-mie-g") or given(v, "--atmo-ground-albedo")) and not atmosphere(v)),
    (gf, lambda v: (refl(v) == "rt" or ao(v) == "rtao") and not rt(v)),
    (gf, lambda v: (given(v, "--reflection-probe") or given(v, "--reflection-capture-probe")) and refl(v) == "off"),
    (gf, lambda v: given(v, "--legacy-environment") and (not given(v, "--material-scenario") or refl(v) != "off" or denoise(v) != "off" or ao(v) != "off")),
    (gf, lambda v: given(v, "--debug-probe-no-parallax") and not given(v, "--reflection-probe") and not given(v, "--reflection-capture-probe")),
    (gl, lambda v: (shadows(v) == "rt" or lighting(v) != "legacy" or gi(v) != "off") and not rt(v)),
    (gs, lambda v: given(v, "--reflection-scene") and (bench(v) != 5 or given(v, "--lighting-scene"))),
    (gf, lambda v: on(v, "--lighting-denoise-energy") and denoise(v) != "custom"),
    (gf, lambda v: signal(v) == 9 and (ao(v) == "off" or denoise(v) != "custom")),
    (gf, lambda v: signal(v) == 10 and (refl(v) == "off" or denoise(v) != "custom")),
    (gf, lambda v: v("--reflection-scene") == "ao-temporal-wall" and (ao(v) != "rtao" or num(v, "--ao-radius", 1) != 2 or gi(v) != "off" or refl(v) != "off" or lighting(v) != "legacy" or temporal(v) or num(v, "--render-scale", 1) != 1 or given(v, "--dynamic-resolution") or num(v, "--temporal-views", 1) != 1 or num(v, "--resolution-script", 0) != 0 or num(v, "--reference-scale", 1) != 1)),
    (gf, lambda v: signal(v) == 8 and (gi(v) == "off" or denoise(v) != "custom")),
    (gf, lambda v: signal(v) == 6 and refl(v) == "off"),
    (gf, lambda v: signal(v) == 7 and ao(v) == "off"),
    (gs, lambda v: given(v, "--corpus-rig") and (bench(v) != 3 or text(v, "--scene") in ("", "procedural"))),
    (gs, lambda v: given(v, "--material-overrides") and (bench(v) is None or (bench(v) != 3 and not (bench(v) == 1 and scenario(v)[0] == 2)) or text(v, "--scene") in ("", "procedural"))),
    (gt, lambda v: given(v, "--transmission-motion") and scenario(v)[0] != 3),
    (gt, lambda v: num(v, "--material-toggle-every", 0) > 0 and not scenario(v)[2] and not scenario(v)[3]),
    (gs, lambda v: given(v, "--material-scenario") and (bench(v) != 1 or given(v, "--lighting-scene") or given(v, "--reflection-scene"))),
    (gt, lambda v: not given(v, "--legacy-environment") and given(v, "--material-scenario") and refl(v) == "off" and denoise(v) == "off" and scenario(v)[1]),
    (gs, lambda v: given(v, "--lighting-scene") and bench(v) != 5),
    (gs, lambda v: given(v, "--switch-sequence") and (num(v, "--switch-every", 0) == 0 or bench(v) is None or int(v("--switch-sequence").split(",")[0]) - 1 != bench(v))),
    (gr, lambda v: text(v, "--capture-linear") != "" and text(v, "--capture-linear-sequence") != ""),
    (gr, lambda v: num(v, "--capture-linear-accumulate", 0) > 0 and (text(v, "--capture-linear") == "" or num(v, "--capture-linear-frame", 0) + 1 < num(v, "--capture-linear-accumulate", 0))),
    (gr, lambda v: (text(v, "--capture-linear") != "" or text(v, "--capture-linear-sequence") != "") and (not visibility(v) or not benchmark(v))),
    (gl, lambda v: (given(v, "--gi-probe-anchor") or given(v, "--gi-spacing") or given(v, "--gi-grid")) and gi(v) == "off"),
    (gl, lambda v: v("--debug-transmittance-map") == "off" and shadows(v) != "csm"),
    (gl, lambda v: v("--debug-receiver-own") == "off" and shadows(v) != "csm"),
    (gl, lambda v: v("--debug-csm-plane") == "off" and shadows(v) != "csm"),
    (gl, lambda v: (v("--debug-transmittance-dedup") == "off" or given(v, "--debug-transmittance-inject")) and not rt(v)),
    (gl, lambda v: given(v, "--debug-gi-no-visibility") and (num(v, "--debug-lighting", 0) == 0 or gi(v) == "off" or given(v, "--debug-gi-corrupt"))),
    (gl, lambda v: given(v, "--debug-gi-corrupt") and (num(v, "--debug-lighting", 0) == 0 or gi(v) == "off" or (v("--debug-gi-corrupt") == "pdf" and gi(v) == "ddgi"))),
    (gr, lambda v: signal(v) == 1 and gi(v) == "off"),
    (gr, lambda v: signal(v) == 2 and lighting(v) == "legacy"),
    (gr, lambda v: signal(v) == 3 and shadows(v) == "off"),
    (gr, lambda v: signal(v) in (4, 5) and not receivers(v)),
    (gr, lambda v: (text(v, "--export-reference") != "" and num(v, "--export-reference-frame", 0) >= total(v)) or (text(v, "--capture-linear") != "" and num(v, "--capture-linear-frame", 0) >= total(v))),
    (gr, lambda v: text(v, "--export-reference") != "" and not benchmark(v)),
    (gl, lambda v: receivers(v) and given(v, "--debug-rt-deform")),
    (gl, lambda v: v("--debug-lighting-corrupt") == "overflow" and lighting(v) == "legacy"),
    (gl, lambda v: v("--debug-lighting-corrupt") == "caster" and shadows(v) != "csm"),
    (gl, lambda v: v("--debug-lighting-corrupt") in ("pdf", "light") and lighting(v) != "restir"),
    (gl, lambda v: on(v, "--contact-shadows") and shadows(v) == "off"),
    (gl, lambda v: not (128 <= num(v, "--shadow-map-size", 2048) <= 8192 and int(num(v, "--shadow-map-size", 2048)) & (int(num(v, "--shadow-map-size", 2048)) - 1) == 0) or num(v, "--lighting-candidates", 8) < 1 or num(v, "--lighting-candidates", 8) > 8 or num(v, "--lighting-spatial-samples", 4) > 4 or num(v, "--gi-rays", 64) < 8 or num(v, "--gi-rays", 64) > 512),
    (gl, lambda v: gi(v) != "off" and lighting(v) == "legacy"),
    (gl, lambda v: gi(v) == "restir" and (given(v, "--force-family") or v("--lighting-preset") == "reduced")),
    (gl, lambda v: given(v, "--debug-lighting-corrupt") and (not receivers(v) or num(v, "--debug-lighting", 0) == 0)),
    (gl, lambda v: num(v, "--debug-lighting", 0) != 0 and not receivers(v)),
    (gt, lambda v: given(v, "--debug-transmission-both-branches") and (num(v, "--debug-lighting", 0) == 0 or refl(v) != "rt" or scenario(v)[0] != 3)),
    (gt, lambda v: (given(v, "--debug-lobe-guide-corrupt") or given(v, "--debug-lobe-guide-no-rog") or given(v, "--debug-lobe-guide-delay") or given(v, "--debug-lobe-guide-dump")) and num(v, "--debug-lobe-guide", 0) == 0),
    (gt, lambda v: num(v, "--debug-lobe-guide", 0) != 0 and (not visibility(v) or not path_mesh(v) or not needs_dl(v))),
    (gx, lambda v: not rt(v) and (anyof(v, RT_ROWS) or v("--rt-proxy") == "manifest" or v("--debug-view") == "rt")),
    (gx, lambda v: text(v, "--rt-proxy-manifest") != "" and v("--rt-proxy") != "manifest"),
    (gb, lambda v: given(v, "--scene-static-touch") and not given(v, "--scene-static-hierarchy")),
    (gb, lambda v: given(v, "--scene-burst-motion") and num(v, "--scene-burst", 0) == 0),
    (gb, lambda v: num(v, "--scene-burst-count", 1) > 1 and num(v, "--scene-burst-every", 0) == 0),
    (gx, lambda v: given(v, "--debug-rt-proxy-transition") and (v("--rt-proxy") != "manifest" or num(v, "--debug-rt", 0) == 0 or num(v, "--switch-every", 0) != 0 or given(v, "--debug-rt-deform") or given(v, "--debug-rt-corrupt"))),
    (gx, lambda v: given(v, "--debug-rt-proxy-transition") and benchmark(v) and total(v) < 24),
    (gx, lambda v: given(v, "--debug-rt-deform") and (num(v, "--debug-rt", 0) == 0 or v("--debug-view") != "rt" or v("--rt-proxy") == "manifest")),
    (gx, lambda v: given(v, "--debug-rt-corrupt") and num(v, "--debug-rt", 0) == 0),
    (gx, lambda v: rt(v) and (given(v, "--graph-scenario") or num(v, "--memory-stress", 0) > 0 or given(v, "--transient-test"))),
    (gm, lambda v: path_mesh(v) and v("--gpu-driven") == "off"),
    (gm, lambda v: given(v, "--force-family") and v("--hiz-path") == "sampler"),
    (gm, lambda v: not path_mesh(v) and (num(v, "--debug-meshlets", 0) > 0 or given(v, "--debug-meshlets-corrupt") or v("--debug-view") not in (None, "none", "rt"))),
]
TAIL = [
    (gm, lambda v: given(v, "--debug-gpu-scene-corrupt") and num(v, "--debug-gpu-scene", 0) == 0),
    (gm, lambda v: given(v, "--debug-meshlets-corrupt") and num(v, "--debug-meshlets", 0) == 0),
]
OUTPUTS = ["--report", "--report-frames", "--frame-trace", "--capture", "--capture-sequence", "--capture-linear",
           "--capture-linear-sequence", "--export-reference", "--dump-graph", "--export-class-manifest", "--harvest-pipelines",
           "--debug-particles-dump"]
def exits_early(v): return given(v, "--transient-test") or num(v, "--memory-stress", 0) > 0

before, after = build_main()
assert len(before) == len(MAIN), (len(before), len(MAIN))
assert len(after) == 4, after                 # gpu scene, meshlets, outputs, report-frames
for line, (group, pred) in zip(before, MAIN):
    R(line, group, pred)

# ---- launch_options_f16.cpp -----------------------------------------------------------------------------------------------
f16 = (tree / "launch_options_f16.cpp").read_text().split("\n")
helper = {i + 1 for i, l in enumerate(f16) if "std::string(option)" in l}                # the two returns of needsModule
sites = [i + 1 for i, l in enumerate(f16) if "needsModule(" in l and "const auto" not in l]
refusals = [i + 1 for i, l in enumerate(f16) if "return refuse(" in l and i + 1 not in helper and "bool refuse(" not in l]
def transparency(v): return v("--transparency") != "off"
def tc(v, w): return v("--debug-transparency-corrupt") == w
def particles(v): return v("--particles") != "off"
def pc(v, *w): return v("--debug-particles-corrupt") in w
def dbg_particles(v): return num(v, "--debug-particles", 0) != 0
def decals(v): return v("--decals") != "off"
gT, gP, gD, gC, gE = "F16 transparency", "F16 particles", "F16 decals", "F16 capture signals", "F16 export"
def transmission(v): return word(v, "--transmission", "auto")
MODULE = [  # the call sites of needsModule, in order: what "given" means there
    lambda v: given(v, "--oit-debug"), lambda v: given(v, "--debug-oit-skew"), lambda v: given(v, "--debug-oit-burst"),
    lambda v: given(v, "--debug-transparency-indexed"), lambda v: given(v, "--debug-transparency-corrupt"),
    lambda v: given(v, "--debug-opaque-pyramid"), lambda v: num(v, "--debug-opaque-depth", 0) != 0]
F16 = [
    (gT, lambda v: transmission(v) == "rt" and not rt(v)),
    (gT, lambda v: transmission(v) == "probes" and rt(v)),
    (gT, lambda v: transmission(v) == "raster" and not transparency(v)),
    (gT, lambda v: transmission(v) == "raster" and not visibility(v)),
    (gT, lambda v: v("--debug-transmission-route") == "off" and transmission(v) != "raster"),
    (gT, lambda v: v("--debug-oit-order") not in (None, "forward") and scenario(v)[0] != 4),
    (gT, lambda v: given(v, "--debug-imageblock") and not visibility(v)),
    (gT, lambda v: given(v, "--debug-imageblock") and not benchmark(v)),
    (gT, lambda v: tc(v, "visibility") and shadows(v) == "off"),
    (gT, lambda v: tc(v, "gi-normal") and gi(v) == "off"),
    (gT, lambda v: tc(v, "fog-opaque-depth") and not fog(v)),
    (gT, lambda v: tc(v, "caster-opaque") and shadows(v) == "off"),
    (gT, lambda v: tc(v, "tlas-opaque") and not rt(v)),
    (gT, lambda v: v("--debug-transparency-corrupt") in ("lag", "lag-no-reset") and num(v, "--temporal-views", 1) != 1),
    (gT, lambda v: tc(v, "reactive-off") and not temporal(v)),
    (gT, lambda v: tc(v, "reactive-limit-1") and not temporal(v)),
    (gT, lambda v: tc(v, "footprint-lit") and receivers(v)),
    (gT, lambda v: tc(v, "stack-raster") and not receivers(v)),
    (gT, lambda v: given(v, "--debug-opaque-pyramid-corrupt") and not transparency(v)),
    (gT, lambda v: given(v, "--debug-opaque-depth-corrupt") and num(v, "--debug-opaque-depth", 0) == 0),
    (gP, lambda v: given(v, "--particle-capacity") and not particles(v)),
    (gP, lambda v: given(v, "--particle-sort") and not particles(v)),
    (gP, lambda v: dbg_particles(v) and not particles(v)),
    (gP, lambda v: dbg_particles(v) and not transparency(v)),
    (gP, lambda v: dbg_particles(v) and (not benchmark(v) or not given(v, "--fixed-timestep"))),
    (gP, lambda v: pc(v, "order", "seed", "drop") and not dbg_particles(v)),
    (gP, lambda v: pc(v, "skip-group", "reseed") and not particles(v)),
    (gP, lambda v: pc(v, "skip-group", "reseed") and not transparency(v)),
    (gP, lambda v: given(v, "--debug-particles-dump") and not dbg_particles(v)),
    (gD, lambda v: num(v, "--debug-decals", 0) != 0 and not decals(v)),
    (gD, lambda v: given(v, "--debug-decals-corrupt") and not decals(v)),
    (gD, lambda v: v("--debug-decals-corrupt") == "mask" and num(v, "--debug-decals", 0) == 0),
    (gC, lambda v: num(v, "--capture-linear-level", 0) != 0 and signal(v) != 14),
    (gC, lambda v: 13 <= signal(v) <= 15 and not visibility(v)),
    (gC, lambda v: 13 <= signal(v) <= 15 and not transparency(v)),
    (gC, lambda v: 16 <= signal(v) <= 19 and not needs_dl(v)),
    (gE, lambda v: given(v, "--export-fog") and not fog(v)),
    (gE, lambda v: given(v, "--export-fog") and not benchmark(v)),
]
assert len(refusals) == len(F16), (len(refusals), len(F16))
assert len(sites) == len(MODULE), sites
direct = dict(zip(refusals, F16))
for line in sorted(refusals + sites):
    if line in direct:
        R(line, direct[line][0], direct[line][1], "launch_options_f16.cpp")
    else:
        has = MODULE[sites.index(line)]
        R(line, gT, lambda v, has=has: has(v) and not transparency(v), "launch_options_f16.cpp", "off")
        R(line, gT, lambda v, has=has: has(v) and not visibility(v), "launch_options_f16.cpp", "vis")

for (line, (group, pred)) in zip(after[:2], TAIL):
    R(line, group, pred)
for name in OUTPUTS:
    R(after[2], "options that exit before the first frame", lambda v, name=name: exits_early(v) and text(v, name) != "", variant=name)
R(after[3], gr, lambda v: text(v, "--report-frames") != "" and given(v, "--no-gpu-timing"))
NR = len(RULES)


# ---- the solver ---------------------------------------------------------------------------------------------------------
def solve(constraints, a=None, read=None, order=None):
    r"""First assignment that makes every constraint true, or None.  \`read\` collects the variables branched on."""
    env = Env()
    env.a = dict(a or {})

    def go(i):
        if i == len(constraints):
            return dict(env.a)
        try:
            return go(i + 1) if constraints[i](env) else None
        except Need as need:
            name = need.args[0]
            if read is not None:
                read.add(name)
            for value in [None] + D[name]:
                env.a[name] = value
                found = go(i)
                if found is not None:
                    return found
                del env.a[name]
            return None
    return go(0)


def implicants(pred):
    """Every branch of the search that makes one rule true: a full disjunctive form of the rule over the domain."""
    env = Env()
    result = []

    def go():
        try:
            if pred(env):
                result.append(dict(env.a))
        except Need as need:
            name = need.args[0]
            for value in [None] + D[name]:
                env.a[name] = value
                go()
                del env.a[name]
    go()
    return result


def held(a):
    """The rules a complete command line breaks (every variable not in it is not written)."""
    env = Env()
    env.a = {name: a.get(name) for name in D}
    return [i for i in range(NR) if RULES[i][4](env)]


def neg(i):
    return lambda v, p=RULES[i][4]: not p(v)


def alone(i, excluded):
    r"""A line that breaks rule i and none of \`excluded\`, by refinement: add the negation of what the last answer broke."""
    banned = []
    while True:
        a = solve([RULES[i][4]] + [neg(j) for j in banned])
        if a is None:
            return None, banned
        broken = [j for j in held(a) if j in excluded]
        if not broken:
            return a, banned
        banned += broken


def override(v, name, value):
    env = lambda n: value if n == name else v(n)
    env.a = {**v.a, name: value}
    return env


def independent(i, x, u, w):
    """A line where rule i holds with x = u, not with x = w, and no earlier rule is broken with x = u."""
    p, banned = RULES[i][4], []

    def changes(v):
        return v(x) == u and p(v) and not p(override(v, x, w))
    while True:
        a = solve([changes] + [neg(j) for j in banned])
        if a is None:
            return None
        broken = [j for j in held(a) if j < i]
        if not broken:
            return a
        banned += broken


def core(i, banned):
    keep = list(banned)
    for j in list(banned):
        trial = [k for k in keep if k != j]
        if solve([RULES[i][4]] + [neg(k) for k in trial]) is None:
            keep = trial
    return keep


def pair_job(i):
    found, unsat = [], []
    for j in range(i + 1, NR):
        read = set()
        a = solve([RULES[i][4], RULES[j][4]], read=read)
        (found.append((i, j, a)) if a is not None else unsat.append((i, j, sorted(read))))
    return found, unsat


PAIR = set()     # satisfiable pairs, set before the triple workers fork


def triple_job(i):
    found, from_pair, own = [], 0, []
    for j in range(i + 1, NR):
        for k in range(j + 1, NR):
            if (i, j) not in PAIR or (i, k) not in PAIR or (j, k) not in PAIR:
                from_pair += 1
                continue
            a = solve([RULES[i][4], RULES[j][4], RULES[k][4]])
            if a is None:
                own.append((i, j, k))
            else:
                found.append((i, j, k, a))
    return found, from_pair, own


# ---- command lines ------------------------------------------------------------------------------------------------------
def argv(a, reverse=False):
    items = [(n, w) for n, w in a.items() if w is not None]
    items.sort(key=lambda x: order_index[x[0]], reverse=reverse)
    line = []
    for n, w in items:
        line.append(n)
        if rows[n][0]:
            line.append(w)
    return line
order_index = {n: i for i, n in enumerate(rows)}


def main():
    out.mkdir(parents=True, exist_ok=True)
    cases = open(out / "cases.tsv", "w")
    counts = {}

    def emit(cls, tag, line):
        counts[cls] = counts.get(cls, 0) + 1
        cases.write("\x1f".join([cls, tag] + line) + "\x1e")

    def tag(a):   # the rules the model says this line breaks, as the oracle names them: parity.cpp compares the two
        return ",".join(str(RULES[i][1] * (10 if RULES[i][2] == "vis" else 1)) for i in held(a))

    def emit_model(cls, a):
        emit(cls, tag(a), argv(a))
        emit(cls, tag(a), argv(a, True))

    # every value of every domain is a value the parser reads
    for n, values in D.items():
        for w in values:
            emit("domain", "", argv({n: w}))

    TABLE_LIMIT, tables = 1_000_000, {}
    dead, lone = {}, {}
    for i in range(NR):
        a, banned = alone(i, set(range(i)))
        if a is None:
            dead[i] = core(i, banned)
        else:
            emit_model("first-error", a)
        a, _ = alone(i, set(range(NR)) - {i})
        lone[i] = a is not None
        if a is not None:
            emit_model("only-this-rule", a)
    imps = {}
    for i in range(NR):
        imps[i] = implicants(RULES[i][4])
        for a in imps[i]:
            emit_model("disjunct", a)
    # every option must be seen to matter on its own (a lost atom shows only where no other atom of its rule holds, which
    # a branch that stops at the first true atom does not give): for each rule, each option it reads and each two words of
    # that option, a line with no earlier rule broken where the rule holds with one word and not with the other
    effects = no_effect = 0
    for i in range(NR):
        support = set()
        for a in imps[i]:
            support |= set(a)
        solve([RULES[i][4]], read=support)
        solve([neg(i), lambda v: False], read=support)
        for x in sorted(support, key=order_index.get):
            for u, w in itertools.permutations([None] + D[x], 2):
                a = independent(i, x, u, w)
                if a is None:
                    no_effect += 1
                    continue
                effects += 1
                for value in (u, w):
                    b = dict(a)
                    b[x] = value
                    emit("independent-effect", tag(b), argv(b))
    counts["effects_found"], counts["effects_impossible"] = effects, no_effect
    # the whole truth table of every rule over the classes of the options it reads, when it has at most TABLE_LIMIT rows.
    # A larger one is retried with one representative for the rows that only ask for the post chain or for --rt (that they
    # are interchangeable is an assumption); what is still too large is listed in rules.json and has no table.
    direct = {"--temporal-views", "--reference-scale", "--dynamic-resolution", "--resolution-script", "--upscaler",
              "--render-scale", "--debug-post-curves", "--debug-rt", "--debug-rt-deform", "--debug-rt-corrupt",
              "--debug-rt-proxy-transition"}
    interchangeable = [set(POST_ROWS) - direct - {"--sharpen"}, set(RT_ROWS) - direct - {"--rt-probe"}]
    for i in range(NR):
        support = set()
        for a in imps[i]:
            support |= set(a)
        solve([RULES[i][4]], read=support)
        support = sorted(support, key=order_index.get)
        size = lambda names: __import__("math").prod(len(D[n]) + 1 for n in names)
        kind = "full"
        if size(support) > TABLE_LIMIT:
            support = [n for n in support if not any(n in group for group in interchangeable)]
            kind = "one representative per interchangeable row"
        tables[i] = {"rows": size(support), "kind": kind if size(support) <= TABLE_LIMIT else "none"}
        if size(support) > TABLE_LIMIT:
            continue
        env = Env()
        key = RULES[i][1] * (10 if RULES[i][2] == "vis" else 1)
        for values in itertools.product(*([None] + D[n] for n in support)):
            a = dict(zip(support, values))
            env.a = {**dict.fromkeys(D), **a}
            truth = int(bool(RULES[i][4](env)))
            emit("truth-table", "" if RULES[i][2].startswith("--") else f"{key}:{truth}", argv(a))
    seen = set()
    for i in range(NR):
        for a in imps[i]:
            for n in a:
                for w in [None] + D[n]:
                    if w == a[n]:
                        continue
                    b = dict(a)
                    b[n] = w
                    key = tuple(sorted((x, y) for x, y in b.items() if y is not None))
                    if key not in seen:
                        seen.add(key)
                        emit("one-atom-away", tag(b), argv(b))
    # the texts that print the name of the option that asked: every source, and the first of two sources
    sources = [("--atmosphere", "on"), ("--fog", "on"), ("--clouds", "on"), ("--tile-resolve", ""), ("--adaptive-shading", ""),
               ("--debug-visibility", "")] + [(n, D[n][-1]) for n in POST_ROWS]
    triggers = [("--render-path", "forward"), ("--geometry-path", "indexed"), ("--material-binning", "on")]
    rt_sources = [(n, D[n][-1]) for n in RT_ROWS]
    for first, second in itertools.permutations(sources, 2):
        for t in triggers:
            emit("named-source", "", argv(dict([t])) + argv(dict([first])) + argv(dict([second])))
    for first, second in itertools.permutations(rt_sources, 2):
        emit("named-source", "", argv(dict([first])) + argv(dict([second])))

    workers = multiprocessing.get_context("fork").Pool(4)
    pairs, unsat_pairs = [], []
    for found, unsat in workers.map(pair_job, range(NR), chunksize=1):
        pairs += found
        unsat_pairs += unsat
    workers.close()
    PAIR.update((i, j) for i, j, _ in pairs)
    for i, j, a in pairs:
        emit_model("pair", a)
    workers = multiprocessing.get_context("fork").Pool(4)
    triples = from_pair = 0
    own = []
    for found, skipped, unsat in workers.imap(triple_job, range(NR), chunksize=1):
        for i, j, k, a in found:
            triples += 1
            emit_model("triple", a)
        from_pair += skipped
        own += unsat
    workers.close()
    cases.close()

    # ---- rules.json ---------------------------------------------------------------------------------------------------------
    srcs = {f: (tree / f).read_text().split("\n") for f in ("launch_options.cpp", "launch_options_f16.cpp")}

    def statement(file, line):
        r"""The condition and the error text as written: from the nearest \`if (\` at or above the refusal."""
        src = srcs[file]
        s = line - 1
        while not re.search(r"\bif\s*\(|\bcase\b", src[s]):
            s -= 1
        blob = "\n".join(src[s:line + 2])
        at = re.search(r"\bif\s*\(", blob).end()
        depth, p = 1, at
        while depth:
            depth += {"(": 1, ")": -1}.get(blob[p], 0)
            p += 1
        condition = " ".join(blob[at:p - 1].split())
        rest = blob[p:]
        m = re.search(r"(?:error\s*=\s*|refuse\(error,\s*)(.*?);", rest, re.S)
        return s + 1, condition, " ".join(m.group(1).split()).rstrip(")") if m else ""

    def enclosing(file, line):
        """The conditions, loops and case labels around a rule, outermost first."""
        src = srcs[file]
        stack, head = [], ""
        for l in src[:line - 1]:
            l = l.split("//")[0]
            for c in l:
                if c == "{":
                    stack.append(" ".join(head.split()))
                    head = ""
                elif c == "}":
                    stack and stack.pop()
                    head = ""
                elif c == ";" and head.count("(") == head.count(")"):
                    head = ""
                else:
                    head += c
            head += " "
        kept = [h for h in stack if re.match(r"(if|for|switch|else)\b", h)]
        if any(h.startswith("switch") for h in kept):
            k, labels = line - 1, []
            while not re.search(r"\bcase \w+:", src[k]):
                k -= 1
            while re.search(r"\bcase \w+:", src[k]):
                labels += re.findall(r"case (\w+):", src[k])
                k -= 1
            kept.append("case " + " | ".join(reversed(labels)))
        if file.endswith("f16.cpp") and "validateExportLane" in "\n".join(src[max(0, line - 4):line]):
            kept.append("after: if (o.exportFog.empty()) return true")
        return kept

    fields = {
        "launch_options.cpp": re.compile(r"\bout\.(\w+)"), "launch_options_f16.cpp": re.compile(r"\bo\.(\w+)")}
    implications = [
        {"id": "I0", "line": "launch_options.cpp:917", "writes": "out = LaunchOptions{}", "after_rules": "before the loop"},
        {"id": "I1", "writes": "post = an F14 option is on or a written row Needs::Post", "match": "out.post = forPost"},
        {"id": "I2", "writes": "noPipelineArchive |= debugShaderLog", "match": "out.noPipelineArchive |="},
        {"id": "I3", "writes": "gpuCapture |= gpuCaptureFrame set or gpuCaptureOverMs > 0", "match": "out.gpuCapture |="},
        {"id": "I4", "writes": "visibility = true when an option needs the visibility path", "match": "if (user) out.visibility = true;"},
        {"id": "I5", "writes": "geometryPath = Mesh when visibility", "match": "out.geometryPath = GeometryPath::Mesh;"},
    ]
    for x in implications[1:]:
        x["line"] = next(i + 1 for i, l in enumerate(srcs["launch_options.cpp"]) if x["match"] in l)
        del x["match"]
    module_names = {}
    ids = [f"R{i + 1:03d}" for i in range(NR)]
    records = []
    for i, (file, line, variant, group, pred) in enumerate(RULES):
        start, condition, error = statement(file, line)
        if variant in ("off", "vis"):
            call = " ".join(srcs[file][line - 1].split())
            m = re.search(r'needsModule\((.*), "([^"]+)"\)', call)
            if not m:
                m = re.search(r'needsModule\((.*)', call)
            expr = "the guard below" if m.group(1) == "true" else m.group(1)
            condition = f"{expr} given, and " + ("off (--transparency off)" if variant == "off" else "!o.visibility")
            option = m.group(2) if m.lastindex == 2 else "?"
            error = f'"{option} is refused with --transparency off"' if variant == "off" else f'"{option} requires --render-path visibility"'
        if variant.startswith("--"):
            condition = f"(transientTest || memoryStress > 0) && the output of {variant} is not empty"
        if "switch (o.debug" in "\n".join(srcs[file][max(0, line - 4):line]) and file.endswith("f16.cpp") and condition.startswith("!"):
            label = next(srcs[file][k].strip() for k in range(line - 1, 0, -1) if srcs[file][k].strip().startswith("case "))
            condition = f"{label} {condition}"
        atoms = set()
        for a in imps[i]:
            atoms |= set(a)
        previous = implications[1:]
        records.append({
            "enclosing": enclosing(file, start),
            "id": ids[i], "file": "src/options/" + file, "line": line, "condition_line": start, "variant": variant,
            "group": group, "fields": sorted(set(fields[file].findall(condition))), "options_read": sorted(atoms),
            "condition": condition, "error": error,
            "implications_before": [x["id"] for x in previous if file.endswith("f16.cpp") or x["line"] < line],
            "implications_after": [x["id"] for x in previous if file == "launch_options.cpp" and x["line"] > line],
            "can_break_alone": lone[i], "never_first": i in dead, "truth_table": tables[i],
        })
        if i in dead:
            records[-1]["covered_by"] = [ids[j] for j in dead[i]]
    # equal texts, equal conditions (equivalent over the domain), and implications between rules
    by_text = {}
    for r in records:
        by_text.setdefault(r["error"], []).append(r["id"])
    equal_texts = [v for v in by_text.values() if len(v) > 1]
    sat = {(i, j) for i, j, _ in pairs}
    inside = []
    equal = []
    for i, j in sat:
        ij = solve([RULES[i][4], neg(j)]) is None
        ji = solve([RULES[j][4], neg(i)]) is None
        if ij and ji:
            equal.append([ids[i], ids[j]])
        elif ij:
            inside.append([ids[i], "implies", ids[j]])
        elif ji:
            inside.append([ids[j], "implies", ids[i]])
    total_pairs = NR * (NR - 1) // 2
    total_triples = NR * (NR - 1) * (NR - 2) // 6
    summary = {
        "rules": NR, "pairs": total_pairs, "pairs_satisfiable": len(pairs), "pairs_impossible": len(unsat_pairs),
        "triples": total_triples, "triples_satisfiable": triples, "triples_with_an_impossible_pair": from_pair,
        "triples_impossible_only_as_three": len(own), "variables": len(D), "case_classes": counts,
        "truth_tables": {k: sum(t["kind"] == k for t in tables.values()) for k in ("full", "one representative per interchangeable row", "none")},
        "rules_without_a_table": [ids[i] for i, t in tables.items() if t["kind"] == "none"],
    }
    assert len(pairs) + len(unsat_pairs) == total_pairs and triples + from_pair + len(own) == total_triples
    json.dump({"base": "0e98d53835d3612460c7cc725db5031f68cebb44", "implications": implications, "summary": summary,
               "equal_texts": equal_texts, "equal_conditions": sorted(equal), "rule_implies_rule": sorted(inside),
               "never_first": [ids[i] for i in dead], "cannot_break_alone": [ids[i] for i in range(NR) if not lone[i]],
               "rules": records}, open(out / "rules.json", "w"), indent=1)
    with open(out / "impossible.txt", "w") as f:
        f.write("# Pairs no command line breaks together: the exhaustive search over these options found no assignment.\n")
        for i, j, read in unsat_pairs:
            f.write(f"{ids[i]} {ids[j]} : {' '.join(read)}\n")
        f.write("# Triples whose three pairs are possible but the three together are not.\n")
        for i, j, k in own:
            f.write(f"{ids[i]} {ids[j]} {ids[k]}\n")
    print(json.dumps(summary))


main()
