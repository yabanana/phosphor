"""(Copy of .scratch/f16/harvest-2026-12-02/harvest-canon.py with the vertex-colour twins added to UNREAD, closure a7 WP HARV.)
Canonicalise labeled function descriptors across separately harvested KEPT files before tools/merge_pipeline_harvests.py.

The Metal serializer labels a specialised function by its effective specialisation: one process records one descriptor per label,
so the same label can carry different `constant_values` lists in two processes when they set constants the function does not read
(observed: transparency_vs, label 8833D866..., with 22=1 / 26=1 extra). This script applies the serializer's own in-process rule
across processes -- the first descriptor seen for a label wins -- under a strict guard: same parent function descriptor and equal
values on every constant id present in both. Anything else is a STOP (exit 1). Library function descriptors must never conflict.

Usage: python3 -I harvest-canon.py BEFORE OUTDIR KEPT...   (writes OUTDIR/<name>.canon.json, prints every replacement)
"""
import json
import pathlib
import sys


def consts(d):
    return {c["id"]["data"]: json.dumps(c["value"], sort_keys=True) for c in d.get("constant_values", [])}


def ident(d):
    # The merge tool relabels every library reference to one label (normalize_library): compare without it.
    return json.dumps({k: v for k, v in d.items() if k != "library"}, sort_keys=True, separators=(",", ":"))


before = json.load(open(sys.argv[1]))
outdir = pathlib.Path(sys.argv[2])
seen = {"library_function_descriptors": {}, "specialized_function_descriptors": {}}
for kind in seen:
    for d in before["function_descriptors"].get(kind, []):
        seen[kind][d["label"]] = d
# F16 closure a7 (WP HARV): the vertex-colour twins.  transparency_vs_vc (shaders/transparency_lit_vc.metal) and forward_surface_tskip_vs_vc
# (shaders/forward_overflow_skip.metal) read kTransparency (FC 28) only (candidateTransparent / loadMatrix / surfaceNormal, the per-vertex
# colour stream); neither reads FC 22, and Metal gave one label to the 22=1 / 22=2 / 22-absent specialisations seen (round 1 harvest).
# Round 2 (R7's hold=tt harvest): forward_surface_tskip_vs (the non-colour twin, same module) likewise reads kTransparency only --
# shaders/forward_overflow_skip.inc:68 is the one reader of a function constant in the module's own code, and neither
# surface_geometry.h nor temporal_motion.h reads FC 22 / 26 -- and the committed script holds it as {25=1, 28=k} (label 4966...) while the
# tt run set 22=96 / 26=1 as well: one effective specialisation, one label (the verify stage proves the lookup).
UNREAD = {"transparency_vs": {22, 26}, "transparency_vs_vc": {22}, "forward_surface_tskip_vs_vc": {22}, "forward_surface_tskip_vs": {22, 26}}
names = {d["label"]: d["name"] for d in before["function_descriptors"]["library_function_descriptors"]}
replaced, stop = 0, False
for path in sys.argv[3:]:
    corpus = json.load(open(path))
    names.update({d["label"]: d["name"] for d in corpus["function_descriptors"]["library_function_descriptors"]})
    for kind in seen:
        out = []
        for d in corpus["function_descriptors"].get(kind, []):
            first = seen[kind].get(d["label"])
            if first is None:
                seen[kind][d["label"]] = d
                out.append(d)
                continue
            if ident(first) == ident(d):
                out.append(d)
                continue
            a, b = consts(first), consts(d)
            differing = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
            parent = names.get(d.get("function_descriptor", "")[4:], "?")
            # Proven unread (source: shaders/transparency_draw.metal transparency_vs calls candidateTransparent / loadMatrix /
            # surfaceNormal only; none reads FC 22 or 26) AND Metal gave the same label to every value seen.
            allowed = UNREAD.get(parent, set())
            if kind == "specialized_function_descriptors" and first["function_descriptor"] == d["function_descriptor"] and differing <= allowed:
                print(f"canon {pathlib.Path(path).name} {d['label'][:16]} {parent} differing={sorted(differing)} "
                      f"first={sorted(a.items())} this={sorted(b.items())}")
                out.append(first)
                replaced += 1
            else:
                print(f"STOP {pathlib.Path(path).name} {kind} {d['label']}: first={ident(first)[:300]} this={ident(d)[:300]}")
                stop = True
                out.append(d)
        corpus["function_descriptors"][kind] = out
    name = pathlib.Path(path).name.replace(".final.json", ".canon.json")
    json.dump(corpus, open(outdir / name, "w"), indent=2, sort_keys=True)
print(f"replaced {replaced}; stop {stop}")
sys.exit(1 if stop else 0)
