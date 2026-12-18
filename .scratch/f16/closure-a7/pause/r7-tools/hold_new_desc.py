#!/usr/bin/env python3
"""List the pipeline descriptors of each harvest not held by the committed archive (semantic identity of
tools/filter_pipeline_harvest.py), with their functions and constant 28 values; also those new relative to the solo harvest.
Usage: python3 -I hold_new_desc.py REPO OUTDIR (OUTDIR/<k>-raw.mtl4-json)"""
import json
import sys
from pathlib import Path

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "tools"))
import filter_pipeline_harvest as f  # noqa: E402

archive = json.loads((repo / "shaders/pipelines.mtl4-json").read_text())
present = f.semantic_keys(archive)


def entries(corpus):
    functions = corpus.get("function_descriptors", {})
    single = {"function_descriptors": functions}
    res = {}
    for kind, descriptors in corpus.get("pipeline_descriptors", {}).items():
        for d in descriptors:
            key = next(iter(f.semantic_keys({**single, "pipeline_descriptors": {kind: [d]}})))
            res[key] = key
    return res


def describe(key):
    kind, body = key
    resolved = json.loads(body)
    fns = []

    def walk(v):
        if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], list):
            c28 = next((json.loads(val) for idx, val in v[1] if idx == 28), None)
            fns.append(f"{v[0]}" + (f"[c28={c28}]" if c28 is not None else ""))
            return
        if isinstance(v, dict):
            for x in v.values(): walk(x)
        elif isinstance(v, list):
            for x in v: walk(x)
    walk(resolved)
    return f"{kind.replace('_pipeline_descriptors', '')}: {' + '.join(fns)}"


solo = None
for k in ("solo", "trans", "liquid", "thick", "spawn", "own", "move", "rebuild"):
    p = out / f"{k}-raw.mtl4-json"
    if not p.is_file():
        print(f"{k}: no harvest"); continue
    corpus = json.loads(p.read_text())
    keys = set(entries(corpus))
    new = sorted(keys - present)
    if k == "solo": solo = keys
    beyond = sorted(keys - present - (solo or set())) if k != "solo" else []
    print(f"{k}: {len(keys)} descriptors, {len(new)} not in the archive, {len(beyond)} of them not in solo's harvest either")
    for key in (new if k == "solo" else beyond):
        print("   ", describe(key))
