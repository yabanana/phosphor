"""Drop every pipeline descriptor that carries a linking key (linked pipelines are never looked up in the archive).
Usage: python3 -I harvest-nolink.py KEPT OUT   (prints the per-array count of dropped descriptors)"""
import json
import sys


def linked(x):
    if isinstance(x, dict):
        return any("link" in k or linked(v) for k, v in x.items())
    if isinstance(x, list):
        return any(linked(v) for v in x)
    return False


d = json.load(open(sys.argv[1]))
dropped = {k: sum(map(linked, v)) for k, v in d["pipeline_descriptors"].items()}
d["pipeline_descriptors"] = {k: [p for p in v if not linked(p)] for k, v in d["pipeline_descriptors"].items()}
json.dump(d, open(sys.argv[2], "w"), indent=2, sort_keys=True)
print("dropped-linked", json.dumps(dropped, sort_keys=True))
