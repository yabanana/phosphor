"""Print the members of LaunchOptions (name, type) of a source tree, read from the AST of clang.

The parameters of bench 8, a structure since be4e2879, are printed member by member (million.x).
"""
import json, os, subprocess, sys
root = sys.argv[1]

def members(record):
    src = '#include "options/launch_options.h"\n'
    out = subprocess.run(["xcrun","clang++","-std=c++20","-fsyntax-only","-I",root+"/src","-x","c++","-","-Xclang","-ast-dump=json","-Xclang","-ast-dump-filter="+record],
                         input=src, text=True, capture_output=True)
    if out.returncode: sys.exit(out.stderr)
    dec = json.JSONDecoder(); text = out.stdout; i = 0; rows = []
    while i < len(text):
        while i < len(text) and text[i] not in "{": i += 1
        if i >= len(text): break
        node, i = dec.raw_decode(text, i)
        if node.get("kind") == "CXXRecordDecl" and node.get("name") == record and node.get("completeDefinition"):
            rows = [(n["name"], n["type"]["qualType"]) for n in node["inner"] if n["kind"] == "FieldDecl"]
    return rows

for n, t in members("LaunchOptions"):
    if t.endswith("MillionInstancesParams"):
        for inner, kind in members("MillionInstancesParams"): print(n + "." + inner, kind, sep="\t")
    else: print(n, t, sep="\t")
