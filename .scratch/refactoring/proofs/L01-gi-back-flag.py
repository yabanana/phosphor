"""L01-01: which REFLECT_COMPOSE_* bits does each frame's composite block carry?

Domain: the text of ReflectionPasses::Impl::prepare (runs every frame) and ::add (runs only when the engine
recompiles the graph, Engine::frame -> buildFrameGraph) in src/platform/metal/reflection_passes.cpp.
Model: compose flags are rebuilt from 0 by prepare; add may OR more bits and re-upload.  A frame that reuses
the cached graph runs prepare only.  Property: every bit add can set is also decided by prepare.
Negative control: the same source with the bit also decided in prepare must satisfy the property.
Usage: python3 L01-gi-back-flag.py <repository root>
"""
import pathlib, re, sys

def body(text, head):
    i = text.index(head); j = text.index("{", i); depth = 0
    for k in range(j, len(text)):
        depth += (text[k] == "{") - (text[k] == "}")
        if depth == 0: return text[j:k + 1]
    raise ValueError(head)

def bits(code):  # bits OR-ed into composeParams (preComposeParams derives from it)
    return set(re.findall(r"(?<!pre)composeParams\.flags\|=(REFLECT_COMPOSE_\w+)", code))

def check(text):
    prepare, add = body(text, "void prepare(const SceneStore&"), body(text, "TextureRef add(")
    assert re.search(r"(?<![eE])composeParams=\{f\.width", prepare), "prepare no longer rebuilds composeParams"
    return bits(prepare), bits(add), bits(add) - bits(prepare)

root = pathlib.Path(sys.argv[1])
src = (root / "src/platform/metal/reflection_passes.cpp").read_text()
p, a, lost = check(src)
print("prepare decides:", sorted(p)); print("add decides:    ", sorted(a)); print("lost on cached frames:", sorted(lost))
anchor = "if(gi&&options.gi!=GiMode::Off)composeParams.flags|=REFLECT_COMPOSE_GI;"
assert src.count(anchor) == 1
_, _, control = check(src.replace(anchor, anchor + "if(gi&&gi->backAvailable()&&lobeKernels)composeParams.flags|=REFLECT_COMPOSE_GI_BACK;"))
print("control (bit decided in prepare) lost:", sorted(control))
for name, missing in (("source", lost), ("control", control)):
    frames = ["GI_BACK" if (compiled or not missing) else "-" for compiled in (True, False, False, True, False)]
    print(f"{name}: compile,cached,cached,compile(capture),cached ->", frames)
sys.exit(0 if lost == {"REFLECT_COMPOSE_GI_BACK"} and not control else 1)
