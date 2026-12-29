"""faults-chosen.py TREE OUT: eight faulted copies of the chosen form, each a fault that parity.cpp must report.

f1-f7 are the faults of faults.py in the new text; f8 reaches the class parse-before-rule, which f1-f7 do not.
"""
import pathlib, shutil, sys
tree, out = map(pathlib.Path, sys.argv[1:3])
src = (tree / "src/options/launch_options.cpp").read_text()

def line_with(text):
    found = [l for l in src.split("\n") if text in l]
    assert len(found) == 1, (text, len(found))
    return found[0] + "\n"

def once(s, old, new):
    assert s.count(old) == 1, (old, s.count(old))
    return s.replace(old, new)

full, march = line_with('return "--cloud-full-rate requires'), line_with('return "--cloud-march-steps requires')
capture, offscreen = line_with('return "Choose --capture or'), line_with('return "--offscreen requires')
implication = line_with("o.visibility |= user != nullptr;")
archive = line_with("o.noPipelineArchive |= o.debugShaderLog;")
binning = line_with("if (o.materialBinning && unbinned)")
accepted = line_with("if (broken.empty()) return true;")
option = line_with("error = refusalText(*option, read, value, std::move(refusal));")
faults = {
    "f1-exchanged": lambda s: once(s, full + march, march + full),
    "f2-atom-lost": lambda s: once(s, "&& o.temporalViews == 1 && o.benchmark()))", "&& o.benchmark()))"),
    "f3-text": lambda s: once(s, "AO capture requires --ao", "AO capture requires --ao."),
    "f4-implication-after-rule": lambda s: once(once(s, implication, ""), binning, implication + binning),
    "f5-state-after-refusal": lambda s: once(once(s, archive, ""), accepted,
        "    if (broken.empty()) {\n        out.noPipelineArchive |= out.debugShaderLog;\n        return true;\n    }\n"),
    "f6-captures-offscreen-exchanged": lambda s: once(s, capture + offscreen, offscreen + capture),
    "f7-threshold-off-by-one": lambda s: once(s, "runFrames < 24", "runFrames <= 24"),
    "f8-rule-before-the-option-word": lambda s: once(s, option, option +
        "            if (std::string rule = applyImplications(out, given); !rule.empty()) error = std::move(rule);\n"),
}
for name, fault in faults.items():
    copy = out / name
    shutil.copytree(tree / "src", copy / "src", dirs_exist_ok=True)
    (copy / "src/options/launch_options.cpp").write_text(fault(src))
    print(name)
