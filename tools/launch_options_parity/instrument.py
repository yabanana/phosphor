"""Copy a src/options tree and make every cross rule record itself and let the next one run (the oracle of model.py)."""
import pathlib, re, sys
src, dst = map(pathlib.Path, sys.argv[1:3])
dst.mkdir(parents=True, exist_ok=True)
decl = 'extern std::string g_hits;\n#define HIT(line, text) (g_hits += std::to_string(line) + ":" + (text) + "\\x1f")\n'
cpp = (src / "launch_options.cpp").read_text()
head, tail = cpp.split("given.push_back(option);", 1)
# Line numbers must survive: replacements never add or remove a line.
tail, n = re.subn(r"return false;", "HIT(__LINE__, error);", tail)
cpp = head + "given.push_back(option);" + tail
cpp = cpp.replace("namespace phosphor {", decl.replace("\n", " ", 1).rstrip("\n").replace("\n", " ") if False else "namespace phosphor {", 1)
(dst / "launch_options.cpp").write_text(cpp)
f16 = (src / "launch_options_f16.cpp").read_text()
body, entry = f16.split("bool validateF16Options(", 1)
body, m = re.subn(r"return refuse\(error, ", "HIT(__LINE__, ", body)
body = body.replace("if (!needsModule(", "if (!needsModuleAt(__LINE__, ")
body = body.replace("const auto needsModule = [&](bool given, const char* option) {", "const auto needsModuleAt = [&](int line, bool given, const char* option) {")
# the two rules of the helper are reported at the line of the call
body = body.replace("if (off) HIT(__LINE__, std::string(option)", "if (off) HIT(line, std::string(option)")
body = body.replace("if (!o.visibility) HIT(__LINE__, std::string(option)", "if (!o.visibility) HIT(line * 10, std::string(option)")
(dst / "launch_options_f16.cpp").write_text(body + "bool validateF16Options(" + entry)
for h in ("launch_options.h", "option_table.h", "launch_options_f16.h"):
    (dst / h).write_text((src / h).read_text())
print(n, "returns of launch_options.cpp and", m, "of launch_options_f16.cpp turned into records")
