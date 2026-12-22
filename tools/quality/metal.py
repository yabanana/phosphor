"""Phosphor source contracts, without preprocessing, reflection or GPU execution."""

import json
import math
import posixpath
import re
from collections import Counter
from fnmatch import fnmatchcase


def _clean(text):
    # Keep offsets and quoted include/flag names intact.
    return re.sub(r'"(?:\\.|[^"\\\n])*"|//[^\n]*|/\*.*?\*/',
                  lambda m: m[0] if m[0][0] == '"' else re.sub(r'[^\n]', ' ', m[0]), text, flags=re.S)


def analyze(files: dict[str, str]) -> dict:
    metrics = Counter()
    findings = []

    def report(rule, path, offset, symbol, message, severity="warning"):
        findings.append(dict(rule="metal." + rule, path=path, line=files[path].count("\n", 0, offset) + 1,
                             symbol=symbol, message=message, severity=severity))

    shaders = {p: _clean(files[p]) for p in sorted(files)
               if p.startswith("shaders/") and p.endswith((".metal", ".h", ".inc"))}
    _layouts(files, metrics, report)
    _bindings(files, shaders, metrics, report)
    _dependencies(files, shaders, metrics, report)
    _variants(files, metrics, report)
    _history(files, shaders, metrics, report)
    _walk_history(files, shaders, report)
    return {"metrics": dict(metrics), "findings": findings}


def _scalar_offsets(body):
    """Only flat, four-byte members with literal array bounds. Never infer pointer padding."""
    offsets = {}
    size = 0
    for declaration in body.strip().split(";"):
        if not declaration.strip():
            continue
        scalar = re.fullmatch(r"\s*(?:u32|float)\s+([^;]+)", declaration)
        if not scalar:
            return None
        for field in scalar[1].split(","):
            m = re.fullmatch(r"\s*(\w+)\s*(?:\[\s*(\d{1,9})\s*\])?\s*", field)
            if not m:
                return None
            offsets[m[1]] = size
            size += 4 * int(m[2] or 1)
    return size, offsets


def _layouts(files, metrics, report):
    path = "src/renderer/gpu_types.h"
    text = _clean(files.get(path, ""))
    guards = {m[1]: m for m in re.finditer(
        r"(?:PHOSPHOR_STATIC_ASSERT|static_assert)\s*\(\s*sizeof\s*\(\s*(\w+)\s*\)\s*==\s*(\d+)[uU]?\s*[,)]", text)}
    offsets = list(re.finditer(r"offsetof\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)\s*==\s*(\d+)[uU]?\s*[,)]", text))
    for struct in re.finditer(r"\bstruct\s+(\w+)\s*\{([^{}]*)\}\s*;", text):
        name, body = struct.groups()
        metrics["gpu_structs"] += 1
        guard = guards.get(name)
        if not guard:
            report("size-guard", path, struct.start(), name, f"No literal sizeof assertion for {name}.")
        vector = re.search(r"\b(?:float|half|int|uint|vec)3\s+\w+", body)
        if vector:
            report("vector", path, struct.start(2) + vector.start(), name,
                   f"Check three-lane alignment in shared {name}. Prefer scalar fields.")
        layout = _scalar_offsets(body)
        if not layout:
            continue
        metrics["gpu_scalar_layouts"] += 1
        size, fields = layout
        if guard and guard[2] != str(size):
            report("size", path, guard.start(), name, f"{name} scalar fields total {size} bytes, assertion expects {guard[2]}.", "error")
        for m in offsets:
            if m[1] == name and m[2] in fields and m[3] != str(fields[m[2]]):
                report("offset", path, m.start(), name, f"Expected {name}.{m[2]} at byte {fields[m[2]]}.", "error")


def _bindings(files, shaders, metrics, report):
    # Follow the concrete composite table through both host writers and the shared slot numbers.
    header = _clean(files.get("src/renderer/transparency_bindings.h", ""))
    slots = dict(re.findall(r"\b(TF_\w+)\s*=\s*(\d+)u?\s*;", header))
    host = {}
    for suffix in ("", "_fog"):
        cpp = _clean(files.get(f"src/platform/metal/transparency_passes{suffix}.cpp", ""))
        for setter, name, index in re.findall(
                r"compositeTable_->set(Texture|Address)\(\s*(\w+)[^,;]*,\s*(\w+)\s*\)", cpp):
            arg = {"paramsAddress_": "params", "fogParams_": "fog"}.get(name, name.rstrip("_"))
            host[arg] = ("texture" if setter == "Texture" else "buffer", slots.get(index, index))

    signature = r"\b(?:kernel|vertex|fragment)\s+\w+\s+(?:\w+\()?\b(\w+)\)?\s*\(([^;{}]*)\)\s*\{"
    binding = r"(\w+)\s*\[\[\s*(buffer|texture|sampler)\s*\(\s*(\w+)\s*\)"
    for path, text in shaders.items():
        for fn in re.finditer(signature, text):
            seen = {}
            for m in re.finditer(binding, fn[2]):
                name, kind, index = m.groups()
                slot = kind, slots.get(index, index)
                metrics["shader_bindings"] += 1
                pos = fn.start(2) + m.start()
                if slot in seen:
                    report("binding", path, pos, fn[1], f"{fn[1]} uses {kind}({index}) for {seen[slot]} and {name}.")
                seen[slot] = name
                if fn[1] == "transparency_composite" and name in host:
                    expected, value = host[name]
                    if value.isdecimal() and slot[1].isdecimal():
                        metrics["composite_bindings_checked"] += 1
                        if slot != host[name]:
                            report("composite", path, pos, name,
                                   f"Host binds {name} as {expected}({value}), shader reads {kind}({index}).")


def _watched_paths(reload):
    watchers = {}
    for root, exts in re.findall(r"FileWatcher\s+\w+\s*\(\s*(\w+)\s*,\s*\{([^}]*)\}", reload):
        folder = {"shaderDir_": "shaders", "PHOSPHOR_RENDERER_SOURCE_DIR": "src/renderer"}.get(root)
        if folder:
            watchers[folder] = re.findall(r'"(\.\w+)"', exts)
    return watchers


def _dependencies(files, shaders, metrics, report):
    path = "src/platform/metal/shader_reloader.cpp"
    reload = _clean(files.get(path, ""))
    cmake = re.sub(r"#.*", "", files.get("cmake/App.cmake", ""))
    watchers = _watched_paths(reload)
    recursive = "recursive_directory_iterator" in _clean(files.get("src/core/file_watcher.cpp", ""))
    patterns = []
    for mode, args in re.findall(r"\((GLOB_RECURSE|GLOB|APPEND)\s+PHOSPHOR_SHADER_HEADERS\b([^)]*)\)", cmake):
        for pat in re.findall(r"(?:shaders|src)/[^\s\"()]+", args):
            patterns.append((pat, mode == "GLOB_RECURSE"))
    seen = set()
    for source, text in shaders.items():
        for inc in re.finditer(r'^\s*#\s*include\s+"([^"]+)"', text, re.M):
            local = posixpath.normpath(posixpath.join(posixpath.dirname(source), inc[1]))
            dep = local if local in files else "src/" + inc[1]
            if dep not in files or dep in seen:
                continue
            seen.add(dep)
            metrics["shader_includes"] += 1
            if patterns and not any(fnmatchcase(dep, pat) and (deep or pat.count("/") == dep.count("/"))
                                    for pat, deep in patterns):
                report("dependency", source, inc.start(1), dep, f"{dep} is outside PHOSPHOR_SHADER_HEADERS in App.cmake.")
            folder, ext = posixpath.dirname(dep), posixpath.splitext(dep)[1]
            if watchers and not any(ext in allowed and (folder == root or recursive and folder.startswith(root + "/"))
                                    for root, allowed in watchers.items()):
                report("watch", source, inc.start(1), dep, f"Editing {dep} alone may not trigger ShaderReloader.")

    if cmake and reload:
        _modules(path, reload, cmake, report)


def _modules(path, reload, cmake, report):
    removed, prepended = set(), set()
    for action, args in re.findall(r"list\((REMOVE_ITEM|PREPEND)\s+PHOSPHOR_METAL_SHADERS\s+([^)]+)\)", cmake):
        (removed if action == "REMOVE_ITEM" else prepended).update(re.findall(r"(\w+\.metal)\b", args))
    bundle = re.search(r"\bbundled\[\]\s*=\s*\{([^}]+)\}", reload)
    if bundle and removed:
        excluded = set(re.findall(r'"(\w+\.metal)"', bundle[1])) - {"material_passes.metal"}
        diff = sorted(excluded ^ (removed - prepended))
        if diff:
            report("bundle", path, bundle.start(), "bundled", "Build/reload standalone modules differ for " + ", ".join(diff))
    special = dict(re.findall(r"set\(PHOSPHOR_METAL_EXTRA_FLAGS_(\w+)\s+([^)]+)\)", cmake))
    for module, flags in special.items():
        flag = re.search(r'filename\(\)\s*==\s*"' + module + r'\.metal"\s*\)([^;]*);', reload)
        if not flag or re.findall(r'"(-[^"]+)"', flag[1]) != flags.split():
            report("module-flags", path, flag.start() if flag else 0, module,
                   f"Check reload flags for {module}.metal against App.cmake: {flags.strip()}.")


def _variants(files, metrics, report):
    path = "shaders/variants.def"
    declarations, axes = {}, {}
    text = files.get(path, "")
    for m in re.finditer(r"^[ \t]*(axis|reserved)[ \t]+([^#\n]+)", text, re.M):
        parts = m[2].split()
        if len(parts) != (6 if m[1] == "axis" else 3):
            continue
        name, kind, index = parts[:3]
        if not index.isdecimal() or len(index) > 3:
            continue
        index = int(index)
        if index in declarations or name in declarations.values():
            report("variant", path, m.start(), name, f"Duplicate function constant name or index: {name} ({index}).", "error")
            continue
        declarations[index] = name
        if m[1] == "axis":
            try:
                low, high = (int({"false": "0", "true": "1"}.get(v, v)) for v in parts[3:5])
            except ValueError:
                continue
            if not (0 <= low <= high < 2**32) or kind not in ("bool", "uint"):
                report("variant", path, m.start(), name, f"Check axis {name} type and unsigned bounds.")
                return
            axes[index] = ("ConstantBool" if kind == "bool" else "ConstantUInt", low, high)
    if axes:
        _archive(files, axes, metrics, report)


def _archive(files, axes, metrics, report):
    archive = "shaders/pipelines.mtl4-json"
    total = math.prod(high - low + 1 for _, low, high in axes.values())
    metrics["forward_variants"] = total
    if archive not in files:
        return
    try:
        found = _archived(json.loads(files[archive])["function_descriptors"], axes)
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        report("archive", archive, 0, "forward_fs", "Cannot read the Metal archive's function descriptors.")
        return
    metrics["forward_archived"] = found
    if found != total:
        report("archive", archive, max(0, files[archive].find('"forward_fs"')), "forward_fs",
               f"Archive contains {found} of {total} dense forward_fs combinations from variants.def.")


def _archived(table, axes):
    """Count distinct in-range tuples for the plain forward fragment only."""
    labels = {"fnd:" + d["label"] for d in table["library_function_descriptors"] if d["name"] == "forward_fs"}
    found = set()
    for spec in table["specialized_function_descriptors"]:
        if spec["function_descriptor"] not in labels:
            continue
        constants = spec.get("constant_values", [])
        values = {c["id"]["data"]: (c["value_type"], c["value"]["data"]) for c in constants}
        if len(values) != len(constants) or values.keys() != axes.keys():
            continue
        for index, (kind, low, high) in axes.items():
            tag, value = values[index]
            expected = bool if kind == "ConstantBool" else int
            if tag != kind or type(value) is not expected or not low <= value <= high:
                break
        else:
            found.add(tuple(values[i][1] for i in axes))
    return len(found)


def _history(files, shaders, metrics, report):
    # A view persists across frame slots. Look at the first key, not views[f.view].slots[f.slot].
    use = (r"\b(?:\w*[Hh]istory|histories|hizRegistry|registries\[\w+\])_?\.(?:begin|get|read|write|invalidate)\s*\("
           r"|\b(?:views|histories)_?\s*\[")
    for path in sorted(files):
        if not path.startswith(("src/platform/metal/", "src/app/")) or not path.endswith((".cpp", ".h")):
            continue
        for match in re.finditer(r"(?:" + use + r")\s*(?:\w+\.)?(?:slot|frameSlot)_?\b", _clean(files[path])):
            report("history-slot", path, match.start(), match[0], "Check that history uses a view ID, not a frame slot.")

    # Scope the check to the named function. A comparison in a diagnostic kernel proves nothing here.
    denoise = ("viewID", "historyEpoch", "instanceGeneration", "materialRevision")
    di = ("instanceGeneration", "materialRevision")
    gi = ("materialRevision", "viewRevision")
    for path, name, op, keys in (
        ("shaders/denoise.metal", "denoiseCompatible", "!=", denoise),
        ("src/renderer/denoise_settings.cpp", "denoiseCompatible", "!=", denoise),
        ("shaders/denoise.metal", "denoise_temporal", "=", denoise),
        ("src/renderer/denoise_settings.cpp", "denoiseTemporal", "=", denoise),
        ("shaders/restir_common.h", "diCompatible", "!=", di),
        ("src/renderer/reservoir.h", "compatible", "!=", di),
        ("shaders/restir_gi.metal", "giReusable", "==", gi),
        ("src/renderer/gi_reservoir.h", "giHistoryCompatible", "==", gi),
    ):
        text = shaders[path] if path in shaders else _clean(files.get(path, ""))
        start, body = _body(text, name)
        if not body:
            continue
        metrics["history_functions"] += 1
        for key in keys:
            pairs = re.findall(r"(\w+)\." + key + r"\s*" + op + r"\s*(\w+)\." + key + r"\b", body)
            if not any(left != right for left, right in pairs):
                report("history-key", path, start, name,
                       f"Check {name}: no distinct .{key} {op} .{key} pair found.")


def _body(text, name):
    """Match ordinary definitions and wrapped MSL names such as DN_FN(denoiseCompatible)."""
    fn = re.search(r"\b" + name + r"\)?\s*\([^;{}]*\)\s*\{", text)
    if fn:
        depth = 1
        for brace in re.compile(r"[{}]").finditer(text, fn.end()):
            depth += 1 if brace[0] == "{" else -1
            if depth == 0:
                return fn.end(), text[fn.end():brace.start()]
    return 0, ""


def _walk_history(files, shaders, report):
    path = "shaders/subsurface_accumulate.metal"
    start, body = _body(shaders.get(path, ""), "subsurface_accumulate")
    # A same-material test in the neighbour loop says nothing about the reprojected pixel.
    read = body.find("termHistory.read")
    blend = body.find("mix(", read)
    if 0 <= read < blend and "saUnpack(" in body[read:blend] and "saPack(" in body[blend:]:
        compared = re.search(r"\bmaterial\s*(?:==|!=)|(?:==|!=)\s*material\b|sssHistoryAccepts\([^;]*\bmaterial\b",
                             body[read:blend])
        stored = re.search(r"(?:saPack\(|gainOut\.write\()[^;]*\bmaterial\b", body[blend:])
        if not compared or not stored:
            report("history-material", path, start + read, "subsurface_accumulate",
                   "Check equal-depth reuse. Expected the material stored and compared after the history read.")

    path = "src/platform/metal/visibility_renderer.cpp"
    source = _clean(files.get(path, ""))
    header = _clean(files.get("src/platform/metal/visibility_renderer.h", ""))
    pairs = re.search(r"array\s*<\s*MTL::Texture\s*\*\s*,\s*2\s*>\s*histTerm_[^;]*\bhistGain_", header)
    if pairs and "temporal.viewIndex" in source and re.search(r"\bhistCur_\s*\^=\s*1u?\b", source):
        shared = re.search(r"bindTexture\(\s*hist(Term|Gain)Prev_,\s*hist\1_\[histCur_\s*\^", source)
        if shared:
            report("history-view", path, shared.start(), "histCur_",
                   "Walk history ping-pong has no visible view key. Check that A1 reads A0 after A0, B0.")
