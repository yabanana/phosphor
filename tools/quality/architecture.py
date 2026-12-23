"""Include graph, layer boundaries and review signals tied to the Phosphor tree."""
from collections import Counter, defaultdict
import posixpath
import re

from snapshot import sources

INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]')
APPLE = ("Metal/", "QuartzCore/", "MetalFX/", "Foundation/", "AppKit/", "Cocoa/", "MetalKit/")
PORTABLE = ("src/core/", "src/options/", "src/renderer/", "src/rendergraph/", "src/scene/", "src/diagnostics/",
            "src/testbench/", "src/pipeline/")
COMMENT = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)


def strip_comments(text):
    return COMMENT.sub(lambda m: "\n" * m[0].count("\n") if m[0].startswith("/") else m[0], text)


def finding(rule, path, line, message, symbol="", severity="warning"):
    return dict(rule=rule, path=path, line=line, message=message, symbol=symbol, severity=severity)


def cycles(graph):
    """Tarjan components, so one dense include cycle produces one finding."""
    index, low, stack, active = {}, {}, [], {}

    def visit(path):
        index[path] = low[path] = len(index)
        active[path] = len(stack)
        stack.append(path)
        for dest in sorted(graph[path]):
            if dest not in index:
                yield from visit(dest)
                low[path] = min(low[path], low[dest])
            elif dest in active:
                low[path] = min(low[path], index[dest])
        if index[path] == low[path]:
            start = active[path]
            component = stack[start:]
            del stack[start:]
            for member in component:
                del active[member]
            if len(component) > 1 or path in graph[path]:
                yield sorted(component)

    for path in sorted(graph):
        if path not in index:
            yield from visit(path)


def analyze(files):
    bodies = sources(files)
    graph = {p: {} for p in bodies}
    incoming = Counter()
    findings = []
    for path, text in bodies.items():
        for number, line in enumerate(strip_comments(text).splitlines(), 1):
            match = INCLUDE.match(line)
            if not match:
                continue
            include = match[1]
            for root in (posixpath.dirname(path), "src", "shaders", ""):
                target = posixpath.normpath(posixpath.join(root, include))
                if target in graph:
                    graph[path][target] = number
                    break
            if path.startswith(PORTABLE):
                if include.startswith(APPLE) or target.startswith("src/platform/metal/"):
                    findings.append(finding("architecture.apple-in-core", path, number,
                                            f"Portable source includes {include}", include, "error"))
                elif target.startswith(("src/app/", "src/imgui/")):
                    findings.append(finding("architecture.reverse-dependency", path, number,
                                            f"Portable source depends on {target}", target))
        incoming.update(graph[path].keys())

    components = list(cycles(graph))
    for group in components:
        src = group[0]
        line = min(n for target, n in graph[src].items() if target in group)
        findings.append(finding("architecture.include-cycle", src, line,
                                "Mutually dependent files: " + ", ".join(group), src))
    nodes = [{"path": p, "includes": sorted(graph[p]), "fan_in": incoming[p], "fan_out": len(graph[p])}
             for p in sorted(graph)]
    return {"metrics": {"include_edges": sum(incoming.values()), "include_cycles": len(components),
                        "max_includes": max(map(len, graph.values()), default=0)},
            "includes": nodes, "components": components, "findings": findings}


def member_usage(path, text, written, read):
    packed = []
    for number, line in enumerate(strip_comments(text).splitlines(), 1):
        line = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
        if path.startswith("src/") and line.count(";") >= 3 and not re.search(r'\bfor\s*\(', line):
            packed.append(number)
        for field in re.finditer(r'(?:\.|->)\s*([A-Za-z_]\w*)\b\s*', line):
            name = field[1]
            tail = line[field.end():]
            if tail.startswith("("):
                continue  # Calling store.count() does not read a field named count.
            if path.startswith("src/") and tail.startswith("=") and not tail.startswith("=="):
                written[name].append((path, number))
            else:
                read.add(name)
    return packed


def review_signals(files):
    findings = []
    written, read = defaultdict(list), set()
    pins = dense = 0
    for path, text in files.items():
        if not path.endswith((".cpp", ".cc", ".cxx", ".h", ".hpp", ".mm", ".metal", ".inc")):
            continue
        if path.startswith("tests/"):
            if not re.search(r'(?:PHOSPHOR_SOURCE_DIR|readSource\(|readFile\(|withoutSpaces\()', text):
                continue
            matches = [i for i, line in enumerate(text.splitlines(), 1)
                       if re.search(r'(?:countOf\(\w+,\s*|\.find\()"[^"]*[;({]', line)]
            if matches:
                pins += len(matches)
                findings.append(finding("test.source-coupling", path, matches[0],
                                        f"{len(matches)} source-string checks. Verify the behavior survives a rename.",
                                        "source-checks"))
        elif path.startswith(("src/", "shaders/")):
            packed = member_usage(path, text, written, read)
            if packed:
                dense += len(packed)
                findings.append(finding("style.packed-effects", path, packed[0],
                                        f"{len(packed)} lines with multiple statements. Review control flow.",
                                        "packed-lines"))
    for name in sorted(written.keys() - read):
        path, line = written[name][0]
        findings.append(finding("cpp.possible-write-only", path, line,
                                f"Check {name}: writes but no explicit member read in src/ or shaders/. Check ABI, aliases and clients.",
                                name))
    return {"metrics": {"source_string_checks": pins, "packed_lines": dense,
                        "possible_write_only": len(written.keys() - read)}, "findings": findings}
