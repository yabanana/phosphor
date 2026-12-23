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


def default_comparable_types(files, parser, equality):
    types = set()
    for path, body in files.items():
        if path.startswith("src/") and "operator" in body and "default" in body:
            for _, match in equality.matches(parser.parse(body.encode()).root_node):
                if b"".join(match["op"][0].text.split()) == b"operator==":
                    types.add(match["type"][0].text)
    return types


def compared_designators(files):
    """Match individual initializers, never exempt a field spelling across unrelated types."""
    candidates = {p: body for p, body in files.items()
                  if p.startswith("src/") and re.search(r'[{,]\s*\.\s*\w+\s*=', body)}
    if not candidates:
        return

    from tree_sitter import Parser, Query, QueryCursor
    from structure import CPP

    parser = Parser(CPP)
    equality = QueryCursor(Query(CPP, """
        (struct_specifier name: (type_identifier) @type body: (field_declaration_list
          (function_definition declarator: (function_declarator declarator: (operator_name) @op)
            (default_method_clause))))
    """))
    declarations = QueryCursor(Query(CPP, """
        (declaration type: (type_identifier) @type declarator: (init_declarator
          declarator: (identifier) @name value: (initializer_list) @fields)) @decl
    """))
    comparisons = QueryCursor(Query(CPP, """
        (binary_expression left: (identifier) @operand operator: ["==" "!="])
        (binary_expression operator: ["==" "!="] right: (identifier) @operand)
    """))
    types = default_comparable_types(files, parser, equality)
    for path, body in candidates.items():
        for _, match in declarations.matches(parser.parse(body.encode()).root_node):
            decl = match["decl"][0]
            if match["type"][0].text not in types or decl.parent.type != "compound_statement":
                continue
            operands = comparisons.captures(decl.parent).get("operand", [])
            name = match["name"][0].text
            if not any(o.start_byte >= decl.end_byte and o.text == name for o in operands):
                continue
            for pair in match["fields"][0].named_children:
                field = pair.child_by_field_name("designator")
                if field and field.type == "field_designator" and not field.has_error:
                    yield path, field.start_point.row + 1, field.named_children[-1].text.decode()


def source_checks(path, text):
    code = strip_comments(text)
    if not re.search(r'\b(?:PHOSPHOR_SOURCE_DIR\b|(?:readSource|readFile|withoutSpaces|repoText)\s*\()', code):
        return
    # Compare each needle separately, including repeated occurrences on the same line.
    pattern = (r'(?:\bcountOf\s*\(\s*\w+\s*,|(?:\b\w+\s*)?\.\s*(?:find|rfind|contains)\s*\()'
               r'\s*"((?:\\.|[^"\\])*)"(?:\s*\)(?:\s*(?:[!=<>]=|[<>])\s*[\w:]+)?)?')
    for match in re.finditer(pattern, code):
        if re.search(r'[;({=]|->|::', match[1]):
            symbol = re.sub(r'\s+', '', match[0])
            yield finding("test.source-coupling", path, code.count("\n", 0, match.start()) + 1,
                          "Source-string check. Verify the behavior survives a rename.", symbol)


def member_usage(path, text, written, read, compared):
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
                if compared[path, number, name]:
                    compared[path, number, name] -= 1
                else:
                    written[name].append((path, number))
            else:
                read.add(name)
    return packed


def review_signals(files):
    findings = []
    written, read = defaultdict(list), set()
    compared = Counter(compared_designators(sources(files)))
    pins = dense = 0
    for path, text in files.items():
        if not path.endswith((".cpp", ".cc", ".cxx", ".h", ".hpp", ".mm", ".metal", ".inc")):
            continue
        if path.startswith("tests/"):
            for check in source_checks(path, text):
                findings.append(check)
                pins += 1
        elif path.startswith(("src/", "shaders/")):
            packed = member_usage(path, text, written, read, compared)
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
    limits = [
        "Field reads and struct types match by name. Default equality covers explicit struct locals "
        "compared directly after designated initialization. No overload, shadowing or alias resolution.",
        "Source checks match literal searches in tests with source-reading markers. No data flow analysis.",
    ]
    return {"metrics": {"source_string_checks": pins, "packed_lines": dense,
                        "possible_write_only": len(written.keys() - read)},
            "review_signal_limits": limits, "findings": findings}
