"""Estimate host structure from unexpanded C++ source, independent of a build."""

from collections import Counter, defaultdict
from graphlib import CycleError, TopologicalSorter
from itertools import combinations
import re

from tree_sitter import Language, Parser, Query, QueryCursor
import tree_sitter_cpp

from snapshot import generated


CPP = Language(tree_sitter_cpp.language())
DEFINITIONS = Query(CPP, """
    (function_definition body: (_)) @function
    [(class_specifier body: (_)) (struct_specifier body: (_))] @class
    (translation_unit (declaration) @storage)
    (declaration_list (declaration) @storage)
    (declaration (storage_class_specifier)) @storage
    (field_declaration (storage_class_specifier)) @storage
    [(ERROR) (MISSING)] @error
""")
TYPE_NAMES = Query(CPP, "(type_identifier) @type")
LOOPS = {"for_statement", "for_range_loop", "while_statement", "do_statement"}
CONTROL = LOOPS | {"if_statement", "conditional_expression", "switch_statement", "catch_clause"}
GETTER_WORK = dict.fromkeys(LOOPS, "loop") | {"new_expression": "new"}
GETTER = re.compile(r"(?:get[A-Z_].*|get|size|count|length|capacity|data|empty|value)$")


def text(node):
    return node.text.decode("utf-8") if node else ""


def type_names(node):
    if node is None:
        return set()
    return {text(t) for t in QueryCursor(TYPE_NAMES).captures(node).get("type", [])}


def qualified(node, name):
    parts = [name]
    parent = node.parent
    while parent:
        if parent.type in {"namespace_definition", "struct_specifier", "class_specifier"}:
            parts.append(text(parent.child_by_field_name("name")) or "(anonymous)")
        elif parent.type == "function_definition":
            parts.append(text(declarator(parent.child_by_field_name("declarator"))))
        parent = parent.parent
    return "::".join(reversed(parts))


def declarator(node):
    """Peel pointers, references and parenthesized declarators, including callbacks."""
    while node and node.type.endswith("_declarator"):
        node = node.child_by_field_name("declarator") or next(
            (c for c in node.named_children if c.type.endswith(("_declarator", "identifier"))), None)
    return node


def tokens(node, omit=None):
    if node == omit or node.type == "comment":
        return
    if not node.child_count:
        yield text(node)
    for child in node.children:
        yield from tokens(child, omit)


def identity(fn):
    dec = fn.child_by_field_name("declarator")
    while dec and dec.type in {"reference_declarator", "pointer_declarator"}:
        dec = next((c for c in dec.named_children if c.type.endswith("_declarator")), None)
    if not dec:
        return None
    if dec.type == "operator_cast":
        name = "operator " + text(dec.child_by_field_name("type"))
        dec = dec.child_by_field_name("declarator")
    else:
        name = text(dec.child_by_field_name("declarator"))
    params = dec.child_by_field_name("parameters") if dec else None
    if not name or not params:
        return None
    name = qualified(fn, name)
    types, names = [], []
    for arg in params.children:
        if arg.type == "...":
            types.append("...")
        elif arg.type.endswith("parameter_declaration") and text(arg) != "void":
            ident = declarator(arg.child_by_field_name("declarator"))
            names.append((text(ident), "maybe_unused" in text(arg)))
            types.append(" ".join(t for c in arg.children if c.type != "=" and
                                  c != arg.child_by_field_name("default_value") for t in tokens(c, ident)))
    suffix = "".join(text(c) for c in dec.named_children if c.type in {"type_qualifier", "ref_qualifier"})
    return name, f"{name}({', '.join(types)}){suffix}", names, len(types)


def warning(path, node, symbol, rule, message):
    return dict(rule="cpp." + rule, path=path, line=node.start_point.row + 1, symbol=symbol,
                severity="warning", message=message)


def storage_warnings(path, decl):
    if decl.has_error or text(decl).startswith("PHOSPHOR_GPU_CONSTANT "):
        return
    qualifiers = {text(c) for c in decl.named_children if c.type in {"type_qualifier", "storage_class_specifier"}}
    if qualifiers & {"const", "constexpr", "extern", "thread_local"}:
        return
    if "static" not in qualifiers and decl.parent.type not in {"translation_unit", "declaration_list"}:
        return
    for d in decl.children_by_field_name("declarator"):
        # Skip function declarations, including functions returning pointers.
        while d and d.type in {"init_declarator", "pointer_declarator"}:
            d = d.child_by_field_name("declarator")
        if d and d.type in {"identifier", "field_identifier"}:
            yield warning(path, d, qualified(decl, text(d)), "shared-mutable-state",
                          "Non-const static storage. Check ownership and synchronization.")


def forwards(body, names):
    statements = [n for n in body.named_children if n.type != "comment"]
    if len(statements) != 1 or statements[0].type not in {"return_statement", "expression_statement"}:
        return False
    call = statements[0].named_children[0] if statements[0].named_child_count else None
    if not call or call.type != "call_expression":
        return False
    if "(" in text(call.child_by_field_name("function")):
        return False
    args = call.child_by_field_name("arguments")
    return [text(a) for a in args.named_children if a.type != "comment"] == [n for n, _ in names]


def control_cost(node, depth):
    """Return additional paths, cognitive cost and nesting for child nodes."""
    kind = node.type
    if kind in CONTROL:
        chained = kind == "if_statement" and node.parent.type == "else_clause"
        return int(kind != "switch_statement"), 1 if chained else depth + 1, depth + 1
    if kind == "else_clause":
        # The if's depth already includes its alternative.
        first = next((c for c in node.named_children if c.type != "comment"), None)
        if first and first.type == "if_statement":
            return 0, 0, depth - 1
        return 0, 1, depth
    if kind == "case_statement" and node.child_by_field_name("value"):
        return 1, 0, depth
    if kind == "lambda_expression":
        return 0, 0, depth + 1
    if kind == "goto_statement":
        return 0, 1, depth
    if kind == "binary_expression":
        op = text(node.child_by_field_name("operator"))
        if op in {"&&", "||", "and", "or"}:
            same = node.parent.type == kind and op == text(node.parent.child_by_field_name("operator"))
            return 1, int(not same), depth
    return 0, 0, depth


def body_metrics(fn, roots):
    """Summarize a function in one traversal, including its initializers and lambdas."""
    stack = [(node, 0) for node in roots]
    decisions = cognitive = statements = nesting = 0
    identifiers, sites, work = set(), [], set()
    types = type_names(fn.child_by_field_name("type")) | type_names(fn.child_by_field_name("declarator"))
    while stack:
        node, depth = stack.pop()
        kind = node.type
        if kind in {"function_definition", "comment"}:
            continue
        if kind in {"declaration", "for_range_loop"} or (
                kind.endswith("_statement") and kind != "compound_statement"):
            statements += 1
        cc, effort, depth = control_cost(node, depth)
        decisions += cc
        cognitive += effort
        nesting = max(nesting, depth)
        if kind == "identifier" or (kind == "field_identifier" and node.parent.type == "field_initializer"):
            identifiers.add(text(node))
        elif kind == "type_identifier":
            # Engine e(seed) can parse as a function declaration with parameter type "seed".
            if node.parent.type == "parameter_declaration":
                identifiers.add(text(node))
            else:
                types.add(text(node))
        elif kind == "field_expression" and text(node.child_by_field_name("argument")) == "this":
            identifiers.add(text(node.child_by_field_name("field")))
        elif kind == "call_expression":
            sites.append(node)
        elif kind in GETTER_WORK:
            work.add(GETTER_WORK[kind])
        stack.extend((child, depth) for child in node.named_children)
    metrics = dict(cyclomatic=decisions + 1, cognitive=cognitive, statements=statements, nesting=nesting,
                   _ids=identifiers, _types=types)
    return metrics, sites, work


def call_usage(sites):
    calls, receivers, getters = set(), set(), Counter()
    for node in sites:
        target = node.child_by_field_name("function")
        call = text(target)
        calls.add(call)
        if target.type == "field_expression":
            receivers.add(text(target.child_by_field_name("argument")))
            field = text(target.child_by_field_name("field"))
            args = node.child_by_field_name("arguments")
            if re.fullmatch(r"get[A-Z_].*|count", field) and args and not args.named_child_count:
                getters[call] += 1
    return calls, receivers - {"this"}, getters


def profile(path, fn, identity_data, findings):
    name, signature, names, count = identity_data
    body = fn.child_by_field_name("body")
    initializers = [c for c in fn.named_children if c.type == "field_initializer_list"]
    metrics, sites, work = body_metrics(fn, [body, *initializers])
    calls, receivers, getters = call_usage(sites)

    if not fn.has_error:
        def flag(rule, message):
            findings.append(warning(path, fn, name, rule, message))

        for arg, optional in names:
            if arg and not optional and arg not in metrics["_ids"]:
                flag("unused-parameter", f"No body or initializer reference to parameter '{arg}'. Check the contract.")
        if not initializers and forwards(body, names):
            flag("forwarding-wrapper", "Single call forwards all arguments unchanged. Check the boundary it protects.")
        work.update(calls & {"std::find", "std::find_if", "std::count", "std::count_if", "std::accumulate"})
        if not count and work and GETTER.fullmatch(name.split("::")[-1]):
            flag("getter-work", f"Getter contains {', '.join(sorted(work))}. Check cost at its callers.")
        for call, repeats in sorted(getters.items()):
            if repeats > 1:
                flag("repeated-getter", f"{call}() appears {repeats} times. Check cost and validity before reuse.")

    return dict(path=path, line=fn.start_point.row + 1, end_line=fn.end_point.row + 1,
                name=name, signature=signature, **metrics, parameters=count, fan_in=0, fan_out=len(calls),
                collaborators=len(receivers), partial=fn.has_error, _calls=calls)


def call_target(index, caller, call):
    """The nearest declaration hides outer scopes even when overloaded."""
    key = call.removeprefix("this->")
    if "." in key or "->" in key:
        return None
    scopes = caller.split("::")[:-1] if not key.startswith("::") else []
    for n in range(len(scopes), -1, -1):
        candidates = index.get("::".join([*scopes[:n], key.lstrip(":")]))
        if candidates:
            return candidates[0] if len(candidates) == 1 else None
    return None


def link_calls(rows, coverage):
    """Resolve unique names only. Count edges on acyclic paths to leaves."""
    index = defaultdict(list)
    for i, row in enumerate(rows):
        index[row["name"]].append(i)
    graph = {}
    for i, row in enumerate(rows):
        targets = {call_target(index, row["name"], call) for call in row.pop("_calls")}
        targets.discard(None)
        graph[i] = targets
        for j in targets:
            rows[j]["fan_in"] += 1
    coverage["resolved_call_edges"] = sum(len(targets) for targets in graph.values())
    order = TopologicalSorter(graph)
    try:
        order.prepare()
    except CycleError:
        pass  # get_ready still exposes all nodes independent of cycles.
    depth = {}
    while order.is_active():
        ready = order.get_ready()
        for i in ready:
            depth[i] = 1 + max((depth[j] for j in graph[i]), default=-1)
        order.done(*ready)
    coverage["cyclic_or_dependent_functions"] = len(rows) - len(depth)
    return max(depth.values(), default=0)


def register_class(classes, cls):
    name = text(cls.child_by_field_name("name"))
    if not name:
        return
    fields, dependencies = classes.setdefault(qualified(cls, name), (set(), set()))
    for field in cls.child_by_field_name("body").named_children:
        if field.type == "field_declaration":
            fields.update(text(declarator(d)) for d in field.children_by_field_name("declarator")
                          if d.type != "function_declarator")
            dependencies.update(type_names(field))


def class_metrics(rows, classes):
    methods = defaultdict(list)
    for row in rows:
        owner = row["name"].rpartition("::")[0]
        ids, types = row.pop("_ids"), row.pop("_types")
        if owner in classes:
            fields, dependencies = classes[owner]
            methods[owner].append(ids & fields)
            dependencies.update(types)
    for name in sorted(methods):
        fields, dependencies = classes[name]
        uses = methods[name]
        shared = sum(not a.isdisjoint(b) for a, b in combinations(uses, 2))
        yield dict(name=name, methods=len(uses), fields=len(fields),
                   coupling=len(dependencies - {name.split("::")[-1]}),
                   method_pairs=len(uses) * (len(uses) - 1) // 2, shared_field_pairs=shared)


def analyze(files: dict[str, str]) -> dict:
    parser = Parser(CPP)
    cursor = QueryCursor(DEFINITIONS)
    functions, findings, classes = [], [], {}
    coverage = dict(parser_files=0, parse_errors={}, excluded_generated=[], skipped_definitions=[], notes=[
        "Tree-sitter C++ estimates, not clang-tidy. Unexpanded macros, all preprocessor arms, "
        "Objective-C++ parsed as C++. Recovery may miss definitions. Lambdas roll into the enclosing function.",
        "Cyclomatic counts loops, if, non-default cases, catches, ternaries and short circuits. "
        "Cognitive weights control by nesting, counts boolean runs, else and goto. Statements include declarations.",
        "Fan-out counts distinct callee spellings. Fan-in and depth (edges) use unique direct and this calls "
        "in lexical scopes. Depth excludes cycles and their callers. Receiver types and dispatch are unresolved.",
        "Collaborators count member-call receivers. Coupling counts type names. Shared-field method pairs use "
        "identifier overlap. No alias, shadowing, lifetime or runtime cost analysis.",
    ])
    for path in sorted(files):
        if not path.startswith("src/") or not path.endswith((".cpp", ".cc", ".cxx", ".h", ".hpp", ".mm")):
            continue
        if generated(files[path]):
            coverage["excluded_generated"].append(path)
            continue
        coverage["parser_files"] += 1
        root = parser.parse(files[path].encode("utf-8")).root_node
        captures = cursor.captures(root)
        if root.has_error:
            coverage["parse_errors"][path] = sorted({n.start_point.row + 1 for n in captures.get("error", [])})
        for decl in captures.get("storage", []):
            findings.extend(storage_warnings(path, decl))
        for cls in captures.get("class", []):
            register_class(classes, cls)
        for fn in sorted(captures.get("function", []), key=lambda n: n.start_byte):
            key = identity(fn)
            if key:
                functions.append(profile(path, fn, key, findings))
            else:
                coverage["skipped_definitions"].append(dict(path=path, line=fn.start_point.row + 1))

    metrics = dict(functions=len(functions), decisions=sum(f["cyclomatic"] - 1 for f in functions),
                   cognitive=sum(f["cognitive"] for f in functions), statements=sum(f["statements"] for f in functions),
                   max_call_depth=link_calls(functions, coverage), partial_functions=sum(f["partial"] for f in functions))
    for key in ("cyclomatic", "cognitive", "statements", "nesting", "parameters", "fan_in", "fan_out", "collaborators"):
        metrics["peak_" + key] = max((f[key] for f in functions), default=0)
    findings.sort(key=lambda f: (f["path"], f["line"], f["rule"], f["message"]))
    return dict(metrics=metrics, functions=functions, findings=findings, coverage=coverage,
                classes=list(class_metrics(functions, classes)))
