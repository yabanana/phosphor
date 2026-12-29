"""Small, source-linked obligations for Phosphor. No preprocessing or execution."""
import re

from tree_sitter import Parser, Query, QueryCursor
import z3

from proofs import Obligation
from structure import CPP, text, tokens
from unsigned_expr import translate

GRAPH = "src/rendergraph/render_graph.h"
ALIAS = "src/rendergraph/aliasing.h"
DENOISE = "src/renderer/denoise_history_layout.h"
TYPES = "src/core/types.h"
GPU_TYPES = "src/renderer/gpu_types.h"
SOURCES = {"lifetime": (GRAPH, TYPES), "ranges": (ALIAS, GRAPH, TYPES),
           "denoise": (DENOISE, GPU_TYPES, TYPES)}
PATHS = frozenset(path for paths in SOURCES.values() for path in paths)


def unique(items, label):
    matches = list(items)
    if len(matches) != 1 or matches[0].has_error:
        raise ValueError(f"Expected one unambiguous definition of {label}")
    return matches[0]


def nodes(files, path, pattern):
    if path not in files:
        raise ValueError(f"Missing source: {path}")
    root = Parser(CPP).parse(files[path].encode()).root_node
    return QueryCursor(Query(CPP, pattern + " @node")).captures(root).get("node", [])


def definitions(files, path, kind, name):
    for node in nodes(files, path, f"({kind})"):
        ident = node.child_by_field_name("name")
        if kind == "function_definition":
            decl = node.child_by_field_name("declarator")
            ident = decl.child_by_field_name("declarator") if decl else None
        if text(ident) == name:
            yield node


def width(files, bits, *headers):
    name = f"u{bits}"
    pattern = "[(alias_declaration) (type_definition) (preproc_def) (preproc_function_def)]"
    expected = {TYPES: f"uint{bits}_t", GPU_TYPES: "uint"}
    for path in (TYPES, *headers):
        declarations = [node for node in nodes(files, path, pattern)
                        if text(node.child_by_field_name("name")) == name
                        or any(name in tokens(d) for d in node.children_by_field_name("declarator"))]
        if path not in expected and not declarations:
            continue
        decl = unique(declarations, f"{name} in {path}")
        if path not in expected or decl.type != "alias_declaration" or text(decl.child_by_field_name("type")) != expected[path]:
            raise ValueError(f"Unexpected {name} definition in {path}")


def fields(files, struct, names, bits, *headers):
    width(files, bits, GRAPH, *headers)
    node = unique(definitions(files, GRAPH, "struct_specifier", struct), struct)
    body = node.child_by_field_name("body")
    if not body:
        raise ValueError(f"Missing body for {struct}")
    members = body.named_children
    for name in names:
        field = unique((field for field in members if text(field.child_by_field_name("declarator")) == name), name)
        decl = "".join(tokens(field)).split("=")[0].rstrip(";")
        if decl != f"u{bits}{name}":
            raise ValueError(f"Expected u{bits} {struct}::{name}")


def expression(files, path, signature, owner=None):
    """Fail closed on changed parameter order/types, scope, statements or return type."""
    name = signature.split("(")[0].split()[-1]
    fn = unique(definitions(files, path, "function_definition", name), name)
    parent = fn.parent.parent
    actual_owner = text(parent.child_by_field_name("name")) if parent else ""
    if actual_owner != (owner or "phosphor"):
        raise ValueError(f"Unexpected scope for {name}: {actual_owner}")
    decl = fn.child_by_field_name("declarator")
    actual = text(fn.child_by_field_name("type")) + "".join(tokens(decl))
    if actual != re.sub(r"\s+", "", signature):
        raise ValueError(f"Signature changed for {name}")
    body = fn.child_by_field_name("body")
    stmt = unique((c for c in body.named_children if c.type != "comment"), f"{name} body")
    if stmt.type != "return_statement":
        raise ValueError(f"Expected a single return in {name}")
    value = unique((c for c in stmt.named_children if c.type != "comment"), f"{name} expression")
    return text(value)


def boolean(source, values):
    result = translate(source, values)
    if not z3.is_bool(result):
        raise ValueError("Implicit conversion to bool is outside the proof fragment")
    return result


def unsigned(source, values):
    result = translate(source, values)
    if not z3.is_bv(result) or result.size() != 32:
        raise ValueError("Expected a u32 expression without implicit conversion")
    return result


def lifetime(files):
    fields(files, "Lifetime", ("first", "last"), 32)
    used = expression(files, GRAPH, "bool used() const", "Lifetime")
    overlaps = expression(files, GRAPH, "bool overlaps(const Lifetime& o) const", "Lifetime")
    a, b, c, d = z3.BitVecs("first last other_first other_last", 32)
    values = {"first": a, "last": b, "o.first": c, "o.last": d,
              "used()": boolean(used, {"first": a, "last": b}),
              "o.used()": boolean(used, {"first": c, "last": d})}
    result = boolean(overlaps, values)
    latest_start = z3.If(z3.UGE(a, c), a, c)
    earliest_end = z3.If(z3.ULE(b, d), b, d)
    expected = z3.ULE(latest_start, earliest_end)
    return Obligation("lifetime", [a, b, c, d], z3.BoolVal(True),
                      z3.And(values["used()"] == z3.ULE(a, b), result == expected),
                      result == z3.ULT(latest_start, earliest_end),
                      "Inclusive pass lifetimes, including unused intervals; control drops shared endpoints.",
                      SOURCES["lifetime"])


def ranges(files):
    fields(files, "Placement", ("offset", "size"), 64, ALIAS)
    body = expression(files, ALIAS, "bool rangesIntersect(const Placement& a, const Placement& b)", "phosphor::rg")
    a, n, b, m = z3.BitVecs("a_offset a_size b_offset b_size", 64)
    actual = boolean(body, {"a.offset": a, "a.size": n, "b.offset": b, "b.size": m})
    # Compute mathematical endpoints with a spare bit, independently from the C++ sum.
    x, size_x, y, size_y = (z3.ZeroExt(1, v) for v in (a, n, b, m))
    end_x, end_y = x + size_x, y + size_y
    domain = z3.And(n != 0, m != 0, z3.ULT(end_x, 2**64), z3.ULT(end_y, 2**64))
    start = z3.If(z3.UGE(x, y), x, y)
    end = z3.If(z3.ULE(end_x, end_y), end_x, end_y)
    return Obligation("ranges", [a, n, b, m], domain, actual == z3.ULT(start, end),
                      actual == z3.ULE(start, end),
                      "Nonempty half-open byte ranges, both ends fit u64; control counts adjacency.",
                      SOURCES["ranges"])


def denoise(files):
    width(files, 32, DENOISE, GPU_TYPES)
    # The pre-lobe and lobe-enabled record formats have different flags fields.
    modern = "SPECULAR_SAMPLE_LOBE_SHIFT" in files[GPU_TYPES] or "denoiseStateLobe" in files[DENOISE]
    layout = {"length": (0, 16), "flags": (16, 4 if modern else 8), "path": (24, 7), "valid": (31, 1)}
    if modern:
        layout["lobe"] = (20, 3)
    params = "u32 length, u32 flags, u32 path, u32 valid" + (", u32 lobe = 0u" if modern else "")
    pack = expression(files, DENOISE, f"u32 denoisePackState({params})")
    inputs = {field: z3.BitVec(field, 32) for field in layout}
    packed = unsigned(pack, inputs)
    domain = []
    properties = []
    word = z3.BitVec("word", 32)
    for field, (shift, bits) in layout.items():
        domain.append(z3.ULT(inputs[field], 1 << bits))
        unpack = expression(files, DENOISE, f"u32 denoiseState{field.title()}(u32 state)")
        reference = z3.Extract(shift + bits - 1, shift, word)
        properties.append(unsigned(unpack, {"state": word}) == z3.ZeroExt(32 - bits, reference))
        properties.append(unsigned(unpack, {"state": packed}) == inputs[field])
    if modern:
        properties.append(z3.Extract(23, 23, packed) == 0)
    version = "lobe, flags:4, bit 23 zero" if modern else "legacy, flags:8"
    return Obligation("denoise", [*inputs.values(), word], z3.And(*domain), z3.And(*properties),
                      z3.LShR(packed, 30) == inputs["valid"],
                      f"{version}. Decode every u32 and recover all in-range fields after packing. Control shifts valid by 30.",
                      SOURCES["denoise"])


CASES = {"lifetime": lifetime, "ranges": ranges, "denoise": denoise}
