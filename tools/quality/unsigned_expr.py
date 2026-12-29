"""Translate the pure unsigned C++ fragment used by the source proofs."""

import operator
import re

from tree_sitter import Parser
import z3

from structure import CPP, text, tokens


UNSIGNED = {
    "+": operator.add, "&": operator.and_, "|": operator.or_,
    "<": z3.ULT, "<=": z3.ULE, ">": z3.UGT, ">=": z3.UGE,
}
BOOLEAN = {"&&": z3.And, "||": z3.Or}


def _operands(node, count):
    args = [child for child in node.named_children if child.type != "comment"]
    if len(args) != count:
        raise ValueError(f"expected {count} operands in {text(node)}")
    return args


def _unwrapped(node):
    while node.type == "parenthesized_expression":
        node, = _operands(node, 1)
    return node


def _literal(node, *, shift=False):
    raw = text(node)
    match = re.fullmatch(r"(0|[1-9][0-9]*|0[xX][0-9a-fA-F]+)([uU]?)", raw)
    if node.type != "number_literal" or not match or not (shift or match[2]):
        raise ValueError(f"expected unsigned literal or constant shift count, got {raw}")
    number = int(match[1], 0)
    if number >= (32 if shift else 2**32):
        raise ValueError(f"out of range literal: {raw}")
    return number


def _symbol(node, values):
    key = "".join(tokens(node))
    value = values.get(key)
    if node.type == "call_expression":
        if key in {"used()", "o.used()"} and z3.is_bool(value):
            return value
        raise ValueError(f"unknown or non-boolean call: {key}")
    if node.type == "field_expression" and not re.fullmatch(r"\w+\.\w+", key):
        raise ValueError(f"unsupported field: {key}")
    if z3.is_bool(value) or (z3.is_bv(value) and value.size() in (32, 64)):
        return value
    raise ValueError(f"unknown symbol or unsupported type: {key}")


def _binary(op, left, right):
    if left.sort() != right.sort():
        raise ValueError(f"implicit conversion in {op}")
    if op == "==":
        return left == right
    if op == "!=":
        return left != right
    operations = BOOLEAN if z3.is_bool(left) else UNSIGNED
    if op not in operations:
        raise ValueError(f"unsupported {left.sort()} operator: {op}")
    return operations[op](left, right)


def _shift(op, left, rhs):
    if not z3.is_bv(left) or left.size() != 32:
        raise ValueError("only u32 shifts are supported")
    count = _literal(_unwrapped(rhs), shift=True)
    return left << count if op == "<<" else z3.LShR(left, count)


def _parse(expression):
    # A trailing line comment must not consume the synthetic semicolon.
    if not isinstance(expression, str) or "\\" in expression or "\0" in expression:
        raise ValueError("invalid expression or unsupported line splicing")
    expression = re.sub(r"\r\n?", "\n", expression)
    root = Parser(CPP).parse(f"return {expression}\n;".encode()).root_node
    if root.has_error or root.child_count != 1 or root.children[0].type != "return_statement":
        raise ValueError(f"expected one complete expression: {expression}")
    operand, = _operands(root.children[0], 1)
    return operand


def translate(expression: str, values: dict[str, z3.ExprRef]) -> z3.ExprRef:
    """Parse one expression. Bind fields and pure calls by spelling, e.g. o.last and used()."""
    def visit(node):
        node = _unwrapped(node)
        if node.type in {"identifier", "field_expression", "call_expression"}:
            return _symbol(node, values)
        if node.type == "number_literal":
            return z3.BitVecVal(_literal(node), 32)
        if node.type == "conditional_expression":
            condition, yes, no = map(visit, _operands(node, 3))
            if yes.sort() != no.sort():
                raise ValueError("implicit conversion in conditional")
            return z3.If(condition if z3.is_bool(condition) else condition != 0, yes, no)
        if node.type == "binary_expression":
            lhs, rhs = _operands(node, 2)
            left = visit(lhs)
            op = text(node.child_by_field_name("operator"))
            if op in {"<<", ">>"}:
                return _shift(op, left, rhs)
            return _binary(op, left, visit(rhs))
        raise ValueError(f"unsupported expression: {text(node)}")

    try:
        return visit(_parse(expression))
    except (z3.Z3Exception, RecursionError) as error:
        raise ValueError(f"unsupported expression: {error}") from error
