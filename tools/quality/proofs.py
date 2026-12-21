"""Prove a contract by refutation. Require a satisfiable domain and a detected negative control."""
from dataclasses import dataclass
from hashlib import sha256
import json
import re

import z3


@dataclass(frozen=True)
class Obligation:
    name: str
    variables: list
    requires: z3.BoolRef
    ensures: z3.BoolRef
    mutant: z3.BoolRef
    scope: str
    sources: tuple = ()


def unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate key {key}")
        result[key] = value
    return result


def decode(raw):
    if len(raw) > 1024 * 1024:
        raise ValueError("Expected a small JSON model (at most 1 MiB)")
    data = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(data, dict):
        raise ValueError("A model must be a JSON object")
    return data


def load(path):
    return decode(path.read_bytes())


def timeline(_files):
    """One view on one ordered queue. Observe accept/reject and required completion only."""
    reader, writer, frontier, submission = z3.BitVecs("reader writer frontier submission", 64)
    writing = z3.Bool("writing")

    def largest(a, b):
        return z3.If(z3.UGE(a, b), a, b)

    # Each accepted operation changes only its own counter in the full model.
    accepted = z3.And(z3.UGE(submission, reader), z3.UGE(submission, writer))
    next_read = z3.If(z3.And(accepted, z3.Not(writing)), submission, reader)
    next_write = z3.If(z3.And(accepted, writing), submission, writer)
    reduced_accept = z3.UGE(submission, frontier)
    reduced_next = z3.If(reduced_accept, submission, frontier)
    invariant = frontier == largest(reader, writer)
    initial = z3.simplify(z3.substitute(invariant, *((v, z3.BitVecVal(0, 64)) for v in (reader, writer, frontier))))
    step = z3.And(accepted == reduced_accept, reduced_next == largest(next_read, next_write))
    # From zero one write reaches any chosen u64. For two different frontiers
    # the smaller request is accepted only by the lower frontier.
    reachable = z3.substitute(reduced_next, (frontier, z3.BitVecVal(0, 64))) == submission
    smaller = z3.If(z3.ULT(frontier, submission), frontier, submission)
    distinct = z3.Implies(frontier != submission, z3.UGE(smaller, frontier) != z3.UGE(smaller, submission))
    return Obligation("timeline", [reader, writer, frontier, submission, writing], invariant,
                      z3.And(initial, step, reachable, distinct), accepted == z3.UGE(submission, writer),
                      "Single ordered timeline model: exact frontier needs 64 bits for acceptance and max only.")


def predicate(form, variables):
    # Accept a term, never a command stream, quoted symbols, comments or file directives.
    if not isinstance(form, str) or not re.fullmatch(r"[\w\s().+*/=<>~#-]+", form, re.ASCII):
        raise ValueError("Expected a single SMT-LIB Boolean expression")
    depth = 0
    for char in form:
        depth += int(char == "(") - int(char == ")")
        if depth < 0 or depth > 128:
            raise ValueError("Invalid SMT-LIB expression nesting")
    if depth or re.search(r"\(\s*(?:forall|exists|lambda|let|as|match|par)\b", form):
        raise ValueError("Expected a balanced quantifier-free expression without local definitions")
    try:
        expressions = z3.parse_smt2_string(f"(assert {form})", decls=variables)
    except z3.Z3Exception as error:
        raise ValueError(f"Invalid predicate: {error}") from error
    if len(expressions) != 1 or not z3.is_bool(expressions[0]):
        raise ValueError("Expected one Boolean expression")
    return expressions[0]


def contract(data):
    keys = {"name", "variables", "requires", "ensures", "mutant"}
    if set(data) != keys or not isinstance(data["name"], str) or not data["name"].strip():
        raise ValueError(f"Expected a named contract with fields {sorted(keys)}")
    fields = data["variables"]
    if not isinstance(fields, dict) or not fields:
        raise ValueError("Declare the input variables")
    sorts = {"bool": z3.BoolSort(), "int": z3.IntSort(), "real": z3.RealSort(),
             "u32": z3.BitVecSort(32), "u64": z3.BitVecSort(64),
             "f16": z3.Float16(), "f32": z3.Float32(), "f64": z3.Float64()}
    variables = {}
    for name, kind in fields.items():
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", name) or not isinstance(kind, str) or kind not in sorts:
            raise ValueError(f"Invalid identifier or type for {name}")
        variables[name] = z3.Const(name, sorts[kind])
    terms = [predicate(data[key], variables) for key in ("requires", "ensures", "mutant")]
    return Obligation(data["name"], list(variables.values()), *terms, scope="Supplied SMT model only")


def witness(solver, variables):
    model = solver.model()
    values = {}
    for var in variables:
        value = model.eval(var, model_completion=True)
        if z3.is_int_value(value) or z3.is_bv_value(value):
            values[str(var)] = value.as_long()
        elif z3.is_bool(value):
            values[str(var)] = z3.is_true(value)
        else:
            values[str(var)] = value.sexpr()
    return values


def check(case, timeout_ms, emit_smt):
    if not 1 <= timeout_ms <= 2**31 - 1:
        raise ValueError("Solver timeout must fit a positive signed 32-bit value in ms")
    result = dict(name=case.name, status="incomplete", scope=case.scope, sources=case.sources,
                  kind="source-expression" if case.sources else "model")
    solver = z3.Solver()
    solver.set(timeout=timeout_ms)
    solver.add(case.requires)
    for key, extra in (("domain", True), ("proof", z3.Not(case.ensures)), ("control", z3.Not(case.mutant))):
        solver.push()
        solver.add(extra)
        if key == "proof":
            query = solver.sexpr() + "(check-sat)\n"
            result["query_sha256"] = sha256(query.encode()).hexdigest()
            if emit_smt:
                result["smt2"] = query
        answer = solver.check()
        result[key] = str(answer)
        if answer == z3.unknown:
            result["reason"] = f"{key}: {solver.reason_unknown()}"
            return result
        if key == "domain" and answer == z3.unsat:
            result["reason"] = "Inconsistent assumptions (empty domain)"
            return result
        if key == "proof" and answer == z3.sat:
            result.update(status="fail", counterexample=witness(solver, case.variables),
                          reason="Counterexample to the requested guarantee")
            return result
        if key == "control":
            if answer == z3.unsat:
                result["reason"] = "The negative control survived under these assumptions"
                return result
            result.update(status="pass", control_witness=witness(solver, case.variables))
        solver.pop()
    return result
