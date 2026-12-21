"""Independent controls for the solver and its boundary with source text."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import z3

import proofs
import source_proofs

ROOT = Path(__file__).resolve().parents[3]
MAX = 2**32 - 1


def sources():
    return {path: (ROOT / path).read_text() for path in source_proofs.PATHS}


class Proofs(unittest.TestCase):
    def setUp(self):
        self.spec = dict(name="Increment", variables={"x": "u32"},
                         requires="(bvult x #xffffffff)",
                         ensures="(bvugt (bvadd x #x00000001) x)",
                         mutant="(bvugt (bvadd x #x00000000) x)")

    def verify(self, **changes):
        return proofs.check(proofs.contract({**self.spec, **changes}), 3000, True)

    def test_domain_and_control_are_required(self):
        self.assertEqual(self.verify(requires="false")["status"], "incomplete")
        self.assertEqual(self.verify(mutant="true")["status"], "incomplete")
        with patch.object(z3.Solver, "check", return_value=z3.unknown):
            self.assertEqual(self.verify()["status"], "incomplete")

    def test_u32_overflow_and_smt_replay(self):
        ok = self.verify()
        self.assertEqual(ok["status"], "pass")
        self.assertEqual(ok["proof"], "unsat")
        self.assertIn("x", ok["control_witness"])
        solver = z3.Solver()
        solver.from_string(ok["smt2"])
        self.assertEqual(solver.check(), z3.unsat)
        bad = self.verify(requires="true")
        self.assertEqual(bad["status"], "fail")
        self.assertEqual(bad["counterexample"], {"x": MAX})

    def test_accept_only_expressions(self):
        for text in ("true) (reset) (assert true", "(exit)", "true; false", "x", "true false", ""):
            with self.subTest(expression=text), self.assertRaises(ValueError):
                self.verify(ensures=text)
        with self.assertRaises(ValueError):
            self.verify(typo="x")

    def test_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.json"
            path.write_text('{"inputs":1,"inputs":2}')
            with self.assertRaises(ValueError):
                proofs.load(path)

    def test_source_contracts(self):
        files = sources()
        for name, builder in source_proofs.CASES.items():
            with self.subTest(name=name):
                outcome = proofs.check(builder(files), 4000, False)
                self.assertEqual(outcome["status"], "pass", outcome)

    def test_meeting_at_one_pass_is_not_disjoint(self):
        files = sources()
        path = source_proofs.GRAPH
        files[path] = files[path].replace("first <= o.last", "first < o.last")
        outcome = proofs.check(source_proofs.lifetime(files), 3000, False)
        self.assertEqual(outcome["status"], "fail")
        values = outcome["counterexample"]
        self.assertEqual(values["first"], values["other_last"])

    def test_bytes_touching_are_not_overlapping(self):
        files = sources()
        path = source_proofs.ALIAS
        files[path] = files[path].replace("a.offset < b.offset", "a.offset <= b.offset")
        outcome = proofs.check(source_proofs.ranges(files), 3000, False)
        self.assertEqual(outcome["status"], "fail")
        point = outcome["counterexample"]
        self.assertEqual(point["a_offset"], point["b_offset"] + point["b_size"])

    def test_layout_guards_both_pack_and_unpack(self):
        for old, new in (("<< 24", "<< 23"), ("state >> 31", "state >> 30")):
            files = sources()
            path = source_proofs.DENOISE
            files[path] = files[path].replace(old, new)
            outcome = proofs.check(source_proofs.denoise(files), 3000, False)
            self.assertEqual(outcome["status"], "fail")

    def test_shadowed_or_missing_type_is_incomplete(self):
        import formal
        path = source_proofs.GRAPH
        for alias in ("using u32 = int32_t;", "typedef signed int u32;", "#define u32 int"):
            files = sources()
            files[path] = files[path].replace("struct Lifetime {", "struct Lifetime {\n" + alias + "\n")
            self.assertEqual(formal.verify(files, "lifetime")["status"], "incomplete", alias)
        files[path] = "struct Lifetime;"
        self.assertEqual(formal.verify(files, "lifetime")["status"], "incomplete")
        for alias in ("using u64 = int64_t;", "typedef signed long u64;"):
            files = sources()
            files[path] = files[path].replace("struct Placement {", "struct Placement { " + alias)
            self.assertEqual(formal.verify(files, "ranges")["status"], "incomplete", alias)
        files = sources()
        files[source_proofs.ALIAS] = files[source_proofs.ALIAS].replace("namespace phosphor::rg {", "")
        self.assertEqual(formal.verify(files, "ranges")["status"], "incomplete")
        files = sources()
        gpu = source_proofs.GPU_TYPES
        files[gpu] = files[gpu].replace("using u32 = uint;", "/*\nusing u32 = uint;\n*/\nusing u32 = ushort;")
        self.assertEqual(formal.verify(files, "denoise")["status"], "incomplete")

    def test_unsupported_source_is_not_silently_assumed(self):
        for old, new in [("u32 first", "int first"), ("return used()", "audit(); return used()"),
                         ("const Lifetime& o", "const Other& o"), ("first <= last", "custom(first, last)"),
                         ("first <= last", "first")]:
            files = sources()
            path = source_proofs.GRAPH
            files[path] = files[path].replace(old, new)
            with self.subTest(mutation=new), self.assertRaises(ValueError):
                source_proofs.lifetime(files)
