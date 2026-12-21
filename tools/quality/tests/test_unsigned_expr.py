"""Cross-check the translation against unsigned integer arithmetic."""

import unittest

from hypothesis import example, given, strategies as st
import z3

from unsigned_expr import translate


MAX = 2**32 - 1


class UnsignedExpressions(unittest.TestCase):
    @given(st.integers(0, MAX), st.integers(0, 31))
    @example(MAX, 0)
    @example(2**31, 31)
    @example(1, 31)
    def test_logical_shifts_and_wraparound(self, x, count):
        values = {"x": z3.BitVecVal(x, 32)}
        for source, expected in (
            (f"x >> ({count})", x >> count),
            (f"x << {count}u", (x << count) % 2**32),
            ("x + 1u", (x + 1) % 2**32),
            ("(x & 0x7fffffffu) | (x ? 0x80000000u : 0u)", (x % 2**31) + bool(x) * 2**31),
        ):
            self.assertEqual(z3.simplify(translate(source, values)).as_long(), expected, source)

    def test_unsigned_order_and_wraparound_at_both_widths(self):
        for width in (32, 64):
            values = {"x": z3.BitVecVal(2**width - 1, width), "y": z3.BitVecVal(1, width)}
            for source in ("x > y", "x >= y", "y < x", "y <= x", "y != x", "x + y < y"):
                self.assertTrue(z3.is_true(z3.simplify(translate(source, values))), source)

    def test_pure_symbols_and_comments(self):
        a, b = z3.Bools("a b")
        x, y = z3.BitVecs("x y", 32)
        values = {"used()": a, "o.used()": b, "first": x, "o.last": y}
        source = "used() && o. /* note */ used () || first == o . last // trailing"
        self.assertTrue(translate(source, values).eq(z3.Or(z3.And(a, b), x == y)))

    def test_line_comment_stops_at_each_cpp_line_ending(self):
        for newline in ("\r", "\n", "\r\n"):
            value = translate(f"1u // note{newline}+ 2u", {})
            self.assertEqual(z3.simplify(value).as_long(), 3)

    def test_reject_partial_or_unsupported_syntax(self):
        x = z3.BitVec("x", 32)
        values = {"x": x, "other()": x, "used(x)": x, "o->x": x, "count": z3.BitVecVal(1, 32)}
        for source in ("", "/* x */", "x +", "(x", "x)", "x x", "x; x", "x; //", "x\0",
                       "x /*", "x\\\n+ 1u", "x ?: x", "x ? x : missing", "x, x",
                       "x ^ x", "-x", "x++", "x = x", "other()", "used(x)", "o->x",
                       "u32(x)", "(int)x", "1.5", "1", "012u", "0x100000000u", "4294967296u",
                       "x >> -1", "x << 32", "x >> 0x100000000u", "x << count", "x >> (1 + 1)"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                translate(source, values)

    def test_reject_implicit_conversions_and_other_sorts(self):
        values = {"x": z3.BitVec("x", 32), "y": z3.BitVec("y", 64), "b": z3.Bool("b"),
                  "small": z3.BitVec("small", 8), "number": z3.Int("number"), "used()": z3.BitVec("wrong", 32)}
        for source in ("small", "number", "used()", "x + y", "x == y", "x && b", "b | b",
                       "b ? x : b", "y << 1", "b >> 1", "b < b", "x + 1"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                translate(source, values)
