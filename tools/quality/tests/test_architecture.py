"""In-memory checks for review signals and their baseline identity."""
import unittest

import architecture
import compare


def pins(code):
    source = 'auto s = readSource("src/app/engine.cpp");\n' + code
    return architecture.review_signals({"tests/trap.cpp": source})["findings"]


class ReviewSignals(unittest.TestCase):
    def test_only_compared_designators_use_default_equality(self):
        files = {
            "src/app/engine.cpp": """
                void run() {
                    const GraphKey key{
                        .scene = sceneVersion(), .resources = mesh ? mesh->version() : 0,
                    };
                    if (!(key == graphKey_)) rebuild();
                    TransparentListFacts f;
                    f.heldFeatureUnion = store.heldFeatureUnion();
                    f.scene = 1;
                }""",
            "src/app/engine.h": """
                struct GraphKey {
                    unsigned scene, resources;
                    bool operator==(const GraphKey&) const = default;
                };""",
        }

        def warnings():
            return [(f["symbol"], f["line"]) for f in architecture.review_signals(files)["findings"]
                    if f["rule"] == "cpp.possible-write-only"]

        self.assertEqual(warnings(), [("heldFeatureUnion", 8), ("scene", 9)])
        for path, old, new in (("src/app/engine.cpp", "key ==", "other =="),
                               ("src/app/engine.h", "= default;", "{ return true; }")):
            original = files[path]
            files[path] = original.replace(old, new)
            self.assertIn(("resources", 4), warnings())
            files[path] = original

    def test_source_checks_compare_individually(self):
        before = pins('CHECK(countOf(s, "foo();") == 1); CHECK(s.find("bar();") != npos);')
        moved = pins('\nCHECK(s . find( "bar();" ) != npos);\nCHECK(countOf (s,\n "foo( );") == 1);')
        self.assertEqual(len(before), 2)
        self.assertEqual(len(moved), 2)
        self.assertEqual(list(compare.difference(moved, before)), [])
        after = pins('CHECK(s.find("bar();") != npos);\nCHECK(countOf(s, "baz();") == 1);')
        (added,) = compare.difference(after, before)
        self.assertEqual((added["rule"], added["line"], added["severity"]),
                         ("test.source-coupling", 3, "warning"))
        self.assertEqual(len(list(compare.difference(after + after, after))), 2)

    def test_different_expectation_for_the_same_needle(self):
        before = pins('REQUIRE(countOf(s, "foo();") == 1);')
        changed = pins('REQUIRE(countOf(s, "foo();") == 0);')
        self.assertEqual(len(list(compare.difference(changed, before))), 1)

    def test_comments_and_plain_messages_are_not_source_checks(self):
        self.assertFalse(pins('// CHECK(s.find("fn();"));\nCHECK(s.find("bad value") != npos);'))
