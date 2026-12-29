"""Contract tests for the snapshot C++ analysis."""

import json
import unittest

import structure


def analyze(source):
    return structure.analyze({"src/example.cpp": source})


class StructureTest(unittest.TestCase):
    def test_decisions_cover_nested_and_flat_branches(self):
        report = analyze("""
            bool check(bool a, bool b, bool c) {
                if (a && b && c || !a) {
                    for (auto item : items) if (item) return true;
                } else if (c) return false;
                else return b;
                return false;
            }
        """)
        (f,) = report["functions"]
        self.assertEqual((f["line"], f["end_line"]), (2, 8))
        # Four control decisions, three short circuits. Two boolean runs,
        # nesting costs 1 + 2 + 3, then one each for else-if and else.
        self.assertEqual((f["cyclomatic"], f["cognitive"], f["nesting"]), (8, 10, 3))
        self.assertEqual((f["parameters"], f["statements"]), (3, 8))
        self.assertEqual(report["metrics"]["decisions"], 7)

    def test_lambda_and_initializer_count_once(self):
        (f,) = analyze("""
            struct C {
                C(int x) : value(x ? 1 : 0) {
                    auto read = [this] { if (value) use(value); };
                    switch (v) { case 2: read(); break; default: break; }
                }
            };
        """)["functions"]
        self.assertEqual(f["name"], "C::C")
        self.assertEqual((f["cyclomatic"], f["cognitive"]), (4, 4))
        self.assertEqual(analyze("struct X { X(int x): x_(x) {} };")["findings"], [])

    def test_names_and_signatures(self):
        rows = analyze("""
            namespace p {
                struct S::Impl {
                    void sync(const T& first, int n = 1) {}
                    int verify() const;
                    int verify() { return 0; }
                };
                int S::Impl::verify() const { return 0; }
            }
        """)["functions"]
        (other,) = analyze("namespace p { void S::Impl::sync(const T &arg, int count) {} }")["functions"]
        self.assertEqual(rows[0]["name"], "p::S::Impl::sync")
        self.assertEqual(rows[0]["signature"], other["signature"])
        self.assertEqual(rows[1]["name"], rows[2]["name"])
        self.assertNotEqual(rows[1]["signature"], rows[2]["signature"])

    def test_fan_and_depth_do_not_guess_overloads_or_follow_cycles(self):
        report = analyze("""
            void a() { b(); b(); overloaded(1); }
            void b() { c(); }
            void c() {}
            void overloaded(int) {}
            void overloaded(long) {}
            void rec() { rec(); }
        """)
        a, b, _, first, second, _ = report["functions"]
        self.assertEqual((a["fan_out"], b["fan_in"]), (2, 1))
        self.assertEqual((first["fan_in"], second["fan_in"]), (0, 0))
        self.assertEqual(report["metrics"]["max_call_depth"], 2)
        self.assertEqual(report["coverage"]["cyclic_or_dependent_functions"], 1)

    def test_class_metrics_join_header_and_implementation(self):
        report = structure.analyze({
            "src/cache.h": "class Cache { Store items; int total; void a(); void b(); void c(); };",
            "src/cache.cpp": """
                void Cache::a(){ items.clear(); }
                void Cache::b(){ this->items.update(); }
                void Cache::c(){ ++total; }
            """,
        })
        (cls,) = report["classes"]
        self.assertEqual((cls["name"], cls["coupling"], cls["methods"]), ("Cache", 1, 3))
        self.assertEqual((cls["shared_field_pairs"], cls["method_pairs"]), (1, 3))
        self.assertEqual(report["functions"][0]["collaborators"], 1)

    def test_collaborating_types_and_nested_calls(self):
        report = analyze("struct A { void run(Service& s) { s.go(); } int id() { return make().id(); } };")
        self.assertEqual(report["classes"][0]["coupling"], 1)
        self.assertEqual(report["findings"], [])

    def test_warning_evidence_and_near_misses(self):
        report = analyze("""
            static int shared;
            static const int immutable = 1;
            thread_local int local;
            void send(int n) { sink(n); }
            void change(int n) { sink(n + 1); }
            void ignored(int x, [[maybe_unused]] int y) { /* x */ }
            void ok(void (*cb)(int), int z) { cb(z); cb(z); }
            struct Data {
                int count() const { int n=0; for (int i : ids) ++n; return n; }
                int read() { return data.getValue() + data.getValue(); }
            };
        """)
        self.assertCountEqual([w["rule"] for w in report["findings"]], [
            "cpp.forwarding-wrapper", "cpp.unused-parameter", "cpp.shared-mutable-state",
            "cpp.getter-work", "cpp.repeated-getter",
        ])
        for w in report["findings"]:
            self.assertEqual(w["severity"], "warning")
            self.assertGreater(w["line"], 0)

    def test_initializer_and_project_constants_are_not_warnings(self):
        report = analyze("""
            PHOSPHOR_GPU_CONSTANT unsigned kBound = 99u;
            void f(int seed) { Engine e(seed); e.reset(); }
            void g() { v.size(); v.size(); }
            int* get() { static int x; return &x; }
            int* makePtr();
        """)
        self.assertEqual([w["symbol"] for w in report["findings"]], ["get::x"])

    def test_member_call_cannot_inflate_free_function_fan_in(self):
        report = analyze("""
            namespace state { void end() {} void draw() { end(); } }
            void trace() { auto i = vec.end(); }
        """)
        end, draw, trace = report["functions"]
        self.assertEqual((end["fan_in"], draw["fan_out"], trace["fan_out"]), (1, 1, 1))

    def test_nearest_overload_set_hides_global_but_explicit_scope_still_resolves(self):
        report = structure.analyze({
            "src/a.cc": "void draw() {}",
            "src/b.hpp": "struct Canvas { void draw(int) {} void draw(long) {} void send() { draw(1); } };",
            "src/c.cxx": "void Canvas::render() { ::draw(); this->send(); }",
        })
        self.assertEqual([f["fan_in"] for f in report["functions"]], [1, 0, 0, 1, 0])
        self.assertEqual(report["coverage"]["resolved_call_edges"], 2)

    def test_local_class_body_is_counted_only_in_its_own_method(self):
        outer, inner = analyze("""
            void outer() {
                struct Local { void run() { if (ready) work(); } };
                finish();
            }
        """)["functions"]
        self.assertEqual((outer["cyclomatic"], outer["fan_out"]), (1, 1))
        self.assertEqual((inner["cyclomatic"], inner["fan_out"]), (2, 1))

    def test_partial_coverage_and_determinism(self):
        files = {"tests/b.cpp": "void test(){}", "src/f.mm": "void f() { x( ; }",
                 "src/a.h": "void a() {}", "src/shader.metal": "void kernel() {}",
                 "src/gen.h": "// GENERATED by tool\nvoid generated() {}"}
        report = structure.analyze(files)
        self.assertEqual(report["coverage"]["parser_files"], 2)
        self.assertIn("src/f.mm", report["coverage"]["parse_errors"])
        self.assertEqual(report["coverage"]["excluded_generated"], ["src/gen.h"])
        self.assertEqual(json.dumps(report), json.dumps(structure.analyze(dict(reversed(files.items())))))
        self.assertEqual(structure.analyze({})["metrics"]["max_call_depth"], 0)
