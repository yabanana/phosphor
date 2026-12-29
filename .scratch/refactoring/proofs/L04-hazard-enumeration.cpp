// L04-hazard-enumeration.cpp -- standalone CPU probe of the review, not engine code.  No GPU.
// Links the REAL portable sources of phase/f17 81d38a9ce6b9.  From the repository root of that revision:
//   clang++ -std=c++20 -O2 -w -Isrc -I<dir of tinygltf's json.hpp> L04-hazard-enumeration.cpp \
//     src/rendergraph/{render_graph,aliasing,barrier_plan,tbdr_passes,graph_lint,scenario}.cpp \
//     src/rendergraph/optimizer/plan.cpp -o probe && ./probe <graphs> <max passes> <async 0|1> [shaders/graph-plans.json]
// Domain: random graphs (seed 1..N) of 2..max passes, 3 consecutive frames, every pair of conflicting accesses.
// Model: SDK semantics of barrierAfterQueueStages (MTL4CommandEncoder.h: prior encoders -> current and future encoders).
//   Assumption A1: a pass really runs work in every stage it declares.  Tile memory orders attachments of one render group.
// Result on the unmodified sources, default policies (Greedy / Conservative), SDK semantics:
//   4000 5 0: 106 graphs with violations of 4000 (135391 pairs); 4000 8 0: 167 (300549); 4000 5 1: 100 (125992).
//   Graph transition with a reused heap: 933 of 2567, 854 of 2358, 688 of 2481 pairs of graphs.
//   Topological violations 0, overlapping live placements 0 in every run.
// With L04-frame-barrier.patch: 0 violations and 0 transition violations in the same three domains.
// Negative control (queue barriers removed): 3588 of 4000 graphs reported (4000 5 0).
// L04 probe: links the real portable render graph and enumerates, over random graphs, every pair of
// conflicting accesses (same resource, swapped persistent pair, or overlapping placement) in FRAMES consecutive frames.
// Happens-before = transitive closure of the barriers/events of the CompiledGraph under the documented Metal 4 semantics.
#include "rendergraph/render_graph.h"
#include "rendergraph/barrier_plan.h"
#include "rendergraph/scenario.h"
#include "rendergraph/aliasing.h"
#include "rendergraph/optimizer/plan.h"
#include <algorithm>
#include <bitset>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>
using namespace phosphor; using namespace phosphor::rg;
constexpr int FRAMES = 3; constexpr size_t MAXN = 1400;
struct Sizer : ResourceSizer {
    SizeAlign textureSize(u32, const TextureDesc& d) const override { return {(d.estimatedBytes() + 255) / 256 * 256, 256}; }
    SizeAlign bufferSize(u32, const BufferDesc& d) const override { return {(d.size + 255) / 256 * 256, 256}; }
};
struct Swap { u32 prev, next; };
struct Opt { bool future = true; bool dropFirstUse = false; };
Stages st(const Access& a) { return a.stages ? a.stages : (isAttachment(a.usage) ? Stages(StageFragment) : Stages(0)); }
struct Checker {
    const RenderGraph& g; const CompiledGraph& c; const std::vector<Swap>& swaps; Opt opt; const RenderGraph* g0 = nullptr; const CompiledGraph* c0 = nullptr; // frame 0 may run another graph (transition)
    const RenderGraph& G(int f) const { return f == 0 && g0 ? *g0 : g; }
    const CompiledGraph& C(int f) const { return f == 0 && c0 ? *c0 : c; }
    struct Node { int f; u32 pos; Stages s; };
    std::vector<Node> nodes; std::map<std::tuple<int, u32, Stages>, int> id; std::vector<std::bitset<MAXN>> reach;
    std::map<std::string, std::string> found; long pairs = 0;
    const PassNode& pass(u32 pos, int f = 1) const { return G(f).passes()[C(f).order[pos]]; }
    int queue(u32 pos, int f = 1) const { return pass(pos, f).queue == Queue::AsyncCompute; }
    void edge(int a, int b) { reach[a][b] = 1; }
    bool run() {
        for (int f = 0; f < FRAMES; ++f) for (u32 p = 0; p < C(f).order.size(); ++p) {
            Stages all = 0; for (auto* l : {&pass(p, f).reads, &pass(p, f).writes}) for (auto& a : *l) all |= st(a);
            for (Stages b = 1; b <= StageMachineLearning; b <<= 1) if (all & b) { id[{f, p, b}] = nodes.size(); nodes.push_back({f, p, b}); }
        }
        if (nodes.size() > MAXN) return false;
        reach.assign(nodes.size(), {});
        auto after = [](Stages m, Stages s) { return (m & s) || (s == StageTile && (m & StageFragment)); };
        auto before = [&](Stages m, const Node& y) {
            if (m & y.s) return true;
            return pass(y.pos, y.f).type == PassType::Raster && (y.s == StageFragment || y.s == StageTile) && (m & StageGeometry);
        };
        for (int f = 0; f < FRAMES; ++f) for (auto& pb : C(f).barriers) for (auto& b : pb.barriers) {
            const u32 e = C(f).encoderOfPosition[pb.position]; const int q = queue(pb.position, f);
            for (size_t x = 0; x < nodes.size(); ++x) for (size_t y = 0; y < nodes.size(); ++y) {
                const Node &X = nodes[x], &Y = nodes[y];
                if (queue(X.pos, X.f) != q || queue(Y.pos, Y.f) != q || !after(b.afterStages, X.s) || !before(b.beforeStages, Y)) continue;
                const u32 ex = C(X.f).encoderOfPosition[X.pos], ey = C(Y.f).encoderOfPosition[Y.pos];
                const bool ycur = Y.f == f && ey == e && Y.pos >= pb.position;
                if (b.scope == BarrierScope::Encoder) { if (ycur && X.f == f && ex == e && X.pos < pb.position) edge(x, y); continue; }
                const bool xprior = X.f < f || (X.f == f && ex < e);
                const bool ylater = Y.f > f || (Y.f == f && ey > e);
                if (xprior && (ycur || (opt.future && ylater))) edge(x, y);
            }
        }
        for (size_t x = 0; x < nodes.size(); ++x) for (size_t y = 0; y < nodes.size(); ++y) {
            const Node &X = nodes[x], &Y = nodes[y];
            if (X.f == Y.f && X.pos == Y.pos && pass(X.pos, X.f).type == PassType::Raster && (X.s & StageGeometry) && (Y.s == StageFragment || Y.s == StageTile)) edge(x, y);
        }
        bool seg = false; for (int f = 0; f < FRAMES; ++f) for (u32 p = 0; p < C(f).order.size(); ++p) seg |= queue(p, f) == 1;
        if (seg) for (size_t x = 0; x < nodes.size(); ++x) for (size_t y = 0; y < nodes.size(); ++y) {
            const Node &X = nodes[x], &Y = nodes[y]; if (queue(X.pos, X.f) == queue(Y.pos, Y.f)) continue;
            if (X.f < Y.f) edge(x, y); // executor: the first submission of frame N of each queue waits for frame N-1 of the other
            for (auto& s : C(X.f).queueSyncs) if (X.f == Y.f && queue(s.signalAfterPosition, X.f) == queue(X.pos, X.f) && queue(s.waitBeforePosition, X.f) == queue(Y.pos, X.f) && X.pos <= s.signalAfterPosition && Y.pos >= s.waitBeforePosition) edge(x, y);
        }
        for (size_t k = 0; k < nodes.size(); ++k) for (size_t i = 0; i < nodes.size(); ++i) if (reach[i][k]) reach[i] |= reach[k];
        struct A { u32 pos; const Access* a; bool w; u32 r; };
        if (g0) return transition();
        std::vector<A> acc; for (u32 p = 0; p < c.order.size(); ++p) { for (auto& a : pass(p).reads) acc.push_back({p, &a, false, a.resource}); for (auto& a : pass(p).writes) acc.push_back({p, &a, true, a.resource}); }
        std::map<u32, Placement> pl; for (auto& p : c.aliasing.placements) pl[p.resource] = p;
        auto phys = [&](u32 r, int f) -> long { for (size_t i = 0; i < swaps.size(); ++i) { if (r == swaps[i].prev) return 1000 + 2 * i + f % 2; if (r == swaps[i].next) return 1000 + 2 * i + 1 - f % 2; } return r; };
        for (auto& x : acc) for (auto& y : acc) for (int f1 = 0; f1 < FRAMES; ++f1) for (int f2 = f1; f2 < FRAMES; ++f2) {
            if (f1 == f2 && x.pos >= y.pos) continue; if (!x.w && !y.w) continue;
            const auto &rx = g.resources()[x.r], &ry = g.resources()[y.r];
            const bool same = phys(x.r, f1) == phys(y.r, f2); bool alias = false;
            if (!same) { if (!pl.count(x.r) || !pl.count(y.r) || !rangesIntersect(pl[x.r], pl[y.r])) continue; alias = true; }
            if (same && rx.imported && (rx.importFlags & ImportPerFrame) && f1 != f2) continue;
            if (same && !rx.imported && c.memoryless[x.r]) continue;
            const bool grp = f1 == f2 && c.groupOfPosition[x.pos] != ~0u && c.groupOfPosition[x.pos] == c.groupOfPosition[y.pos];
            if (grp && same && isAttachment(x.a->usage) && isAttachment(y.a->usage)) continue;
            ++pairs; bool ok = !(grp && alias);
            for (Stages a = 1; a <= StageMachineLearning && ok; a <<= 1) if (st(*x.a) & a) for (Stages b = 1; b <= StageMachineLearning && ok; b <<= 1) if (st(*y.a) & b) ok = reach[id[{f1, x.pos, a}]][id[{f2, y.pos, b}]];
            if (ok) continue;
            const bool swapped = x.r != y.r && same;
            std::string kind = std::string(alias ? "ALIAS " : swapped ? "SWAP " : rx.imported ? "PERSISTENT " : "TRANSIENT ") + (x.w ? (y.w ? "WAW" : "RAW") : "WAR") + (f1 == f2 ? " same-frame" : " cross-frame") + (grp ? " in-one-render-group" : "");
            if (!found.count(kind)) { std::ostringstream o; o << pass(x.pos).name << "@" << x.pos << "[" << stagesName(st(*x.a)) << "] " << rx.name << " f" << f1 << " -> " << pass(y.pos).name << "@" << y.pos << "[" << stagesName(st(*y.a)) << "] " << ry.name << " f" << f2; found[kind] = o.str(); }
        }
        return true;
    }
    // Frame 0 = old graph, frame 1 = new graph, same placement heap (TransientHeap::reserve keeps it when large enough).
    bool transition() {
        std::map<u32, Placement> p0, p1; for (auto& p : c0->aliasing.placements) p0[p.resource] = p; for (auto& p : c.aliasing.placements) p1[p.resource] = p;
        for (u32 a = 0; a < c0->order.size(); ++a) for (u32 b = 0; b < c.order.size(); ++b)
            for (int wx = 0; wx < 2; ++wx) for (auto& x : wx ? pass(a, 0).writes : pass(a, 0).reads) for (int wy = 0; wy < 2; ++wy) for (auto& y : wy ? pass(b, 1).writes : pass(b, 1).reads) {
                if (!wx && !wy) continue; const auto &rx = g0->resources()[x.resource], &ry = g.resources()[y.resource];
                const bool heap = p0.count(x.resource) && p1.count(y.resource) && rangesIntersect(p0[x.resource], p1[y.resource]);
                const bool import = rx.imported && ry.imported && rx.name == ry.name && !(rx.importFlags & ImportPerFrame) && rx.name.rfind("persistent", 0) == 0;
                if (!heap && !import) continue; ++pairs; bool ok = true;
                for (Stages s = 1; s <= StageMachineLearning && ok; s <<= 1) if (st(x) & s) for (Stages t = 1; t <= StageMachineLearning && ok; t <<= 1) if (st(y) & t) ok = reach[id[{0, a, s}]][id[{1, b, t}]];
                if (ok) continue; const std::string kind = std::string("TRANSITION ") + (heap ? "heap" : "persistent") + (wx ? (wy ? " WAW" : " RAW") : " WAR");
                if (!found.count(kind)) { std::ostringstream o; o << "old " << pass(a, 0).name << "[" << stagesName(st(x)) << "] " << rx.name << " -> new " << pass(b, 1).name << "[" << stagesName(st(y)) << "] " << ry.name; found[kind] = o.str(); }
            }
        return true;
    }
};
void describe(const RenderGraph& g, const CompiledGraph& c) {
    for (u32 pos = 0; pos < c.order.size(); ++pos) {
        auto& p = g.passes()[c.order[pos]]; std::printf("      @%u %s enc%u%s:", pos, p.name.c_str(), c.encoderOfPosition[pos], p.queue == Queue::AsyncCompute ? " async" : "");
        for (auto& a : p.reads) std::printf(" R %s v%u[%s%s]", g.resources()[a.resource].name.c_str(), a.version, stagesName(st(a)).c_str(), isAttachment(a.usage) ? ",att" : "");
        for (auto& a : p.writes) std::printf(" W %s v%u[%s%s]", g.resources()[a.resource].name.c_str(), a.version, stagesName(st(a)).c_str(), isAttachment(a.usage) ? ",att" : "");
        for (auto& pb : c.barriers) if (pb.position == pos) for (auto& b : pb.barriers) std::printf(" {%s %s->%s%s}", b.scope == BarrierScope::Encoder ? "enc" : "queue", stagesName(b.afterStages).c_str(), stagesName(b.beforeStages).c_str(), b.aliasing ? " alias" : "");
        std::printf("\n");
    }
    for (auto& p : c.aliasing.placements) std::printf("      heap %s [%llu,%llu) life %u..%u\n", g.resources()[p.resource].name.c_str(), (unsigned long long)p.offset, (unsigned long long)(p.offset + p.size), c.lifetimes[p.resource].first, c.lifetimes[p.resource].last);
}
struct Rng { std::mt19937 r; u32 operator()(u32 n) { return r() % n; } };
void randomGraph(RenderGraph& g, Rng& rnd, std::vector<Swap>& swaps, bool async, int nmax) {
    struct T { TextureRef cur; bool att; bool readable; u32 size; };
    std::vector<T> tex; std::vector<std::pair<BufferRef, bool>> buf;
    const u32 persist = rnd(3);
    for (u32 i = 0; i < persist; ++i) buf.push_back({g.importBuffer("persistent" + std::to_string(i), {4096}, ImportContentsDefined | ImportOutput), true});
    if (rnd(3) == 0) buf.push_back({g.importBuffer("perframe", {4096}, ImportPerFrame | ImportOutput), false});
    if (rnd(4) == 0) { auto a = g.importBuffer("swapPrev", {4096}, ImportContentsDefined); auto b = g.importBuffer("swapNext", {4096}, ImportOutput); swaps.push_back({a.resource, b.resource}); buf.push_back({a, true}); buf.push_back({b, false}); }
    const u32 swapPrev = swaps.empty() ? ~0u : swaps[0].prev;
    const int n = 2 + rnd(nmax - 1); int made = 0;
    for (int p = 0; p < n; ++p) {
        const u32 k = rnd(100); PassType type = k < 50 ? PassType::Raster : k < 88 ? PassType::Compute : PassType::Blit;
        const Queue q = async && type == PassType::Compute && rnd(3) == 0 ? Queue::AsyncCompute : Queue::Graphics;
        const char* tn = type == PassType::Raster ? "R" : type == PassType::Compute ? "C" : "B";
        g.addPass(std::string(tn) + std::to_string(p), type, q, [&](PassBuilder& b) {
            std::set<u32> touched; const u32 size = rnd(4) == 0 ? 32 : 64;
            const Stages rs = type == PassType::Raster ? 0 : type == PassType::Compute ? StageDispatch : StageBlit;
            auto readStage = [&]() -> Stages { return rs ? rs : (rnd(2) ? StageVertex : StageFragment); };
            const Usage ru = type == PassType::Blit ? Usage::CopySrc : Usage::ShaderRead, wu = type == PassType::Blit ? Usage::CopyDst : Usage::ShaderWrite;
            if (type == PassType::Raster) {
                T* pick = nullptr; for (auto& t : tex) if (t.att && t.size == size && rnd(2)) pick = &t;
                if (pick) { const u32 l = pick->readable ? rnd(3) : 0; pick->cur = b.writeColor(pick->cur, 0, l == 2 ? LoadIntent::Preserve : l == 1 ? LoadIntent::Discard : LoadIntent::Clear); pick->readable = true; touched.insert(pick->cur.resource); }
                else { T t{b.createTexture("att" + std::to_string(made++), {Format::RGBA8Unorm, size, size}), true, true, size}; t.cur = b.writeColor(t.cur, rnd(2), LoadIntent::Clear); touched.insert(t.cur.resource); tex.push_back(t); }
            }
            for (auto& t : tex) if (t.readable && !touched.count(t.cur.resource) && rnd(4) == 0) { b.read(t.cur, ru, readStage()); touched.insert(t.cur.resource); }
            for (auto& x : buf) if (x.second && !touched.count(x.first.resource) && rnd(4) == 0) { b.read(x.first, ru, readStage()); if (x.first.resource != swapPrev && rnd(3) == 0) x.first = b.write(x.first, wu, rs ? rs : StageFragment); touched.insert(x.first.resource); }
            for (auto& x : buf) if (!touched.count(x.first.resource) && x.first.resource != swapPrev && rnd(6) == 0) { x.first = b.write(x.first, wu, rs ? rs : StageFragment); x.second = true; touched.insert(x.first.resource); }
            if (type != PassType::Raster && rnd(3)) { T t{b.createTexture("sto" + std::to_string(made++), {Format::RGBA8Unorm, 64, 64}), false, true, 64}; t.cur = b.write(t.cur, wu, rs); tex.push_back(t); }
            if (rnd(5) < 4) b.setSideEffect();
        }, {});
    }
}
int main(int argc, char** argv) {
    const int count = argc > 1 ? atoi(argv[1]) : 20000; const int nmax = argc > 2 ? atoi(argv[2]) : 5; const bool async = argc > 3 && atoi(argv[3]);
    static const Sizer sizer;
    struct Cfg { const char* name; AliasPolicy a; BarrierPolicy b; bool future; int neg; };
    // Negative controls: 1 = remove all queue barriers, 2 = remove encoder barriers; the checker must report.
    const Cfg cfgs[] = {{"greedy/conservative, SDK semantics", AliasPolicy::Greedy, BarrierPolicy::Conservative, true, 0},
                        {"greedy/conservative, barrier limited to its encoder", AliasPolicy::Greedy, BarrierPolicy::Conservative, false, 0},
                        {"coloring/minimal, SDK semantics", AliasPolicy::Coloring, BarrierPolicy::Minimal, true, 0},
                        {"NEGATIVE CONTROL without queue barriers", AliasPolicy::Greedy, BarrierPolicy::Conservative, true, 1}};
    for (auto& cfg : cfgs) {
        std::map<std::string, std::pair<long, u32>> hist; std::map<std::string, size_t> best; long ok = 0, rejected = 0, pairs = 0, bad = 0, nq = 0, ne = 0, topo = 0, lifeOverlap = 0;
        for (int i = 0; i < count; ++i) {
            RenderGraph g; Rng rnd{std::mt19937(i + 1)}; std::vector<Swap> sw; randomGraph(g, rnd, sw, async, nmax);
            CompileOptions o; o.sizer = &sizer; o.aliasPolicy = cfg.a; o.barrierPolicy = cfg.b; CompiledGraph c = compile(g, o);
            if (!c.ok) { ++rejected; continue; } ++ok;
            for (auto& d : c.dependencies) if (c.position(d.from) >= c.position(d.to)) ++topo;
            auto& P = c.aliasing.placements; for (size_t x = 0; x < P.size(); ++x) for (size_t y = x + 1; y < P.size(); ++y) if (rangesIntersect(P[x], P[y]) && c.lifetimes[P[x].resource].overlaps(c.lifetimes[P[y].resource])) ++lifeOverlap;
            if (cfg.neg == 1) for (auto& pb : c.barriers) std::erase_if(pb.barriers, [](const Barrier& b) { return b.scope == BarrierScope::Queue; });
            for (auto& pb : c.barriers) for (auto& b : pb.barriers) (b.scope == BarrierScope::Queue ? nq : ne)++; Checker k{g, c, sw, {cfg.future}}; k.run(); pairs += k.pairs; bad += !k.found.empty();
            for (auto& [kind, ex] : k.found) { ++hist[kind].first; const size_t sz = c.order.size() * 100 + g.resources().size(); if (!best.count(kind) || sz < best[kind]) { best[kind] = sz; hist[kind].second = i; } }
        }
        std::printf("== %s: %ld graphs compiled, %ld rejected, %ld ordered pairs checked, %ld graphs with violations; topological violations %ld, overlapping live placements %ld\n", cfg.name, ok, rejected, pairs, bad, topo, lifeOverlap);
        std::printf("  queue barriers %ld, encoder barriers %ld\n", nq, ne);
        for (auto& [kind, v] : hist) {
            std::printf("  %-48s %ld graphs; smallest seed %u\n", kind.c_str(), v.first, v.second + 1);
            if (cfg.neg) continue;
            RenderGraph g; Rng rnd{std::mt19937(v.second + 1)}; std::vector<Swap> sw; randomGraph(g, rnd, sw, async, nmax);
            CompileOptions o; o.sizer = &sizer; o.aliasPolicy = cfg.a; o.barrierPolicy = cfg.b; CompiledGraph c = compile(g, o); Checker k{g, c, sw, {cfg.future}}; k.run();
            std::printf("    %s\n", k.found[kind].c_str()); describe(g, c);
        }
    }
    { std::map<std::string, std::pair<long, u32>> h; long ok = 0, pairs = 0, bad = 0;
      for (int i = 0; i < count; ++i) { RenderGraph A, B; Rng ra{std::mt19937(i + 1)}, rb{std::mt19937(i + 1000001)}; std::vector<Swap> sa, sb; randomGraph(A, ra, sa, async, nmax); randomGraph(B, rb, sb, async, nmax);
        CompileOptions o; o.sizer = &sizer; CompiledGraph ca = compile(A, o), cb = compile(B, o); if (!ca.ok || !cb.ok || cb.aliasing.heapSize > ca.aliasing.heapSize) continue; ++ok;
        Checker k{B, cb, sb, {true}, &A, &ca}; k.run(); pairs += k.pairs; bad += !k.found.empty(); for (auto& [x, e] : k.found) if (!h[x].first++) { h[x].second = i; std::printf("    first %s (seed %d): %s\n", x.c_str(), i + 1, e.c_str()); } }
      std::printf("== graph transition, heap reused: %ld pairs of graphs, %ld ordered accesses, %ld with violations\n", ok, pairs, bad); for (auto& [x, v] : h) std::printf("  %-32s %ld\n", x.c_str(), v.first); }
    // Scenario graphs (the only ones with committed plans).
    std::vector<GraphPlan> plans; if (argc > 4) { std::ifstream in(argv[4]); std::stringstream t; t << in.rdbuf(); fromJson(t.str(), plans); }
    for (u32 s = 0; s < scenarioCount(); ++s) for (int mode = 0; mode < 3; ++mode) {
        ScenarioParams sp; const std::string fam = scenarioFamily(s, sp); const GraphPlan* plan = mode == 2 ? findPlan(plans, fam) : nullptr; if (mode == 2 && !plan) { std::printf("scenario %s: no plan\n", fam.c_str()); continue; }
        if (plan) { sp.remat = plan->remat; sp.async = plan->async; }
        RenderGraph g; Scenario sc; std::string err; TextureRef d = g.importTexture("Drawable", {Format::BGRA8Srgb, 2560, 1440}, ImportOutput | ImportPerFrame);
        if (!buildScenario(s, sp, g, d, sc, {}, &err)) { std::printf("%s\n", err.c_str()); continue; }
        std::vector<Swap> sw; u32 prev = ~0u; for (auto& im : sc.imports) { if (im.role == ScenarioImport::Role::HistoryRead) prev = im.resource; if (im.role == ScenarioImport::Role::HistoryWrite) sw.push_back({prev, im.resource}); }
        CompileOptions o; o.sizer = &sizer; if (mode) { o.aliasPolicy = AliasPolicy::Coloring; o.barrierPolicy = BarrierPolicy::Minimal; }
        if (plan) { o.order = planOrder(g, *plan, &err); if (o.order.empty()) { std::printf("scenario %s: plan rejected: %s\n", scenarioName(s), err.c_str()); continue; } }
        CompiledGraph c = compile(g, o); Checker k{g, c, sw, {true}}; const bool fit = k.run();
        std::printf("scenario %-14s mode %s: passes %zu ok %d checked %d pairs %ld violations %zu heap %.1f MiB maxlive %.1f\n", scenarioName(s), mode == 0 ? "off" : mode == 1 ? "greedy(coloring/minimal)" : "plan", c.order.size(), c.ok, fit, k.pairs, k.found.size(), c.aliasing.heapSize / 1048576.0, c.aliasing.maxLiveSize / 1048576.0);
        for (auto& [a, b] : k.found) std::printf("    %s: %s\n", a.c_str(), b.c_str());
    }
}
