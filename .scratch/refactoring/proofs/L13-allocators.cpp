// L13-allocators.cpp -- LinearRing and TlsfAllocator (real sources) against independent shadow models.  No GPU.
// clang++ -std=c++20 -O2 -w -Isrc L13-allocators.cpp src/core/memory/{linear_ring,tlsf_allocator}.cpp
#define private public
#include "core/memory/linear_ring.h"
#include "core/memory/tlsf_allocator.h"
#undef private
#include <cstdio>
#include <map>
#include <set>
#include <random>
#include <vector>
#include <tuple>
using namespace phosphor;
// --- LinearRing: every sequence of up to DEPTH actions {allocate(size, align), next frame}. Invariant: a returned range is inside the buffer, aligned,
// and disjoint from every range of the current frame and of the framesInFlight-1 previous ones.
struct Rg { u64 frame, b, e; };
long ringStates = 0, ringAllocs = 0, ringBad = 0, slotUsedDiff = 0, spuriousFull = 0;
static void ringRec(LinearRing r, std::vector<Rg> live, u64 frame, int depth, u64 cap, u32 n, int recycle) {
    ++ringStates; if (!depth) return;
    { LinearRing q = r; q.endFrame(); const u64 nf = frame + 1; LinearRing noFlag = q; std::fill(noFlag.slotUsed_.begin(), noFlag.slotUsed_.end(), true); // drop the information of slotUsed_
      q.beginFrame(nf); noFlag.beginFrame(nf); slotUsedDiff += q.tail_ != noFlag.tail_; std::vector<Rg> l; for (auto& x : live) if (x.frame + recycle > nf) l.push_back(x); ringRec(q, l, nf, depth - 1, cap, n, recycle); }
    for (u64 size : {u64(1), u64(2), u64(3), cap / 2, cap}) for (u64 al : {u64(1), u64(4)}) { LinearRing q = r; auto o = q.allocate(size, al); if (!o) { if (live.empty()) ++spuriousFull; continue; } ++ringAllocs;
        bool bad = *o + size > cap || *o % al; for (auto& x : live) if (*o < x.e && x.b < *o + size) bad = true; if (bad) { ++ringBad; continue; }
        auto l = live; l.push_back({frame, *o, *o + size}); ringRec(q, l, frame, depth - 1, cap, n, recycle); }
}
// --- TLSF: BFS over all reachable layouts of a small range (state = sequence of (size, free)); each allocate checked against a shadow map.
int main() {
    for (u32 n : {1u, 2u, 3u}) for (u64 cap : {5ull, 8ull, 12ull}) { LinearRing r(cap, n); r.beginFrame(0); ringRec(r, {}, 0, 6, cap, n, int(n)); }
    std::printf("LinearRing: states %ld, successful allocations %ld, violations %ld, tail differences without slotUsed_ %ld, refusals with no live range %ld\n", ringStates, ringAllocs, ringBad, slotUsedDiff, spuriousFull);
    { ringBad = 0; LinearRing r(8, 3); r.beginFrame(0); ringRec(r, {}, 0, 6, 8, 3, 4); std::printf("NEGATIVE CONTROL (GPU holds one more frame than the ring assumes): violations %ld\n", ringBad); }
    long states = 0, trans = 0, bad = 0, missed = 0, missedFit = 0, impossible = 0; std::set<std::vector<std::pair<u64, bool>>> seen; const u64 CAP = 40; std::vector<std::vector<std::pair<int, u64>>> frontier{{}}; // history replay: (op, arg)
    auto replay = [&](const std::vector<std::pair<int, u64>>& h, TlsfAllocator& t, std::map<u64, std::pair<u64, u32>>& live) { for (auto& [op, a] : h) { if (op >= 0) { auto x = t.allocate(a, u64(1) << op); live[x.offset] = {a, x.handle}; } else { auto it = live.find(a); t.free(it->second.second); live.erase(it); } } };
    auto sig = [&](TlsfAllocator& t) { std::vector<std::pair<u64, bool>> s; u32 f = ~0u; for (u32 i = 0; i < t.nodes_.size(); ++i) if (t.nodes_[i].live && t.nodes_[i].prevPhys == ~0u) f = i; for (; f != ~0u; f = t.nodes_[f].nextPhys) s.push_back({t.nodes_[f].size, t.nodes_[f].isFree}); return s; };
    { TlsfAllocator t(CAP); seen.insert(sig(t)); }
    while (!frontier.empty() && states < 60000) { std::vector<std::vector<std::pair<int, u64>>> next; for (auto& h : frontier) { ++states; if (states >= 60000) break;
        std::map<u64, std::pair<u64, u32>> live0; { TlsfAllocator t(CAP); replay(h, t, live0); }
        std::vector<std::pair<int, u64>> ops; for (u64 s : {1ull, 5ull, 16ull, 17ull, 24ull, 33ull, 40ull}) for (int a : {0, 2, 4}) ops.push_back({a, s}); for (auto& [off, v] : live0) ops.push_back({-1, off});
        for (auto& op : ops) { ++trans; TlsfAllocator t(CAP); std::map<u64, std::pair<u64, u32>> live; replay(h, t, live);
            if (op.first >= 0) { const u64 al = u64(1) << op.first; bool fits = false; { u64 off = 0; for (auto& [sz, fr] : sig(t)) { if (fr) { u64 o = (off + al - 1) & ~(al - 1); if (o + op.second <= off + sz) fits = true; } off += sz; } }
                auto x = t.allocate(op.second, al); if (!x.valid()) { if (fits) { ++missedFit; bool empty = live.empty(); missed += empty; } continue; } if (!fits) ++impossible;
                if (x.offset % al || x.offset + op.second > CAP) ++bad; for (auto& [o, v] : live) if (x.offset < o + v.first && o < x.offset + op.second) ++bad; std::string e; if (!t.validate(&e)) { ++bad; std::printf("%s\n", e.c_str()); }
            } else { t.free(live[op.second].second); std::string e; if (!t.validate(&e)) ++bad; }
            if (seen.insert(sig(t)).second) { auto hh = h; hh.push_back(op); next.push_back(hh); } } }
      frontier = std::move(next); }
    std::printf("TLSF capacity %llu: layouts expanded %ld (closed: %s), transitions %ld, overlap/alignment/structure violations %ld, impossible successes %ld, refusals although an aligned hole fits %ld (of which in an empty range %ld)\n", (unsigned long long)CAP, states, frontier.empty() ? "yes" : "no", trans, bad, impossible, missedFit, missed);
    // Randomised 64-bit range
    std::mt19937_64 rng(1); long rb = 0, ro = 0; for (int seed = 0; seed < 40; ++seed) { TlsfAllocator t((u64(1) << 27) + 4096 * (rng() % 64)); std::map<u64, std::pair<u64, u32>> live; for (int i = 0; i < 4000; ++i) { ++ro; if (live.empty() || rng() % 5 < 3) { const u64 s = 1 + (rng() >> (40 + rng() % 20)), al = u64(1) << (rng() % 17); auto x = t.allocate(s, al); if (!x.valid()) continue; auto it = live.lower_bound(x.offset); if (x.offset % al || x.offset + s > t.capacity() || (it != live.end() && it->first < x.offset + s) || (it != live.begin() && std::prev(it)->first + std::prev(it)->second.first > x.offset)) ++rb; live[x.offset] = {s, x.handle}; } else { auto it = live.begin(); std::advance(it, rng() % live.size()); t.free(it->second.second); live.erase(it); } } std::string e; if (!t.validate(&e)) ++rb; }
    std::printf("TLSF random: operations %ld, violations %ld\n", ro, rb);
    { // stale handle: a double free after the node slot is recycled releases somebody else's block
      TlsfAllocator t(64); auto a = t.allocate(16), g = t.allocate(16); t.free(a.handle); auto b = t.allocate(16); t.free(a.handle); auto c = t.allocate(16); std::printf("TLSF double free of a recycled handle: b=[%llu] c=[%llu] overlap=%d\n", (unsigned long long)b.offset, (unsigned long long)c.offset, b.offset == c.offset); }
}
// RESULT (phase/f17 81d38a9ce6b9)
// LinearRing: states 465331, successful allocations 366950, violations 0, tail differences without slotUsed_ 0, refusals with no live range 17258
// NEGATIVE CONTROL (GPU holds one more frame than the ring assumes): violations 1006
// TLSF capacity 40: layouts expanded 60000 (closed: no), transitions 1553082, overlap/alignment/structure violations 0, impossible successes 0, refusals although an aligned hole fits 53423 (of which in an empty range 3)
// TLSF random: operations 160000, violations 0
// TLSF double free of a recycled handle: b=[0] c=[0] overlap=1
