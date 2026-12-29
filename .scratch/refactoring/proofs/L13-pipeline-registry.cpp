// L13-pipeline-registry.cpp -- the REAL PipelineRegistry, bounded exhaustive exploration (3 entries at most, all event orders).  No GPU.
// clang++ -std=c++20 -O2 -w -Isrc -I<json> L13-pipeline-registry.cpp src/pipeline/{pipeline_registry,pipeline_desc,pipeline_key}.cpp src/core/log.cpp
#define private public
#include "pipeline/pipeline_registry.h"
#undef private
#include <cstdio>
#include <deque>
#include <map>
#include <set>
#include <string>
using namespace phosphor; using namespace phosphor::pipe;
static std::map<void*, int> freed; static void rel(void*, void* o) { ++freed[o]; }
int main() {
    // Events are replayed on a fresh registry because it is neither copyable nor resettable.
    // a=add, r=begin reload, F/f=final ok/failed, B/b=fallback ok/failed (entry, generation tag current or pending)
    struct Ev { char k; u32 h; u32 g; }; std::deque<std::vector<Ev>> q{{}}; std::set<std::string> seen; long states = 0, trans = 0, dStaged = 0, dBorn = 0, dReady = 0, dFailed = 0, dbl = 0, leak = 0, both = 0; std::map<std::string, long> failedFallback; std::string w;
    while (!q.empty()) { auto h = q.front(); q.pop_front(); freed.clear(); std::vector<void*> made; std::string sig; u32 size, gen, pend; std::vector<Ev> next;
        { PipelineRegistry r(4); r.setReleaser(rel, nullptr); static char pool[4096]; size_t k = 0; std::string trace; bool finalFailed[3] = {};
          for (auto& e : h) { trace += e.k; if (e.k != 'a' && e.k != 'r') trace += std::to_string(e.h) + "g" + std::to_string(e.g); trace += ' '; if (e.k == 'a') { PipelineDesc d; r.add(PipelineKey(100 + r.size()), d); } else if (e.k == 'r') r.beginGeneration(); else { Completion c; c.handle = e.h; c.generation = e.g; c.fallback = e.k == 'B' || e.k == 'b'; if (e.k == 'F' || e.k == 'B') { c.object = &pool[k++]; made.push_back(c.object); } r.post(c); } r.drain(); }
          ++states; for (auto& e : r.entries_) { dStaged += e.stagedDone != (e.staged != nullptr); const bool born = r.reloadPending() && e.generation == r.pendingGeneration_; dBorn += born != e.bornPending; dReady += (e.state == PipelineState::Ready) != (e.final != nullptr); both += e.final && e.fallback; if (e.state == PipelineState::Fallback && !e.fallback) ++dFailed; }
          size = r.size(); gen = r.generation(); pend = r.pendingGeneration();
          sig = std::to_string(pend - gen) + (r.reloadFailed_ ? "x" : ""); for (auto& e : r.entries_) sig += "|" + std::to_string(int(e.state)) + (e.final ? "F" : "") + (e.fallback ? "B" : "") + (e.staged ? "S" : "") + (e.bornPending ? "N" : "") + ":" + std::to_string(int(pend) - int(e.generation)) + "," + std::to_string(int(gen) - int(e.generation));
          for (void* o : made) { int held = 0; for (auto& e : r.entries_) held += (e.final == o) + (e.fallback == o) + (e.staged == o); if (held + freed[o] != 1) ++dbl; }
        }
        for (void* o : made) if (freed[o] != 1) ++leak;
        if (!seen.insert(sig).second || h.size() >= 9) continue;
        if (size < 2) next.push_back({'a', 0, 0}); if (pend < 3) next.push_back({'r', 0, 0}); for (u32 e = 0; e < size; ++e) for (u32 g = 0; g <= pend; ++g) for (char k : {'F', 'f', 'B', 'b'}) next.push_back({k, e, g});
        for (auto& e : next) { ++trans; auto hh = h; hh.push_back(e); q.push_back(hh); } }
    std::printf("PipelineRegistry: distinct observable layouts %zu, histories replayed %ld, transitions %ld\n", seen.size(), states, trans);
    std::printf("stagedDone != (staged != null): %ld | bornPending != (reload pending && generation == pending): %ld | (state == Ready) != (final != null): %ld | final and fallback both held: %ld | Fallback without object: %ld | objects not owned exactly once: %ld | leaked or freed twice at destruction: %ld\n", dStaged, dBorn, dReady, both, dFailed, dbl, leak);
    { PipelineRegistry r(4); PipelineDesc d; auto h = r.add(1, d); Completion f; f.handle = h; r.post(f); r.drain(); const int a = int(r.state(h)); static char o; Completion b; b.handle = h; b.fallback = true; b.object = &o; r.post(b); r.drain(); std::printf("final failed, then fallback arrives: state %d -> %d (2 = Ready, 1 = Fallback, 3 = Failed)\n", a, int(r.state(h))); }
}
// RESULT (phase/f17 81d38a9ce6b9)
// PipelineRegistry: distinct observable layouts 684, histories replayed 14214, transitions 14213
// stagedDone != (staged != null): 0 | bornPending != (reload pending && generation == pending): 0 | (state == Ready) != (final != null): 0 | final and fallback both held: 0 | Fallback without object: 0 | objects not owned exactly once: 0 | leaked or freed twice at destruction: 0
// final failed, then fallback arrives: state 3 -> 1 (2 = Ready, 1 = Fallback, 3 = Failed)
// Bound: histories of at most 9 events, 2 entries, 3 reloads; one representative history per layout.
