// L08 probe: synchronous history expiry of the DI reservoir chain (CPU twin src/renderer/reservoir.h).
// Static scene, all pixels reset on frame 0, product presets (8 candidates, M cap 64, age 16, 4 neighbours).
// Prints, per frame, mean M and RMSE of the estimate, for three rules: product / no age / de-phased initial age.
#include "renderer/reservoir.h"
#include <cstdio>
#include <random>
#include <vector>
using namespace phosphor;
int main() {
    constexpr u32 N = 256, L = 32, frames = 70, candidates = 8, neighbours = 4, maxM = 64, runs = 40;
    std::mt19937 scene(7); std::uniform_real_distribution<double> U(0.0, 1.0);
    std::vector<double> f(L), vis(L); double truth = 0;
    for (u32 i = 0; i < L; ++i) { f[i] = std::pow(U(scene), 6.0) + 1e-3; vis[i] = U(scene) < 0.6; truth += f[i] * vis[i]; }
    for (int rule = 0; rule < 3; ++rule) {
        std::vector<double> se(frames), meanM(frames), hist(frames);
        for (u32 run = 0; run < runs; ++run) {
            std::mt19937 g(1000 + run);
            GPUDIParams p{}; p.viewID = 0; p.historyEpoch = 1; p.lightRevision = 1; p.maxHistoryAge = rule == 1 ? ~0u : 16u;
            std::vector<GPUDIReservoir> history(N), temporal(N), out(N);
            for (u32 t = 0; t < frames; ++t) {
                for (u32 x = 0; x < N; ++x) {
                    GPUDIReservoir r{}; r.historyEpoch = 1; r.lightRevision = 1;
                    for (u32 c = 0; c < candidates; ++c) {
                        const u32 l = std::min(L - 1, u32(U(g) * L));
                        GPUDIReservoir s{}; s.lightIndex = l; s.lightID = l; s.lightRevision = 1; s.target = float(f[l]);
                        di::stream(r, s, f[l] * L, 1, U(g));
                    }
                    if (rule == 2 && t == 0) r.age = (x * 2654435761u >> 16) % 16u;
                    di::finalize(r);
                    if (t) { GPUSampledLight li{}; li.id = history[x].lightID;
                        if (di::reusable(history[x], p, li)) { di::merge(r, history[x], float(f[history[x].lightIndex]), maxM, U(g)); hist[t] += 1; } }
                    di::finalize(r); temporal[x] = r;
                }
                for (u32 x = 0; x < N; ++x) {
                    GPUDIReservoir r = temporal[x];
                    for (u32 k = 0; k < neighbours; ++k) {
                        const u32 q = std::min(N - 1, u32(U(g) * N)); if (q == x) continue;
                        GPUSampledLight li{}; li.id = temporal[q].lightID;
                        if (di::reusable(temporal[q], p, li)) di::merge(r, temporal[q], float(f[temporal[q].lightIndex]), maxM, U(g), false);
                    }
                    di::finalize(r); out[x] = r;
                    const double e = (r.valid ? f[r.lightIndex] * vis[r.lightIndex] * r.normalization : 0.0) - truth;
                    se[t] += e * e; meanM[t] += r.M;
                }
                history = temporal;
            }
        }
        std::printf("rule %s\n", rule == 0 ? "product(age<16)" : rule == 1 ? "no-age" : "de-phased");
        for (u32 t = 0; t < frames; ++t)
            std::printf("  f%02u M %7.1f  history %5.1f%%  relRMSE %.3f\n", t, meanM[t] / (N * runs), 100.0 * hist[t] / (N * runs), std::sqrt(se[t] / (N * runs)) / truth);
    }
}
