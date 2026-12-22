// L08 probe: GI reservoir history after a reset, with and without the age limit (CPU twin src/renderer/gi_reservoir.h).
// Build: c++ -std=c++20 -O2 -I src -I <glm> L08-gi-age.cpp
// One fresh path per pixel and frame, temporal merge (history = temporal output), four neighbours, static scene.
// Secondary radiance = direct part + indirect part. The indirect part is what the probe atlas returns:
//   0 on the reset frame (gi_common.h:53), then a(t+1) = 0.95 a(t) + 0.05 (s + rho a(t)) from a(1) = s.
// Prints, per frame, the bias against the truth of THAT frame, the relative RMSE and the mean M.
#include "renderer/gi_reservoir.h"
#include <cstdio>
#include <random>
#include <vector>
using namespace phosphor;
int main() {
    constexpr u32 N = 256, L = 64, frames = 200, neighbours = 4, runs = 60;
    constexpr double rho = 0.5, single = 0.5; // steady indirect = single / (1 - rho) = 1, equal to the mean direct part
    std::mt19937 scene(7); std::uniform_real_distribution<double> U(0.0, 1.0);
    std::vector<double> direct(L); double sum = 0;
    for (auto& d : direct) { d = U(scene) < 0.4 ? 0.0 : std::pow(U(scene), 3.0); sum += d; }
    for (auto& d : direct) d *= L / sum;                       // mean 1
    std::vector<double> atlas(frames, 0.0); double a = 0;
    for (u32 t = 0; t < frames; ++t) { atlas[t] = a; a = t == 0 ? single : 0.95 * a + 0.05 * (single + rho * a); }
    std::vector<double> product;
    struct Rule { const char* name; u32 maxAge, cap; };
    for (const Rule rule : {Rule{"product (age<32, cap 32)", 32, 32}, Rule{"no age, cap 32", ~0u, 32}, Rule{"no age, cap 16", ~0u, 16}, Rule{"no age, cap 8", ~0u, 8}}) {
        std::vector<double> bias(frames), se(frames), meanM(frames);
        for (u32 run = 0; run < runs; ++run) {
            std::mt19937 g(1000 + run);
            std::vector<GPUGiReservoir> history(N), temporal(N);
            for (u32 t = 0; t < frames; ++t) {
                const double truth = 1.0 + atlas[t];
                for (u32 x = 0; x < N; ++x) {
                    const u32 i = std::min(L - 1, u32(U(g) * L));
                    GPUGiReservoir s{}, r{}; const float f = float(direct[i] + atlas[t]);
                    giAddCandidate(r, s, f, 1.0f, float(U(g))); giFinalize(r); // density 1: the integral is the mean of f
                    if (t && history[x].M && (rule.maxAge == ~0u || history[x].age < rule.maxAge)) {
                        if (rule.maxAge == ~0u) history[x].age = 0;
                        giMerge(r, history[x], history[x].target, true, float(U(g)), rule.cap); giFinalize(r);
                    }
                    temporal[x] = r;
                }
                for (u32 x = 0; x < N; ++x) {
                    GPUGiReservoir r = temporal[x];
                    for (u32 k = 0; k < neighbours; ++k) {
                        const u32 q = std::min(N - 1, u32(U(g) * N)); if (q == x) continue;
                        if (rule.maxAge != ~0u && temporal[q].age >= rule.maxAge) continue;
                        giMerge(r, temporal[q], temporal[q].target, true, float(U(g)), rule.cap);
                    }
                    giFinalize(r); const double e = double(r.target) * r.W - truth;
                    bias[t] += e / truth; se[t] += e * e / (truth * truth); meanM[t] += r.M;
                }
                history = temporal;
            }
        }
        std::vector<double> rmse(frames); double worstBias = 0, worstRmse = 0, meanRmse = 0; u32 worse = 0;
        for (u32 t = 0; t < frames; ++t) {
            rmse[t] = std::sqrt(se[t] / (N * runs));
            if (t >= 20) { worstBias = std::max(worstBias, std::abs(bias[t] / (N * runs))); worstRmse = std::max(worstRmse, rmse[t]); meanRmse += rmse[t] / (frames - 20); }
            if (!product.empty() && rmse[t] > 1.02 * product[t]) ++worse;
        }
        if (product.empty()) product = rmse;
        std::printf("rule %s\n  frames 20-199: worst bias %.3f, worst relRMSE %.3f, mean relRMSE %.3f; frames more than 2%% above the product: %u of %u\n", rule.name, worstBias, worstRmse, meanRmse, worse, frames);
        for (u32 t = 0; t < frames; ++t)
            if (t < 12 || (t >= 28 && t < 38) || t % 10 == 0 || t == 65 || t == 66 || t == 67)
                std::printf("  f%03u truth %.3f  bias %+.3f  relRMSE %.3f  M %6.1f\n", t, 1.0 + atlas[t], bias[t] / (N * runs), std::sqrt(se[t] / (N * runs)), meanM[t] / (N * runs));
    }
}
