// L08 probe: (1) absolute 2 cm position gate of the solar history under the real jitter; (2) redundancy of the revision words in the record.
#include "renderer/history_registry.h"
#include "renderer/shadow_math.h"
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <cmath>
#include <cstdio>
#include <vector>
using namespace phosphor;
static glm::dmat4 jittered(u32 sample, u32 w, u32 h) {
    const float t = std::tan(glm::radians(30.0f)); glm::mat4 P(0); P[0][0] = 1 / (t * float(w) / h); P[1][1] = 1 / t; P[2][3] = -1; P[3][2] = 0.1f;
    glm::mat4 J = P; const auto j = temporalJitter(sample); applyRasterJitter(&J[0][0], &P[0][0], j[0], j[1], w, h); return glm::dmat4(J);
}
static glm::dvec3 ray(const glm::dmat4& P, double px, double py, u32 w, u32 h) {
    const glm::dvec4 q = glm::inverse(P) * glm::dvec4(2 * px / w - 1, 1 - 2 * py / h, 1, 1); return glm::dvec3(q) / q.w;
}
int main() {
    const u32 w = 1920, h = 1080;
    for (int scene = 0; scene < 2; ++scene) {
        std::printf(scene ? "facing wall at distance d\n" : "horizontal floor, camera 1.7 m above, static camera and scene\n");
        for (double d : {3., 6., 9., 12., 20., 30., 45., 60.}) {
            u64 ok = 0, okStill = 0, n = 0;
            for (u32 s = 1; s <= 16; ++s) for (int still = 0; still < 2; ++still) {
                const auto now = jittered(s, w, h), old = jittered(still ? s : s - 1, w, h);
                const double row = scene ? 540 : 540 + 1.7 / d / std::tan(glm::radians(30.0)) * 540;
                for (int dx = 0; dx < 40; ++dx) {
                    const double x = 700 + 13 * dx + 0.5, y = std::floor(row) + (dx % 5) + 0.5;
                    auto hit = [&](glm::dvec3 r) { return scene ? r * (d / -r.z) : r * (-1.7 / r.y); };
                    const glm::dvec3 a = hit(ray(now, x, y, w, h)); const glm::dvec4 c = old * glm::dvec4(a, 1);
                    const double ox = (c.x / c.w * 0.5 + 0.5) * w, oy = (0.5 - c.y / c.w * 0.5) * h;
                    const glm::dvec3 b = hit(ray(old, std::floor(ox) + 0.5, std::floor(oy) + 0.5, w, h));
                    GPUShadowParams p{}; p.flags = SHADOW_FLAG_HISTORY_VALID; p.temporalPositionThreshold = 0.02f; p.temporalNormalThreshold = 0.95f;
                    GPUShadowSurface cur{}; GPUShadowHistory prev{}; cur.valid = prev.valid = 1; cur.geometricNormal[1] = prev.geometricNormal[1] = 1;
                    for (int k = 0; k < 3; ++k) { cur.position[k] = float(a[k]); prev.position[k] = float(b[k]); }
                    const bool m = shadowHistoryMatches(p, cur, prev); if (still) okStill += m; else { ok += m; ++n; }
                }
            }
            std::printf("  d %5.1f m: accepted %5.1f%% with jitter, %5.1f%% without (control)\n", d, 100.0 * ok / n, 100.0 * okStill / n);
        }
    }
    // Exhaustive bounded check with the REAL registry: 2 views x 5 events, all sequences of 6 frames.
    for (int broken = 0; broken < 2; ++broken) {
        u64 sequences = 0, reuse = 0, bad = 0; u32 total = 1; for (int i = 0; i < 6; ++i) total *= 10;
        for (u32 code = 0; code < total; ++code) {
            HistoryRegistry reg; struct Tag { u32 view = ~0u, light = 0; u64 epoch = 0; } buffer[2]; u32 light = 1; u64 epoch = 1; u32 c = code; float m[16]{};
            for (u32 fr = 0; fr < 6; ++fr) {
                const u32 view = c % 2, event = c / 2 % 5; c /= 10;
                if (event == 1) ++epoch; if (event == 2) { ++light; ++epoch; } if (event == 4) for (u32 v = 0; v < 2; ++v) reg.invalidate(v, "layout");
                const auto decision = reg.begin(view, {8, 8, 8, 8}, broken ? 1 : epoch, event == 3, false);
                if (!decision.reset) { ++reuse; const auto& t = buffer[view]; bad += t.view != view || t.light != light || t.epoch != epoch; }
                buffer[view] = {view, light, epoch}; reg.read(view, fr + 1); reg.write(view, fr + 1, m);
            }
            ++sequences;
        }
        std::printf("%s: %llu sequences, %llu history reads, %llu with a tag different from the current one\n", broken ? "negative control (epoch not given to begin)" : "registry", sequences, reuse, bad);
    }
}
