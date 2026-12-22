// L08 probe: DDGI ray set (src/renderer/probe_grid.cpp probeRayDirection) and relocation in a narrow gap.
#include "renderer/probe_grid.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
using namespace phosphor;
int main() {
    const float kPi = 3.14159265358979f;
    for (u32 n : {64u, 256u}) {
        float best = 0; for (u32 fr = 0; fr < 4096; ++fr) for (u32 r = 0; r < n; ++r) best = std::max(best, probeRayDirection(r, n, fr).z);
        std::printf("rays %u: max z over the 4096-frame period %.6f -> unsampled polar cap half-angle %.2f deg\n", n, best, std::acos(best) * 180 / kPi);
        for (float deg : {5.f, 9.f, 12.f, 20.f}) {
            const float c = std::cos(deg * kPi / 180); const double exact = kPi * (1 - double(c) * c);
            double z = 0, x = 0;
            for (u32 fr = 0; fr < 4096; ++fr) for (u32 r = 0; r < n; ++r) { const auto d = probeRayDirection(r, n, fr); if (d.z > c) z += d.z; if (d.x > c) x += d.x; }
            const double k = 4 * kPi / (4096.0 * n);
            std::printf("  cap %4.1f deg: irradiance/exact  axis +Z %.3f   axis +X (control) %.3f\n", deg, z * k / exact, x * k / exact);
        }
    }
    // Slab walls at x = +-half around the probe, infinite in y, z; everything is a front face.
    for (float half : {0.06f, 0.09f, 0.11f}) for (float start : {0.0f, 0.02f}) {
        ProbeGridConfig cfg; cfg.origin = {0, 0, 0}; ProbeGrid grid(cfg);
        u32 active = 0, last = 0; const u32 frames = 400;
        for (u32 fr = 0; fr < frames; ++fr) {
            const glm::vec3 p = grid.position(0); std::vector<GPUProbeRay> rays(cfg.raysPerProbe);
            for (u32 r = 0; r < rays.size(); ++r) { const auto d = probeRayDirection(r, cfg.raysPerProbe, fr); GPUProbeRay q{};
                const float x = p.x + start; float t = std::abs(d.x) < 1e-6f ? cfg.maxDistance : ((d.x > 0 ? half : -half) - x) / d.x;
                q.direction[0] = d.x; q.direction[1] = d.y; q.direction[2] = d.z; q.distance = std::clamp(t, 0.f, cfg.maxDistance); rays[r] = q; }
            const auto u = grid.update(0, rays); active += u.active; if (fr >= frames - 100) last += u.active;
        }
        std::printf("slab half-width %.2f start %.2f: active %u/%u frames, last 100: %u, offset x %.4f\n", half, start, active, frames, last, grid.states()[0].offset[0]);
    }
}
