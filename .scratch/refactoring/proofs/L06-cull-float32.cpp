// Float32 conservativeness of the engine's culling tests (cull_math.h / meshlet_cull_math.h, unmodified) against the vertices the
// vertex path itself computes in float32: pw = M*v, clip = VP*pw.  A violation is an OBSERVABLE one: the test rejects the bound
// while a vertex on its sphere lands inside the tested region.
// Domain: 1920x1080, near 0.1, infinite reverse-Z, camera and object at world magnitude R, M = rotation x uniform scale (the tight
// case of the Gershgorin bound), extreme sphere points.  Controls: radius x 0.99 and depth margin x -1000 must produce violations.
#include "renderer/meshlet_cull_math.h"
#include <cstdio>
#include <cstring>
#include <random>
using namespace phosphor;
struct V { double x, y, z; };
static V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static V operator*(V a, double s) { return {a.x * s, a.y * s, a.z * s}; }
static double dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static V norm(V a) { return a * (1.0 / std::sqrt(dot(a, a))); }
static void xf(const float* m, const float* v, float* o, int rows) {
    for (int r = 0; r < rows; ++r) o[r] = m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r];
}
int main(int argc, char** argv) {
    const bool controlRadius = argc > 1 && !std::strcmp(argv[1], "radius");
    const bool controlDepth  = argc > 1 && !std::strcmp(argv[1], "depth");
    const bool candidate = argc > 1 && !std::strcmp(argv[1], "candidate");
    const double kNear = 0.1, W = 1920, H = 1080, fy = 1.0 / std::tan(0.5), fx = fy * H / W;
    std::printf("control=%s\n", argc > 1 ? argv[1] : "none");
    std::printf("%8s %10s | %9s %12s | %9s %12s | %9s\n", "R", "trials", "frustum", "max px", "depth", "max gap m", "rect");
    for (double R : {10.0, 100.0, 1000.0, 10000.0, 100000.0}) {
        std::mt19937_64 g(7);
        std::uniform_real_distribution<double> U(-1, 1), P(0, 1);
        long bad = 0, badDepth = 0, badRect = 0, tested = 0; double maxPx = 0, maxGap = 0;
        for (long t = 0; t < 400000; ++t) {
            const V eye = norm({U(g), U(g) * 0.1, U(g)}) * R;
            const V f = (t & 1) ? norm({U(g), 0.3 * U(g), U(g)}) : V{0, 0, -1};
            const V s = norm(cross(f, {0, 1, 0})), u = cross(s, f);
            // view-projection built in double, stored in float (as a renderer that rounds once)
            const V rx = s * fx, ry = u * fy;
            const double vd[16] = {rx.x, ry.x, 0, f.x, rx.y, ry.y, 0, f.y, rx.z, ry.z, 0, f.z, -dot(rx, eye), -dot(ry, eye), kNear, -dot(f, eye)};
            float vp[16]; for (int i = 0; i < 16; ++i) vp[i] = float(vd[i]);
            GPUMeshletCullParams p{};
            p.viewport[0] = float(W); p.viewport[1] = float(H); p.nearPlane = float(kNear);
            p.hizSize[0] = 1024; p.hizSize[1] = 1024; p.hizLevels = 11;
            // planes exactly as extractFrustumPlanesReverseZ (cull_reference.cpp): rows of the float32 matrix, normalised in float32
            V pn[5];
            for (int i = 0; i < 5; ++i) {
                const int r = i < 2 ? 0 : i < 4 ? 1 : 2; const float sg = (i == 1 || i >= 3) ? -1.0f : 1.0f;
                float q[4]; for (int j = 0; j < 4; ++j) q[j] = vp[4 * j + 3] + sg * vp[4 * j + r];
                const float len = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
                for (int j = 0; j < 4; ++j) p.planes[i * 4 + j] = q[j] / len;
                pn[i] = norm({q[0], q[1], q[2]});
            }
            // rotation x uniform scale
            const V a = norm({U(g), U(g), U(g)}), b0 = norm(cross(a, {U(g), U(g), U(g)})), c0 = cross(a, b0);
            const double sc = 0.25 + 2 * P(g), rad = 0.02 + 0.5 * P(g), dist = 0.5 + 30 * P(g) * P(g);
            const int k = int(P(g) * 4);
            const bool frustumCase = (t >> 1) & 1;
            const V nrm = frustumCase ? pn[k] : f;
            // frustum case: the sphere centre lies r (1 +- 1e-4) outside side plane k; depth case: in front of the camera
            V centre = eye + f * dist;
            if (frustumCase) centre = centre + pn[k] * (-dot(pn[k], centre + eye * -1) - rad * sc * (1 + 1e-4 * U(g)));
            float m[16] = {float(a.x * sc), float(a.y * sc), float(a.z * sc), 0, float(b0.x * sc), float(b0.y * sc), float(b0.z * sc), 0,
                           float(c0.x * sc), float(c0.y * sc), float(c0.z * sc), 0, float(centre.x), float(centre.y), float(centre.z), 1};
            GPUMeshletBounds mb{}; mb.radius = float(rad); mb.coneCutoff = 1;
            const float inflated = mb.radius;
            if (controlRadius) mb.radius *= 0.99f;
            const GPUWorldSphere w = meshletWorldSphere(m, mb);
            bool culled = meshletFrustumCulled(p, w);
            if (candidate) { // candidate fix: absolute margin proportional to the magnitude of the terms (4 x 2^-23)
                culled = false;
                for (int i = 0; i < 5; ++i) {
                    const float ax = p.planes[i * 4] * w.x, ay = p.planes[i * 4 + 1] * w.y, az = p.planes[i * 4 + 2] * w.z, d = p.planes[i * 4 + 3];
                    if (ax + ay + az + d + w.r < -4.0f / 8388608.0f * (std::fabs(ax) + std::fabs(ay) + std::fabs(az) + std::fabs(d))) culled = true;
                }
            }
            const HiZFootprint fp = hizFootprint(vp, w, p);
            ++tested;
            // the extreme mesh-space point towards the normal (frustum) or towards the camera (depth), plus 6 random ones
            for (int i = 0; i < 7; ++i) {
                V d = i ? norm({U(g), U(g), U(g)}) : (frustumCase ? nrm : f * -1);
                const V dm{dot(d, a), dot(d, b0), dot(d, c0)};
                const float v[3] = {float(dm.x * inflated), float(dm.y * inflated), float(dm.z * inflated)};
                float pw[3], c[4]; xf(m, v, pw, 3); xf(vp, pw, c, 4);
                const double cw = c[3]; if (cw <= kNear) continue;
                const double px = (c[0] / cw * 0.5 + 0.5) * W, py = (0.5 - c[1] / cw * 0.5) * H;
                if (culled) {
                    const double in = std::min(std::min(px, W - px), std::min(py, H - py));
                    if (in > 0) { ++bad; maxPx = std::max(maxPx, in); }
                }
                if (fp.usable) {
                    const float depth = c[2] / c[3];
                    const float eps = controlDepth ? -1000 * HIZ_DEPTH_EPS : HIZ_DEPTH_EPS;
                    if (depth > fp.nearestDepth * (1 + eps)) { ++badDepth; maxGap = std::max(maxGap, kNear / fp.nearestDepth - kNear / depth); }
                    if (px >= 0 && py >= 0 && px < W && py < H) {
                        const u32 s2 = fp.level + 1, tx = u32(px) >> s2, ty = u32(py) >> s2;
                        if (tx < fp.x0 || tx > fp.x1 || ty < fp.y0 || ty > fp.y1) ++badRect;
                    }
                }
            }
        }
        std::printf("%8.0f %10ld | %9ld %12.4g | %9ld %12.4g | %9ld\n", R, tested, bad, maxPx, badDepth, maxGap, badRect);
    }
}
