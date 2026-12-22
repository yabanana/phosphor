// Size of the float32 margin a conservative sphere/plane test needs, against the vertices of BOTH vertex forms of the engine:
//   A: VP * (M * v)  (forward, shadows, resolve)      B: (VP * M) * v  (visibility_mesh, visibility_mesh_vc)
// Test: reject iff dist + r < -k * 2^-23 * (|nx cx| + |ny cy| + |nz cz| + |d|) [plane term]; "S" adds k * 2^-23 * (|M||c| + |t|)_1 to r.
// Cases: "at R"  = the instance is translated to R, sphere centre near the mesh origin;
//        "mesh"  = the geometry is authored at R in mesh space, M has no translation;
//        "cancel"= authored at R and translated back near the origin (camera near the origin).
// Every sphere lies r (1 +- 1e-4) outside one side plane (first argument "narrow"), or r (1 +- 1e-4) +- 1e-5 R ("wide", the default); the tested
// vertex is the extreme point towards the plane.  The "impl" column is the real meshletFrustumCulled of the header found by -I.
// Control: k = 0 (the present test) must show violations.  A violation = the bound is rejected and the vertex is inside the viewport.
// Build from the repository root (CPU only):
//   clang++ -std=c++20 -O2 -ffp-contract=off -Isrc <this file> -o cull-margin && ./cull-margin narrow && ./cull-margin wide
// Recorded on revision 81d38a9ce6b9 (200,000 spheres per row, seed 11), narrow band:
//   the present header rejects visible vertices in every row at 10 m and beyond, e.g. "at R" 1 km form A 23,532, "cancel" 1 km form A 24,572;
//   a margin on the plane terms alone, k = 4, still leaves 21,654 in "cancel" 1 km form A;
//   the same margin plus the term on the radius ("S") leaves 0 for every k >= 1 in all 40 rows.
// With cullWorldSphere enlarged by 2^-20 * sum(|M c| terms + |t|) and no plane margin the "impl" column is 0 in all 40 rows of both bands.  In the
// narrow band that margin is wider than the band, so most rows cull nothing: use the wide band (22,158 to 72,518 culled per row) to see that the
// fixed test still culls.  Uniform scale, one rounding of the matrix: an engine that composes matrices in float32 can have a larger error.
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

static void mul(const float* a, const float* b, float* o) { for (int c = 0; c < 4; ++c) for (int r = 0; r < 4; ++r) o[4*c+r] = a[r]*b[4*c] + a[4+r]*b[4*c+1] + a[8+r]*b[4*c+2] + a[12+r]*b[4*c+3]; }
int main(int argc, char** argv) {
    const bool wide = argc < 2 || std::strcmp(argv[1], "narrow") != 0;
    const double kNear = 0.05, W = 1920, H = 1080, fy = 1.0 / std::tan(0.5), fx = fy * H / W;
    const int K[] = {0, 1, 2, 4, 8, 16}; const char* names[] = {"at R", "mesh", "cancel", "far"};
    std::printf("%-7s %8s form | violations for k = 0 1 2 4 8 16 (plane term) || with S | max px at k = 0\n", "case", "R");
    for (int kind = 0; kind < 4; ++kind) for (double R : {10.0, 100.0, 1000.0, 10000.0, 100000.0}) {
        long bad[2][2][6] = {}, impl[2] = {}, culledAll = 0; double worst[2] = {};
        std::mt19937_64 g(11); std::uniform_real_distribution<double> U(-1, 1), P(0, 1);
        for (long t = 0; t < 200000; ++t) {
            const double E = kind == 2 ? 3.0 : R;
            const V eye = norm({U(g), U(g) * 0.1, U(g)}) * E, f = kind == 3 ? norm(norm(eye) * -1 + V{0.1 * U(g), 0.1 * U(g), 0.1 * U(g)}) : norm({U(g), 0.3 * U(g), U(g)}), s = norm(cross(f, {0, 1, 0})), u = cross(s, f);
            const float view[16] = {float(s.x), float(u.x), float(-f.x), 0, float(s.y), float(u.y), float(-f.y), 0, float(s.z), float(u.z), float(-f.z), 0, float(-dot(s, eye)), float(-dot(u, eye)), float(dot(f, eye)), 1};
            const float proj[16] = {float(fx), 0, 0, 0, 0, float(fy), 0, 0, 0, 0, 0, -1, 0, 0, float(kNear), 0};
            float vp[16]; mul(proj, view, vp); // composed in float32, as glm does
            float pl[4]; V pn; { const int k = int(P(g) * 4), r = k / 2; const float sg = k & 1 ? -1.0f : 1.0f; for (int j = 0; j < 4; ++j) pl[j] = vp[4*j+3] + sg * vp[4*j+r];
                const float len = std::sqrt(pl[0]*pl[0] + pl[1]*pl[1] + pl[2]*pl[2]); pn = norm({pl[0], pl[1], pl[2]}); for (float& x : pl) x /= len; }
            const V a = norm({U(g), U(g), U(g)}), b0 = norm(cross(a, {U(g), U(g), U(g)})), c0 = cross(a, b0);
            const double sc = 0.25 + 2 * P(g), rad = 0.02 + 0.5 * P(g), dist = kind == 3 ? R * (0.9 + 0.2 * P(g)) : 0.5 + 30 * P(g) * P(g);
            V centre = eye + f * dist;
            centre = centre + pn * (-(pl[0]*centre.x + pl[1]*centre.y + pl[2]*centre.z + double(pl[3])) - rad * sc * (1 + 1e-4 * U(g)) - (wide ? 1e-5 * R * U(g) * P(g) : 0.0));
            // world = L * (c + v) + T ; choose the mesh-space centre c, T follows
            const V cm = (kind == 0 || kind == 3) ? V{U(g), U(g), U(g)} : kind == 1 ? V{dot(centre, a) / sc, dot(centre, b0) / sc, dot(centre, c0) / sc} : norm({U(g), U(g), U(g)}) * R;
            const float cf[3] = {float(cm.x), float(cm.y), float(cm.z)};
            const V lc = a * (cf[0] * sc) + b0 * (cf[1] * sc) + c0 * (cf[2] * sc), T = kind == 1 ? V{0, 0, 0} : centre + lc * -1;
            const float m[16] = {float(a.x*sc), float(a.y*sc), float(a.z*sc), 0, float(b0.x*sc), float(b0.y*sc), float(b0.z*sc), 0, float(c0.x*sc), float(c0.y*sc), float(c0.z*sc), 0, float(T.x), float(T.y), float(T.z), 1};
            GPUMeshletBounds mb{}; for (int i = 0; i < 3; ++i) mb.center[i] = cf[i]; mb.radius = float(rad) ; mb.coneCutoff = 1;
            const V dm{dot(pn, a), dot(pn, b0), dot(pn, c0)};
            const float v[3] = {float(cf[0] + dm.x * rad), float(cf[1] + dm.y * rad), float(cf[2] + dm.z * rad)};
            // the cook computes the radius from the stored float vertices: cover the stored vertex exactly
            { const double dx = double(v[0]) - cf[0], dy = double(v[1]) - cf[1], dz = double(v[2]) - cf[2]; mb.radius = std::nextafter(float(std::sqrt(dx*dx + dy*dy + dz*dz)), 1e9f); }
            const GPUWorldSphere w = meshletWorldSphere(m, mb);
            float in[2]; for (int form = 0; form < 2; ++form) { float c[4]; if (form == 0) { float pw[3]; xf(m, v, pw, 3); xf(vp, pw, c, 4); } else { float mvp[16]; mul(vp, m, mvp); xf(mvp, v, c, 4); }
                const double cw = c[3]; in[form] = cw <= kNear ? -1 : float(std::min(std::min((c[0]/cw*0.5+0.5)*W, (0.5-c[0]/cw*0.5)*W), std::min((c[1]/cw*0.5+0.5)*H, (0.5-c[1]/cw*0.5)*H))); }
            const float px = pl[0]*w.x, py = pl[1]*w.y, pz = pl[2]*w.z, d = px + py + pz + pl[3], mag = std::fabs(px) + std::fabs(py) + std::fabs(pz) + std::fabs(pl[3]);
            float sm = 0; for (int r = 0; r < 3; ++r) sm += std::fabs(m[r]*cf[0]) + std::fabs(m[4+r]*cf[1]) + std::fabs(m[8+r]*cf[2]) + std::fabs(m[12+r]);
            { GPUMeshletCullParams q{}; for (int i = 0; i < 5; ++i) q.planes[i*4+3] = 1.0f; for (int j = 0; j < 4; ++j) q.planes[j] = pl[j]; if (meshletFrustumCulled(q, w)) { ++culledAll; for (int form = 0; form < 2; ++form) if (in[form] > 0) ++impl[form]; } }
            for (int S = 0; S < 2; ++S) for (int i = 0; i < 6; ++i) { const float e = float(K[i]) / 8388608.0f; const float r = w.r + (S ? e * sm : 0.0f);
                if (d + r < -e * mag) for (int form = 0; form < 2; ++form) if (in[form] > 0) { ++bad[S][form][i]; if (i == 0) worst[form] = std::max(worst[form], double(in[form])); } }
        }
        for (int form = 0; form < 2; ++form) { std::printf("%-7s %8.0f   %c  |", names[kind], R, "AB"[form]); for (int S = 0; S < 2; ++S) { for (int i = 0; i < 6; ++i) std::printf(" %6ld", bad[S][form][i]); std::printf(S ? " |" : " ||"); } std::printf(" %.4g | impl %ld of %ld culled\n", worst[form], impl[form], culledAll); }
    }
}