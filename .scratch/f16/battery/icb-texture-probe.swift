// F16 battery fix F3 (2026-12-02): which fragment constructs Metal refuses in an ICB-capable render pipeline (M5 Max, macOS 27.3).
// Run: python3 -I tools/gpu_lock.py swift icb-texture-probe.swift  (probe 1 = textures, probe 2 = ray tracing)
// Results 2026-12-02: fs_plain OK; fs_tex_used FAIL; fs_tex_read FAIL; fs_tex_unused OK; fs_depth_used FAIL; fs_bindless OK;
// fs_dyn FAIL; fs_fc fc=false OK; fs_fc fc=true FAIL; fs_as_only OK; fs_ift (linked, icb) OK; fs_query OK.
// Failure text: "Fragment shader cannot be used with indirect command buffers".
// ===== probe 1 =====
import Metal
let src = """
#include <metal_stdlib>
using namespace metal;
struct VOut { float4 pos [[position]]; float2 uv; };
vertex VOut vs(uint vid [[vertex_id]], const device float4* p [[buffer(0)]]) { VOut o; o.pos = p[vid]; o.uv = p[vid].xy; return o; }
fragment float4 fs_plain(VOut in [[stage_in]], constant float4& c [[buffer(0)]]) { return c; }
fragment float4 fs_tex_used(VOut in [[stage_in]], texture2d<float> t [[texture(0)]]) { constexpr sampler s; return t.sample(s, in.uv); }
fragment float4 fs_tex_read(VOut in [[stage_in]], texture2d<float> t [[texture(0)]]) { return t.read(uint2(in.pos.xy)); }
fragment float4 fs_tex_unused(VOut in [[stage_in]], texture2d<float> t [[texture(0)]], constant float4& c [[buffer(0)]]) { return c; }
fragment float4 fs_depth_used(VOut in [[stage_in]], depth2d<float> d [[texture(0)]]) { return float4(d.read(uint2(in.pos.xy))); }
struct Handle { texture2d<float> t; };
fragment float4 fs_bindless(VOut in [[stage_in]], const device Handle* h [[buffer(0)]]) { constexpr sampler s; return h[0].t.sample(s, in.uv); }
constant bool useTex [[function_constant(0)]];
fragment float4 fs_fc(VOut in [[stage_in]], texture2d<float> t [[texture(0)]], constant float4& c [[buffer(0)]]) { if (useTex) return t.read(uint2(in.pos.xy)); return c; }
fragment float4 fs_dyn(VOut in [[stage_in]], texture2d<float> t [[texture(0)]], constant uint& f [[buffer(0)]]) { if (f != 0u) return t.read(uint2(in.pos.xy)); return float4(0); }
"""
let dev = MTLCreateSystemDefaultDevice()!
let lib = try! dev.makeLibrary(source: src, options: nil)
func test(_ name: String, _ fc: Bool? = nil) {
    let d = MTLRenderPipelineDescriptor()
    d.vertexFunction = lib.makeFunction(name: "vs")
    if let v = fc { let cv = MTLFunctionConstantValues(); var b = v; cv.setConstantValue(&b, type: .bool, index: 0); d.fragmentFunction = try! lib.makeFunction(name: name, constantValues: cv) }
    else { d.fragmentFunction = lib.makeFunction(name: name) }
    d.colorAttachments[0].pixelFormat = .rgba16Float
    d.supportIndirectCommandBuffers = true
    do { _ = try dev.makeRenderPipelineState(descriptor: d); print("\(name)\(fc.map { " fc=\($0)" } ?? ""): OK") }
    catch { print("\(name)\(fc.map { " fc=\($0)" } ?? ""): FAIL \(error.localizedDescription)") }
}
for n in ["fs_plain", "fs_tex_used", "fs_tex_read", "fs_tex_unused", "fs_depth_used", "fs_bindless", "fs_dyn"] { test(n) }
test("fs_fc", false); test("fs_fc", true)
// ===== probe 2 (separate script: run it on its own) =====
// import Metal
// let src = """
// #include <metal_stdlib>
// using namespace metal;
// using namespace raytracing;
// struct VOut { float4 pos [[position]]; float3 wp; };
// vertex VOut vs(uint vid [[vertex_id]], const device float4* p [[buffer(0)]]) { VOut o; o.pos = p[vid]; o.wp = p[vid].xyz; return o; }
// struct Payload { uint hits; };
// [[intersection(triangle, triangle_data, instancing)]]
// bool alpha_fn(uint prim [[primitive_id]], ray_data Payload& pl [[payload]], const device float* m [[buffer(0)]]) { pl.hits++; return m[prim] > 0.5f; }
// fragment float4 fs_as_only(VOut in [[stage_in]], instance_acceleration_structure as [[buffer(1)]]) {
//     intersector<triangle_data, instancing> it; ray r(in.wp, float3(0,1,0), 0.001, 100.0);
//     auto h = it.intersect(r, as); return float4(h.type == intersection_type::none ? 1.0 : 0.0);
// }
// fragment float4 fs_ift(VOut in [[stage_in]], instance_acceleration_structure as [[buffer(1)]], intersection_function_table<triangle_data, instancing> ift [[buffer(2)]]) {
//     intersector<triangle_data, instancing> it; it.accept_any_intersection(true); ray r(in.wp, float3(0,1,0), 0.001, 100.0);
//     Payload pl{0}; auto h = it.intersect(r, as, 0xFF, ift, pl); return float4(h.type == intersection_type::none ? 1.0 : 0.0);
// }
// fragment float4 fs_query(VOut in [[stage_in]], instance_acceleration_structure as [[buffer(1)]], const device float* m [[buffer(3)]]) {
//     intersection_params pr; pr.accept_any_intersection(true); ray r(in.wp, float3(0,1,0), 0.001, 100.0);
//     intersection_query<triangle_data, instancing> q(r, as, pr);
//     for (uint i = 0; i < 64u && q.next(); ++i) { if (q.get_candidate_intersection_type() == intersection_type::triangle && m[q.get_candidate_primitive_id()] > 0.5f) q.commit_triangle_intersection(); }
//     return float4(q.get_committed_intersection_type() == intersection_type::none ? 1.0 : 0.0);
// }
// """
// let dev = MTLCreateSystemDefaultDevice()!
// let lib = try! dev.makeLibrary(source: src, options: nil)
// func test(_ name: String, linked: Bool, icb: Bool) {
//     let d = MTLRenderPipelineDescriptor()
//     d.vertexFunction = lib.makeFunction(name: "vs"); d.fragmentFunction = lib.makeFunction(name: name)
//     d.colorAttachments[0].pixelFormat = .rgba16Float
//     d.supportIndirectCommandBuffers = icb
//     if linked { let lf = MTLLinkedFunctions(); lf.functions = [lib.makeFunction(name: "alpha_fn")!]; d.fragmentLinkedFunctions = lf }
//     do { _ = try dev.makeRenderPipelineState(descriptor: d); print("\(name) linked=\(linked) icb=\(icb): OK") }
//     catch { print("\(name) linked=\(linked) icb=\(icb): FAIL \(error.localizedDescription)") }
// }
// test("fs_as_only", linked: false, icb: true)
// test("fs_ift", linked: true, icb: false)
// test("fs_ift", linked: true, icb: true)
// test("fs_query", linked: false, icb: true)
