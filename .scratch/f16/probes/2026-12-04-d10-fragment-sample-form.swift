// F16 ticket 14b diagnosis: in a FRAGMENT shader, does sample(uv, gradient2d(dfdx(uv), dfdy(uv))) equal the same sample through an
// exact identity transform the compiler cannot see (uv * k + o, gradients * k, k = 1 and o = 1 from a buffer)?  A perspective plane
// (w from 1 to 12) with a 512x512 checker (32-texel cells, generated mipmaps), aniso 8 and 1.  Rows: r = plain explicit-dfdx sample,
// g = implicit sample(uv), b = opaque-transform explicit sample, a = opaque-transform with o = 0 (k only).
import Metal
import Foundation

let side = 512, cell = 32, W = 1024, H = 1024
var pixels = [UInt8](repeating: 255, count: side * side * 4)
for y in 0..<side { for x in 0..<side {
    let v: UInt8 = ((x / cell + y / cell) % 2 == 0) ? 51 : 230
    let i = (y * side + x) * 4; pixels[i] = v; pixels[i + 1] = v; pixels[i + 2] = v
} }
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: side, height: side, mipmapped: true)
td.usage = [.shaderRead]; td.storageMode = .private
let tex = device.makeTexture(descriptor: td)!
let sd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: side, height: side, mipmapped: false)
sd.storageMode = .shared
let staging = device.makeTexture(descriptor: sd)!
pixels.withUnsafeBytes { staging.replace(region: MTLRegionMake2D(0, 0, side, side), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: side * 4) }
do {
    let cb = queue.makeCommandBuffer()!; let b = cb.makeBlitCommandEncoder()!
    b.copy(from: staging, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0), sourceSize: MTLSize(width: side, height: side, depth: 1),
           to: tex, destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
    b.generateMipmaps(for: tex); b.endEncoding(); cb.commit(); cb.waitUntilCompleted()
}
let source = """
#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; float2 uv; };
constexpr sampler s8(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(8));
constexpr sampler s1(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(1));
vertex V vs(uint id [[vertex_id]]) {
    // a floor plane seen at a grazing angle: near edge w = 1, far edge w = 12 (perspective-correct uv 0..6)
    const float2 c[4] = {float2(-1, -1), float2(1, -1), float2(-1, 1), float2(1, 1)};
    const float w[4] = {1.0f, 1.0f, 12.0f, 12.0f};
    const float2 uv[4] = {float2(0, 0), float2(3, 0), float2(0, 6), float2(3, 6)};
    V o; o.pos = float4(c[id] * w[id] * float2(0.97f, 0.93f) + float2(0.013f, 0.021f) * w[id], 0.5f * w[id], w[id]); o.uv = uv[id] + float2(0.137f, 0.291f);
    return o;
}
struct Params { float k; float o; uint aniso; };
fragment float4 fs(V in [[stage_in]], texture2d<float> t [[texture(0)]], constant Params &p [[buffer(0)]]) {
    const float2 dx = dfdx(in.uv), dy = dfdy(in.uv);
    if (p.aniso == 8u) {
        return float4(t.sample(s8, in.uv, gradient2d(dx, dy)).x, t.sample(s8, in.uv).x,
                      t.sample(s8, in.uv * p.k + p.o, gradient2d(dx * p.k, dy * p.k)).x, t.sample(s8, in.uv * p.k, gradient2d(dx * p.k, dy * p.k)).x);
    }
    return float4(t.sample(s1, in.uv, gradient2d(dx, dy)).x, t.sample(s1, in.uv).x,
                  t.sample(s1, in.uv * p.k + p.o, gradient2d(dx * p.k, dy * p.k)).x, t.sample(s1, in.uv * p.k, gradient2d(dx * p.k, dy * p.k)).x);
}
"""
let library = try! device.makeLibrary(source: source, options: nil)
let pd = MTLRenderPipelineDescriptor()
pd.vertexFunction = library.makeFunction(name: "vs"); pd.fragmentFunction = library.makeFunction(name: "fs")
pd.colorAttachments[0].pixelFormat = .rgba32Float
let pipeline = try! device.makeRenderPipelineState(descriptor: pd)
let od = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: W, height: H, mipmapped: false)
od.usage = [.renderTarget]; od.storageMode = .shared
let target = device.makeTexture(descriptor: od)!
struct Params { var k: Float; var o: Float; var aniso: UInt32 }
for aniso: UInt32 in [8, 1] {
    var params = Params(k: 1.0, o: 1.0, aniso: aniso)
    let rp = MTLRenderPassDescriptor()
    rp.colorAttachments[0].texture = target; rp.colorAttachments[0].loadAction = .clear; rp.colorAttachments[0].storeAction = .store
    rp.colorAttachments[0].clearColor = MTLClearColor(red: -1, green: -1, blue: -1, alpha: -1)
    let cb = queue.makeCommandBuffer()!; let e = cb.makeRenderCommandEncoder(descriptor: rp)!
    e.setRenderPipelineState(pipeline); e.setFragmentTexture(tex, index: 0); e.setFragmentBytes(&params, length: MemoryLayout<Params>.stride, index: 0)
    e.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4); e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    var out = [Float](repeating: 0, count: W * H * 4)
    out.withUnsafeMutableBytes { target.getBytes($0.baseAddress!, bytesPerRow: W * 16, from: MTLRegionMake2D(0, 0, W, H), mipmapLevel: 0) }
    var covered = 0
    var maxRG: Float = 0, maxRB: Float = 0, maxRA: Float = 0, maxGB: Float = 0
    var overRG = 0, overRB = 0, overRA = 0, overGB = 0
    for i in 0..<(W * H) {
        let r = out[i * 4], g = out[i * 4 + 1], b = out[i * 4 + 2], a = out[i * 4 + 3]
        if r < 0 { continue }
        covered += 1
        let drg = abs(r - g), drb = abs(r - b), dra = abs(r - a), dgb = abs(g - b)
        maxRG = max(maxRG, drg); maxRB = max(maxRB, drb); maxRA = max(maxRA, dra); maxGB = max(maxGB, dgb)
        if drg > 0.002 { overRG += 1 }; if drb > 0.002 { overRB += 1 }; if dra > 0.002 { overRA += 1 }; if dgb > 0.002 { overGB += 1 }
    }
    print(String(format: "aniso %u, covered %d: plain-explicit vs implicit max %.4f (%d > 0.002) | plain vs opaque k,o=1 max %.4f (%d) | plain vs opaque k only max %.4f (%d) | implicit vs opaque max %.4f (%d)",
                 aniso, covered, maxRG, overRG, maxRB, overRB, maxRA, overRA, maxGB, overGB))
}
