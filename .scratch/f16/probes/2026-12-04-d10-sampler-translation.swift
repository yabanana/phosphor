// F16 ticket 14b diagnosis (battery attempt 4): is the GPU sampler translation-invariant for a whole-cell UV offset?
// Samples a 512x512 checker (32-texel cells, generated mipmaps) at (u + 1/16, v) and its inverted twin at (u, v) with the same explicit
// gradients, for random positions / gradients, with max_anisotropy 1 and 8.  In exact arithmetic both samples are equal (the mips of the
// inverted texture are exact 32-texel translations of the checker's, verified on the engine's own mips).  Prints max / p99 of |a - b|.
// Negative control: offset 1/16 + 1/1024 (half a texel at level 0) must differ clearly.
import Metal
import Foundation

let side = 512, cell = 32
func checker(_ inverted: Bool) -> [UInt8] {
    var p = [UInt8](repeating: 255, count: side * side * 4)
    for y in 0..<side { for x in 0..<side {
        let dark = ((x / cell + y / cell) % 2 == 0) != inverted
        let v: UInt8 = dark ? 51 : 230
        let i = (y * side + x) * 4; p[i] = v; p[i + 1] = v; p[i + 2] = v
    } }
    return p
}
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
func texture(_ data: [UInt8]) -> MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: side, height: side, mipmapped: true)
    d.usage = [.shaderRead]; d.storageMode = .private
    let t = device.makeTexture(descriptor: d)!
    let s = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: side, height: side, mipmapped: false)
    s.storageMode = .shared
    let staging = device.makeTexture(descriptor: s)!
    data.withUnsafeBytes { staging.replace(region: MTLRegionMake2D(0, 0, side, side), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: side * 4) }
    let cb = queue.makeCommandBuffer()!; let b = cb.makeBlitCommandEncoder()!
    b.copy(from: staging, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0), sourceSize: MTLSize(width: side, height: side, depth: 1), to: t, destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
    b.generateMipmaps(for: t); b.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return t
}
let source = """
#include <metal_stdlib>
using namespace metal;
constexpr sampler s1(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(1));
constexpr sampler s8(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(8));
kernel void probe(texture2d<float> a [[texture(0)]], texture2d<float> b [[texture(1)]], device const float4 *q [[buffer(0)]],
                  device float4 *out [[buffer(1)]], constant float &offset [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const float4 p = q[i];            // u, v, gradient scale (log2 texels per pixel), anisotropy direction angle
    const float len = exp2(p.z) / 512.0f, c = cos(p.w), s = sin(p.w);
    const float2 dx = float2(c, s) * len, dy = float2(-s, c) * len * 0.125f;     // 8:1 footprint
    const float2 dxi = float2(c, s) * len, dyi = float2(-s, c) * len;             // isotropic footprint
    out[i] = float4(a.sample(s1, float2(p.x + offset, p.y), gradient2d(dxi, dyi)).x - b.sample(s1, p.xy, gradient2d(dxi, dyi)).x,
                    a.sample(s8, float2(p.x + offset, p.y), gradient2d(dx, dy)).x - b.sample(s8, p.xy, gradient2d(dx, dy)).x,
                    a.sample(s1, float2(p.x + offset, p.y), gradient2d(dx, dy)).x - b.sample(s1, p.xy, gradient2d(dx, dy)).x, 0);
}
"""
let library = try! device.makeLibrary(source: source, options: nil)
let pipeline = try! device.makeComputePipelineState(function: library.makeFunction(name: "probe")!)
let ta = texture(checker(false)), tb = texture(checker(true))
let n = 1 << 20
var rng = SystemRandomNumberGenerator()
var q = [SIMD4<Float>](repeating: .zero, count: n)
for i in 0..<n { q[i] = SIMD4(Float.random(in: 0..<1, using: &rng), Float.random(in: 0..<1, using: &rng), Float.random(in: -2..<7, using: &rng), Float.random(in: 0..<6.2831853, using: &rng)) }
let qb = device.makeBuffer(bytes: q, length: n * 16, options: .storageModeShared)!
let ob = device.makeBuffer(length: n * 16, options: .storageModeShared)!
for (name, off) in [("offset 1/16", Float(1.0 / 16.0)), ("control 1/16 + 1/1024", Float(1.0 / 16.0 + 1.0 / 1024.0))] {
    var offset = off
    let cb = queue.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(pipeline); e.setTexture(ta, index: 0); e.setTexture(tb, index: 1)
    e.setBuffer(qb, offset: 0, index: 0); e.setBuffer(ob, offset: 0, index: 1); e.setBytes(&offset, length: 4, index: 2)
    e.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    let o = ob.contents().bindMemory(to: SIMD4<Float>.self, capacity: n)
    for (k, label) in ["isotropic, aniso 1", "8:1 footprint, aniso 8", "8:1 footprint, aniso 1"].enumerated() {
        var v = (0..<n).map { abs(o[$0][k]) }; v.sort()
        let over = v.filter { $0 > 0.002 }.count
        print(String(format: "%@ | %@: max %.4f p99 %.5f p99.9 %.5f, > 0.002: %d of %d", name, label, v[n - 1], v[n * 99 / 100], v[n * 999 / 1000], over, n))
    }
}
