// Test samples for shared-struct-vector-member (the path component selects the rule).
struct GPUSample {
    // ruleid: shared-struct-vector-member
    float3 position;
    // ruleid: shared-struct-vector-member
    glm::vec3 direction;
    // ruleid: shared-struct-vector-member
    packed_float3 packed[2];
    // ok: shared-struct-vector-member
    float px, py, pz;
    // ok: shared-struct-vector-member
    float4 color;
    // ok: shared-struct-vector-member
    uint32_t index;
};
