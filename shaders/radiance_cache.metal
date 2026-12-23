#include "gi_cache_common.h"

// Correctness-first serial update: the host dispatches exactly ONE thread. Previous readers
// finish via the graph before this write; subsequent readers follow it.
// At most min(extra.cacheUpdateCount,256) candidates are considered per frame.
// No locks, RGB atomics, empty-state publish race or spin wait. A future parallel update needs evidence.
kernel void radiance_cache_update(constant GPUProbeGridParams& p [[buffer(0)]],
                                  device GPURadianceCacheEntry* cache [[buffer(1)]],
                                  const device GPUGiReservoir* candidates [[buffer(2)]],
                                  constant GPUProbeTraceExtra& extra [[buffer(3)]]) {
    if(p.reset) for(uint lane=0;lane<p.cacheCapacity;++lane) cache[lane]={};
    uint updateCount=min(extra.cacheUpdateCount,256u),candidateCount=extra.cacheCandidateCount;
    if(!candidateCount) return;
    uint begin=uint((ulong(p.frameIndex)*ulong(updateCount))%ulong(candidateCount));
    for(uint c=0;c<min(updateCount,candidateCount);++c) {
        GPUGiReservoir sample=candidates[(begin+c)%candidateCount];
        if(!(sample.flags&GI_SAMPLE_VALID) || sample.slot==~0u) continue;
        giCacheStore(float3(sample.position[0],sample.position[1],sample.position[2]),
                     float3(sample.normal[0],sample.normal[1],sample.normal[2]),
                     float3(sample.radiance[0],sample.radiance[1],sample.radiance[2]),p,cache);
    }
}
