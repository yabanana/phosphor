#pragma once
#include "gi_math.h"
#include "renderer/gpu_types.h"
using namespace phosphor;

// World-space radiance cache: open addressing over cacheProbeLimit lanes, one writer thread per frame.
// The keys are cells of a quarter of the probe spacing and 16x16 octahedral bins of the normal.
inline uint giDirectionBin(float3 d) {
    uint2 b=uint2(clamp(giOctEncode(normalize(d))*0.5f+0.5f,0.0f,0.999999f)*16.0f);
    return b.x|(b.y<<4u);
}
inline float giCellSize(constant GPUProbeGridParams& p) { return min(min(p.spacing[0],p.spacing[1]),p.spacing[2])*0.25f; }
inline bool giCacheKey(float3 point,float3 normal,constant GPUProbeGridParams& p,thread GPURadianceCacheEntry& key) {
    if(!all(isfinite(point)) || !all(isfinite(normal)) || dot(normal,normal)<1e-20f || giCellSize(p)<=0.0f) return false;
    float3 cell=floor(point/giCellSize(p));
    // Shader float cannot represent INT_MAX exactly. Reject the boundary.
    if(any(cell<=-2147483648.0f) || any(cell>=2147483520.0f)) return false;
    uint3 bits=as_type<uint3>(int3(cell));
    key={};key.cellX=bits.x;key.cellY=bits.y;key.cellZ=bits.z;
    key.normalBin=giDirectionBin(normal);
    return true;
}
inline uint giCacheHash(GPURadianceCacheEntry k) {
    return giHash(k.cellX)^giHash(k.cellY+0x9e3779b9u)^giHash(k.cellZ+0x85ebca6bu)^
        giHash(k.normalBin+0xc2b2ae35u);
}
inline bool giCacheSame(GPURadianceCacheEntry a,GPURadianceCacheEntry b) {
    return a.cellX==b.cellX && a.cellY==b.cellY && a.cellZ==b.cellZ && a.normalBin==b.normalBin;
}
inline bool giCacheCurrent(GPURadianceCacheEntry e,constant GPUProbeGridParams& p) {
    return e.generation==p.cacheGeneration && p.frameIndex-e.lastFrame<=p.cacheMaxAge;
}
inline bool giCacheLookup(float3 point,float3 normal,constant GPUProbeGridParams& p,
                          const device GPURadianceCacheEntry* cache,thread float3& L) {
    GPURadianceCacheEntry key;
    if(p.reset || !giCacheKey(point,normal,p,key)) return false;
    uint start=giCacheHash(key)%p.cacheCapacity;
    for(uint i=0;i<min(p.cacheProbeLimit,p.cacheCapacity);++i) {
        GPURadianceCacheEntry e=cache[(start+i)%p.cacheCapacity];
        // The mean of a few samples is noise that all the pixels of the cell would share.
        if(giCacheCurrent(e,p) && giCacheSame(e,key) && e.samples>=8u) {
            L=float3(e.radiance[0],e.radiance[1],e.radiance[2]);
            return true;
        }
    }
    return false;
}
// Averages a sample into the entry of its key, or replaces the first lane that is not current, or else the oldest one.
// A reset does not stop it: the lanes that this frame has written after the clear are current.
inline void giCacheStore(GPURadianceCacheSample s,constant GPUProbeGridParams& p,device GPURadianceCacheEntry* cache) {
    const float3 point(s.position[0],s.position[1],s.position[2]),normal(s.normal[0],s.normal[1],s.normal[2]);
    float3 L(s.radiance[0],s.radiance[1],s.radiance[2]);
    GPURadianceCacheEntry key;
    if(!all(isfinite(L)) || any(L<0.0f) || !giCacheKey(point,normal,p,key)) return;
    uint start=giCacheHash(key)%p.cacheCapacity,lane=start,oldest=0u;
    for(uint i=0;i<min(p.cacheProbeLimit,p.cacheCapacity);++i) {
        uint candidate=(start+i)%p.cacheCapacity;
        GPURadianceCacheEntry e=cache[candidate];
        const bool current=giCacheCurrent(e,p);
        if(current && giCacheSame(e,key)) {
            lane=candidate;
            key.samples=min(e.samples,63u); // from here on the mean follows a changing signal
            L=mix(float3(e.radiance[0],e.radiance[1],e.radiance[2]),L,1.0f/float(key.samples+1u));
            break;
        }
        const uint age=current?p.frameIndex-e.lastFrame:~0u;
        if(age>oldest) {oldest=age;lane=candidate;}
    }
    key.radiance[0]=L.x;key.radiance[1]=L.y;key.radiance[2]=L.z;
    key.generation=p.cacheGeneration;key.lastFrame=p.frameIndex;++key.samples;
    cache[lane]=key;
}
