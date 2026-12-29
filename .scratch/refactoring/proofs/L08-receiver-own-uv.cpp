// L08 probe (L08-03): the uv at which the receiver-own term samples each texture, with the real shader headers and a small Metal stand-in.
// Build from the repository root: c++ -std=c++20 -I .scratch/refactoring/proofs/L08-metal-shim -I src -I shaders L08-receiver-own-uv.cpp
// Expected after the fix: base colour (0.35, 0.5), metallic-roughness (0.45, 0.5), transmission (0.55, 0.5).
#include <metal_stdlib>
#include "renderer/gpu_types.h"
#include <vector>
#include <cstring>
#include <cstdio>
using namespace phosphor;
#include "texture_transform_core.h"
#include "shadow_receiver_own.h"
int main(){
  GPUMaterial m{}; m.flags=MATERIAL_FLAG_TEXTURE_TRANSFORM|(MATERIAL_FEATURE_TRANSMISSION<<MATERIAL_FEATURE_SHIFT);
  m.baseColor[0]=m.baseColor[1]=m.baseColor[2]=m.baseColor[3]=1; m.metallic=0; m.baseColorTex=0; m.metallicRoughnessTex=1; m.extensionIndex=0;
  std::vector<GPUMaterialExtRecord> ext(64); std::memset(ext.data(),0,ext.size()*sizeof(ext[0]));
  auto& e1=*reinterpret_cast<GPUMaterialExt1*>(&ext[1]); e1.transmissionFactor=1; e1.transmissionTex=2;
  m.textureTransformIndex=8; auto* tt=reinterpret_cast<GPUTextureTransformRecord*>(&ext[8]);
  auto set=[&](unsigned slot,float ox){auto& t=tt[slot/3].t[slot%3];t.m[0]=t.m[3]=1;t.o[0]=ox;tt[0].slotMask|=1u<<slot;};
  set(TT_SLOT_BASE_COLOR,0.1f);set(TT_SLOT_METAL_ROUGH,0.2f);set(TT_SLOT_TRANSMISSION,0.3f);
  float2 want=texXfSlotUv(ext.data(),m.flags,m.textureTransformIndex,TT_SLOT_TRANSMISSION,float2(0.25f,0.5f));printf("caster rule, transmission slot %g %g\n",want.x,want.y);
  RtTextureHandle tex[3]; for(int i=0;i<3;++i)tex[i].tex.id=i;
  printf("transmissive %d index field at %zu\n", int(shadowCasterTransmissive(m.flags,m.extensionIndex,m.alphaCutoff)), offsetof(GPUMaterial,textureTransformIndex));
  auto ln=shadowReceiverOwnLn(&m,0,1,tex,ext.data(),float2(0.25f,0.5f),float3(0,1,0),float3(0,1,0));
  for(int i=0;i<3;++i)printf("slot tex %d uv %g %g\n",i,FakeTexture::seen[i].x,FakeTexture::seen[i].y);
  printf("%g\n",ln.x);
}
