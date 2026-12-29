// L11 probe: the real EmitterTable with an authored rate that changes at run time (dt = 1/60 s), and its size after the last emitter goes.
// Build: c++ -std=c++20 -O2 -DGLM_ENABLE_EXPERIMENTAL -Isrc -I<glm> L11-emission.cpp src/renderer/emitter_table.cpp src/scene/ecs.cpp
#include "renderer/emitter_table.h"
#include "scene/components.h"
#include "scene/ecs.h"
#include <cstdio>
using namespace phosphor;
struct Rig{ ECS ecs; EntityID e; EmitterTable t; Rig(float r){ e=ecs.createEntity(); ParticleEmitterComponent c; c.rate=r; ecs.addComponent(e,std::move(c)); }
 void rate(float r){ ecs.getComponent<ParticleEmitterComponent>(e).rate=r; }
 unsigned step(){ t.sync(ecs,1.0f/60.0f); unsigned n=t.emitters()[0].spawnCount; ecs.endFrame(); return n; } };
int main(){
 { Rig r(100); unsigned long long s=0; unsigned mx=0; for(int i=0;i<600;++i){unsigned n=r.step(); s+=n; mx=n>mx?n:mx;} std::printf("control constant 100/s 10 s: births %llu max/step %u\n",s,mx); }
 { Rig r(100); for(int i=0;i<600;++i) r.step(); r.rate(0); unsigned long long s=0; for(int i=0;i<600;++i) s+=r.step(); r.rate(100); unsigned n=r.step(); std::printf("off 10 s then on: births while off %llu, first step after on %u (expected 1-2)\n",s,n); }
 { Rig r(100); for(int i=0;i<6000;++i) r.step(); r.rate(1000); unsigned n=r.step(); std::printf("100 -> 1000 /s at t=100 s: first step %u (expected 16-17)\n",n); }
 { Rig r(1000); for(int i=0;i<6000;++i) r.step(); r.rate(100); int k=0; while(r.step()==0&&k<100000) ++k; std::printf("1000 -> 100 /s at t=100 s: silent steps %d = %.1f s (expected 0.01 s)\n",k,k/60.0); }
 { Rig r(100); for(int i=0;i<60;++i) r.step(); r.ecs.destroyEntity(r.e); r.t.sync(r.ecs,1.0f/60.0f); std::printf("after the last emitter is destroyed: table size %zu (present() = size != 0), valid slots %d\n",r.t.emitters().size(),(r.t.emitters()[0].flags&EMITTER_FLAG_VALID)?1:0); }
}
