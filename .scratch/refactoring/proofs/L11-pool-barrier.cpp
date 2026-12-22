// L11 probe: persistent pool imports that swap their physical buffers every frame.
#include "rendergraph/barrier_plan.h"
#include "rendergraph/render_graph.h"
#include <cstdio>
using namespace phosphor; using namespace phosphor::rg;
static CompiledGraph run(bool split, BarrierPolicy pol, Stages* got){
  RenderGraph g; TextureDesc ctd; ctd.format=Format::RGBA8Unorm; ctd.width=64; ctd.height=64;
  BufferRef prev=g.importBuffer("Particle pool previous",{4096},ImportContentsDefined|ImportOutput);
  BufferRef cur=g.importBuffer("Particle pool current",{4096},ImportContentsDefined|ImportOutput);
  BufferRef out=g.importBuffer("Out",{4096},ImportOutput|ImportPerFrame);
  auto nop=[](PassContext&){};
  if(split) g.addPass("Integrate",PassType::Compute,[&](PassBuilder&b){ b.read(prev,Usage::ShaderRead,StageDispatch); prev=b.write(prev,Usage::ShaderWrite,StageDispatch);},nop);
  g.addPass("Particle step",PassType::Compute,[&](PassBuilder&b){ b.read(prev,Usage::ShaderRead,StageDispatch); if(!split) prev=b.write(prev,Usage::ShaderWrite,StageDispatch); cur=b.write(cur,Usage::ShaderWrite,StageDispatch);},nop);
  // stand-in for the Transparency draw: a compute pass declaring the read at Object|Mesh is illegal, so a raster pass
  TextureRef rt=g.importTexture("Color",ctd,ImportOutput|ImportPerFrame);
  g.addPass("Transparency",PassType::Raster,[&](PassBuilder&b){ b.read(cur,Usage::ShaderRead,StageObject|StageMesh); rt=b.write(rt,Usage::ColorAttachment,StageFragment);},nop);
  CompileOptions o; o.barrierPolicy=pol; CompiledGraph c=compile(g,o);
  if(!c.ok){ for(auto&e:c.errors) std::printf("err %s\n",e.c_str()); }
  *got=0;
  for(auto&pb:c.barriers) for(auto&b:pb.barriers) { std::printf("  pos %u scope %d after %s before %s res",pb.position,(int)b.scope,stagesName(b.afterStages).c_str(),stagesName(b.beforeStages).c_str()); bool hasPrev=false; for(u32 r:b.resources){ std::printf(" %s",g.resources()[r].name.c_str()); if(r==0) hasPrev=true;} std::puts(""); if(hasPrev&&*got==0) *got=b.afterStages; }
  return c; }
int main(){ int bad=0; for(BarrierPolicy p:{BarrierPolicy::Conservative,BarrierPolicy::Minimal}) for(bool split:{false,true}){ Stages s; std::printf("policy %s split %d\n",p==BarrierPolicy::Minimal?"minimal":"conservative",split); run(split,p,&s); bool ok=(s&(StageObject|StageMesh))==(StageObject|StageMesh); std::printf("  first use of 'previous' waits for the previous frame's mesh reads: %s\n",ok?"yes":"NO"); if(ok==split) ++bad; } return bad; }
