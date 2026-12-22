// L04: stage validation and partial writes.  Build like L04-hazard-enumeration.cpp (without optimizer/plan.cpp).
// Result: StageNone and a fragment stage in a compute pass compile with ok=1 and a barrier that orders nothing useful;
// a write without a read of the previous version culls the previous writer.
#include "rendergraph/render_graph.h"
#include "rendergraph/barrier_plan.h"
#include <cstdio>
using namespace phosphor; using namespace phosphor::rg;
static void show(const char* t,const RenderGraph& g){auto c=compile(g,{});printf("%s: ok=%d errors=%zu order=",t,c.ok,c.errors.size());for(u32 p:c.order)printf("%s ",g.passes()[p].name.c_str());for(auto&e:c.errors)printf("\n   err %s",e.c_str());for(auto&pb:c.barriers)for(auto&b:pb.barriers)printf("\n   @%u %s %s->%s",pb.position,b.scope==BarrierScope::Encoder?"enc":"queue",stagesName(b.afterStages).c_str(),stagesName(b.beforeStages).c_str());puts("");}
int main(){
 for(Stages s:{Stages(StageDispatch),Stages(StageNone),Stages(StageFragment)}){RenderGraph g;BufferRef a;auto out=g.importBuffer("out",{4},ImportOutput|ImportPerFrame);
  g.addPass("W",PassType::Compute,[&](PassBuilder&b){a=b.write(b.createBuffer("a",{4}),Usage::ShaderWrite,StageDispatch);},{});
  g.addPass("X",PassType::External,[&](PassBuilder&b){b.setSideEffect();},{});
  g.addPass("R",PassType::Compute,[&](PassBuilder&b){b.read(a,Usage::ShaderRead,s);b.write(out,Usage::ShaderWrite,StageDispatch);},{});
  char n[64];snprintf(n,64,"compute read declared at stage %s",stagesName(s).c_str());show(n,g);}
 {RenderGraph g;BufferRef a;auto out=g.importBuffer("out",{4},ImportOutput|ImportPerFrame);
  g.addPass("FirstHalf",PassType::Compute,[&](PassBuilder&b){a=b.write(b.createBuffer("a",{8}),Usage::ShaderWrite,StageDispatch);},{});
  g.addPass("SecondHalf",PassType::Compute,[&](PassBuilder&b){a=b.write(a,Usage::ShaderWrite,StageDispatch);},{});
  g.addPass("Use",PassType::Compute,[&](PassBuilder&b){b.read(a,Usage::ShaderRead,StageDispatch);b.write(out,Usage::ShaderWrite,StageDispatch);},{});show("partial write without read",g);}
}