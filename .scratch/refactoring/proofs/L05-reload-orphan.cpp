// Real CompileQueue + PipelineRegistry, driven exactly as PipelineCache::submit / reload / drain drive them.
#include "pipeline/compile_queue.h"
#include "pipeline/pipeline_registry.h"
#include <atomic>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <chrono>
using namespace phosphor; using namespace phosphor::pipe;
static int obj[8];
int main(){
  for(int control=0; control<2; ++control){
    PipelineRegistry reg(8); reg.setReleaser([](void*,void*){},nullptr);
    CompileQueue q(1);
    std::atomic<bool> gate{false};
    PipelineDesc a; a.kind=PipelineKind::Compute; a.functions[0]="a"; PipelineDesc b=a; b.functions[0]="b";
    const auto ha=reg.add(pipelineKey(a),a);
    q.submit(CompilePriority::Urgent, reg.pendingGeneration(), [&]{ Completion c; c.handle=ha; c.generation=0; c.object=&obj[0]; reg.post(c); });
    q.waitIdle(); reg.drain(); // a is Ready
    q.submit(CompilePriority::Urgent, ~0u, [&]{ while(!gate) std::this_thread::yield(); }); // worker busy (another compile, or an SDK factory job)
    const auto hb=reg.add(pipelineKey(b),b);
    q.submit(CompilePriority::Urgent, reg.pendingGeneration(), [&]{ Completion c; c.handle=hb; c.generation=0; c.object=&obj[1]; reg.post(c); });
    // PipelineCache::reload
    const u32 g=reg.beginGeneration(); const u32 dropped=q.cancelBefore(g);
    for(u32 h=0;h<reg.size();++h) q.submit(CompilePriority::Specialize,g,[&reg,h,g,control]{ Completion c; c.handle=h; c.generation=g; c.object=(h==0&&control==0)?nullptr:&obj[2+h]; reg.post(c); }); // a fails to compile in the edited library
    gate=true; q.waitIdle(); reg.drain();
    printf("%s: dropped %u, reload failures %u, reloads %u, a state %d, b state %d object %s, jobs left %zu\n", control?"control (reload ok)":"reload with one bad pipeline", dropped, reg.stats().reloadFailures, reg.stats().reloads, int(reg.state(ha)), int(reg.state(hb)), reg.get(hb)?"yes":"none", q.outstanding());
  }
  { // a job that throws posts no completion
    PipelineRegistry reg(8); CompileQueue q(1); PipelineDesc a; a.kind=PipelineKind::Compute; a.functions[0]="a"; const auto h=reg.add(pipelineKey(a),a);
    q.submit(CompilePriority::Urgent,0,[&]{ throw std::runtime_error("x"); }); q.waitIdle(); reg.drain();
    printf("throwing resolve: state %d failures %u jobs left %zu (0 = Pending: waitReady/waitFinal/waitAllReady never return)\n", int(reg.state(h)), reg.stats().failures, q.outstanding());
  }
}
