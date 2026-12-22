// L04: are the committed plans still applicable?  Build like L04-hazard-enumeration.cpp; run with shaders/graph-plans.json.
// 4f3b9eb1: applied.  c5945e98 (Format::RGBA32Uint inserted before other enumerators) and 81d38a9ce6b9: key mismatch, all four rejected.
#include "rendergraph/scenario.h"
#include "rendergraph/optimizer/plan.h"
#include <cstdio>
#include <fstream>
#include <sstream>
using namespace phosphor; using namespace phosphor::rg;
int main(int c,char**v){std::ifstream in(v[1]);std::stringstream t;t<<in.rdbuf();std::vector<GraphPlan> plans;std::string e;if(!fromJson(t.str(),plans,&e)){printf("%s\n",e.c_str());return 1;}
 for(u32 s=0;s<scenarioCount();++s){ScenarioParams p;const GraphPlan* pl=findPlan(plans,scenarioFamily(s,p));if(!pl){printf("%s none\n",scenarioName(s));continue;}p.remat=pl->remat;p.async=pl->async;RenderGraph g;Scenario sc;TextureRef d=g.importTexture("Drawable",{Format::BGRA8Srgb,3200,1800},ImportOutput|ImportPerFrame);buildScenario(s,p,g,d,sc,{},&e);std::string err;auto o=planOrder(g,*pl,&err);printf("  %s: %s\n",scenarioName(s),o.empty()?err.c_str():"applied");}}
