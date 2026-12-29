// L11 probe: decalTileRect(decalBoxToWorld(row)) (float) against decalCoverage (double) far from the origin.
#include "renderer/decal_coverage.h"
#include "renderer/decal_math.h"
#include <glm/gtc/matrix_transform.hpp>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace phosphor;
int main(){ const u32 W=1920,H=1080,TX=(W+15)/16,TY=(H+15)/16; const float nearP=0.1f;
 for(double off:{0.0,10.0,100.0,1000.0,3000.0,10000.0,100000.0}){ std::mt19937 g(5); auto U=[&](double a,double b){return std::uniform_real_distribution<double>(a,b)(g);}; int boxes=0,badBoxes=0; unsigned long long missed=0,cov=0; double worst=0;
  for(int k=0;k<400;++k){ glm::vec3 c((float)off,(float)(off*0.1),(float)-off); glm::vec3 eye=c+glm::vec3((float)U(-2,2),(float)U(-2,2),(float)U(1,8)); glm::mat4 view=glm::lookAt(eye,c+glm::vec3((float)U(-1,1),(float)U(-1,1),0.f),glm::vec3(0,1,0));
   float t=1.0f/std::tan(0.5f*1.0471976f); glm::mat4 P(0.f); P[0][0]=t*H/W; P[1][1]=t; P[2][3]=-1; P[3][2]=nearP; glm::mat4 VP=P*view;
   glm::mat4 M=glm::translate(glm::mat4(1),c)*glm::rotate(glm::mat4(1),(float)U(0,6.28),glm::normalize(glm::vec3(1,(float)U(0,1),0.3f)))*glm::scale(glm::mat4(1),glm::vec3((float)U(0.05,1.5),(float)U(0.05,1.5),(float)U(0.05,1)));
   DecalMat4 box; std::memcpy(box.m,&M[0][0],64); DecalRows inv=decalWorldToLocalRows(box); GPUDecal row{}; std::memcpy(row.worldToDecal,inv.rows,48);
   DecalMat4 vp; std::memcpy(vp.m,&VP[0][0],64); DecalTileRect r=decalTileRect(decalBoxToWorld(row),vp,W,H);
   DecalCoverageView v; v.viewProjection=glm::dmat4(VP); v.eye=glm::dvec3(eye); v.nearPlane=nearP; v.width=W; v.height=H; std::vector<u8> tiles(TX*TY,0); unsigned long long n=decalCoverage(row,v,tiles); if(!n) continue; ++boxes; bool b=false; for(u32 y=0;y<TY;++y)for(u32 x=0;x<TX;++x) if(tiles[y*TX+x]){++cov; if(!(x>=r.x0&&x<r.x1&&y>=r.y0&&y<r.y1)){++missed;b=true;}} badBoxes+=b; }
  std::printf("offset %8.0f m: boxes covering pixels %d, boxes with a missed tile %d, tiles covered %llu missed %llu\n",off,boxes,badBoxes,cov,missed); } }
