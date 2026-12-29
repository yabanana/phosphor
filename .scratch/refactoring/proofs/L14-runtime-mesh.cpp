#include "renderer/scene_store.h"
#include "renderer/gpu_scene.h"
#include "scene/ecs.h"
#include "scene/components.h"
#include "scene/procedural.h"
#include <cstdio>
using namespace phosphor;
static EntityID spawn(ECS& ecs, u32 mesh){ auto e=ecs.createEntity(); TransformComponent t{}; t.updateMatrix(); ecs.addComponent(e,std::move(t));
  MeshInstanceComponent m{}; m.meshHandle=mesh; m.setVisible(true); ecs.addComponent(e,std::move(m)); ecs.addComponent(e,MaterialComponent{}); return e; }
int main(){ ECS ecs; GpuScene scene; SceneStore store;
  auto a=ProceduralMeshes::generatePlane(1,1,1,1); u32 ha=scene.uploadMesh(a.positions,a.normals,a.tangents,a.uvs,a.indices);
  spawn(ecs,ha); store.sync(ecs,scene); ecs.endFrame();
  const size_t gpuIndices=scene.indices().size(), gpuVerts=scene.vertices().size(), gpuMeshes=scene.meshInfos().size(); // what syncGeometry uploaded at load
  auto b=ProceduralMeshes::generateTorus(1.f,.3f,16,8); u32 hb=scene.uploadMesh(b.positions,b.normals,b.tangents,b.uvs,b.indices);
  spawn(ecs,hb); store.sync(ecs,scene); ecs.endFrame(); // the frame loop: no syncGeometry
  for(const auto& g: store.gpuBuckets()) std::printf("bucket mesh %u indices [%u,%u) vertexOffset %u | uploaded: indices %zu vertices %zu meshes %zu %s\n",g.meshIndex,g.indexOffset,g.indexOffset+g.indexCount,g.vertexOffset,gpuIndices,gpuVerts,gpuMeshes,g.indexOffset+g.indexCount>gpuIndices?"OUT OF RANGE":"ok");
  // silent cases
  auto e=ecs.createEntity(); TransformComponent t{}; ecs.addComponent(e,std::move(t)); MeshInstanceComponent m{}; m.meshHandle=999; m.setVisible(true); ecs.addComponent(e,std::move(m));
  store.sync(ecs,scene); std::printf("instances after an unknown mesh handle: %u (no message above)\n",store.instanceCount());
}
