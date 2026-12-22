// Probe L03: matrix ownership transition. The World/Sim/Churn helpers are the engine's own (tests/test_scene_store.cpp), cut before the first TEST_CASE.
#include "store_helpers.inc"
#include <cstdio>
static int bad = 0;
static void line(const char* name, bool bytesOk, bool worldOk, const std::string& verify, u32 rec) {
    std::printf("%-58s mirrorBytes=%s world=%s verify=%s instanceRecords=%u\n", name, bytesOk ? "ok" : "BAD", worldOk ? "ok" : "WRONG", verify.empty() ? "ok" : verify.c_str(), rec);
    if (!worldOk) ++bad;
}
static void run(const char* name, bool viaHierarchy, bool identity, bool withKid) {
    World w; w.padMaterials(64);
    for (int i = 0; i < 64; ++i) w.add(0, glm::vec3(float(i), 5, 0)); // enough slots for delta records
    const EntityID parent = w.add(0, glm::vec3(3, 4, 5));
    const EntityID e = w.add(1);
    w.ecs.getComponent<TransformComponent>(e) = identity ? TransformComponent{} : World::xform(glm::vec3(1, 0, 0));
    if (viaHierarchy) w.ecs.addComponent(e, HierarchyComponent{parent}); else w.addMotion(e);
    if (withKid) w.child(e, 2, glm::vec3(0, 1, 0));
    Sim sim;
    w.sync(); auto r = sim.step(w.store, w.ecs, w.all);
    if (!r.bytesOk || !r.worldOk) std::printf("setup wrong\n");
    w.ecs.endFrame();
    if (viaHierarchy) w.ecs.getArray<HierarchyComponent>().remove(e); else w.ecs.getArray<MotionComponent>().remove(e);
    for (int f = 0; f < 3; ++f) { // the error persists on later frames
        w.sync(); const std::string v = w.verify(); r = sim.step(w.store, w.ecs, w.all);
        if (f == 0 || f == 2) line((std::string(name) + (f ? " +2 frames" : "")).c_str(), r.bytesOk, r.worldOk, v, w.store.stats().instanceRecords);
        w.ecs.endFrame();
    }
    const u32 s = w.store.slotOf(e);
    std::printf("    GPU translation of e = (%g, %g, %g)\n", sim.inst[s].modelMatrix[12], sim.inst[s].modelMatrix[13], sim.inst[s].modelMatrix[14]);
}
int main() {
    run("remove MotionComponent, identity", false, true, false);
    run("remove MotionComponent, identity, with a child", false, true, true);
    run("remove HierarchyComponent, identity", true, true, false);
    run("CONTROL remove MotionComponent, translated", false, false, false);
    run("CONTROL remove HierarchyComponent, translated", true, false, false);
    std::printf("wrong worlds: %d\n", bad);
}
