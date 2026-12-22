// Probe L03: ECS contracts the types do not enforce (compiled with NDEBUG semantics for assert, see the build line).
#include "store_helpers.inc"
#include <cstdio>
int main() {
    { // 1. parent destroyed, its id recycled by an unrelated entity
        World w; const EntityID p = w.add(0, glm::vec3(1, 0, 0)); const EntityID c = w.child(p, 1, glm::vec3(0, 1, 0));
        w.sync(); w.ecs.endFrame();
        w.ecs.destroyEntity(p); w.sync();
        std::printf("parent destroyed: child slot %s, verify '%s'\n", w.store.slotOf(c) == NONE ? "hidden" : "drawn", w.verify().c_str()); w.ecs.endFrame();
        const EntityID q = w.add(2, glm::vec3(100, 0, 0)); w.sync();
        const u32 s = w.store.slotOf(c);
        std::printf("new unrelated entity id %u (parent was %u): child %s", q, p, s == NONE ? "hidden\n" : "drawn again");
        if (s != NONE) std::printf(", node parent slot %u == slot of the new entity %u, verify '%s'\n", w.store.nodes()[s].parentSlot, w.store.slotOf(q), w.verify().c_str());
    }
    { // 2. a component added twice
        ECS e; const EntityID a = e.createEntity(), b = e.createEntity();
        e.addComponent(a, TransformComponent{}); e.addComponent(b, TransformComponent{});
        e.addComponent(a, TransformComponent{});
        std::printf("duplicate add: dense size %u for 2 entities\n", e.getArray<TransformComponent>().size());
        e.destroyEntity(a);
        std::printf("after destroy(a): dense size %u, has(a)=%d, entities:", e.getArray<TransformComponent>().size(), int(e.getArray<TransformComponent>().has(a)));
        for (EntityID x : e.getArray<TransformComponent>().entities()) std::printf(" %u", x); std::printf(" (a=%u b=%u)\n", a, b);
    }
    { // 3. a component added to a destroyed id is inherited by the recycled entity
        ECS e; const EntityID a = e.createEntity(); e.destroyEntity(a); e.addComponent(a, HierarchyComponent{7});
        const EntityID b = e.createEntity(); std::printf("add on a dead id: new entity %u hasHierarchy=%d\n", b, int(e.hasComponent<HierarchyComponent>(b)));
    }
}
