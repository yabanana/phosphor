// Test samples for tools/semgrep/phosphor-traps.yml (C++ rules). Never compiled.
// semgrep annotations: a "ruleid" line marks the NEXT line as a required finding, an "ok" line as a forbidden one.

void gpuResources(MTL::Device* device, Ctx& ctx) {
    // ruleid: gpu-resource-outside-gpumemory
    auto* a = device->newBuffer(64, MTL::ResourceStorageModeShared);
    // ruleid: gpu-resource-outside-gpumemory
    auto* b = device_->newTexture(desc);
    // ruleid: gpu-resource-outside-gpumemory
    auto* c = ctx.device()->newSharedBuffer(64, opts);
    // ruleid: gpu-resource-outside-gpumemory
    auto* d = device->newTextureView(tex, fmt);
    // ruleid: gpu-resource-outside-gpumemory
    auto* e = device->newHeap(heapDesc);
    // ruleid: gpu-resource-outside-gpumemory
    auto* f = dev->newBuffer(16, opts);
    // ruleid: gpu-resource-outside-gpumemory
    auto* g = ctx.device().newTexture(desc);
    // ok: gpu-resource-outside-gpumemory
    auto* h = memory_->newTexture(desc);
    // ok: gpu-resource-outside-gpumemory
    auto* i = heap_->newBuffer(size, opts);
    // ok: gpu-resource-outside-gpumemory
    auto* j = ctx.memory().newBuffer(64, opts, MemoryCategory::Scene, "x");
    // ok: gpu-resource-outside-gpumemory
    auto* k = memory.newTexture(desc, MemoryCategory::Textures, "y");
    // ok: gpu-resource-outside-gpumemory
    auto* l = device->newCommandQueue();
}

void timing(MTL4::CommandBuffer* cb, MTL4::CounterHeap* h) {
    // ruleid: write-timestamp-into-heap
    enc->writeTimestampIntoHeap(h, 0);
    // ok: write-timestamp-into-heap
    enc->writeTimestamp(stage, h, 0);
    // ruleid: invalidate-counter-range
    h->invalidateCounterRange(range);
    // ok: invalidate-counter-range
    h->resolveCounterRange(range);
}

void pipelines(MTL::Device* device) {
    // ruleid: compiler-outside-pipeline-cache
    auto* comp = device->newCompiler(desc, &err);
    // ok: compiler-outside-pipeline-cache
    auto* q = device->newCommandQueue();
}

void icb(MTL::RenderCommandEncoder* enc) {
    // ruleid: execute-commands-in-buffer
    enc->executeCommandsInBuffer(icb, range);
    // ok: execute-commands-in-buffer
    enc->drawPrimitives(prim, 0, 3);
}

struct V { int* begin(); int* end(); };
struct B { V store; V items(); };
B make(int);

void rangeFor() {
    B named = make(1);
    // ruleid: range-for-over-member-of-temporary
    for (const int& m : make(1).store) { (void)m; }
    // ruleid: range-for-over-member-of-temporary
    for (int m : B{}.store) { (void)m; }
    // ruleid: range-for-over-member-of-temporary
    for (const auto& m : Built("terrain/coat=union").store.materials()) { (void)m; }
    // ok: range-for-over-member-of-temporary
    for (int m : named.store) { (void)m; }
    // ok: range-for-over-member-of-temporary
    for (int m : make(1)) { (void)m; }
    // ok: range-for-over-member-of-temporary
    for (int i = 0; i < 3; ++i) { (void)i; }
    // ok: range-for-over-member-of-temporary
    for (int m : ns::value.items) { (void)m; }
}
