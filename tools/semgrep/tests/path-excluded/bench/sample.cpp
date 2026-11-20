// Spike code under bench/ is outside the rules (it measures the raw API on purpose).
void spike(MTL::Device* device) {
    // ok: gpu-resource-outside-gpumemory
    auto* a = device->newBuffer(64, MTL::ResourceStorageModeShared);
    // ok: write-timestamp-into-heap
    enc->writeTimestampIntoHeap(h, 0);
    // ok: compiler-outside-pipeline-cache
    auto* comp = device->newCompiler(desc, &err);
}
