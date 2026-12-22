```json plan-ticket
{
 "id": "16",
 "title": "A private resource larger than a heap page no longer creates an empty heap",
 "epic": "R1",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [
  {
   "id": "07",
   "why": "its tool captures the parent revision and compares two folders"
  }
 ],
 "needs": [
  "gpu-window"
 ],
 "decisions": [],
 "lane": "memory",
 "owns": [
  "src/core/memory/tlsf_allocator.h",
  "src/platform/metal/gpu_memory.cpp",
  "tests/test_tlsf.cpp"
 ],
 "anchors": [
  {
   "file": "src/platform/metal/gpu_memory.cpp",
   "find": "desc->setSize(std::max(context_.budget().heapPageSize(), alignUp(size, align)));",
   "why": "the heap size that cannot hold the request"
  },
  {
   "file": "src/platform/metal/gpu_memory.cpp",
   "find": "const TlsfAllocator::Allocation a = heaps_[index].tlsf.allocate(size, align);",
   "why": "the allocation that must come before the heap exists"
  },
  {
   "file": "src/platform/metal/gpu_memory.cpp",
   "find": "const bool wasEmpty = heaps_[i].tlsf.stats().allocationCount == 0;",
   "why": "first statement of the placement loop; O(free blocks) query"
  },
  {
   "file": "src/platform/metal/gpu_memory.cpp",
   "find": "if (h.tlsf.stats().allocationCount != 0) continue;",
   "why": "second O(free blocks) query, in trimEmptyHeaps"
  },
  {
   "file": "src/platform/metal/gpu_memory.cpp",
   "find": "for(size_t previous=~size_t{0};!pending_.empty() && pending_.size()!=previous;) {",
   "why": "the fixed-point loop only the destructor has"
  }
 ],
 "tests": [
  {
   "id": "rf.16.allocation_count_is_stats",
   "level": "L1",
   "mutant": "allocationCount() returns nodes_.size(): differs from stats().allocationCount after the first free"
  }
 ],
 "gates": [
  {
   "id": "RF16-1",
   "level": "L2",
   "metric": "placement heaps larger than the page, and heaps without an allocation right after their creation, counted from the \"placement heap N bytes\" trace lines of a run with DI, GI ReSTIR, a level switch and a resize",
   "threshold": "0 of both kinds, 0 validation messages",
   "control": "parent revision, same run: at least 1"
  },
  {
   "id": "RF16-2",
   "level": "L3",
   "metric": "device_allocated_bytes_last minus engine_resource_bytes_last, 1080p, DI + GI ReSTIR, parent revision against candidate",
   "threshold": "at least 3,000 MiB below the parent (the reserve model predicts 3,851; the margin is chosen before measuring)",
   "control": "default options (legacy DI, shadows and GI off): the difference must not change"
  },
  {
   "id": "RF16-3",
   "level": "L3",
   "metric": "differing pixels against the parent revision: case list of ticket 07 plus the two configurations of RF16-2, captured by this ticket on both",
   "threshold": "0",
   "control": "one flipped byte in a copied folder: compare must exit 1"
  }
 ],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | step | certainty |
|---|---|---|---|---|---|
| L05-01 | S2 | P1 | bugfix | 1 | proven on the real allocator (CPU); device total not measured |
| L05-14, heap and release parts | S4 | P3 | behaviour-preserving (count); bugfix (release order) | 2, 3 | deduced from the source |

## Objective
`GpuMemory::place` creates a heap only for a request that the heap can hold.

## Evidence
- `src/platform/metal/gpu_memory.cpp:86` (`GpuMemory::place`) sizes a new heap as max(page, aligned size). Line 116 then asks the TLSF for that size. `TlsfAllocator::allocate` (`src/core/memory/tlsf_allocator.cpp:138`) searches `size + alignment - 1`, rounded up to the next list boundary. The only free block, the whole heap, is in a lower list, so the search fails.
- `place` returns false at line 117, but the empty heap is already created and resident (line 95). `newBuffer`, `newTexture` and `newAccelerationStructure` then create a standalone copy (lines 212, 237, 313).
- Counterexample: page 128 MiB, request 200 MiB, alignment 256. Proof `../proofs/L05-dedicated-heap.cpp`: every size above the page fails in the heap created for it, for pages of 16, 32, 64 and 128 MiB and alignments 256, 16384 and 65536.
- The empty heap is not lost for ever. The placement loop (lines 67-80) offers it to later requests: a 158 MiB buffer enters the empty 190 MiB heap of an earlier one. `trimEmptyHeaps` (line 426) frees empty heaps at a bench load (`src/app/engine.cpp:1479`) and under memory pressure (`src/app/engine.cpp:1536`). Below critical pressure it keeps one per residency class, marked volatile. The waste lasts from the creation until one of these events.
- The page is 128 MiB on the M5 Max (`tests/test_memory_budget.cpp:70`). At 1920x1080 these buffers exceed it (`../proofs/L05-buffer-sizes.cpp`): `GPUDISurface` 189.8 MiB, `GPUGiReservoir` 253.1 MiB, `GPUShadowHistory`, `GPULobeGuide` and the specular denoise history 158.2 MiB each. The default options do not allocate them.
- `releaseCompleted` (line 408) keeps a parent whose view is destroyed later in the same pass, so the next `trimEmptyHeaps` can miss its heap. Only the destructor repeats the pass (lines 50-52).

## Contracts
- A request that an empty page can hold keeps its placement rule, its alignment and the single residency entry of its heap.
- Any other request is standalone. **This changes some objects.** Today such a request is placed when an earlier, larger one left an empty heap; after the change it is a separate resource with its own residency entry. Content, usage and lifetime do not change.
- Every internal heap has the page size and holds at least one allocation when `place` returns.
- A parent resource is destroyed only after its views and after the frame it waits for.
- The TLSF rounding rule stays in `TlsfAllocator`. The trace texts `GPU allocation N ...` keep their format (`tests/test_visibility_feature_union.cpp:1003` and `tools/f16_guide_allocations.py` read them).

## Solution
Change the order inside `place`: build the `TlsfAllocator` of one page first and allocate in it; return false when the allocation is invalid; only then create the Metal heap and move the allocator into the entry. The allocator itself answers the question, so no new query and no second copy of its rule exist.

Rejected: a predicate `fitsEmpty` in the allocator. It repeats `allocate` and needs its own equivalence test. Rejected: rounding the heap size up to the list boundary. It keeps the dedicated path and adds unused bytes to every large resource.

## Removable
- The `std::max(page, aligned size)` case, and the failure after the heap was created.
- Two O(free blocks) `stats()` calls; the repetition loop of the destructor.
- No state, type or option is added; one accessor is.

## Callers, dependencies, risks
- Callers of `place`: `newBuffer`, `newTexture`, `newAccelerationStructure`. They already handle false.
- Small resources that used to land in the empty heaps now need pages of their own. Total memory therefore depends on the scene order; the table in Metrics includes this effect only for DI and GI buffers.
- More residency entries: one per large resource instead of one per heap that held it.
- `tools/f16_guide_allocations.py` accepts a "placement heap" line before a labelled resource. At activation the lobe guide no longer has one at 1080p. The coordinator reruns its row and does not adapt numbers by hand.
- No other ticket owns these files.

## Metrics
Simulated reserve sequences (`../proofs/L05-heap-sequence.cpp`): other systems excluded, alignment 256, reuse of empty heaps included, no trim in between.

| case | requested | today | after |
|---|---|---|---|
| 1080p DI | 2974 MiB | 3554 MiB | 2993 MiB |
| 1080p DI + GI ReSTIR | 6265 MiB | 10135 MiB | 6284 MiB |
| 2160p DI + GI ReSTIR | 25059 MiB | 44044 MiB | 25059 MiB |

These are predictions of heap bytes before the next trim, not device measurements. The device number comes from RF16-2.

## Steps
### Step 1 — Allocate before creating the heap
- **Do:** reorder `GpuMemory::place` as in Solution; set the heap size to the page; correct the comment above it.
- **Red:** RF16-1 on the parent revision (coordinator). On the CPU, `../proofs/L05-dedicated-heap.cpp` shows the failing composition; no unit test reaches this Metal file.
- **Green:** `cmake --build build/linux --target metal_syntax_check` and the unit tests pass.
- **Stop if:** a caller treats false from `place` as an error instead of creating a standalone resource.

### Step 2 — Constant-time allocation count
- **Do:** add `TlsfAllocator::allocationCount() const` returning the existing member; use it in `place` and `trimEmptyHeaps`.
- **Red:** `rf.16.allocation_count_is_stats`, one check in the existing randomized loop, fails with a stub that returns 0.
- **Green:** unit tests pass.
- **Stop if:** `validate()` fails in the randomized test.

### Step 3 — Release to a fixed point
- **Do:** move the repetition of the destructor into `releaseCompleted`: repeat the pass while it destroys something. The destructor makes one call.
- **Red:** none on the CPU; RF16-1 covers the path with its level switch and resize.
- **Green:** `metal_syntax_check` passes.
- **Stop if:** a pass destroys a resource whose frame is not complete.

## Verification
- Regression: `tests/test_tlsf.cpp` and `tests/test_memory_budget.cpp` unchanged except for the added check.
- Argument for step 1: the heap is created only after a valid allocation exists in it. Termination of step 3: each repeated pass destroys at least one of a finite number of pending resources.
- Device (coordinator): RF16-1 with `PHOSPHOR_TRACE_GPU_ALLOCATIONS=1` and API validation, RF16-2, RF16-3, zero allocations in measured frames, `tools/f16_guide_allocations.py` on its usual row.

## Done when
1. `cmake --build build && ctest --test-dir build --output-on-failure` exits 0 (writer).
2. `cmake --build build/linux --target metal_syntax_check` exits 0 (writer).
3. RF16-1, RF16-2, RF16-3 recorded by the coordinator.

## Rollback
Three independent commits; no file format or saved data depends on them.

## Out of scope
- Choosing another page size: at 1280x720 the same DI sequence keeps 1792 MiB for 1322 MiB requested, because of page remainders. This needs a measurement; memory by mode is ticket 95.
- A report field for unused page bytes: the exit line "GPU memory: ... placement heaps, X of Y MiB used" already shows them.
- Flexible pipelines of an abandoned reload, the third part of L05-14: ticket 17.

## Cold-read answer key
- Files touched: `tlsf_allocator.h`, `gpu_memory.cpp`, `tests/test_tlsf.cpp`.
- First red check: RF16-1 on the parent revision, because the empty heap appears in the trace.
- Command that proves the ticket is written: `ctest --test-dir build --output-on-failure`.
- Stops: a caller treats false as an error; `validate()` fails; a resource dies before its frame.
