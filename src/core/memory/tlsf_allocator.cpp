#include "core/memory/tlsf_allocator.h"

#include <algorithm>
#include <bit>
#include <limits>

namespace phosphor {

namespace {

u32 floorLog2(u64 v) { return 63u - static_cast<u32>(std::countl_zero(v)); }

bool isPowerOfTwo(u64 v) { return v != 0 && (v & (v - 1)) == 0; }

u64 alignUp(u64 v, u64 alignment) { return (v + alignment - 1) & ~(alignment - 1); }

} // namespace

TlsfAllocator::TlsfAllocator(u64 capacity) : capacity_(capacity) {
    for (auto& row : heads_) row.fill(NONE);
    if (capacity_ == 0) return;

    const u32 node = newNode();
    nodes_[node].size = capacity_;
    insertFree(node);
}

// Sizes below SL_COUNT map linearly into first level 0; larger sizes use the
// position of their top bit (first level) and the next SL_BITS bits (second).
TlsfAllocator::Index TlsfAllocator::mappingInsert(u64 size) {
    if (size < SL_COUNT) return {0, static_cast<u32>(size)};
    const u32 log2 = floorLog2(size);
    return {log2 - SL_BITS + 1, static_cast<u32>((size >> (log2 - SL_BITS)) ^ SL_COUNT)};
}

// Round the size up to the next list boundary, so that any block in the
// resulting list is large enough (good-fit search without scanning).
bool TlsfAllocator::mappingSearch(u64 size, Index& index) {
    if (size >= SL_COUNT) {
        const u64 round = (u64{1} << (floorLog2(size) - SL_BITS)) - 1;
        if (size > std::numeric_limits<u64>::max() - round) return false;
        size += round;
    }
    index = mappingInsert(size);
    return index.fl < FL_COUNT;
}

u32 TlsfAllocator::newNode() {
    if (freeNodes_.empty()) {
        nodes_.emplace_back();
        return static_cast<u32>(nodes_.size() - 1);
    }
    const u32 node = freeNodes_.back();
    freeNodes_.pop_back();
    nodes_[node] = Node{};
    return node;
}

void TlsfAllocator::insertFree(u32 node) {
    Node& n = nodes_[node];
    const Index idx = mappingInsert(n.size);
    const u32 head = heads_[idx.fl][idx.sl];
    n.prevFree = NONE;
    n.nextFree = head;
    if (head != NONE) nodes_[head].prevFree = node;
    heads_[idx.fl][idx.sl] = node;
    flBitmap_ |= u64{1} << idx.fl;
    slBitmaps_[idx.fl] |= 1u << idx.sl;
}

void TlsfAllocator::removeFree(u32 node) {
    Node& n = nodes_[node];
    if (n.prevFree != NONE) {
        nodes_[n.prevFree].nextFree = n.nextFree;
    } else {
        const Index idx = mappingInsert(n.size);
        heads_[idx.fl][idx.sl] = n.nextFree;
        if (n.nextFree == NONE) {
            slBitmaps_[idx.fl] &= ~(1u << idx.sl);
            if (slBitmaps_[idx.fl] == 0) flBitmap_ &= ~(u64{1} << idx.fl);
        }
    }
    if (n.nextFree != NONE) nodes_[n.nextFree].prevFree = n.prevFree;
}

u32 TlsfAllocator::findFree(Index& index) const {
    // Same first level, second level >= requested.
    u32 slMap = slBitmaps_[index.fl] & (~0u << index.sl);
    if (slMap == 0) {
        // Any larger first level.
        const u64 flMap = index.fl + 1 < 64 ? flBitmap_ & (~u64{0} << (index.fl + 1)) : 0;
        if (flMap == 0) return NONE;
        index.fl = static_cast<u32>(std::countr_zero(flMap));
        slMap    = slBitmaps_[index.fl];
    }
    index.sl = static_cast<u32>(std::countr_zero(slMap));
    return heads_[index.fl][index.sl];
}

u32 TlsfAllocator::splitTail(u32 node, u64 size) {
    if (nodes_[node].size == size) return NONE;
    const u32 tail = newNode(); // may reallocate nodes_: index, don't hold references
    Node& n = nodes_[node];
    Node& t = nodes_[tail];
    t.offset   = n.offset + size;
    t.size     = n.size - size;
    t.prevPhys = node;
    t.nextPhys = n.nextPhys;
    if (n.nextPhys != NONE) nodes_[n.nextPhys].prevPhys = tail;
    n.nextPhys = tail;
    n.size     = size;
    return tail;
}

TlsfAllocator::Allocation TlsfAllocator::allocate(u64 size, u64 alignment) {
    if (size == 0 || !isPowerOfTwo(alignment) || size > capacity_) return {};

    // Searching for size + alignment - 1 guarantees an aligned fit in any
    // block of the list found, whatever the block's offset.
    const u64 slack = alignment - 1;
    if (size > std::numeric_limits<u64>::max() - slack) return {};
    Index idx;
    if (!mappingSearch(size + slack, idx)) return {};
    u32 node = findFree(idx);
    if (node == NONE) return {};
    removeFree(node);

    // Front padding up to the aligned offset becomes its own free block.
    const u64 padding = alignUp(nodes_[node].offset, alignment) - nodes_[node].offset;
    if (padding > 0) {
        const u32 aligned = splitTail(node, padding);
        insertFree(node); // the padding; its previous neighbour is used, so no merge
        node = aligned;
    }
    const u32 tail = splitTail(node, size);
    if (tail != NONE) insertFree(tail); // next neighbour was used: no merge needed

    nodes_[node].used = true;
    ++allocationCount_;
    return {nodes_[node].offset, node};
}

void TlsfAllocator::free(Handle handle) {
    if (handle >= nodes_.size() || !nodes_[handle].used) return;

    u32 node = handle;
    nodes_[node].used = false;
    --allocationCount_;

    // Merge with the next physical block.
    const u32 next = nodes_[node].nextPhys;
    if (next != NONE && !nodes_[next].used) {
        removeFree(next);
        nodes_[node].size += nodes_[next].size;
        nodes_[node].nextPhys = nodes_[next].nextPhys;
        if (nodes_[next].nextPhys != NONE) nodes_[nodes_[next].nextPhys].prevPhys = node;
        freeNodes_.push_back(next);
    }
    // Merge into the previous physical block.
    const u32 prev = nodes_[node].prevPhys;
    if (prev != NONE && !nodes_[prev].used) {
        removeFree(prev);
        nodes_[prev].size += nodes_[node].size;
        nodes_[prev].nextPhys = nodes_[node].nextPhys;
        if (nodes_[node].nextPhys != NONE) nodes_[nodes_[node].nextPhys].prevPhys = prev;
        freeNodes_.push_back(node);
        node = prev;
    }
    insertFree(node);
}

TlsfAllocator::Stats TlsfAllocator::stats() const {
    Stats s;
    s.allocationCount = allocationCount_;
    // O(free blocks): meant for the UI and tests, not the allocation path.
    for (u32 fl = FL_COUNT; fl-- > 0;) {
        if (!(flBitmap_ & (u64{1} << fl))) continue;
        for (u32 sl = 0; sl < SL_COUNT; ++sl) {
            for (u32 n = heads_[fl][sl]; n != NONE; n = nodes_[n].nextFree) {
                s.freeBytes += nodes_[n].size;
                s.largestFreeBlock = std::max(s.largestFreeBlock, nodes_[n].size);
            }
        }
    }
    s.usedBytes = capacity_ - s.freeBytes;
    return s;
}

bool TlsfAllocator::validate(std::string* error) const {
    auto fail = [&](const std::string& what) {
        if (error) *error = what;
        return false;
    };
    if (capacity_ == 0) return nodes_.empty() ? true : fail("nodes in an empty range");

    // Physical chain: starts at offset 0, contiguous, covers the range.
    u64 offset = 0;
    u32 used = 0, freeBlocks = 0, prev = NONE;
    for (u32 n = 0; n != NONE; prev = n, n = nodes_[n].nextPhys) {
        const Node& b = nodes_[n];
        if (b.prevPhys != prev) return fail("broken prevPhys link");
        if (b.offset != offset) return fail("gap or overlap at offset " + std::to_string(b.offset));
        if (b.size == 0) return fail("zero-sized block");
        if (!b.used && prev != NONE && !nodes_[prev].used) return fail("adjacent free blocks not merged");
        ++(b.used ? used : freeBlocks);
        offset += b.size;
    }
    if (offset != capacity_) return fail("blocks do not cover the range");
    if (used + freeBlocks + freeNodes_.size() != nodes_.size()) return fail("node neither in the physical chain nor recycled");
    if (used != allocationCount_) return fail("allocation count out of sync");

    // Free lists: every entry free, in the list its size maps to, bitmaps exact.
    u32 listed = 0;
    for (u32 fl = 0; fl < FL_COUNT; ++fl) {
        for (u32 sl = 0; sl < SL_COUNT; ++sl) {
            const bool bit = (slBitmaps_[fl] >> sl) & 1u;
            if (bit != (heads_[fl][sl] != NONE)) return fail("second-level bitmap out of sync");
            u32 prevFree = NONE;
            for (u32 n = heads_[fl][sl]; n != NONE; prevFree = n, n = nodes_[n].nextFree) {
                const Node& b = nodes_[n];
                const Index idx = mappingInsert(b.size);
                if (b.used) return fail("used block in a free list");
                if (idx.fl != fl || idx.sl != sl) return fail("free block in the wrong list");
                if (b.prevFree != prevFree) return fail("broken prevFree link");
                if (++listed > freeBlocks) return fail("free lists longer than the free blocks");
            }
        }
        if (((flBitmap_ >> fl) & 1u) != (slBitmaps_[fl] != 0)) return fail("first-level bitmap out of sync");
    }
    if (listed != freeBlocks) return fail("free block missing from the free lists");
    return true;
}

} // namespace phosphor
