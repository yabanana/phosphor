```json plan-ticket
{
 "id": "11",
 "title": "One checked reader for every glTF accessor, and nodes visited once",
 "epic": "R1",
 "kind": "kernel",
 "roadmap": [],
 "blocked_by": [],
 "needs": [],
 "decisions": [],
 "lane": "gltf",
 "owns": ["src/scene/gltf_loader.cpp","src/scene/gltf_loader.h","tests/test_gltf_loader.cpp"],
 "shares": ["src/scene/gltf_loader.cpp","src/scene/gltf_loader.h","tests/test_gltf_loader.cpp"],
 "anchors": [
  {"file":"src/scene/gltf_loader.cpp","find":"static std::vector<T> readAccessor(const tinygltf::Model& model, int accessorIdx) {","why":"the unchecked reader to delete"},
  {"file":"src/scene/gltf_loader.cpp","find":"static std::vector<glm::vec4> readColor0(","why":"the checked reader to generalise"},
  {"file":"src/scene/gltf_loader.cpp","find":"geom.indices.push_back(idx < vertexCount ? idx : 0);","why":"the silent index replacement"},
  {"file":"src/scene/gltf_loader.cpp","find":"processNode(model, model.nodes[static_cast<size_t>(childIdx)], worldTransform);","why":"the recursion without a visited set"},
  {"file":"tests/test_gltf_loader.cpp","find":"TEST_CASE(\"glTF loader preserves primitive materials and reuses geometry across nodes\")","why":"valid multi-node file that must keep loading"}],
 "tests": [
  {"id":"rf.11.uv_normalised","level":"L1","mutant":"divide unsigned shorts by 65536 instead of 65535: the UV 1.0 becomes 0.99998 and the exact comparison fails"},
  {"id":"rf.11.uv_float_unchanged","level":"L1","mutant":"swap the two components of a float UV: the byte comparison with the source floats fails"},
  {"id":"rf.11.stride","level":"L1","mutant":"ignore bufferView.byteStride: the interleaved fixture returns the normals as positions"},
  {"id":"rf.11.unreadable_stream","level":"L1","mutant":"drop the bufferView < 0 test: the accessor without a buffer view is indexed at -1 and ASan stops the test"},
  {"id":"rf.11.index_range","level":"L1","mutant":"restore the replacement of an out-of-range index by 0: the primitive is uploaded and the mesh count is 1, not 0"},
  {"id":"rf.11.incomplete_triangle","level":"L1","mutant":"remove the truncation: the fixture with 4 indices uploads 4 instead of 3"},
  {"id":"rf.11.node_cycle","level":"L1","mutant":"remove the visited test: the two-node cycle recurses until the stack ends"}],
 "gates": [
  {"id":"RF11-1","level":"L1","metric":"vertex and index arrays of GpuScene, against the parent revision, for the float fixtures of tests/test_gltf_loader.cpp and the local Sponza file loaded on the CPU","threshold":"0 different bytes","control":"the reader returns the first component negated: the comparison must report a difference"}],
 "state": "draft"
}
```

## Classification
- Findings: L03-02 · severity S1 · priority P0 · certainty empirical (ASan probe).
- Three of the four failing cases (uv-ushort, uv-ubyte, no-bufferview) are valid glTF 2.0 files; only the node cycle is malformed. Nature: bugfix (steps 1, 3, 4); step 2 is behaviour-preserving for float data.

## Objective
Every accessor the glTF loader reads is checked for index, type, component type, buffer view and bounds before the first byte is copied, and no node is visited twice.

## Evidence
All in `src/scene/gltf_loader.cpp`.
- `readAccessor` (36-56) assumes float components and a default stride of `sizeof(T)`. It is called for POSITION (359), NORMAL (365), TANGENT (370), TEXCOORD_0 (375) and another UV set (399).
- glTF 2.0 core allows TEXCOORD as normalised UNSIGNED_BYTE or UNSIGNED_SHORT. The probe loads such a quad: heap-buffer-overflow at line 53, called from 375. Without ASan the UVs are arbitrary.
- An accessor without `bufferView` is valid (zeros, or the base of a sparse accessor): line 42 indexes `bufferViews[-1]`. The index path has the same shape at 417.
- The index count is not checked. `src/renderer/gpu_scene.cpp:19` only asserts a multiple of 3; Release ignores the incomplete triangle, and with ray tracing `acceleration_structures.cpp:282` throws "Invalid RT mesh ranges".
- An index outside the vertex range becomes 0 in silence (444). An unsupported index type warns once per index (440). Node indices are not checked (227, 323) and a cycle recurses without end: stack overflow at 323.
- `readColor0` (60-92) already performs every check for COLOR_0.
- Counterexamples: `../proofs/L03-probe-gltf.cpp` (cases uv-ushort, uv-ubyte, no-bufferview, node-cycle; control uv-float).
- tinygltf rejects an out-of-range `primitive.indices` accessor and its buffer view, not attribute accessors, a missing buffer view, sparse data or nodes.

## Contracts
- Float attributes produce the same bytes as today, tight or interleaved.
- An attribute whose count differs from POSITION is treated as absent, as today; missing normals and tangents are generated.
- COLOR_0 keeps its rules and its warning (`tests/test_gltf_vertex_colors.cpp`).
- A primitive without a usable required stream is skipped with a warning, the rule the function already applies to a missing POSITION. `loadFromFile` still returns true.
- glTF nodes form strict trees: a node has at most one parent and there are no cycles. A valid file never visits a node twice.

## Solution
One function, `readFloats(model, accessor, components, allowNormalised, problem)`, obtained from `readColor0` by making the component count and the integer rule parameters. It returns floats, or nothing plus the reason. Callers:
- POSITION, NORMAL (3 components) and TANGENT (4): float only, the core rule.
- TEXCOORD_n (2) and COLOR_0 (3 or 4): float, or normalised unsigned byte or short. An integer accessor that is not marked normalised is refused with a reason.
- Indices use a small integer reader with the same bounds check, for unsigned byte, short and int.

Outcomes: unreadable POSITION or indices, or an index >= the vertex count, skip the primitive with one warning naming mesh, stream and reason. An unreadable optional stream is ignored with the same warning. After the indices are built (indexed or sequential), an incomplete last triangle is dropped with one warning; a primitive left without a triangle is skipped. The Release picture does not change.
Limit: a sparse accessor is valid glTF and is still not applied. It is refused with the reason "sparse accessor not supported", in the log only: the support report has entries per material and a list of extension names, none for a stream of a mesh. Putting it in the run report needs a new field: follow-up of ticket 48. An accessor with neither buffer view nor sparse data is all zeros by the standard. Skipping such a POSITION or ignoring such UVs draws the same picture, so zeros are not synthesised.
Nodes: `processNode` receives the node index and a visited vector owned by the load. An index out of range or already visited is skipped with a warning.

Rejected: a validation pass over the whole model before reading. It duplicates the rules (once to validate, once to read) and the two copies can diverge. It becomes useful only for an all-or-nothing load, which no caller needs today.

## Removable
The template `readAccessor` (21 lines), the per-index switch with its warning in the loop, and the special case of `readColor0`, which becomes a caller. Net line count not quantified.

## Callers, dependencies, risks
- Callers of the loader: `scene_viewer.cpp`, `chess_fixture.cpp`, the corpus and the tests. The public interface does not change.
- Risk: a malformed file that loaded by accident now loses a primitive or a repeated node. The warning names it. Sponza must show no new warning.
- Tickets 12, 55 and 78 edit the same source file: land 11 first. Compare the loader with `./phosphor quality diff --base`.

## Metrics
- Unchecked accessor reads: 6 call sites today (five attributes, one index block); target 0. Count: `rg -n "readAccessor" src/scene/gltf_loader.cpp`, target no match.
- Probe cases that end in a sanitizer error: 4 of the 8 modes today (uv-ushort, uv-ubyte, no-bufferview, node-cycle); target 0.

## Steps
### Step 1 — Read normalised texture coordinates
- **Do:** add the fixtures and `readFloats`; route both TEXCOORD reads through it.
- **Red:** `rf.11.uv_normalised`: in the writer build without ASan the loaded UVs differ from (0,1) (1,1) (1,0) (0,0); with ASan the same test stops at the overflow.
- **Green:** the test passes for unsigned byte and unsigned short; `rf.11.uv_float_unchanged` is green before and after.
- **Stop if:** a float UV changes by one bit.

### Step 2 — Route the other attributes and COLOR_0
- **Do:** move POSITION, NORMAL, TANGENT and COLOR_0 to `readFloats`; delete `readAccessor` and the old body of `readColor0`.
- **Red:** `rf.11.unreadable_stream`: a POSITION accessor without a buffer view must give a skipped primitive and a warning; today it is undefined behaviour under ASan.
- **Green:** that test, `rf.11.stride` and `tests/test_gltf_vertex_colors.cpp` pass.
- **Stop if:** a COLOR_0 test needs a new expected value.

### Step 3 — Check the indices
- **Do:** bounds-checked index reader; skip the primitive on an unreadable stream or an index out of range; drop the incomplete last triangle.
- **Red:** `rf.11.index_range`: expected mesh count 0, today 1. `rf.11.incomplete_triangle`: expected 3 indices, today 4 (an assert in Debug).
- **Green:** both pass; the non-indexed path is unchanged.
- **Stop if:** an asset used by a bench has an index out of range: report it before skipping geometry.

### Step 4 — Visit each node once
- **Do:** pass the node index and the visited vector through `processNode`.
- **Red:** `rf.11.node_cycle`: a file whose two nodes list each other must load with one entity per node; today the process ends by stack overflow, so run this case last and alone when recording the red.
- **Green:** the test passes and entity order in the existing node tests is unchanged.
- **Stop if:** a bench asset reuses a node under two parents.

## Verification
- Regression: the 8 modes of the probe become doctest cases under ASan and UBSan.
- Formal proof: none needed; the bounds condition is one inequality on `size_t`. It must not wrap: refuse when `first + element > size`, then when `count - 1 > (size - first - element) / stride`, instead of multiplying.
- No device check: the loader ends at the arrays of `GpuScene`, and RF11-1 compares those bytes.

## Done when
1. `cmake --build build/f16-writer-asan --target phosphor_tests`: exit 0.
2. `build/f16-writer-asan/tests/phosphor_tests -tc="rf.11.*"`: exit 0, no sanitizer report.
3. `ctest --test-dir build/f16-writer --output-on-failure`: exit 0.
4. `rg -n "readAccessor" src/scene/gltf_loader.cpp`: no match. RF11-1 recorded with its control.

## Rollback
Revert the commits of the ticket. Tests of steps 3 and 4 must go with them, because they encode the new outcomes.

## Out of scope
- Images, texture failures and `lastError()`: ticket 12. Refusals in the run report: ticket 48.
- Applying sparse accessors: follow-up of this ticket, a new feature. Very deep valid node chains (the recursion depth is bounded by the node count): follow-up of this ticket.

## Cold-read answer key
- Files touched: `src/scene/gltf_loader.cpp`, `src/scene/gltf_loader.h`, `tests/test_gltf_loader.cpp`.
- First red test: `rf.11.uv_normalised`, because integer UVs are copied as floats.
- Command that proves the ticket is written: command 2 of "Done when".
- Stops: a float attribute changes, or a bench asset relies on a malformed stream or a shared node.
