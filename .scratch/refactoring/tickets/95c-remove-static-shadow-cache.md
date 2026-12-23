# 95c — Remove the static shadow cache

Decided by measurement (D13, `docs/opt-log.md`, "Static cascade cache"): slower than redrawing in every measured scene. Blocked by 56, 63 and 95a, which edit the same files.

## Objective
The cascades have one way to be drawn: every caster, every frame.

## Remove
- `shaders/shadow_cache.metal`, its pipelines, and their records in `shaders/pipelines.mtl4-json`.
- In `src/platform/metal/shadow_passes.cpp`: `planCache`, `addCacheGraph`, the static and dynamic classification of casters, the per-view tile records and maps, the `cached` and `cls` parameters of `drawCascade`.
- The settings `staticCache`, `cacheCapacity`, `cacheUpdateBudget`; the CPU helpers that only the cache uses (`shadowDirtyTiles`, tile revisions, their tests); the GPU structures of the cache in `gpu_types.h`; the counters in the report.
- The option `--shadow-cache`, the value `cache` of `--debug-lighting-corrupt`, and every tool or test that passes them. A tool case that exists only to run the cache goes; a case that only sets `off` loses the argument.
- The section of `docs/implementation/F10-CONTRACT.md` that describes the cache.

## Contracts
- The image, the graph and the pass times without the cache do not change.
- A report field that goes away is removed from its readers too. Old reports stay readable.
- `cache-stress` stays only if another check uses it as a scene of moving casters; say which.

## Verification
- `rg -n "shadow_cache|shadowCache|staticCache|ShadowCache|CORRUPT_CACHE|shadow-cache"` over `src shaders tools tests cmake` finds nothing.
- `--shadow-cache on` is refused as an unknown option.
- Portable tests, the Python tests of the touched tools, the app build and the metallib.
- Coordinator: the identity cases, one `--shadows csm` run with API validation, and the archive check.

## Stop if
A structure or a pass that the plain cascades use needs a change of behaviour to lose its cache part.
