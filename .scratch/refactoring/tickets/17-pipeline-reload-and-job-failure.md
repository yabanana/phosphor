```json plan-ticket
{
 "id": "17",
 "title": "Every requested pipeline reaches a final state after a failed reload or a throwing job",
 "epic": "R1",
 "kind": "integration",
 "roadmap": [],
 "blocked_by": [],
 "needs": ["gpu-window"],
 "decisions": [],
 "lane": "pipelines",
 "owns": ["src/pipeline/compile_queue.h","src/pipeline/compile_queue.cpp","src/pipeline/pipeline_registry.h","src/pipeline/pipeline_registry.cpp","src/platform/metal/pipeline_cache.cpp","tests/test_compile_queue.cpp"],
 "shares": ["src/platform/metal/pipeline_cache.cpp"],
 "anchors": [
  {"file":"src/platform/metal/pipeline_cache.cpp","find":"queue_->cancelBefore(generation);","why":"the call that orphans pending entries, and the only caller of cancelBefore"},
  {"file":"src/platform/metal/pipeline_cache.cpp","find":"// Jobs of the previous generation were cancelled or are finishing; new","why":"comment that must follow the new rule"},
  {"file":"src/platform/metal/pipeline_cache.cpp","find":"if (!task) throw std::runtime_error(\"Failed to create compiler archive-lookup options\");","why":"an explicit exception inside a compile job"},
  {"file":"src/pipeline/compile_queue.cpp","find":"// A throwing job must never kill the worker; the exception is dropped.","why":"where the completion is lost today"},
  {"file":"src/pipeline/pipeline_registry.h","find":"bool  bornPending    = false; // added while a reload was pending","why":"derivable state"},
  {"file":"src/pipeline/pipeline_registry.cpp","find":"const bool ready = e.bornPending ? e.final != nullptr : e.stagedDone;","why":"the only decision both flags feed"}
 ],
 "tests": [
  {"id":"rf.17.throwing_job_runs_its_failure_handler","level":"L1","mutant":"remove the call of the handler from the catch block of workerMain: the handler count stays 0"}
 ],
 "gates": [
  {"id":"RF17-1","level":"L2","metric":"exit status and result lines of tools/hot_reload_check.sh (Debug build)","threshold":"0 failures","control":"its own negative control: the check without the probe library must fail"}
 ],
 "state": "draft"
}
```

## Classification
| finding | severity | priority | nature | step | certainty |
|---|---|---|---|---|---|
| L05-02 | S3, Debug only | P2 | bugfix | 1 | proven on the real queue and registry |
| L05-14, flexible pipelines part | S4, Debug only | P3 | bugfix | 1 | deduced from the source |
| L05-03 | S3, latent | P2 | bugfix | 2 | queue and registry proven; the exception itself deduced |
| L13-03 | S4 | P3 | behaviour-preserving | 3 | proven over the reachable registry states |

## Objective
No requested pipeline can stay `Pending` when no job is left to complete it.

## Evidence
- `PipelineCache::reload` (`src/platform/metal/pipeline_cache.cpp:906`) starts a generation, then line 912 drops the queued jobs of the served generation. If a pipeline of the new library fails, `PipelineRegistry::abandonReload` (`src/pipeline/pipeline_registry.cpp:270`) discards the new results and nobody submits the dropped jobs again.
- Counterexample, `../proofs/L05-reload-orphan.cpp`: one job dropped, one reload failure, the entry is Pending, has no object and no job. Without the cancellation the entry becomes Ready, both when the reload fails and when it succeeds. Until the next successful reload, `waitReady` on it does not return.
- Line 912 is the only call of `CompileQueue::cancelBefore` outside its own tests. The generation of a queued job is read only by that function.
- `CompileQueue::workerMain` (`src/pipeline/compile_queue.cpp:133`) drops any exception of a job. The jobs post a completion only on their normal paths, so the entry stays Pending with zero recorded failures. `waitForCompletions` (`pipeline_cache.cpp:783`) has no exit for this case.
- `drain` sets `pruneFlexible_` only when a reload commits (line 874), so flexible pipelines built from an abandoned library stay in the map.
- `stagedDone` equals `staged != nullptr`, and `bornPending` equals "a reload is pending and the entry has the pending generation number", in every reachable state (`../proofs/L13-pipeline-registry.cpp`: 684 configurations).

## Contracts
- A frame never sees an object change while it is encoded: results appear only in `drain`.
- A reload commits all its pipelines or none; the old objects are released once, through the release callback.
- A job that throws does not end the process and does not stop its worker.
- Destroying the queue still drops the jobs that did not start; `~PipelineCache` still runs the MetalFX retirement jobs first.
- `--pipeline-sync` keeps its behaviour: an exception on the render thread reaches the caller.
- Results of an old generation that arrive after a commit are released and ignored (existing test "registry: stale generation completions are released").
- `waitFinal`, `waitReady`, `waitAllReady` and `waitAllFinal` keep their exact text: `tests/test_visibility_feature_union.cpp` compares it.

## Solution
1. `reload` does not cancel. Jobs of the served generation keep their library alive through the captured reference, and their results stay valid while the reload is pending. `cancelBefore` and the generation of a queue item have no user left: delete them.
2. `CompileQueue::submit` takes an optional second callable, run by the worker when the job throws. The three jobs that resolve a pipeline (`submit`, the `Specialize` job inside `resolve`, the job in `reload`) pass one that posts a completion with the handle and generation and no object. Autorelease pools of those paths are held by `NS::SharedPtr`, so an exception does not leak them.
3. `Entry` loses both flags. A private predicate returns `reloadPending() && entry.generation == pendingGeneration_`.

Rejected: resubmitting the dropped jobs on abandon. It needs a record of what was dropped, which is new state. Rejected: a header with a job wrapper. The queue already has the catch block. Rejected: a wait that also checks the idle queue. It hides the lost completion.

## Removable
- `cancelBefore` (declaration, body, three tests), `Item::generation` and one parameter of `submit`.
- Two booleans per registry entry and every read and write of them.

## Callers, dependencies, risks
- A development reload now also finishes the compilations of the old library. Cost: extra jobs, Debug only, not measured. `pruneFlexibleBases` waits for an idle queue, so old flexible pipelines are released later.
- A job must not throw after posting its final completion. Today only pool release follows `complete`. Keep it so.
- After an abandon, entries added during the reload keep the abandoned number. `lastIssued_` guarantees that a later reload gets a different one, so the predicate stays false for them.
- `pipeline_cache.cpp` is the only shared file. Order: this ticket, then 52 and 53. Ticket 34 no longer touches it.

## Metrics
- Entries without a possible completion in the proof scenario: 1 today, 0 after.
- Booleans in `Entry`: 4 today, 2 after. New files, types and options: 0. No timing target.

## Steps
### Step 1 — A failed reload leaves nothing behind
- **Do:** remove the call at line 912; delete `cancelBefore`, its three tests, `Item::generation` and the parameter; in `drain` request the prune when the reload is abandoned too; correct the comments that name the cancellation.
- **Red:** `../proofs/L05-reload-orphan.cpp` on the parent revision prints the orphan entry; its variant without the cancellation ends Ready in both cases.
- **Green:** unit tests and `metal_syntax_check` pass.
- **Stop if:** another caller of `cancelBefore` exists.

### Step 2 — A throwing job reports its failure
- **Do:** add the parameter without the call, extend the existing case "a throwing job does not kill the worker" with `rf.17.throwing_job_runs_its_failure_handler`, then call the handler in the catch block. Pass it in the three jobs and log the pipeline label there.
- **Red:** the handler count is 0 where 1 per throwing job is expected.
- **Green:** the count is right, a job that does not throw never runs its handler, the worker continues.
- **Stop if:** an existing path posts twice for one job.

### Step 3 — Derive the two flags
- **Do:** replace the flags with `staged != nullptr` and the predicate.
- **Red:** with a predicate that returns `reloadPending()` only, the existing case "registry: hot reload commits atomically" fails; with one that returns false, "registry: entry added during a pending reload" fails. Both were tried on a copy of the source.
- **Green:** the 15 existing registry cases pass unchanged, as they did on that copy.
- **Stop if:** a registry test must be edited.

## Verification
- Regression: all cases of `tests/test_pipeline_registry.cpp` unchanged; the remaining cases of `tests/test_compile_queue.cpp`.
- Formal: rerun `../proofs/L13-pipeline-registry.cpp` on the changed registry. Its bound (two entries, nine events, three reloads) is an assumption, not a general proof.
- CPU: thread sanitizer run of the two test files.
- Device (coordinator): RF17-1; a normal run has the same pipeline counters.

## Done when
1. `cmake --build build && ctest --test-dir build --output-on-failure` exits 0 (writer).
2. `cmake --build build/linux --target metal_syntax_check` exits 0 (writer).
3. `grep -rnE "cancelBefore|bornPending|stagedDone" src tests` prints nothing (writer).
4. `tools/hot_reload_check.sh` prints "hot reload check: all pass" (coordinator).

## Rollback
Each step is one commit and can be reverted alone, from the last to the first.

## Out of scope
- The publish-delay test hook in the registry (L05-09): kept as it is.
- Compiles still queued at exit (L05-12): not planned, the cost was never measured.
- What the reloader watches and compiles: ticket 62.
- Futures of the MetalFX scaler jobs: they do not go through the registry.

## Cold-read answer key
- Files touched: the six files of `owns`, none new.
- First red check: the reload-orphan proof, because the entry is Pending.
- Command that proves the ticket is written: `ctest --test-dir build --output-on-failure` with the search of point 3.
- Stops: another caller of the cancellation; two completions for one job; a registry test that must change.
