# Ticket 40, 47a e 74 riscritti; lettura a freddo di 60, 61, 62, 70, 71, 76, 78

Base letta: ramo a cdaf4955 (main 635f0134 più regole e ticket 01, 04, 05, 07). Nessuna compilazione, nessun test C++, nessuna GPU.
Fonti delle affermazioni: **letto** nel sorgente; **eseguito** = script Python o jq su dati finti; **modello** = enumerazione Python indicata sotto; **previsto** = da confermare alla prima esecuzione.
Rispetto a 81d38a9c, in `src`, `shaders` e `cmake` cambiano solo `cmake/App.cmake`, `cmake/ReferenceTests.cmake`, `launch_options.*`, `bench_report.*` e i file F17 o post rimossi: altrove le righe citate dai ticket valgono ancora. Tutte le ancore dei dieci ticket compaiono una volta sola.

## Decisioni ancora aperte

| Decisione | Serve a | Senza risposta |
|---|---|---|
| D03, opzione B | 40 | il codice attuale resta: 40 non parte oltre il passo 1 |
| D10 | 60 | vale il default A: 60 può partire |
| D16 | 47, non 47a | 47a si può integrare comunque |

## Ticket 40

### Che cosa non vale più

| Testo del ticket | Stato |
|---|---|
| `blocked_by` 50, "ticket 50 shifts these lines" | 50 è rifiutato. Il blocco resta a `barrier_plan.cpp:276-308` |
| "against 9 … (before ticket 50, which removes 3 of the 9)", "six expectations", "six cases" | le attese da aggiornare sono 9 |
| "Split encoding: ticket 51", "render passes split over command buffers (ticket 51)" | lo split resta e va coperto; resta anche il taglio di submission di MetalFX isolato |
| "five witnesses" | sono sette (W1–W7), più tre casi senza hazard |
| `rf.05.exhaustive_small` | il caso si chiama `rf.05.exhaustive` |
| "both negative controls" | cambiano entrambi: vedi sotto |
| `owns` senza `src/rendergraph/render_graph.h` | i commenti di `ImportPerFrame` e `BarrierPolicy` descrivono la regola rimossa |
| nulla su Minimal | la politica resta, e con lei L04-05: `ordered` (`barrier_plan.cpp:137`) considera ordinati due accessi dello stesso render group anche fra stadi diversi |

### Controlli dell'oracolo

Il modello Python del dominio "3 passi, 1 texture" riproduce tre numeri noti: 1672 grafi, 1273 senza barriere Queue, 304 senza barriere Encoder con la barriera di frame. Con la barriera di frame dell'oracolo sempre presente, il controllo Queue passa da **1273 a 1113**: i 160 grafi persi avevano solo hazard fra frame. Il controllo Encoder passa da **320 a 304** per lo stesso motivo. 1113 è previsto dal modello, non misurato in C++.

### Campi JSON da sostituire

~~~json
{
 "blocked_by": [
  {"id":"05","why":"its oracle holds the counterexamples and the violation counts this ticket sets to zero"},
  {"id":"07","why":"its case list and compare command are used on the parent revision"}
 ],
 "owns": ["bench/barrier_spike/barrier_spike.cpp","bench/barrier_spike/README.md","src/rendergraph/render_graph.h","src/rendergraph/barrier_plan.h","src/rendergraph/barrier_plan.cpp","src/rendergraph/aliasing.cpp","src/rendergraph/tbdr_passes.cpp","src/platform/metal/metal_graph_executor.cpp","src/platform/metal/denoise_passes.cpp","tests/graph_hazard_oracle.h","tests/test_graph_hazards.cpp","tests/test_barrier_plan.cpp","tests/test_render_graph.cpp","tests/test_blend_clip.cpp"],
 "size_waiver": "14 files: 7 engine files with few changed lines each (two of them comments only), the spike and its results table, and 5 test files whose expectations encode the old rule. The removal in the planner and the new barrier in the executor cannot land apart without an unsynchronised state.",
 "tests": [
  {"id":"rf.40.first_on_queue","level":"L1","mutant":"return position == 0 from firstOnQueue: the first pass of the second queue is not reported"},
  {"id":"rf.40.minimal_group","level":"L1","mutant":"treat two accesses of one render group as ordered again: the fragment read of the old occupant is not waited for"}
 ],
 "gates": [
  {"id":"RF40-1","level":"L2","metric":"wrong repetitions of each barrier_spike case frame_to_compute, frame_to_vertex, frame_to_fragment and frame_to_mesh, variant q_all_all_both; producer in the previous commit; consumer once in the next encoder of the same commit and once in the next commit","threshold":"0 of 20 in each case","control":"variant none of each case reports at least 1 wrong repetition of 20"},
  {"id":"RF40-2","level":"L2","metric":"API validation messages on the case list of ticket 07, plus these runs: --resize-every 20; --debug-async-compute; the mesh path with --debug-meshlets 1; --debug-split-encoding --gpu-driven off; --upscaler temporal --metalfx-mode isolated; --graph-scenario 0 to 3 with --graph-opt greedy","threshold":"0","control":"barrier_spike legality render_e_vertex_dispatch aborts with a validation message"},
  {"id":"RF40-3","level":"L2","metric":"image files that differ from the parent revision: the case list of ticket 07 and the runs of RF40-2, same mode and build type","threshold":"0","control":"the same comparison on a copy with one changed byte exits 1"},
  {"id":"RF40-4","level":"L3","metric":"GPU frame span p50 at saturated clocks, parent and change interleaved, on the simple forward bench and the Sponza preset","threshold":"open:noise band measured on the parent in the first quiet window","control":"--debug-gpu-cost adds a known cost that the comparison must report"}
 ]
}
~~~

`shares` riceve anche `src/rendergraph/render_graph.h`. Le ancore restano valide; aggiungere:
`{"file":"src/rendergraph/barrier_plan.cpp","find":"if (ga != kNone && ga == gb) return a.resource == b.resource;","why":"Minimal takes two stages of one render group as ordered"}`.

### Sezioni da sostituire

Evidence: nella prima riga togliere "; ticket 50 shifts these lines" e aggiungere questa voce.

~~~markdown
- `src/rendergraph/barrier_plan.cpp:137` (L04-05): under `BarrierPolicy::Minimal` two accesses of one resource in one render group count as ordered, whatever their stages. A fragment read followed by a vertex read leaves only Vertex in the wait of the next occupant. 5 of 4000 random graphs. The policy is used with `--graph-opt`, off by default.
~~~

~~~markdown
## Contracts
- Pass order, dependencies, fusion of attachment-only groups, queue events, split fences and every barrier for a dependency inside a frame stay as they are.
- SDK text of `barrierAfterQueueStages(after, before)`: `after` covers the earlier encoders of the queue, `before` the current encoder and the later ones. The two queues are ordered by events at the frame boundary (`metal_graph_executor.cpp:637-639` and `663-667`).
- One frame can be several graphics commits: async compute, split encoding and isolated MetalFX cut the submission. The frame barrier is in the first encoder of the queue, so it must also hold for encoders of later commits.
- A resource touched by the async queue is placed for the whole frame (`aliasing.cpp:77-80`): it never shares bytes with another resource.
- Both barrier policies keep the same positions, scopes, before-stages and resources; Minimal names a subset of the after-stages.
- Recorded in `bench/barrier_spike/README.md`: validation accepts a queue barrier with all stages on both sides in render and compute encoders. Every data case there uses one command buffer and puts the barrier in the consumer encoder. Not recorded: an earlier commit as producer, a later encoder or commit as consumer, Object and Mesh. Step 1 measures them. `StageExternal` (`render_graph.h:44`) names every stage except Tile, whose writes complete at Fragment (`defaultBarrierRules`).

## Solution
1. One pure function in `barrier_plan.h`: `bool firstOnQueue(const CompiledGraph&, u32 position)`, true when the position opens its encoder and no earlier encoder uses the same queue. No new field. `encodeBarriers` emits at such a position, before its early return for positions without planned barriers, one queue barrier with `StageExternal` on both sides and visibility Device | ResourceAlias. Its four callers (raster group, split group, External boundary, compute position) need no change.
2. The first use of a transient waits only for earlier occupants of its bytes in the same frame: the loop skips the resource itself and the positions from its first use on, and adds nothing when no stage remains. Minimal keeps `maximalStages(earlier)`. The list of all accesses and the `crossQueue` flag disappear: async memory is never shared. The per-import block disappears for both policies.
3. `ordered` returns false for two accesses of one render group. Equal stages still merge, so only a pair with different stages widens a barrier.
4. `planAliasing` widens a candidate lifetime to the first and last position of its render groups, next to the rule for the second queue. `canJoin` refuses a write to a resource the group already wrote outside an attachment, and a non-attachment write to a resource the group wrote.

Rejected: option A of D03 (add the missing readers): the swapped pairs and the graph change stay uncovered. Rejected: storing the frame barrier in `CompiledGraph::barriers`, as the prototype patch does: 26 of 878 graph-related test cases change, against 9 with the barrier outside the list.

## Removable
33 lines of `barrier_plan.cpp` (276-308), the vector `all` and the `crossQueue` branches, the test case "barriers minimal: memory shared with another queue keeps the conservative stages" (its input cannot come from `planAliasing`), the test case "barriers minimal: persistent import waits for the maximal accesses of the previous frame" (its subject disappears), the need to use both sides of a swapped pair in one pass, and the violation counts of ticket 05.

## Callers, dependencies, risks
- Graph dump, report counter, cost model and tests read `CompiledGraph::barriers`. The frame barrier is constant and outside that list: dumps and the counter only lose the removed barriers.
- Cost model (`optimizer/cost_model.cpp:37-45`, `66-68`, `106-109`): it simulates one frame, so stages that a first use named only for the previous frame were charged as waits inside the frame. Predictions can decrease. Plan keys do not contain barriers. The four plans of `shaders/graph-plans.json` are already refused for another reason (L04-06): do not count that as a result of this ticket.
- Risk: less overlap between consecutive frames. In the two F16 dumps the frame is already nearly serialised (`@0` waits for six stages, `@7` for eight); a small forward graph is not. RF40-4 decides.
- If the barrier held only for its own encoder the change would be worse than today (1105 random graphs of 4000 with violations against 128). Hence Step 1 comes first.
- Not in the model: the encoders that MetalFX owns, and the cuts of the submission. The device runs of RF40-2 and RF40-3 cover them.
~~~

Metrics: aggiungere tre righe.

~~~markdown
| Violating graphs, 3 passes 1 texture, encoder barriers erased (control) | 320 | 304 |
| Same domain, queue barriers erased, frame barrier kept by the oracle (control) | 1273 | 1113, predicted by a model that reproduces 1672, 1273 and 304 |
| Violating random graphs of 4000 under Minimal | 5 | 0 |
~~~

~~~markdown
## Steps
### Step 1 — Measure the barrier across commits and encoders
- **Do:** one case function in `barrier_spike.cpp`, four consumers: compute, vertex, fragment, object with mesh. The rig has one command buffer per run and no mesh pipeline: add the second and third commit and one object/mesh pipeline. Per repetition: commit 1 holds the slow compute producer; commit 2 follows without a CPU wait and holds an encoder that carries the barrier over trivial work; the consumer, without a barrier, is in the next encoder of commit 2 or in commit 3. The carrier alternates compute and render. Add the results to the README table.
- **Red:** RF40-1 control: `none` reports wrong repetitions in each case.
- **Green:** `q_all_all_both` reports 0 of 20 in each case, with and without validation (coordinator).
- **Stop if:** one wrong repetition with the barrier: D03 goes back to the owner. If `none` reports 0 for a consumer, that case proves nothing: make the producer slower or report it as open.
### Step 2 — Render groups: lifetimes, shader writers, Minimal
- **Do:** points 3 and 4 of the solution. W3 and W4 in `rf.05.witnesses` change from "hazard expected" to "none". Add `rf.40.minimal_group`: compute writes T; two fused raster passes read T, the first at Fragment, the second at Vertex; a later pass creates U on the bytes of T; compiled with Minimal.
- **Red:** W3 finds A and B at the same offset, W4 finds one render group, the Minimal case reports the fragment read of T against the first use of U.
- **Green:** all pass and the heap size of the four graph scenarios does not change.
- **Stop if:** a fused group of an engine dump of the parent revision splits.
### Step 3 — Emit the frame barrier
- **Do:** point 1. The oracle orders every access of a frame before every access of the next one with its own statement of the rule, at the first position of each frame. It does not call `firstOnQueue`: a wrong answer there must stay visible in `rf.40.first_on_queue`.
- **Red:** `rf.40.first_on_queue`, on a graph whose second queue starts after position 0, with the function returning false.
- **Green:** `rf.05.exhaustive` and `rf.05.witnesses` report no violation. `rf.05.oracle_controls`: 1672 compiled, 0 violating, 304 without encoder barriers, 1113 without queue barriers. The old barriers are still there, so this step only adds order.
- **Stop if:** a violation remains, or a control differs from 304 or 1113: explain the difference before writing a new number.
### Step 4 — Remove the rules the frame barrier replaces
- **Do:** point 2. Correct the comments that describe the old rule: `barrier_plan.h` (header text and `buildBarrierPlan`), `ImportPerFrame` and `BarrierPolicy` in `render_graph.h`, `denoise_passes.cpp`. Run the 3-pass enumeration also with Minimal and `Coloring`. Update the nine expectations below.
- **Red:** with the block deleted and the oracle without its frame barrier, `rf.05.exhaustive` fails.
- **Green:** no violation under both policies and the whole suite passes.
- **Stop if:** a test case outside the nine changes result.

| Test case | New expectation |
|---|---|
| aliased first use gets an aliasing barrier with the union of stages | position 2 waits for Dispatch only; nothing at position 0 |
| non-aliased transient first use still gets a queue barrier | no barrier at position 0; only the dependency at position 1 remains; rename the case |
| aliasing inside a compute encoder adds an encoder-scope barrier first | the queue barrier waits for Dispatch only |
| a persistent import written every frame waits for the previous frame | one barrier, at position 1; rename the case |
| render graph: full compile of the engine frame | after Fragment, resources {0} |
| F16 20b L2 (`test_blend_clip.cpp`, "previous frame's copy before this frame's read") | the queue barrier for the previous copy is gone |
| barriers minimal: compute to raster alias … | no barrier at position 0; one narrowed barrier, not two |
| barriers minimal: persistent import … | deleted |
| barriers minimal: memory shared with another queue … | deleted |

## Verification
- Regression: the ticket 05 oracle with zero violations, seven witnesses, both negative controls with their new numbers. Run `../proofs/L04-hazard-enumeration.cpp` once for the second queue, with the frame barrier added to its model.
- "random graphs, stages are a subset of conservative" keeps its check that at least one barrier is narrowed.
- Formal: complete enumeration of the small domains. Assumptions: SDK meaning of the barrier (Step 1) and real work in every declared stage.
- CPU: full suite, `metal_syntax_check`. Device, coordinator only: RF40-1 to RF40-4, plus `--debug-graph-transients`.

## Out of scope
- Stage validation at declaration: ticket 41. Graph key: ticket 70. The refused plans of `shaders/graph-plans.json`: L04-06, no ticket while the optimiser stays off by default. Dropping barriers already covered by an earlier one (21 of 53 and 23 of 55 in the two dumps): only after a measured gain.

## Cold-read answer key
- Files touched: the 14 files of `owns`.
- First red test: `rf.05.witnesses` with W3 expected clean, because A and B share offset 0 inside one encoder.
- Command that proves the ticket is written: `phosphor_tests -tc="rf.05.*,rf.40.*"` without violations.
- Stops: a wrong repetition in Step 1, a split engine group, a violation, a control that is not explained, a changed test outside the nine cases.
~~~

"Done when" 2: "The violation counts of ticket 05 are zero and its controls read 304 and 1113." Rollback: "Restore the counts of ticket 05".

Limite: le nove attese sono previste leggendo i test. Il conteggio 9 è quello della revisione (L04-01); sei nomi vengono dal ticket. Dei tre di Minimal, i primi due cambiano per lettura. Il terzo passerebbe ancora: si cancella perché sparisce il ramo che prova. Se al passo 4 il nono caso toccato è un altro, scatta lo stop.

## Ticket 47a

### Che cosa non vale più

| Testo del ticket | Stato |
|---|---|
| "`tools/scenario_table.py`: deleted by 50" | resta (178 righe) e nasconde il `null` |
| "Other readers: arithmetic on `None` raises an error there" | falso per due lettori |
| `owns` di due file | servono anche i due lettori |

Eseguito con report finti:

- `scenario_table.py:58-60` sostituisce una span `null` con `gpu_ms.p50`, che è un'altra metrica: span 1,8 / null / 1,9 e `gpu_ms` 9 danno mediana 1,900 e CV 97,5 %. Se è `null` anche `gpu_ms`, la riga 90 lo scarta: 1,850 da due round su tre, senza avviso.
- `bench_all.sh:70` (`stat`, tabella `--stats`) scarta il `null`: valori 1 / null / 3 danno "2 ± 1.414", due corse su tre. La tabella principale (90-94) e la deviazione dei pass (112) si fermano invece con un errore jq.
- `graph_select.py:117` porta `None` in `statistics.median`: `TypeError`. Nessuna modifica.
- `perf_table.py report` mostra "-" (`num` e `fmt`): non calcola nulla, quindi resta fuori.

### Campi JSON da sostituire

~~~json
{
 "title": "The report readers refuse a null metric instead of hiding it",
 "owns": ["tools/perf_record.sh","tools/test_perf_record.py","tools/bench_all.sh","tools/scenario_table.py"],
 "anchors": [
  {"file":"tools/perf_record.sh","find":"def trio(","why":"drops null values before the mean"},
  {"file":"tools/bench_all.sh","find":"def stat($f)","why":"drops null values before the mean of the --stats table"},
  {"file":"tools/scenario_table.py","find":"def span_p50(rep):","why":"replaces a null span with another metric"}
 ],
 "tests": [
  {"id":"rf.47a.record","level":"L1","mutant":"remove the null check before the first append: perf-history.csv gets a row whose gpu_mean uses two of three runs"},
  {"id":"rf.47a.absent","level":"L1","mutant":"treat an absent gpu_pass_sum_ms as null: a schema v1 report without that key is refused"},
  {"id":"rf.47a.stats","level":"L1","mutant":"select the values different from null in stat again: the --stats row is a mean of two of three runs"},
  {"id":"rf.47a.scenario","level":"L1","mutant":"return gpu_ms.p50 when gpu_frame_span_ms.p50 is null: the self-test finds a table instead of an error"}
 ]
}
~~~

### Sezioni da sostituire

~~~markdown
## Classification
| finding | severity | priority | nature | certainty |
|---|---|---|---|---|
| L02-07 (three readers) | S3 | P1: prerequisite of 47 | bugfix, no effect on today's reports | reproduced with fabricated reports, no renderer |

## Objective
A report whose metric is `null` stops `perf_record.sh`, `bench_all.sh --stats` and `scenario_table.py` with the name of the file and of the field. No row is computed from fewer runs than it declares or from another metric.

## Evidence
(keep the two items on perf_record.sh, then add)
- `tools/bench_all.sh:70` (`stat`): the values 1, null, 3 print "2 ± 1.414", a mean of two runs.
- `tools/scenario_table.py:58-60`: a null `gpu_frame_span_ms.p50` is replaced by `gpu_ms.p50`. Spans 1.8, null, 1.9 with `gpu_ms` 9 give a CV of 97.5 %. With both null, line 90 drops the round and prints a median of two.

## Contracts
- Absent and `null` are different. A schema v1 report has no `gpu_pass_sum_ms`: its cells stay empty in the CSV and "-" in the `--stats` table. A report without `gpu_frame_span_ms` still uses `gpu_ms` in the scenario table.
- CSV headers, table columns and digits do not change for reports without `null`. `scenario_table.py` keeps exit 1 for pixel or validation failures; a null metric exits 2, like missing reports.

## Solution
- `perf_record.sh`: before the first append of a bench and configuration, one `jq` query over its reports looks at `frame_ms`, `cpu_ms`, `gpu_ms`, `gpu_pass_sum_ms` and the `gpu_ms` of each pass, selects objects, and lists the entries whose value is `null`. If any exists, print `error: <file>: <field> is null` and exit 1.
- `bench_all.sh`: the same query on the four frame metrics, before the `--stats` row. The query text is short and the two scripts share no file today: keep one copy in each, do not add a library for it.
- `scenario_table.py`: `load_reports` raises `ValueError` with the path when `gpu_frame_span_ms.p50`, or `gpu_ms.p50` when it is used, is present and null; `main` prints the message and returns 2. `span_p50` chooses by presence of the key. The filters for `None` on lines 90 and 95 disappear where a value is now guaranteed.

Rejected: writing an empty cell. It already means "not reported by this version".

## Removable
The two `None` filters and the fallback median `[0]` of `scenario_table.py`, if no report without both metrics exists: its writer, `graph_scenarios.sh`, always asks for a schema 4 report.

## Callers, dependencies, risks
- `perf_record.sh` and `bench_all.sh` are started by hand. `perf_table.py` reads the CSV and sees no new form; its `report` command prints a null as "-", without arithmetic.
- `graph_scenarios.sh` calls `scenario_table.py` and uses its exit status.
- `graph_select.py:117` needs no change: `statistics.median` raises on `None`.
- Rows of benches recorded before the failing one stay in the history. The message must say which bench stopped.
- Today the engine writes 0 and never `null`, so this ticket can be merged before the decision on D16. Ticket 47 waits for it. If D16 is declined, neither is needed.

## Metrics
- Rows computed from fewer runs than declared, or from another metric, in the fabricated cases: 4 → 0. Output for reports without `null`: 0 changed bytes, dates excluded.

## Steps
### Step 1 — Performance history
(unchanged)
### Step 2 — Statistics table
- **Do:** in `tools/test_perf_record.py` run `bench_all.sh --stats` with the same stub application and a temporary build directory: all finite; second run with a null `gpu_ms.mean`; no `gpu_pass_sum_ms`. Then add the query.
- **Red:** `rf.47a.stats` finds a row with the mean of two runs.
- **Green:** exit 1 with file and field; the finite output is unchanged; the absent field prints "-".
- **Stop if:** the script writes outside the temporary build directory.
### Step 3 — Scenario table
- **Do:** extend `self_test` with a null span and a report without `gpu_frame_span_ms`. Then correct `load_reports`, `span_p50` and the filters.
- **Red:** `rf.47a.scenario`: the table is built.
- **Green:** the error names file and field; the existing assertions pass unchanged.
- **Stop if:** `graph_scenarios.sh` can write a report without both metrics: keep "-" for that row.

## Done when
1. `python3 -I tools/test_perf_record.py` reports 0 failures and 0 skipped tests on the development machine; `python3 -I tools/scenario_table.py --self-test` exits 0.
2. `bash -n tools/perf_record.sh` and `bash -n tools/bench_all.sh` exit 0.

## Out of scope
- Writing `null` in the report: 47. Registering the tests in CTest: 98.

## Cold-read answer key
- Files touched: the four files of `owns`.
- First red test: `rf.47a.record` finds a row computed from two of three runs.
- Command that proves the ticket is written: `python3 -I tools/test_perf_record.py && python3 -I tools/scenario_table.py --self-test`.
- Stops: a stub that is not used; a write outside the temporary directories; a scenario report without both metrics.
~~~

Da correggere anche in 47: "50 deletes that file. If D12 keeps the optimiser…" diventa "47a corrects it"; "`tools/scenario_table.py`: removed by 50" in Out of scope cade; cadono la voce "`bench_report.cpp` is also changed by F17 report tickets" e il numero di schema 14 "which belongs to the F17 `post` object" (qui `BENCH_REPORT_SCHEMA_VERSION` è 13).

## Ticket 74

### Che cosa non vale più

| Testo del ticket | Stato |
|---|---|
| `blocked_by` 44, "the acquisition decides which phase comes first" | 44 e 44a sono rifiutati: simulazione prima, acquisizione dopo |
| `decisions` D01, `needs` owner, "starts after their integration (D01)" | D01 è chiusa, F17 è fermo |
| ordine delle fasi senza l'acquisizione | va detto dove sta il ramo del drawable perso con i suoi recuperi |
| controlli su dispositivo | mancano drawable perso, split e MetalFX isolato, che restano |
| `grep -c "declaredEnvironment(" … prints 0` | corretto solo se il nuovo nome è `declaredSceneEnvironment`: lo è |

Sequenza letta in `Engine::frame`: scena 1602-1779, acquisizione 1784, recupero 1786-1800, contatori e log del caricamento intero 1803-1810, preparazione 1812-2146, chiave 2147-2172, compilazione 2173-2187, codifica 2189-2239, invio 2244, misure 2250-2271, controlli 2272-2295, storia Hi-Z 2296-2304, controllo meshlet 2305.

Vincolo dei test: `tests/test_blend_gate.cpp` confronta l'intero corpo di `if(!acquired){`, compresi `pool->release();return false;` (1593-1597), e chiede nell'ordine del file acquisizione, log, `prepareFrame`, misure (1829). Il ramo resta quindi in `frame()`, e `frame()` sta nel file fra `advanceScene` e `prepareFrame`: nessun altro test cambia.

### Campi JSON da sostituire

~~~json
{
 "title": "Engine::frame as six named phases around the drawable acquisition, with one declared environment and pure graph declaration",
 "blocked_by": [
  {"id":"32","why":"it makes the camera cut persistent per view: the cut is an input of the frame, no longer a local that crosses the phases"},
  {"id":"70","why":"the key and the declaration are the boundary between two phases"},
  {"id":"85","why":"it replaces the setters called from the prepare phase; the phases must be cut on the final signatures"}
 ],
 "needs": ["gpu-window"],
 "decisions": [],
 "gates": [
  {"id":"RF74-1","level":"L2","metric":"differences reported by refactor_identity.py compare against the parent revision, over the case list of ticket 07 and three runs: --debug-split-encoding --gpu-driven off; --upscaler temporal --metalfx-mode isolated; --debug-drop-drawable 5","threshold":"0","control":"swapping the shadow and the direct lighting preparation in a scratch build must differ or fail"},
  {"id":"RF74-2","level":"L2","metric":"sky radiance in the reference export of --reflection-scene specular-environment","threshold":"(0.03, 0.035, 0.045), the value declared by the scenario","control":"the binary of the parent revision writes black"},
  {"id":"RF74-3","level":"L2","metric":"with --debug-drop-drawable 5 --debug-gpu-scene 1: failures of the GPU scene check, and DROP-DRAWABLE lines without a following whole-upload line when the lost sync had work","threshold":"0","control":"a scratch build without requestFullUpload in the recovery branch fails the check"}
 ]
}
~~~

`owns`, `anchors` e `tests` restano.

### Sezioni da sostituire

~~~markdown
## Objective
`Engine::frame` becomes a readable sequence: advance the scene, acquire the drawable, prepare, compile, encode and submit, publish, observe. Per-frame data is written only while preparing and the graph declaration only describes structure.

## Contracts
- Same order of module preparation, same graph, same images, same printed lines.
- The scene advances before the drawable is acquired. `advanceScene` does not know whether the frame will be presented.
- A lost drawable keeps every recovery, in this order: whole scene upload requested when the lost sync had GPU work, unacquired and structure counters while measuring, ray tracing proxy transition told, transparency gate advanced and particle step undone (`noteF16UnacquiredSync`). No later phase runs in that iteration.
- After an acquisition the scene counters of the slot are read before the slot is reused, and the forced whole upload is logged.
- Order that is a real dependency: decals and transparency before the key; ray tracing before shadows; shadows before direct lighting, then GI, then reflections; the environment after the scene sync, where the atmosphere computes it.
- The history is published only for a submitted frame.
- The declared environment of a frame is the value after the sync, for every reader.

## Solution
- `declaredSceneEnvironment(options)`, portable, in `src/testbench/declared_environment.h`; the engine uses the atmosphere's value when it exists. The value is taken once after the sync and passed to background, particles, GI, epochs and snapshot.
- Six private functions: `advanceScene(dt)`, `prepareFrame(inputs)`, `compileIfChanged()`, `encodeAndSubmit()`, `publishHistory()`, `observe()`. The acquisition, its recovery branch and the two actions that follow it stay in `frame()` between the first and the second: the branch leaves the frame, so a reader must see it there.
- In `engine.cpp` the order is `advanceScene`, `frame`, then the other five in call order: this is the textual order of today.
- Values shared by two phases go in one `FrameInputs` (extents, matrices, constants, temporal parameters, environment, cut mask), filled in `prepareFrame` and const afterwards. It holds nothing written by `advanceScene` that a lost drawable would have to undo.
- `declareFrameGraph` receives `const FrameInputs&`. Rule, stated at its declaration: no `lighting::upload`, no write to a parameter block.
- Rejected: a common virtual interface of the passes. The preparations take different inputs; one signature would hide the dependencies listed above.
- Rejected: new owner classes for scene, window and renderer. Moving fields changes no outcome; the phases and their const inputs already say who writes what.
- Rejected: an `acquireFrame()` function. It would split one branch in two places, a recovery and an early return, and change the exact-text check of the recovery for no gain.

## Callers, dependencies, risks
- `tests/test_particle_light.cpp:1166`, 1179 and `tests/test_particle_fog.cpp:1296` pin the call with `declaredEnvironment(...)` as text. The pin on the order of the two calls stays, with the new argument.
- `tests/test_blend_gate.cpp:1593-1597` compares the whole recovery branch and 1829 the order from the acquisition to the measured block. Both stay unchanged with the layout above; ticket 71 updates their member names before this ticket.
- Other text tests search `engine.cpp` for sequences across `frame()`. The unchanged textual order preserves them.
- RF74-2 changes one export on purpose, outside the case list of ticket 07: the base is not recorded again. No tool found combines that scenario with `--export-reference`.
- 92 needs the phases for `step()`: a step must keep the acquisition after the scene.
~~~

Steps 1 e 2 restano. Nel passo 3 e 4:

~~~markdown
### Step 3 — Phases without a change of order
- **Do:** extract the six functions one per commit, moving text only; introduce `FrameInputs` with `prepareFrame`. Do not touch the lines from the acquisition to the forced-upload log.
- **Green:** suites pass after each commit, with `tests/test_blend_gate.cpp` unchanged; RF74-1 and RF74-3 (coordinator) after the last.
- **Stop if:** a local variable is written in two phases; a member written by `advanceScene` is also written by the recovery branch and is not in the list of Contracts.
### Step 4 — Pure declaration and early publication
- **Do:** publish the history right after the submit; make `declareFrameGraph` take const inputs; list in the commit message the writes found in each module's `addToGraph`.
- **Green:** RF74-1 is 0, self checks included.
- **Stop if:** a self check reads the previous history (the meshlet check at 2305 runs after the publication today, the others before it): keep that order and record why.

## Verification
- Regression: every suite; the order pins of particles, fog, lights and the transparency gate.
- Formal: not applicable to moved text. The purity of the declaration is an assumption checked by the cached cases of ticket 07.
- Device (coordinator): RF74-1 to RF74-3; `tools/visual_check.sh` with `--debug-async-compute`, `--debug-graph-transients` and `--resize-every 10`.
~~~

"Done when" 3: "The three gates are recorded." Metrics: `frame()` sotto 60 righe resta possibile (acquisizione, recupero e log occupano oggi 30 righe). Il testo "Four of five evaluations" e le quattro funzioni senza chiamanti di `gpu_capture.h` sono confermati.

## Lettura a freddo

Vale per 70, 71, 76, 78 (e per 72, 85, 92, che lo ripetono): D01 è decisa e F17 è assente. Cadono "needs owner" per D01, "starts after F17 …" e ogni riferimento a file F17.

### 60
- Ancore, righe e nome del caso "candidate capacity bounds every frame" corretti. Nessuno strumento cerca i nomi dei passi condizionali.
- **Mancano** due lettori testuali delle stesse dichiarazioni, fuori da `owns`: `tests/test_decal_overflow.cpp:781-787` e `tests/test_decal_attach.cpp:1384`.

### 61
- Ancore corrette.
- **"Done when" 3 non può passare**: `src/renderer/gpu_types.h:1540` nomina `reflection_composite_lobe` in un commento. Escludere i commenti o correggere quella riga.
- **"2 today" per gli altri proprietari è falso per la visibility**: slot e forme sono ripetuti anche in `requestDecalResolve` (`visibility_renderer.cpp`, circa 132-157) e nel preriscaldamento di riserva (circa 930-953). Il secondo è fissato da `tests/test_visibility_feature_union.cpp:1277`.
- L'header è incluso da 7 file di `platform/metal` (anche `scene_renderer` e `mesh_renderer`) e da `transparent_list.h`, non solo dai cinque proprietari.

### 62
- Ancore, 17 voci, 19 righe e 70 sorgenti corretti. Gli header sono **275**, non 291. "Shared: App.cmake with 52" cade.
- **Mancano lettori, e il ticket romperebbe `./phosphor quality`**: `tools/quality/metal.py:127-147` e `tools/quality/tests/test_metal.py:49-69` leggono `PHOSPHOR_SHADER_HEADERS`. Vanno in `owns`.
- Altri lettori: `tools/f16_ticket_ready.py:301` nomina la lista in un messaggio; `tests/test_decal_sites.cpp:730` legge `App.cmake` e `shader_reloader.cpp` solo per un'assenza e non cambia.

### 70
- Ancore, 37 campi prima e 31 dopo corretti. Il log del ridimensionamento è a **2178-2182**, non 2179-2183.
- Cadono "Ticket 51 removes `splitEncoding`", "F17 adds a chain version", "starts after F17 07b" e "The split-encoding option: 51". Si toglie il campo dalla chiave, l'opzione resta (`engine.cpp:2793`).
- `MeshRenderer::setDebugView` (`mesh_renderer.h:166`) non ha chiamanti: conferma il campo costante ed è rimovibile. `tools/f16_battery/37.json:7` nomina `GraphKey`.

### 71
- Ancore, tre avvii e intervalli di righe corretti.
- "Ticket 44 removes `reacquireFulls_`" cade: il contatore resta nel motore e il suo log è fissato da `tests/test_blend_gate.cpp:1822-1829`.
- **"Change by one expression each" è falso** per `test_blend_gate.cpp`: i nomi compaiono a 1594-1595, 1739-1743, 1749-1750, 1825 e nell'ordine di 1829-1831, che termina con `voidEngine::SceneSamples::reserve`.
- Il ramo del drawable perso scrive `unacquiredFrames` e `structureChanges`: è uno scrittore in più da elencare, e resta.

### 76

| Dato | Ticket | Qui |
|---|---|---|
| opzioni / membri | 332 / 323 | 300 (275 + 25 F16) / 308 |
| `parseLaunchOptions` | 130-1613, 1484 righe | 129-1604, 1476 righe |
| commento d'uso | 15-376, 362 righe | 13-338, 326 righe |
| opzioni non documentate | 137 | 139 |
| rifiuti | 180 | 146 (106 + 40 F16) |
| lettori numerici | 7 → 2 | 5 → 2 (interi a `launch_options.cpp:26` e `f16:21`; float a 155, 331, 379) |
| file di `owns` | con `launch_options_f17.h` | 11: il file non esiste |

- Assenti: `src/renderer/f17_names.h` (modello citato) e `tools/launch_args_check`. I chiamanti del parser sono `engine.cpp:193` e i test.
- Il numero dei rami (270) dipende dal metodo: il mio conteggio testuale dà 267 su entrambe le revisioni.
- Passo 6 e Out of scope: togliere 50, 51 e 52. Le loro opzioni restano nella tabella.

### 78
- Ancore, righe, tre mappature e quattro usi di `sceneDepthThickness` corretti.
- **Mancano** fra i chiamanti di `toGPUMaterial` quelli di `src/testbench/terrain_fixture.cpp` (481, 487, 488, 562).
- **Manca** una quinta composizione dei bit, dentro `toGPUMaterial` stessa: `featureFlags(*mat.extension)` in `scene_extract.cpp`, circa riga 35.
