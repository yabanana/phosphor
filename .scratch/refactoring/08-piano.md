# Piano di refactoring

Il piano ha tre livelli. Il **nucleo** porta quasi tutto il valore: i difetti con effetto visibile, le prove che servono a correggerli, la memoria allocata per modo. Il **secondo giro** si decide dopo aver visto i risultati del nucleo; le sue rimozioni e la struttura formano il blocco di semplificazione del [programma di riduzione](11-riduzione.md), con F17 in pausa fino alla sua fine. Il **catalogo** non è lavoro previsto: conserva analisi già fatte.

| Livello | Ticket |
|---|---:|
| Nucleo | 25 |
| Secondo giro | 68 |
| Catalogo | 7 |
| Chiusura | 1 ([99](tickets/99-closure.md)) |
| Declinati dal proprietario | 5 |

Il piano tiene conto delle decisioni del 2026-12-22 ([decisions.md](decisions.md)): si parte da `main`, F17 è in pausa, l'ordine del frame non cambia e le tre rimozioni proposte non si fanno.

Tutti sono `draft`: contenuto completo, nessuna implementazione autorizzata. Nessuna durata è indicata, perché non c'è una base per stimarla. L'elenco per fase è in [index.md](index.md).

## Nucleo

Base: `main` a `635f0134`. Nessun ticket aspetta F17.

### 1. Senza cambiare le immagini di riferimento (16 ticket)

- **Prove**: [01](tickets/01-ci-test-visibility.md) [04](tickets/04-launch-options-parity-oracle.md) [05](tickets/05-graph-hazard-oracle.md) [06](tickets/06-bsdf-energy-harness.md) [07](tickets/07-refactor-identity-baseline.md). Rendono visibile un errore prima di toccare il codice. Solo [07](tickets/07-refactor-identity-baseline.md) usa la GPU: fornisce i casi, il comando di confronto con la revisione genitore e la coppia primo frame / frame in cache.
- **Difetti che non cambiano le immagini di riferimento**: [11](tickets/11-gltf-accessor-validation.md) [12](tickets/12-gltf-textures-and-errors.md) [13](tickets/13-world-matrix-ownership.md) [14](tickets/14-layer-name-resolution.md) [16](tickets/16-dedicated-heap-placement.md) [17](tickets/17-pipeline-reload-and-job-failure.md) [27](tickets/27-emission-phase.md) [32](tickets/32-scripted-camera-cut.md). Tre dei quattro S1 sono qui: 11, 12 e 14.
- **Esito degli autotest**: [42](tickets/42-self-check-verdict.md). Zero controlli eseguiti significa FAIL.
- **Distruzione**: [74e](tickets/74e-destruction-order.md). Senza `postChain_`, che esiste solo in F17.
- **Memoria**: [95](tickets/95-memory-by-mode-and-view.md), alloca storie e record solo per i modi e le viste attive.

### 2. Correzioni d'immagine (9 ticket)

- **Correzioni d'immagine**: [10](tickets/10-thin-gi-back-flag.md) [18](tickets/18-subsurface-history.md) [21](tickets/21-sun-history-threshold.md) [23](tickets/23-ddgi-ray-support.md) [24](tickets/24-reservoir-age.md) [25](tickets/25-specular-history.md) [26](tickets/26-volume-below-ground.md) [28](tickets/28-lobe-energy.md) [45](tickets/45-motion-is-not-an-epoch.md)

Cambiano le immagini di proposito. Si integrano **uno alla volta**: ogni ticket ricongela la base con l'elenco delle catture cambiate ([09](09-parita.md)), altrimenti le cause si confondono. Il quarto S1 (10) apre questa parte. 45 segue le correzioni dei pesi, perché ridurre i reset prima delle correzioni prolungherebbe la vita di storie sbagliate.

## Declinati

[44](tickets/44-acquire-before-simulate.md) [44a](tickets/44a-remove-frame-recovery.md) (D06) · [50](tickets/50-remove-graph-optimiser.md) (D12) · [51](tickets/51-remove-split-encoding.md) (D09) · [52](tickets/52-remove-metalfx-isolated.md) (D07). Restano come analisi e non si implementano. Nel secondo giro [40](tickets/40-graph-frame-barrier.md), [47a](tickets/47a-report-readers-null.md) e [74](tickets/74-frame-renderer-split.md) ne presuppongono l'esito: vanno riscritti prima di essere usati.

## Secondo giro

- **Prove e strumenti**: [02](tickets/02-source-text-test-support.md) [02a](tickets/02a-one-pfm-module.md) [03](tickets/03-scenario-contract-freeze.md) [07a](tickets/07a-dynamic-temporal-reference.md)
- **Difetti con condizione più stretta**: [15](tickets/15-option-implications.md) [19](tickets/19-meshlet-count-limit.md) [30](tickets/30-ecs-contracts.md) [31](tickets/31-runtime-geometry-guard.md) [33](tickets/33-requested-outputs-exist.md) [34](tickets/34-memory-and-pipeline-guards.md) [20](tickets/20-frustum-float32-margin.md) [22](tickets/22-receiver-own-uv-transform.md) [24a](tickets/24a-gi-reservoir-age.md) [28a](tickets/28a-layer-uv-rotation.md) [29](tickets/29-support-report-and-scatter.md)
- **Contratti**: [40](tickets/40-graph-frame-barrier.md) [41](tickets/41-graph-declaration-contracts.md) [43](tickets/43-explicit-contradictions.md) [46](tickets/46-fog-history.md) [47a](tickets/47a-report-readers-null.md) [47](tickets/47-json-non-finite.md) [48](tickets/48-refusals-are-reported.md) [45a](tickets/45a-local-motion.md)
- **Rimozioni**: [54](tickets/54-decal-dead-layers.md) [55](tickets/55-scene-and-core-dead-code.md) [56](tickets/56-lighting-dead-code.md) [58](tickets/58-history-timeline-and-ring.md) [60](tickets/60-geometry-conditional-work.md) [60a](tickets/60a-overflow-only-textures.md) [60b](tickets/60b-overflow-skip-as-parameter.md) [61](tickets/61-owner-readiness-single-source.md) [62](tickets/62-shader-dependencies-and-watch.md) [65](tickets/65-geometry-residue.md) [65a](tickets/65a-mesh-forward-retirement.md) [73](tickets/73-transparency-coordinator.md) [98](tickets/98-phase-tool-register.md) [53b](tickets/53b-metalfx-denoised-tools.md) [53](tickets/53-relocate-metalfx-denoised.md) [57](tickets/57-volume-unread-state.md) [59](tickets/59-reflection-unread-passes.md) [63](tickets/63-per-pixel-history-identity.md) [56a](tickets/56a-lighting-residue.md)
- **Struttura**: [73a](tickets/73a-transparency-pipeline-selection.md) [75](tickets/75-scenario-catalogue.md) [75b](tickets/75b-transparency-bench-specification.md) [83](tickets/83-lit-transparency-fragments.md) [86](tickets/86-particle-kernels.md) [88](tickets/88-linked-test-oracles.md) [70](tickets/70-graph-key.md) [71](tickets/71-benchmark-recorder.md) [72](tickets/72-self-checks-and-captures.md) [76](tickets/76-option-table.md) [77](tickets/77-options-out-of-core.md) [78](tickets/78-material-record-composition.md) [79](tickets/79-hold-policy-module.md) [81](tickets/81-alpha-coverage-rule.md) [82](tickets/82-lobe-composition.md) [84](tickets/84-denoiser-shared-math.md) [85](tickets/85-renderer-frame-inputs.md) [74](tickets/74-frame-renderer-split.md) [74a](tickets/74a-view-history.md) [85a](tickets/85a-subsurface-module.md). Catene: 71 → 72; 70 e 85 → 74 → 74a; 15 → 76 → 77; 03 → 75 → 75b; 73a → 83; 28 e 28a → 82; 12 → 78 → 79. La scomposizione di `Engine` si ferma a 74a: altre classi spostano campi senza ridurre ciò che si deve sapere.
- **Interfacce ed estensione**: [90](tickets/90-transform-local-matrix.md) [93](tickets/93-extension-and-diagnosis-guide.md) [94](tickets/94-post-stage-contract.md)
- **Misure**: [95a](tickets/95a-sun-chain-when-shadows-are-off.md) [95b](tickets/95b-static-shadow-cache-decision.md) [97](tickets/97-decal-row-filter.md). Se il guadagno non supera il rumore, si registra l'esito e non si cambia il codice.

## Catalogo

[49](tickets/49-numeric-contracts.md) [91](tickets/91-scene-construction-api.md) [90a](tickets/90a-migrate-transform-trs.md) [90b](tickets/90b-remove-transform-trs.md) [92](tickets/92-engine-step.md) [96](tickets/96-vndf-isotropic-experiment.md) [96b](tickets/96b-celestial-radiance-table.md)

90a, 90b e 91 hanno senso solo quando si ridisegna l'API della scena (F39–F41). 92 aspetta un secondo chiamante di `step()`. 96 e 96b aspettano una misura che mostri un collo di bottiglia. 49 è un residuo S4.

### Candidati senza ticket

Opportunità senza un carico che le giustifichi oggi. Restano nei rapporti:

- raggruppamento dei registri del lobo, GTAO in forma chiusa, formati AO, istogramma con esposizione manuale ([L09](review/L09.md));
- raggi duplicati nel payload, TLAS invariata a scena ferma ([L08](review/L08.md));
- barriere già coperte da una precedente ([L04](review/L04.md));
- vettore sparso al posto della mappa ECS, gerarchia modificata a ogni frame ([L03](review/L03.md));
- particelle: rango per SIMD-group, luce fuori campo ([L11](review/L11.md));
- aria davanti alle nuvole a passi adattivi ([L10](review/L10.md)).
- tabelle argomenti, costo delle particelle inattive, configurazione separata per modulo, C ABI dell'host ([L09](review/L09.md), [L11](review/L11.md), [L02](review/L02.md), [L14](review/L14.md)).

## Ordine sui file contesi

Le dipendenze permetterebbero molto lavoro parallelo. I file no: `src/app/engine.cpp` è toccato da 23 ticket su 93 non declinati e il collaudo GPU, uno per volta, serve a 71. Chi scrive in parallelo segue questo ordine. Un ticket fermo su una decisione si salta e si riallinea dopo.

| File | Ordine di integrazione |
|---|---|
| `src/app/engine.cpp` | 32 → 42 → 74e → 19 → 31 → 33 → 43 → 55 → 58 → 60 → 60b → 65a → 75 → 90 → 53 → 70 → 71 → 72 → 76 → 85 → 74 → 74a → 85a |
| `src/app/engine.h` | 32 → 42 → 74e → 33 → 60b → 53 → 70 → 71 → 72 → 74 → 74a |
| `src/renderer/scene_store.cpp` | 13 → 14 → 30 → 48 → 55 → 78 → 79 |
| `src/scene/gltf_loader.cpp` | 11 → 12 → 19 → 55 → 90 → 78 |
| `src/core/launch_options.cpp` | 15 → 43 → 55 → 65a → 75 → 53 → 76 → 77 |
| `src/core/launch_options.h` | 60b → 65a → 53 → 76 → 77 |
| `src/renderer/gpu_types.h` | 24 → 60b → 65a → 24a → 53 → 57 → 59 → 63 → 56a |
| `src/platform/metal/direct_lighting_passes.cpp` | 95 → 24 → 55 → 58 → 60 → 60a → 60b → 61 → 70 → 85 |
| `src/platform/metal/reflection_passes.cpp` | 10 → 25 → 45 → 56 → 61 → 45a → 59 |
| `src/platform/metal/shadow_passes.cpp` | 95 → 45 → 58 → 60 → 60a → 60b → 61 → 95a → 45a |
| `src/platform/metal/visibility_renderer.cpp` | 18 → 60 → 60b → 61 → 85 → 85a |
| `src/platform/metal/pipeline_cache.cpp` | 17 → 53 |
| `shaders/material_shading.h` | 06 → 28 → 54 → 28a → 82 |
| `src/rendergraph/render_graph.h` | 41 → 60a |
| `src/diagnostics/bench_report.h` | 47 → 55 → 60b → 53 |
| `tests/test_visibility_feature_union.cpp` | 10 → 30 → 60b → 73 → 73a → 71 → 85 → 85a |
| `tests/test_blend_gate.cpp` | 60b → 73 → 73a → 71 |
| `cmake/App.cmake` | 60b → 62 → 53 → 72 → 85a |
| `shaders/pipelines.mtl4-json` | 60b → 65a → 53 |

Regole comuni:
- **Schema del report.** Resta 14 per tutto il nucleo: i ticket che lo alzavano sono declinati o nel secondo giro. Se il secondo giro si fa, si alza **una sola volta** per 60b, 53 e 47: lo assegna il coordinatore, d'intesa con F17.
- **`pipelines.mtl4-json`.** Si rigenera con lo strumento a ogni ticket che lo tocca; non si fonde a mano. Vale anche per F17.
- **`CLAUDE.md`.** Chi cambia una regola scritta lì (40, 60b, 65a) la aggiorna nello stesso ticket.

Aree separabili: dati di scena, materiali, volume, particelle e decal, memoria e pipeline, strumenti.

## Rapporto con F17

F17 è ferma a `81d38a9ce6b9` sul proprio ramo ([D01](decisions.md)). Discende da `main`, non tocca `engine.cpp` e in `src/` modifica solo `launch_options` e `bench_report`; il resto sono file nuovi. Alla ripresa, dopo il nucleo:

1. aggiornare `phase/f17` da `main`;
2. rifare la base del suo ticket 01 sulla nuova revisione: quella iniziata il 2026-12-20 si è interrotta durante `f15_check`;
3. rileggere ancore e numeri dei ticket non integrati: 19 dei 96 ticket F17 citano `engine.cpp`;
4. aggiungere `postChain_` all'ordine di distruzione definito da 74e.

Dei 25 ticket del nucleo, 24 hanno tutte le ancore valide su `635f0134`. Il 07 usava una funzione di `tools/f17_baseline.py`, che su `main` non esiste: ora ne scrive una propria. Nel secondo giro e nel catalogo dipendono da file o testo di F17 i ticket 15, 47, 53b, 77 e 94. `tools/phase_plan.py` si esegue dalla copia di `phase/f17`. La catena post va collegata da F17 (07b) prima di 94.

## Decisioni del proprietario

Decise il 2026-12-22: **D01** da `main` con F17 in pausa, **D15** FAIL; rifiutate **D06**, **D07**, **D09** e **D12**. Il nucleo non ha altre decisioni aperte. La tabella elenca quelle che servono solo al secondo giro.

| Decisione | Consiglio | Ticket diretti | A valle | Se si rifiuta |
|---|---|---|---|---|
| D03 | barriera di inizio frame | [40](tickets/40-graph-frame-barrier.md) | — | resta il controllo attuale; L04-01…03 restano latenti |
| D04 | A subito, B dopo | [07a](tickets/07a-dynamic-temporal-reference.md) [45a](tickets/45a-local-motion.md) | [46](tickets/46-fog-history.md) | si ferma a 45 |
| D05 | esperimento a pari costo | [07a](tickets/07a-dynamic-temporal-reference.md) [46](tickets/46-fog-history.md) | [45a](tickets/45a-local-motion.md) | la nebbia resta com'è |
| D08 | rimuovere, se la qualifica HDR non è prevista | [53](tickets/53-relocate-metalfx-denoised.md) [53b](tickets/53b-metalfx-denoised-tools.md) | — | cadono 53 e 53b |
| D10 | A subito, poi C | [60](tickets/60-geometry-conditional-work.md) [60a](tickets/60a-overflow-only-textures.md) [60b](tickets/60b-overflow-skip-as-parameter.md) | [74](tickets/74-frame-renderer-split.md) [74a](tickets/74a-view-history.md) [85](tickets/85-renderer-frame-inputs.md) [85a](tickets/85a-subsurface-module.md) | resta 60 |
| D11 | ritirare dopo verifica dei gate F6 | [65](tickets/65-geometry-residue.md) [65a](tickets/65a-mesh-forward-retirement.md) | [81](tickets/81-alpha-coverage-rule.md) | resta il percorso doppio; 81 si riduce |
| D13 | misurare, poi rimuovere | [95b](tickets/95b-static-shadow-cache-decision.md) | [81](tickets/81-alpha-coverage-rule.md) | resta opzionale |
| D14 | rifiutare solo le contraddizioni esplicite | [43](tickets/43-explicit-contradictions.md) | — | resta il ripiego silenzioso |
| D16 | `null` | [47](tickets/47-json-non-finite.md) | — | cade 47 |
| D17 | dichiararlo non reso | [29](tickets/29-support-report-and-scatter.md) | — | 29 si limita al rapporto |
| D18 | solo la matrice locale | [90](tickets/90-transform-local-matrix.md) | — | cade 90 |
| D22 | immagine identica al posto del testo AIR | [02](tickets/02-source-text-test-support.md) [60b](tickets/60b-overflow-skip-as-parameter.md) [65](tickets/65-geometry-residue.md) [81](tickets/81-alpha-coverage-rule.md) [83](tickets/83-lit-transparency-fragments.md) [86](tickets/86-particle-kernels.md) | [65a](tickets/65a-mesh-forward-retirement.md) [72](tickets/72-self-checks-and-captures.md) [73a](tickets/73a-transparency-pipeline-selection.md) [88](tickets/88-linked-test-oracles.md) [97](tickets/97-decal-row-filter.md) | cadono 60b, 81, 83 e parte di 65 e 86 |
| D23 | esposizione sempre prima della catena | [94](tickets/94-post-stage-contract.md) | — | cade 94 |
| D24 | elenco una volta, poi rimozione | [98](tickets/98-phase-tool-register.md) | [53](tickets/53-relocate-metalfx-denoised.md) [53b](tickets/53b-metalfx-denoised-tools.md) | cade 98; 53b resta senza elenco |
| D25 | estrarre senza cambiare comportamento | [79](tickets/79-hold-policy-module.md) | — | cade 79 |

D02, D19, D20 e D21 toccano un ticket singolo o il catalogo: sono in [decisions.md](decisions.md).

## Ticket da dividere prima di congelarli

Superano 12 file, con deroga motivata: [02a](tickets/02a-one-pfm-module.md) (15), [40](tickets/40-graph-frame-barrier.md) (13), [53](tickets/53-relocate-metalfx-denoised.md) (39), [54](tickets/54-decal-dead-layers.md) (38), [55](tickets/55-scene-and-core-dead-code.md) (18), [56](tickets/56-lighting-dead-code.md) (17), [56a](tickets/56a-lighting-residue.md) (24), [58](tickets/58-history-timeline-and-ring.md) (15), [60b](tickets/60b-overflow-skip-as-parameter.md) (51), [65a](tickets/65a-mesh-forward-retirement.md) (22), [75](tickets/75-scenario-catalogue.md) (13), [77](tickets/77-options-out-of-core.md) (15), [83](tickets/83-lit-transparency-fragments.md) (17), [85](tickets/85-renderer-frame-inputs.md) (13). Per le rimozioni il numero misura quanto il codice è diffuso, non la difficoltà. Per 53 e 60b la divisione va cercata nella lettura a freddo.

## Dal draft all'esecuzione

Il metodo F17 richiede `reviewed`, `cold-read` e `frozen`, ognuno con la propria evidenza. Qui i ticket hanno superato il controllo automatico (ancore, proprietà dei file, test con mutante, gate con controllo) e il [contraddittorio](10-contraddittorio.md). Mancano la lettura a freddo di chi scriverà il codice e le soglie che dipendono dalla base, segnate `open:` nei gate. Prima di [07](tickets/07-refactor-identity-baseline.md) va integrata la CLI di qualità, oggi solo su `codex/engineering-rules`.
