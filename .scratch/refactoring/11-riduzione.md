# Programma di riduzione del codice

Richiesta del proprietario (2026-12-22): programmare la semplificazione e arrivare a circa un quarto delle righe. Lo stesso giorno ha chiesto un refactoring profondo ([standard](12-standard.md)) e autorizzato il primo passo: i ticket 01, 04, 05, 06 e 07 sul ramo `refactor/general`, con commit locali e GPU solo per 07. Il resto aspetta la sua conferma.

## Dove stanno le righe

`main` a `635f0134`, senza righe vuote e commenti: `python3 -I proofs/count_code.py <albero>`.

| Area | Righe | Quota |
|---|---:|---:|
| Strumenti (`tools/`), di cui 111.660 di F15 e F16 | 129.868 | 35% |
| Motore: `src/` e `shaders/` | 94.421 | 26% |
| Test (`tests/`) | 89.595 | 24% |
| Banchi ed esperimenti (`bench/`) | 35.840 | 10% |
| `legacy/` | 12.488 | 3% |
| Altro (schede F16, CMake) | 7.716 | 2% |
| **Totale** | **369.928** | |

Il motore comprende 10.709 righe di scene di prova e circa 9.000 di tabelle numeriche generate, 8.262 delle quali in `aniso_table.h`.

## Un quarto è raggiungibile?

**No, senza togliere funzioni.** Un quarto del totale è circa 92.500 righe: meno del solo motore, cioè un repository senza test né strumenti. Un quarto del motore è circa 23.600 righe: vorrebbe dire rinunciare a gran parte di ciò che rende.

**La metà del totale è un obiettivo da verificare.** Dipende quasi tutto da strumenti e test, non dal motore.

| Voce | Oggi | Dopo | Evidenza |
|---|---:|---:|---|
| `legacy/` | 12.488 | 0 | contato; lo storico resta in Git |
| Esperimenti di fasi chiuse in `bench/` | 24.048 | 0 | contato; resta `bench/soc` (11.792) |
| Tabella anisotropa fuori dal sorgente | 8.262 | 0 | contato; è spostamento, non semplificazione |
| Codice del motore già individuato | circa 3.100 | 0 | contato nei ticket |
| Strumenti F15 e F16 | 111.660 | 30.000 | **obiettivo mio, non dimostrato** |
| Test | 89.595 | 50.000 | **obiettivo mio, non dimostrato** |

Le prime quattro voci portano il totale a circa 322.000. Con le ultime due si arriva a circa 200.000, poco più della metà. Il resto dei ticket di struttura riduce copie e complessità, ma le righe tolte non sono state contate.

## Sequenza

1. **Pulizia**, dopo [01](tickets/01-ci-test-visibility.md) e [07](tickets/07-refactor-identity-baseline.md): `legacy/`, esperimenti chiusi, script non raggiunti ([98](tickets/98-phase-tool-register.md)). Richiede D24 e D26. Prima si controllano i riferimenti: 16 ticket F17 citano `bench/`, e gli eseguibili sono elencati in `CMakeLists.txt` e `cmake/App.cmake`.
2. **Nucleo**: gli altri 23 ticket di [08-piano.md](08-piano.md).
3. **Semplificazione del motore**: 39 ticket.
   - Rimozioni: [54](tickets/54-decal-dead-layers.md) [55](tickets/55-scene-and-core-dead-code.md) [56](tickets/56-lighting-dead-code.md) [58](tickets/58-history-timeline-and-ring.md) [60](tickets/60-geometry-conditional-work.md) [60a](tickets/60a-overflow-only-textures.md) [60b](tickets/60b-overflow-skip-as-parameter.md) [61](tickets/61-owner-readiness-single-source.md) [62](tickets/62-shader-dependencies-and-watch.md) [65](tickets/65-geometry-residue.md) [65a](tickets/65a-mesh-forward-retirement.md) [73](tickets/73-transparency-coordinator.md) [98](tickets/98-phase-tool-register.md) [53b](tickets/53b-metalfx-denoised-tools.md) [53](tickets/53-relocate-metalfx-denoised.md) [57](tickets/57-volume-unread-state.md) [59](tickets/59-reflection-unread-passes.md) [63](tickets/63-per-pixel-history-identity.md) [56a](tickets/56a-lighting-residue.md)
   - Struttura: [73a](tickets/73a-transparency-pipeline-selection.md) [75](tickets/75-scenario-catalogue.md) [75b](tickets/75b-transparency-bench-specification.md) [83](tickets/83-lit-transparency-fragments.md) [86](tickets/86-particle-kernels.md) [88](tickets/88-linked-test-oracles.md) [70](tickets/70-graph-key.md) [71](tickets/71-benchmark-recorder.md) [72](tickets/72-self-checks-and-captures.md) [76](tickets/76-option-table.md) [77](tickets/77-options-out-of-core.md) [78](tickets/78-material-record-composition.md) [79](tickets/79-hold-policy-module.md) [81](tickets/81-alpha-coverage-rule.md) [82](tickets/82-lobe-composition.md) [84](tickets/84-denoiser-shared-math.md) [85](tickets/85-renderer-frame-inputs.md) [74](tickets/74-frame-renderer-split.md) [74a](tickets/74a-view-history.md) [85a](tickets/85a-subsurface-module.md)
   - Prerequisiti dal resto del secondo giro: [02](tickets/02-source-text-test-support.md) [03](tickets/03-scenario-contract-freeze.md) [15](tickets/15-option-implications.md) [22](tickets/22-receiver-own-uv-transform.md) [24a](tickets/24a-gi-reservoir-age.md) [28a](tickets/28a-layer-uv-rotation.md) [30](tickets/30-ecs-contracts.md) [33](tickets/33-requested-outputs-exist.md) [34](tickets/34-memory-and-pipeline-guards.md) [95b](tickets/95b-static-shadow-cache-decision.md)
   - [74](tickets/74-frame-renderer-split.md) va riscritto, perché presuppone il ticket declinato 44.
4. **API**: [90](tickets/90-transform-local-matrix.md) [90a](tickets/90a-migrate-transform-trs.md) [90b](tickets/90b-remove-transform-trs.md) [91](tickets/91-scene-construction-api.md) [92](tickets/92-engine-step.md) [93](tickets/93-extension-and-diagnosis-guide.md), promossi dal catalogo e dal secondo giro.
5. **Passata per modulo** secondo lo [standard](12-standard.md).
6. **Prova pilota su strumenti e test**: una sola famiglia, le decal di F16. Si sostituiscono copie di lettori, confronti e lanci con moduli comuni e casi in tabella. Si accetta solo se ogni mutante scoperto prima resta scoperto dopo. Il rapporto fra righe prima e dopo sostituisce i due obiettivi non dimostrati.
7. **Consolidamento** del resto di strumenti e test, se la prova pilota regge (D27).
8. **Ripresa di F17** sulla nuova base.

La pulizia di `legacy/` ed esperimenti e i passi 5, 6 e 7 non hanno ancora ticket: si scrivono dopo D26 e D27.

## Regole

- Una riga conta come tolta solo se la conoscenza sparisce: niente macro, righe più lunghe o codice spostato altrove.
- Non si cancella una prova perché è lunga. Si cancella se un'altra scopre lo stesso difetto.
- Ogni passo registra il conteggio con lo stesso strumento.

## Decisioni necessarie

Per la pulizia D24 e D26. Per il motore D08, D10, D11, D13, D22, D25 e, per la tabella, D28. Per strumenti e test D27. D26, D27 e D28 sono qui sotto e passano in [decisions.md](decisions.md) quando se ne scrivono i ticket; le altre sono già lì. Ottimizzatore del grafo, MetalFX isolated e codifica divisa (2.445 righe) restano, salvo ripensamento del proprietario.

### D26 — Codice storico fuori dall'albero

- **Contesto.** `legacy/` (12.488 righe) è solo riferimento. Gli esperimenti di fasi chiuse in `bench/` sono 24.048 righe, compilate con il progetto.
- **Opzioni.** A: tenerli. B: toglierli e annotare nei documenti l'ultima revisione che li contiene.
- **Raccomandazione.** **B**, tenendo `bench/soc`. Prima si controlla ogni riferimento, compresi i ticket F17.
- **Default.** Restano.
- **Esito (2026-12-22).** **B.** Oltre a `bench/soc` restano S4 di `f9_spike`, il riproduttore di `f8_spike` e, fino al ticket 40, `barrier_spike` ([prep/pulizia.md](prep/pulizia.md)).

### D27 — Consolidare strumenti e test

- **Contesto.** Strumenti F15 e F16 e test sono 201.255 righe su 369.928 (tabella sopra).
- **Opzioni.** A: ritirare solo gli script non raggiunti. B: prova pilota su una famiglia, poi il resto se i mutanti restano scoperti.
- **Raccomandazione.** **B.** È l'unica strada verso la metà del totale.
- **Default.** Si applica A, se D24 lo consente.

### D28 — Tabella anisotropa

- **Contesto.** `aniso_table.h` contiene 8.262 righe di numeri generati da `tools/aniso_table.py`.
- **Opzioni.** A: tenerla. B: file binario caricato all'avvio. C: generarla durante la compilazione.
- **Raccomandazione.** **B**, a byte uguali. Non semplifica il codice, toglie rumore.
- **Default.** Resta com'è.
