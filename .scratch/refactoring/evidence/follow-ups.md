# Ticket nati dalle revisioni di recupero

Due revisori, comportamento e progetto, hanno riletto la revisione finale di 68 ticket già integrati. 47 hanno due approvazioni. Nessun rilievo è bloccante; quelli importanti sono 30 e stanno qui. Una riga si cancella quando il suo ticket è accettato.

| Ticket | Da | Regola da garantire | Caso che la smentisce |
|---|---|---|---|
| identity-provenance | 07 | `refactor_identity.py freeze` prende il commit da `run.json` | si congela una cattura fatta con un albero modificato o con un'altra build |
| gltf-index-range | 12 | un indice di mesh o di materiale fuori intervallo dà un errore con testo e non lascia entità | un documento per ogni indice: oggi `std::out_of_range` esce dal lettore senza testo |
| requested-output | 33 | ogni file richiesto è scritto per intero, oppure il processo fallisce | con un limite di 4096 byte un file di 4622 risulta riuscito |
| probe-escape | 23 | un probe dentro un muro chiuso accanto a una fessura sotto 0,1 m diventa attivo (`probe_grid.cpp:165`, `ddgi.metal:75`) | l'immagine cambia: il caso va dichiarato |
| thin-sun-rule | 28 | una sola regola del sole per i materiali sottili (`reflections.metal:408`) | con `--rt off --reflections ssr` la trasmissione è contata due volte quando N·V ≤ 0 |
| view-reset | 25, 45, 58, 59 | un solo meccanismo fa arrivare un evento a ogni vista | un evento con due viste: una conserva la storia vecchia |
| sun-history-rule | 21 | kernel e test chiamano la stessa funzione di accumulo del sole | si cambia il kernel e i test, che ne hanno una copia, restano verdi |
| cull-tolerance | 20 | la tolleranza di 1e-3 px vale solo per `FarCamera` | un errore sotto la tolleranza passa in tutte le altre posizioni |
| camera-far | 55 | il costruttore di `Camera` non prende un piano lontano che poi ignora | il chiamante lo cambia e non succede nulla |
| hierarchy-refusals | 48 | un errore di gerarchia è sempre segnalato | prima un avviso innocuo su un materiale, poi un genitore che non è un'istanza: oggi silenzio |
| denoise-endpoint | 84 | una sola funzione decide il recettore liscio, nel kernel e nel gemello C++ | rugosità 0,2 marcata `Smooth`: il gemello accetta, il kernel rifiuta |
| option-table-bounds | 75, 76 | un controllo generato lega campo e limiti di ogni riga | si scambiano i campi di due righe e i test restano verdi |
| hazard-oracle | 05 | una barriera su uno stadio geometrico trattiene il lavoro Fragment solo nei pass che hanno quello stadio | un compute scrive H e P, un pass mesh legge P, un pass a schermo intero legge H senza barriera: oggi 0 conflitti |
| oit-additive | 02 | il segno di overflow non dipende dalla trasmittanza della riga | quinta riga additiva con t = 1: il mutante `carry.t != 1` deve fallire |
| reference-tests | 01 | una sola regola decide se numpy e Mitsuba ci sono | 16 casi saltati con uscita 0 anche se `PHOSPHOR_REQUIRE_REFERENCE_TESTS=ON` |
| option-diff-tool | 04, 76, 77 | nessuno strumento resta senza uso | 1640 righe in `../proofs/launch-options-*`, che non compilano più |
| visibility-desc | 61 | proprietario e controllo di disponibilità usano gli stessi descrittori | si modifica una sola copia: due storie finiscono su kernel diversi |
| engine-order | 74e | una sola asserzione fissa l'ordine di distruzione in `Engine` | un membro spostato prima di `context_` deve impedire la compilazione |
| rt-scene-queries | 56 | `rt_scene.h` offre solo ciò che il prodotto usa | `frameSlots()` non ha chiamanti |
| renderer-doc | 53 | `docs/RENDERER.md` non nomina il denoiser MetalFX rimosso | riga 18 |

I 197 rilievi minori vanno alla corsia che possiede il file, se rendono il risultato più piccolo o più chiaro.
