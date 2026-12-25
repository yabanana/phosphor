# Punti aperti

Che cosa resta dopo l'unione dei ticket 40a, 60b, 79, 83 e 91. Un punto chiuso si cancella da qui: la storia è in Git. L'analisi completa da cui viene l'elenco è nella revisione 757cf1af (`findings.md`, `retired-checks.md`, `missed-thresholds.md`).

## Rilievi

167 id in `../03-problemi.md`: 122 con il codice integrato, 22 aperti, 6 declinati, 17 senza intervento.

| Aperti | Ticket |
|---|---|
| L08-01, L09-04 | 45a |
| L03-12 | 79: `gpu_scene_buffers.cpp:131` e `:164` costruiscono due volte lo stesso descrittore ICB |
| L10-02 | 46 |
| L06-07, L06-08, L06-11 | 65, 65a |
| L01-08, L01-11, L01-13 | 74, 74a |
| L12-04, L12-06 | 75b |
| L08-13 | 81 |
| L10-12 | 83: restano il parametro ignorato di `transparentListRuns`, i campi `pendingRasterVolumeInstances` e `heldFeatureUnion`, che nessuno legge dai fatti, e `lightLimit`, che nessuno shader usa |
| L06-09 | 85, 85a |
| L14-08, L14-10 | 93 |
| L06-10, L09-07, L14-09 | 94 |
| L10-04 | 96b |
| L12-10 | 98: `tests/CMakeLists.txt` non registra `tools/test_f15_encoding_check.py` e `tools/test_f15_chess_subsurface_reference.py` |

- **Declinati:** L01-04 (D06), L04-05, L04-06 e L04-10 (D12), L05-04 (D07), L05-07 (D09).
- **Senza intervento:** L03-09, L05-08, L05-09, L05-12, L08-10, L09-09, L10-07, L10-09, L10-13, L10-15, L11-03, L11-10, L12-05, L13-05, L13-07, L13-08, L14-12. Il motivo è in `../review/`; manca la conferma del proprietario.

Le revisioni di recupero hanno aggiunto altri ticket: [follow-ups.md](follow-ups.md).

## Decisioni del proprietario

- **28-RT.** Con il ray tracing il massimo per pixel della fornace è 1,10 contro una soglia di 1,005, su 8.046 pixel. `tools/f15_check.py` misura già la media per sfera per il trasporto stocastico: lì il risultato è 0,953–1,0008, gli shader vecchi danno 1,1557. Proposta: usare quella regola.
- **24a.** La soglia sull'RMSE grezzo boccia anche due build identiche, circa 14 frame su 199, e il riferimento non è convergente. Proposta, da fissare prima di misurare: 12 semi per build, RMSE medio nei frame 1–16, 17–32 e 33–199, test di permutazione a una coda con livello totale 1%, riferimento convergente a 0,02. Va accettato o rifiutato anche il rumore in più atteso nei frame 17–32, fino al 6,55%.
- **Riferimenti deboli:** 21 (un campione per pixel) e 23 (64 campioni).

## Difetti noti senza ticket

- **`hizViewParams_`** (`mesh_renderer.cpp`) è un solo buffer riscritto a ogni frame mentre la GPU può leggerlo. Solo con `--debug-view hiz`.
- **Scritture non controllate alla chiusura del file:** `offline_reference.cpp`, `fog_export_files.h`, `linear_capture.cpp`, `direct_lighting_passes.cpp`.
- **`--debug-opaque-depth`** senza controlli non fallisce e `--debug-post-curves` non è fra gli autocontrolli richiesti.
- **Pochi fotogrammi diversi, molto di rado.** Nel banco 5 con due viste, reset e ridimensionamenti (`--bench 5 --temporal-views 2 --temporal-script --history-reset-every 60 --resize-every 90`, riflessi tracciati e archivio delle pipeline) la vista 0 ha dato due volte immagini diverse da quelle della versione precedente, fino al reset successivo: su b83dd355 i fotogrammi 154 e 168, su 965697d1 con i buffer nuovi riempiti di parole scelte il 98 e il 112. Le immagini non sono state conservate. Poi 196 ripetizioni senza differenze: 33 su b83dd355, 60 sulla versione precedente, 60 su 965697d1, 43 da 600 fotogrammi su una build che registra anche i campioni dei riflessi a gruppi di 32 pixel. Causa ignota. L'impronta somiglia al difetto di `.scratch/f15/issues/21-permutation-generator.md`, lasciato aperto il 2026-11-16; che sia lo stesso è un'ipotesi. Il proprietario ha accettato di integrare `wave15` con il difetto aperto il 2026-12-25. Per cercarlo ancora: ripetere la scena confrontando le immagini, e conservarle alla prima differenza.
- **Catena d'identità:** l'anello f67c7efe (`run-batch2a`) viene da un albero modificato, e il contenuto della modifica non è registrato. `tools/refactor_identity.py run` ora rifiuta un albero modificato.

## Controlli da rimettere

1. **Ogni `.metal` è compilato o incluso.** `tools/quality/metal.py` non lo verifica più, e tace se non riconosce nessuna radice del watcher. L'import `fnmatchcase` è inutile.
2. **Chi scrive e chi legge la cache di radianza seguono una sola regola.** Il test `rf.56` copre i flag di chi legge, non la condizione di `gi_passes.cpp`.
3. **Tabella dei moduli in `shader_reloader.cpp`:** un `#include` dentro l'inizializzatore impedisce alla CLI di leggere il file per intero.
4. **Collegamento fra epoca e storie in `engine.cpp`:** coperto solo cercando stringhe nel sorgente.
5. **Energia di ReSTIR DI sul dispositivo:** persa con `tools/f11_energy_check.py` (D24).
6. **Misura parziale dei pass:** compare nel log e non nel report JSON.
7. **Corruzione `--debug-lighting 8 --debug-lighting-corrupt bias`:** esce con 0, quindi non prova nulla.

## Invarianti

107 in `../06-invarianti.md`: 77 hanno codice o test che li sostiene, 7 sono falsi, 23 non sono dimostrati.

**Falsi, in tutto o come formulati**

- **L01-I5:** sole, DI, GI, nubi e nebbia aggiornano il registro durante la codifica, prima dell'invio.
- **L01-I6:** nei frame di cattura le pipeline nuove diventano visibili dopo la chiave del grafo. Due moduli compensano, gli altri non sono verificati.
- **L02-I5, L02-I6:** i due difetti sugli autocontrolli e sulle scritture elencati sopra.
- **L04-I6:** il pass «Hi-Z view» può non disegnare nulla.
- **L11-I9:** a 100 km dall'origine si perdono 86 tile su 105.232.
- **L13-I7:** il limite di `cullScaleBound` vale 0 sotto 2⁻⁷⁴ e infinito a 2⁶⁴.

**Non dimostrati**

- **Solo lettura del codice:** L01-I1, L01-I2, L05-I4, L09-I5, L12-I3, L14-I3.
- **Solo campioni o misure:** L03-I1, L03-I8, L05-I10 (da ripetere a ogni MetalFX), L06-I5, L06-I6, L07-I6, L11-I8.
- **Prova da rieseguire perché il codice è cambiato:** L07-I3, L07-I5, L10-I3, L10-I4, L11-I1, L11-I2, L11-I3.
- **Fuori dai modelli:** L03-I4 (capacità della coda), L08-I7, L13-I9 (casi della CLI).
- **Senza id:** l'algebra completa di ReSTIR, la matematica veloce in MSL, la semantica delle barriere di coda fuori da M5 e macOS 27.3. Su questa macchina una barriera di coda con `ResourceAlias` può non aspettare se il suo encoder finisce con una marca temporale precisa (`bench/barrier_spike`, casi `commits_precise_barrier_*`); l'esecutore la evita con due barriere separate.

## Correzioni ai registri

- **wave14, criterio `wave14.images`:** il registro riporta 6 come risultato del controllo negativo. Il numero è stato scritto prima dell'esecuzione: il controllo ne dà 22 (immagini e grafi della revisione più vecchia che cambiano). Il risultato della candidata, 0, è misurato.
- **wave14, testimone:** nomina `--debug-pipeline-fallback`. L'opzione che esercita la regola è `--debug-flexible-pipelines`, provata dopo con 60 frame disegnati da un ripiego e la stessa immagine.
