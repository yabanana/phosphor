# Contraddittorio D — Necessità e semplicità del piano

Metodo: ho letto obiettivo, soluzione, rimozioni e metriche dei 122 ticket, poi ho seguito chiamanti e lettori nel sorgente (revisione `81d38a9c`). Nessun processo GPU. Dove un punto è solo dedotto lo dico.

**Giudizio.** I bug P0/P1 sono in gran parte reali. Il piano che li circonda è troppo grande: 122 ticket, 15.341 righe di testo contro 103.174 righe in `src`, 332 test nuovi, 92 ticket che chiedono una finestra GPU, 37 che toccano `engine.cpp`. Per 23 ticket la classificazione scritta nel ticket stesso è solo P3 o S4. Circa 25 ticket portano quasi tutto il valore.

## Obiezioni

### 1. Ticket 60, 60a, 73b e D10: esiste una terza opzione, più semplice, che conserva la garanzia
- **Evidenza.** D10 mette a confronto A (tenere le pipeline gemelle, 889 righe più 1.219 di test) e B (perdere la garanzia di non troncare). Le gemelle esistono per una sola istruzione, che dipende da un valore messo in una costante di pipeline (`forward_overflow_skip.inc:66-69`). Da lì nascono attese, `Hold`, `Ledger`, contatori e verdetto.
- `forward_surface_vs` è usata solo dai tre pass di overflow: `visibility_renderer.cpp:162`, `shadow_passes.cpp:44`, `direct_lighting_passes.cpp:139`. Non serve quindi una copia per proteggere altri percorsi.
- Lo stadio legge già `GPUTemporalParams` allo slot 8, caricato a ogni frame (`visibility_renderer.cpp:226-231`), e la struct ha un campo libero, `pad0` (`temporal_layout.h:16`). `materials` è già nella stessa tabella, comune a vertex e fragment.
- **Correzione (opzione C).** Usare `pad0` come maschera della lista trasparente: 0 significa "nessuno scarto". Bastano un parametro e un'istruzione in `forward_surface.inc` e un'assegnazione host dopo `prepareF16OverflowSkip`. Cadono shader gemello, cache, hold, ledger, attese e contatori. Il controllo `overflow-opaque` diventa maschera 0.
- **Prova.** Ho applicato la modifica a una copia: `forward.metal` e `material_passes_decals.metal` compilano con i flag del progetto. Resta da provare su device l'identità con `--debug-meshlets-corrupt count`. Il testo AIR cambia, quindi serve D22 B, già raccomandata.
- 60 resta utile (non dichiarare i pass quando l'overflow è impossibile). 60a e 73b vanno rivalutati dopo.

### 2. Ticket 56: due affermazioni false, il ticket non compila come scritto
- **Evidenza.** Dice che `AccelerationStructures::geometryBufferRef` non ha chiamanti. Ne ha due: `direct_lighting_passes.cpp:372` e `reference_snapshot.cpp:55`. Il primo dichiara la lettura della geometria in "World emissive lights". Se lo si toglie per far compilare, sparisce una dipendenza del grafo e nessun test CPU lo segnala.
- Cancella `radiance_cache.h`, ma `gi_passes.cpp:7` lo include e non è in `owns`.
- **Correzione.** Togliere `geometryBufferRef` dalle rimozioni e aggiungere `gi_passes.cpp` a `owns`. Gli altri tre metodi non hanno chiamanti.

### 3. Ticket 70: tipi e stati nuovi dove basta il compilatore
- **Evidenza.** Introduce un enum di 18 moduli, un array, `kUnset`, `set()`, `complete()`, un'uscita a run-time e due test. Scarta gli inizializzatori designati perché "un campo dimenticato prende il default in silenzio". Il ticket 77a usa proprio quelli, senza default e con `-Werror=missing-designated-field-initializers`.
- **Prova.** Sonda con il clang installato: campo mancante, errore di compilazione; elenco completo, compila; `Key last{}` resta valido.
- **Correzione.** `GraphKey` con campi nominati senza default e il flag su quel file. La garanzia arriva prima e non aggiunge stati. Tenere solo la rimozione dei sei campi costanti e la versione della guida ai lobi.

### 4. Ordine 40 → 50 invertito
- **Evidenza.** 50 è bloccato da 40. Ma 40 aggiorna i casi `Minimal` di `test_barrier_plan.cpp` e un'asserzione del modello di costo che 50 cancella subito dopo. I rami `minimal` di `barrier_plan.cpp` stanno nei blocchi che 40 riscrive.
- **Correzione.** 50 prima di 40. Il bug L04-01 è latente: il ticket non mostra un grafo del prodotto che lo violi. 40 può attendere lo spike su device.
- Stesso difetto in **47a**: corregge `tools/scenario_table.py`, che 50 elimina. Togliere quella metà.

### 5. Ticket 77a e 92a: il primo non serve, il secondo non è refactoring
- **Evidenza 77a.** 25 file e 132 membri dichiarati e assegnati una volta in più. Il ticket scrive che non fare nulla "is a valid choice".
- **Evidenza 92a.** Libreria condivisa, ABI C e otto funzioni esportate: una funzione nuova, che la roadmap colloca in F39–F41. Il default di D19 è di non farla.
- **Correzione.** Eliminare 77a, spostare 92a alla sua fase. Di 92 tenere solo `step()`, senza dipendenza da 77a.

### 6. Ticket 10 (S1): bug reale, soluzione sovradimensionata e test che non lo vede
- **Evidenza.** Il flag `GI_BACK` è deciso in `add()` (`reflection_passes.cpp:384-387`), che gira solo quando il grafo viene dichiarato. Il motore legge già `backAvailable()` a ogni frame (`engine.cpp:2090`).
- Il ticket aggiunge un header, una struct di 11 condizioni e una tabella di 2^11 casi. Il difetto però è **dove** si decide: con la funzione pura chiamata ancora in `add()` la tabella resta verde.
- **Correzione.** Decidere in `prepare` con `backAvailable()` e `lobeKernels`, e togliere la seconda decisione. La prova valida è il caso a grafo in cache di 07.

### 7. Catena 72 · 73 · 73c · 74 · 74a–d: spostare non semplifica
- **Evidenza.** È la catena più lunga e dichiara complessità totale attesa invariata. Il guadagno di sicurezza sta nel passo 1 di 74d: un solo ordine di distruzione al posto dei 40 reset di `engine.cpp:558-621`. Il ticket dice "Step 1 is useful alone".
- **Correzione.** Staccare quel passo e farlo subito. Fermarsi a 74 e 74a finché un chiamante reale non chiede altro.

### 8. Ticket 45: la matrice cause × segnali ha righe uguali
- **Evidenza.** Sette cause per cinque segnali, ma scena, struttura, materiale e pipeline danno la stessa riga. Le cause distinguibili sono quattro. Un flag rende inoltre `Soft` uguale a `Hard` finché D04 è aperta.
- **Correzione.** Quattro cause, nessun flag. Il nucleo è prezioso: oggi un oggetto in moto azzera tutto. **07a** serve solo al passo 3 e a 46: rinviarlo a D04 e D05 decise.

### 9. Test permanenti dell'assenza
- **Evidenza.** Circa 13 test verificano che codice cancellato resti cancellato: `rf.50.removed_options`, `rf.51.option_is_refused`, `rf.52.options_are_refused`, `rf.53.fixture-options-are-unknown`, `rf.54.no-key-in-result`, `rf.58.history.no_timeline`, `rf.65a.spike-options-unknown` e altri.
- **Correzione.** Una ricerca `rg` in "Done when". Nessun test da mantenere.

### 10. Ticket 02, 03, 04: strumenti con più conoscenza del necessario
- **04.** Dump scritto a mano di 323 membri, tabella attesa di hash FNV e 654.937 coppie. L'hash dice quale riga di comando cambia, non quale campo, e ogni ticket sulle opzioni deve aggiornarlo. Basta confrontare i dump di base e candidato sulla stessa macchina, come fa 03. Usarlo durante 15, 43 e 76, poi eliminarlo.
- **03.** Tabella JSON e dump esadecimale: due meccanismi per una parità. Basta il dump.
- **02.** L'enum `Reason` obbligatorio non cambia alcun esito. Tenere solo il lettore condiviso.

### 11. Ticket 32: uno stato nuovo per un fatto che è un bit per vista
- **Evidenza.** 14 file, un metodo virtuale, una sentinella e un campo in `HiZHistory`. Metà del problema, il drawable perso, sparisce con 44, che però viene dopo.
- **Correzione.** Una maschera di viste in `Engine`: tutte a 1 al taglio, azzerata per vista alla consegna. Dedotto, non prototipato. Conservare la rimozione dei tre campi `mutable`.

### 12. Ticket 75a, 48, 48a, 64, 64a, 84a: tipi nuovi senza esito nuovo
- **75a.** Interfaccia `BenchProbe`, accessore e due struct in 17 file per evitare circa sette chiamate virtuali vuote. Bastano due virtuali con default vuoto in `TestBench`, oppure nulla.
- **48.** `WarnOnce<N>` con tre verdetti. I tre avvisi mancanti sono utili, il template no: il secondo utente può essere un contatore e una riga di log.
- **64a.** 31 file; il ticket ammette che le righe possono non calare. I controlli negativi girerebbero su pipeline diverse da quelle del prodotto, quindi proverebbero meno. Eliminare.
- **64, 48a.** `PublishDelay` e `StoreFaults` rinominano campi in classi. **84a** unisce con una sentinella due copie oggi concordi. Rinviare.

### 13. Ticket 90a, 90b, 91: 628 punti in 56 file per un guadagno già ottenuto
- **Evidenza.** Dopo 90 la matrice è l'unico dato letto dal motore. Restano 40 byte per componente e l'eleganza dell'API. Il default di D18 è A.
- **Correzione.** Solo 90. Gli altri alla fase che ridisegna l'API della scena.

### 14. R6: ottimizzazioni senza collo di bottiglia
- **Evidenza.** 96, 96a e 96b aggiungono una tabella da 393 KB per circa 0,3 ms di CPU, con guadagno nel motore non misurato. 95c è "counted, not timed". Il progetto chiede prima un collo di bottiglia dimostrato.
- **Correzione.** 95b, 95c, 96, 96a, 96b, 97, 97a diventano voci del catalogo, non ticket.

### 15. Ticket 63: risparmio contato due volte
- **Evidenza.** I 265.420.800 byte valgono con otto buffer. 95 ne lascia due per vista usata, quindi circa 66 MB.
- **Correzione.** 95 prima, poi dichiarare il guadagno residuo.

### 16. Ticket da fondere o togliere
- 53, 53a, 53b, 53c, 53d: una sola rimozione, un ticket con cinque commit. 54 e 54a: uno.
- 28 e 28a riscrivono testo shader che 82 riscrive ancora. 22 aggiunge una terza copia della regola che 81 elimina: fare 81 insieme a 22.
- 58: prova per enumerazione di una riga senza effetto. Basta l'argomento: `frameEnds_` parte da 0. 41 passo 2: un lint per un caso che nessun grafo del motore presenta. 49, 80, 98: rinviare.

## Ticket di maggior valore (25)

1. **Prove:** 01, 07, 42.
2. **Memoria e caricamento:** 11, 12, 13, 14, 16.
3. **Immagine:** 10 (ridotto), 18, 21, 23, 24, 25, 26, 27, 28 con l'harness 06 ridotto al necessario.
4. **Frame e storie:** 44 e 44a insieme, 45 passi 1-2, 74d passo 1.
5. **Rimozioni e memoria GPU:** 50 (prima di 40), 51, 52, 95.

Subito dopo: opzione C dell'obiezione 1, 33, 59, 60.

## Complessità non vista

- **PFM.** 19 definizioni di `read_pfm` e 16 di `write_pfm` in `tools`, con semantica diversa: `f12_reference` e `f10_quality` moltiplicano per |scale|, `f15_gi_glass_shadow_check` e `f15_coat_only_check` lo ignorano, `f16_particles_reference` e `f16_decal_check` accettano solo -1. Lo stesso file può dare numeri diversi. Un solo modulo vale più di molti ticket P3.
- **Riga di lancio di base** ripetuta in circa 40 strumenti Python e in molti JSON di batteria. `--geometry-path mesh` è ridondante con il percorso visibility (`launch_options.cpp:1421`). 43, 65a e 76 pagano questa copia.
- **FNV-1a** scritto a mano in almeno otto file, con due basi diverse: `1469598103934665603` (troncata, in `engine.cpp:1983`, `shadow_passes.cpp:372`, `acceleration_structures.cpp:696`, `local_light_scene.cpp:38,47`, `optimizer.cpp:189`) e `14695981039346656037`. Non è un bug, è conoscenza duplicata.
- **Righe oltre 400 caratteri** nei file dei pass: 19 in `direct_lighting_passes.cpp`, 16 in `gi_passes.cpp`, 16 in `atmosphere_passes.cpp`. Nascondono chiamate (vedi obiezione 2) e moltiplicano i conflitti. Formattarle prima dei ticket paralleli costa poco.

## Che cosa ha retto

- **50.** `PassCost` è letto solo dall'ottimizzatore; il motore sceglie le politiche solo dietro opzioni. D12 B è giustificata.
- **51.** Tutti gli utenti dell'opzione sono elencati: riga 4 della batteria F16, `hot_reload_check.sh`, il commento di `hitch_check`, il test del parser.
- **54.** Senza la variabile diagnostica la chiave è 0 e `x ^ 0 = x`. Lettori elencati.
- **54a.** `decalSiteUnsupportedReason` restituisce sempre `nullptr`; `poolRef`, `stateRef`, `orderRef` e `countersRef` non hanno chiamanti esterni.
- **57.** `fresh` delle nuvole è solo scritto; `previousViewID` è sempre uguale a `viewID`; report e controllo leggono quattro contatori su otto.
- **58.** La rimozione è corretta: nessun lettore di prodotto in `HistoryRegistry`.
- **63.** I tag per pixel sono letti solo da `shadowHistoryMatches`; `viewID` e `lightID` restano nei parametri per i semi.
- **65a.** L'elenco degli usi del percorso forward a mesh è completo. RF65a-2 usa però il percorso indicizzato come oracolo: non eliminarlo.
- **D06 B** regge, con 44 e 44a nello stesso rilascio.
- **Non verificato a fondo:** i lettori di 53a–d, 56a e 61. Nessuna obiezione non equivale a conferma.
