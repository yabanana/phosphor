# Controlli rimossi, indeboliti o ristretti fra 5b44594e e refactor/int

Base `5b44594e`, testa `8f0f3872` (albero pulito anche alla fine). Nessuna build, nessun processo GPU.

## Esito

- **Una garanzia persa ha già lasciato passare un difetto.** Il ticket 56 ha cancellato il testimone CPU della direzione nella chiave della radiance cache; il 56a ha poi tolto la direzione e nessun test CPU se n'è accorto. L'ha trovato la prova GPU RF56A-2.
- **Il controllore Metal vede ancora i binding sbagliati del composite, ma non un `.metal` escluso dalla build.** Prima lo vedeva.
- **Il ritiro di `timeline` è corretto** per una coda ordinata. L'ordine GPU ora è affidato al grafo, che ha violazioni note finché il ticket 40 non è integrato.
- **Il recupero del parser** nasce da direttive dentro un inizializzatore. È C++ legale e basta spostare la tabella.
- **RF56-1 non discrimina.** Sotto ci sono la storia esatta che fallisce e un caso CPU.

## Che cosa ho eseguito

| Prova | Risultato |
|---|---|
| `./phosphor quality review --base 5b44594e --head HEAD --json` | exit 2, `incomplete` per il parser di `shader_reloader.cpp`; caso di prova rimosso: `timeline`; formale `pass` con 3 casi (`lifetime`, `ranges`, `denoise`) |
| Test della CLI: metal 7, proofs 10, automata 7, tickets 18, architecture 4 | tutti verdi |
| `phosphor_tests` già compilato in `rf-batch2`, filtro sui casi sostitutivi | 153 casi, 28.745 asserzioni, verdi |
| Mutanti del controllore su copie in memoria | tabella al punto 2 |
| Parser della CLI su 5 riscritture del reloader | punto 4 |

- **Provenienza del binario:** dal reflog risulta costruito da `634ab865`. `git diff 634ab865 8f0f3872 -- src shaders tests cmake CMakeLists.txt` è vuoto. I test che leggono i sorgenti hanno però letto l'albero attuale di `rf-batch2`, che è a `290ba094`.
- **Conteggio dei nomi** `TEST_CASE`/`SUBCASE` in `tests/*.cpp`: 2.462 prima, 2.615 dopo; 92 spariti o rinominati, 245 nuovi.
- **Fonte esterna al repository:** per RF56-1 ho letto, senza eseguirli, `g56b.sh` ed `ev/56.json` nella cartella `coord-only` del coordinatore.

## Rilievi in ordine di rischio

### 1. Radiance cache: garanzia persa, difetto già passato

- **Proprietà:** una voce si riusa solo con la stessa chiave (cella, normale, direzione uscente), entro l'età massima; lo sfratto è limitato.
- **Dominio:** `--gi cache`, `--gi restir` e le riflessioni che leggono la cache.
- **Testimone che il vecchio test rifiutava:** `5b44594e:tests/test_gi.cpp:165`, `lookup(direction+1)` deve fallire, con il commento «directional key is not optional». Riga 170: età 3 con massimo 2 deve fallire.
- **Che cosa è successo:** `0ce8ce4c` (ticket 56) cancella il test perché provava un gemello CPU non usato dal prodotto. Il 56a toglie poi `directionBin`.
- **Effetto misurato**, dall'esito nel ticket 56a a `290ba094`:

| Errore | Con la direzione | Senza |
|---|---:|---:|
| `--gi cache`, Cornell (RMSE) | 1,434 | 4,299 |
| `--gi cache`, thin-walls (RMSE) | 1,674 | 4,468 |
| `--gi restir`, Cornell (blocchi 8x8) | 0,167 | 0,300 |

- **Stato:** la correzione `290ba094` è su `refactor/fix-56a` e non è in `8f0f3872`. Non aggiunge test CPU, quindi la stessa rimozione passerebbe di nuovo.
- **Controllore GPU:** `shaders/gi_checks.metal` è stato cambiato insieme alla chiave. Alle righe 175-176 dichiara di non poter provare età ed epoca di una lettura.
- **Normale:** secondo lo stesso esito, togliere anche `normalBin` non ha cambiato nulla di misurabile. Anche quella parte della chiave non ha una prova che discrimini.
- **Conclusione: garanzia persa** per direzione, età, sfratto e media limitata a 64 campioni. Il ticket 56 dichiarava la perdita di limiti, sfratto ed età, non della direzione.

### 2. Un `.metal` fuori dalla build non viene più segnalato

`tools/quality/metal.py` non legge più `cmake/App.cmake`.

| Mutante | Base | Oggi |
|---|---|---|
| `post.metal` tolto dalla lista | `metal.bundle` | **silenzio** |
| `PREPEND` di `transparency_draw` perso | `metal.bundle` | **silenzio** |
| flag del modulo esatto tolti in CMake | `metal.module-flags` | **silenzio** |
| `.metal` nuovo in una sottocartella (il GLOB è piatto) | silenzio | silenzio |
| due argomenti sullo stesso `buffer(1)` | `metal.binding` | `metal.binding` |
| composite: `texture(3)`→`6`, `buffer(23)`→`22` | `metal.composite` | `metal.composite` |
| slot diverso fra host e shader in un altro kernel | silenzio | silenzio |
| watcher senza `.inc`, oppure non ricorsivo | non provato | `metal.watch` |
| nessuna delle due radici del watcher riconosciuta | non provato | **silenzio** (`metal.py:141`, `if watchers and …`) |

- **Divergenza fra build e reload:** irraggiungibile. Lo stesso `foreach` di `App.cmake` genera le regole `.air` e le righe di `shader_modules.inc`.
- **Modulo assente da entrambi:** garanzia persa. Un errore al link, in `metal-tt` o all'avvio è plausibile ma non verificato.
- **Flag:** `material_passes_exact_decals` ha un `#error` che ferma la build senza matematica sicura. `material_passes_exact` non ha quella guardia nelle righe che ho letto.
- **Limite preesistente:** il confronto host/shader copre 9 binding su 1.349.
- **Sostituto già provato in memoria:** lista CMake più chiusura degli `#include`. Su HEAD dà 73 file, 67 moduli e zero orfani; nomina il file giusto nei tre casi `post`, `transparency_draw` e sottocartella.

### 3. Ritiro di `timeline` e registro delle storie

- **Vecchia proprietà:** una scrittura è accettata solo se `submission ≥ max(lettore, scrittore)`. Dominio: una vista, una coda ordinata, u64.
- **Testimone:** `read(0,3)` e poi `write(0,2)` lanciava un'eccezione.
- **Perché il caso è irraggiungibile:** `write(view, matrix)` non riceve più la sottomissione, quindi l'errore non si può esprimere. Prima, tutti i chiamanti passavano frame + 1 su una coda sola; `.scratch/refactoring/proofs/L13-history-timeline.py` copre questo caso. Il modello era autonomo e nessun codice attendeva `requiredCompletion`.
- **Sostituti verdi:** `rf.58.history.resets` (reset, campione, generazione) e `rf.63.epoch_implies_tags` (chiave di scena, con controllo negativo maggiore di zero).
- **Buco:** `src/renderer/history_registry.h:7` dice che il grafo ordina gli accessi. `tests/test_graph_hazards.cpp` registra invece 364 violazioni su 15.008 grafi e 4.850 su 12.167 con coppia scambiata (casi W2 e W7). Il ticket 40 (`1916b90d`) non è antenato di HEAD.
- **Limite:** la conclusione non vale per code indipendenti.

### 4. Recupero del parser in `shader_reloader.cpp`

- **Costrutto:** righe 34-38, `#ifndef`, `#include` ed `#endif` dentro `kModules = { … }`. Errori segnalati alle righe 34 e 159.
- **È C++ legale:** le direttive possono stare fra due token qualsiasi. È tree-sitter a non prevederle in una lista di inizializzazione.
- **Danno attuale:** 6 funzioni riconosciute con e senza errore, nessuna parziale. Però `review` resta `incomplete` e può coprire un recupero nuovo.
- **Tentativi falliti:** togliere solo l'`#include`, oppure solo `#ifndef`/`#endif`, lascia l'errore.
- **Riscrittura minima fra quelle provate, zero errori:**

```cpp
#ifdef PHOSPHOR_METAL_SYNTAX_CHECK
const std::vector<ShaderModule> kModules;
#else
#include "shader_modules.inc"
#endif
```

`App.cmake:140` deve scrivere l'intera dichiarazione `const std::vector<ShaderModule> kModules = { righe };`. Configurazione e compilazione non verificate.

### 5. Ticket 56: RF56-1 non discrimina

**Registrato:** 0 px dopo e 0 px anche con la build precedente (`gates.md:38`). Il controllo previsto, `--gi cache` contro `--gi ddgi`, cambia comunque il GI e non prova che il difetto sia visibile. Perché la scena dia 0: non verificato.

**Storia esatta che fallisce** (genitore di `088db907`, oppure `reflectionGiFlags(DDGI)` che restituisce anche `CACHE`):
1. DDGI e riflessioni SSR, frame con `reset == 0`, `--debug-lighting 1`.
2. `ddgi_trace` produce un candidato valido: punto P, normale N, direzione uscente d, radianza L1.
3. `radiance_cache_update` lo scrive. In DDGI il pass esiste solo con la diagnostica (`gi_passes.cpp:139`).
4. Nello stesso frame un raggio SSR colpisce la stessa cella, con gli stessi intervalli di normale e direzione. `reflection_common.h:293` trova la voce: percorso `CACHE`, radianza L1.
5. Senza diagnostica la cache è vuota: percorso `SSR`, radianza L0 diversa da L1. L'immagine dipende dalla diagnostica.

Un modello Python trascritto dal codice (non è il codice) dà:

| | Diagnostica spenta | Diagnostica accesa |
|---|---|---|
| Corretto | SSR, 1 | SSR, 1 |
| Difettoso | SSR, 1 | **CACHE, 3** |

I controlli con altra cella, altra normale, altra direzione o frame di reset tornano a SSR.

**Caso CPU proposto, in due livelli:**
- **Regola.** Una funzione `radianceCacheUpdated(gi, diagnostica)` usata da `gi_passes.cpp:139`. Per ogni modo, se `reflectionGiFlags(gi)` contiene `CACHE`, allora `radianceCacheUpdated(gi, false)` è vero.
  - Il test attuale `rf.56.reflection_flags_follow_the_cache_writer` rifiuta il mutante dei flag, ma nessun test è legato alla condizione dello scrittore.
- **Storia.** Chiave, ricerca e aggiornamento in un header senza ray tracing, compilato con lo shim MSL di `tests/support/msl`. Si esegue la storia sopra e si confrontano percorso e radianza.

**Sul dispositivo, se serve:** contare i campioni con `REFLECTION_PATH_CACHE` in DDGI con diagnostica. Atteso 0; con il mutante deve essere maggiore di 0, altrimenti la scena non è valida.

### 6. Aggancio dell'epoca alle storie: solo testuale

- **Proprietà:** cambiare luce, scena o materiale invalida le storie di sole e GI.
- **Testimone di prima:** altra luce, luce aggiornata, materiale alpha cambiato erano rifiutati eseguendo il confronto dei record.
- **Oggi:** `rf.63.epoch_implies_tags` enumera sequenze di frame su un modello dell'epoca. Il collegamento reale in `engine.cpp` è coperto solo da stringhe (`tests/test_shadows.cpp`, circa 904-912).
- **Conclusione:** proprietà coperta, collegamento **indebolito**.
- **Cambio di contratto (ticket 21):** un ricevitore spostato di 3 cm di lato sullo stesso piano ora è accettato; il test usa lo spostamento lungo la normale (riga 451).

### 7. Prove GPU cancellate per decisione

- **`tools/f11_energy_check.py`:** rilevava un raddoppio della proposta ReSTIR DI (energia dimezzata con controllore verde). I test CPU `rf.24.*` e F11 coprono il gemello C++, non il kernel. **Garanzia persa sul dispositivo**, con decisione D24.
- **Script F12, F13 e F15 della stessa decisione:** D24 ne ritira 21 in tutto, senza chiamanti secondo `prep/pulizia.md`.
- **Spike F5 (K2, K3) e F6 (S3, S4):** controlli di kernel lanciati a mano. Restano gli autocontrolli `--debug-gpu-scene` e `--debug-meshlets`, non eseguiti qui. L'esito di D26, che li autorizza, non l'ho trovato in `decisions.md` né in `index.md`.

### 8. Avviso di statistiche parziali ignorato

`tools/visual_check.sh:52` e `metal_log_allowlist.txt:46` accettano «Per-pass GPU statistics hold N of M». L'avviso è nuovo (`6eb499a7`), quindi non si perde nulla rispetto alla base. In `src/diagnostics` e `src/app` però `passFrames` compare solo nel registratore e nel log: dal report JSON la misura parziale non risulta.

## Controlli sostituiti o irraggiungibili

| Controllo tolto o ristretto | Esito |
|---|---|
| `metal.history-view` (subsurface con due viste) | sostituito: `rf.18.view-reads-its-own-history`, verde |
| `metal.dependency` | irraggiungibile: dipendenze da `-MMD`/`DEPFILE` |
| `metal.history-key` GI senza `materialRevision` | sostituito: metà «reservoir» di `rf.63.epoch_implies_tags`, verde |
| limiti di età dei reservoir DI e GI | sostituiti: `rf.24.*` e `rf.24a.*`, verdi; cambio di contratto |
| limite `M>161` nel controllore GI | più stretto: 1 + 5×16 = 81 |
| `versions` e topologia nel registro RT | sostituiti: `rf.56a.forced_rebuild_covers_topology`, verde |
| `rf.56.retirement_waits_for_the_last_reader` | nome assente; il mutante fa fallire «RT unused snapshots never prevent retirement…» secondo il rapporto del writer, non rieseguito |
| `ShadowStaticCache`: 4 test, 6 eccezioni, chiave `csm-cache` | irraggiungibile: funzione rimossa (95c) |
| `cancelBefore` (3 test) | irraggiungibile: funzione rimossa (17) |
| «a throwing job…» | più forte: `rf.17.throwing_job_runs_its_failure_handler`, verde |
| stadi raster in un pass compute | anticipato: rifiutato alla dichiarazione (41) |
| MetalFX denoised: 2 file di test, 2 test CTest, 7 opzioni | irraggiungibile: funzione rimossa (53). Se torna, va ripreso il criterio D1 del proprietario da `5b44594e` |
| chiave storica dei decal (11 test) | irraggiungibile: diagnostica rimossa (54) |
| `decalSlotMask`, `decalSitePlan` | sostituiti: `rf.97.slot-test-in-loop`, `rf.54.sites`, verdi |
| F16 10 P2, testo dell'inserimento righe | più forte: `rf.88.mark_sequences`, 55.986 sequenze, verde |
| F16 09b V1 | nessuna perdita: provava `unlitRow`, definita nel test stesso |
| F16 31b e 34 j, kernel copia più una modifica | sostituiti: varianti dello stesso corpo in `particle_step_body.h`; per 34 j resta il testo del blocco |
| produttori dei segnali di cattura | sostituito: `switch` in `engine.cpp` con eccezione finale |
| azimut del cielo, miscela a un campione | solo rinominati: ora dichiarano di non coprire lo shader |
| `static_assert` delle particelle | spostati in `particle_step_body.h` |
| `static_assert` 64/80 byte della storia ombre | aggiornato a 48/64 in `rf.63.scalar_is_prefix_of_rgb` |
| rifiuti delle opzioni (303 testi → 144) | generati dalla tabella; 8 opzioni rimosse, 0 aggiunte; limiti numerici confrontati, uguali; `rf.76.*` verdi |
| particelle: scena senza emettitori con dump | caso tolto: la prova non chiede più il controllo |

**Più forti di prima:** CI con `PHOSPHOR_REQUIRE_REFERENCE_TESTS=ON`; `Ran 0 tests` vale come incompleto; un autocontrollo richiesto e mai eseguito è FAIL (42); watcher ricorsivo (62).

## Non verificato

- Effetti sul dispositivo, build, CMake, metallib e suite CTest completa.
- Mutanti sulle regole di storia del controllore: analizzate solo leggendo il codice.
- `f13_f14_check.py` e i file di `tools/f16_battery`: letti solo nelle differenze.

## Ticket da aprire

1. **Testimone CPU della chiave della radiance cache** (P1, prima di integrare `290ba094`)
   - File: `shaders/gi_cache_common.h`, nuovo header di chiave e ricerca senza ray tracing, `shaders/radiance_cache.metal`, `tests/support/msl/metal_stdlib`, `tests/test_gi.cpp`.
   - Test rosso: `cache.key_separates_direction_and_normal`, più età 61 con massimo 60, sfratto della voce più vecchia e media fermata a 64. Rosso su `8f0f3872` per la direzione.
   - Mutanti: togliere `directionBin`; togliere `normalBin`; ignorare `cacheMaxAge`; sfrattare la voce più recente.

2. **Una regola per chi scrive e chi legge la cache** (P1, sostituisce RF56-1)
   - File: `src/renderer/reflection_settings.h`, `src/platform/metal/gi_passes.cpp`, `tests/test_reflections.cpp`; per la storia, l'header del ticket 1.
   - Test rosso: `cache.lookup_implies_unconditional_writer` e `cache.ddgi_reflection_ignores_diagnostics`.
   - Mutanti: `reflectionGiFlags(DDGI)` con `CACHE`; scrittore ridotto a `gi==ReSTIR||debugLighting`.

3. **Ogni `.metal` è compilato o incluso** (P1)
   - File: `tools/quality/metal.py`, `tools/quality/tests/test_metal.py`.
   - Test rosso: `test_unbuilt_module`, con i tre casi del punto 2. Aggiungere un errore se nessuna radice del watcher è riconosciuta. Togliere l'import inutile `fnmatchcase` (riga 8).
   - Mutanti: `REMOVE_ITEM` di `post.metal`; `PREPEND` perso; file in sottocartella; entrambe le radici rinominate.

4. **Tabella dei moduli a livello di namespace** (P2)
   - File: `src/platform/metal/shader_reloader.cpp`, `cmake/App.cmake`.
   - Test rosso: `quality review` esce con 2 per il parser; dopo, nessun errore in quel file. Serve anche la build dell'app e `hot_reload_check.sh`.
   - Mutante: rimettere l'`#include` fra le graffe.

5. **Ordine delle storie scambiate** (P1, dipende dal ticket 40)
   - File: quelli del 40, più `src/renderer/history_registry.h`.
   - Test rosso: `rf.05.exhaustive` e W2/W7 con attesa 0 al posto di 364 e 4.850. Fino ad allora il commento alla riga 7 deve citare il limite.
   - Mutante: togliere la barriera di frame.

6. **Collegamento eseguibile fra epoca e storie** (P2)
   - File: `src/app/engine.cpp`, un header portabile in `src/renderer`, `tests/test_shadows.cpp`.
   - Test rosso: `epoch.host_advances_on_every_input`, che esegue la funzione usata dal motore su luce, scena, materiale e taglio.
   - Mutante: non incrementare `lightRevision` quando cambia `sunKey`.

7. **Energia di ReSTIR DI sul dispositivo** (P2)
   - File: `tools/temporal_reference.py` e il suo test. Prima verificare se lo strumento rileva già il caso.
   - Test rosso: immagine con energia dimezzata, deve fallire.
   - Mutante: proposta ×2 in `shaders/restir_di.metal`.

8. **Misura parziale visibile nel report** (P3)
   - File: `src/diagnostics/benchmark_recorder.cpp`, `src/diagnostics/bench_report.*`, `tests/test_benchmark_recorder.cpp`.
   - Test rosso: 20 frame su 80 devono comparire nel JSON.
   - Mutante: scrivere sempre il numero di frame richiesto.