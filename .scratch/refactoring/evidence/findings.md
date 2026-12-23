# Tracciabilità del refactoring: 167 rilievi, 107 invarianti

**Base.** Q = commit 8f0f3872, che è anche la testa di `refactor/int`. Il codice letto è quindi quello integrato. I percorsi sotto sono relativi a Q; ticket e registri stanno in `Q/.scratch/refactoring/`.

**Metodo.** Script su `03-problemi.md`, `review/L01…L14.md`, i 113 ticket e `git log 635f0134..refactor/int`. Poi lettura a mano di ogni scarto.

**Limiti.**
- Non ho eseguito build, test, solver o GPU. «Test» significa che il test esiste nell'albero, non che l'ho visto passare.
- «Integrato» non significa verificato né accettato: i 106 ticket con blocco JSON hanno ancora `state: draft`.

**Sintesi**

| Rilievi | N |
|---|---:|
| Tutti i ticket integrati (uno, L08-12, con regressione aperta) | 110 |
| Almeno un ticket aperto (6 S2, 23 S3, 5 S4) | 34 |
| Declinati dal proprietario | 6 |
| «Nessun intervento», senza ticket né decisione | 17 |
| **Totale** | **167** |

| Invarianti | N |
|---|---:|
| Sostenuti da codice o test nell'albero | 72 |
| Falsi, in tutto, in parte o come formulati | 12 |
| Ignoti o non dimostrati | 23 |
| **Totale** | **107** |

## 1. Id che differiscono fra le due liste

- **Il ticket 99 non elenca id.** Riporta solo il numero 166, in `tickets/99-closure.md` (passo 1 «Green» e «Done when»). Un confronto id per id con il 99 non è quindi possibile.
- **`03-problemi.md` ha 167 id distinti**, identici alle intestazioni di `review/L01…L14.md` (0 differenze nei due versi).
- **Origine del 166:** `review/contraddittorio-C.md:88`, scritto quando il piano aveva 122 ticket.
- **Id in più: L12-12** (lettori PFM con regole diverse). È una deduzione:
  - `10-contraddittorio.md:71` lo indica come aggiunto dopo quella review;
  - è l'unico rilievo posseduto solo da un ticket nato dopo quel conteggio (02a);
  - la lista precedente non è in git (primo commit 47f78425), quindi il confronto diretto è **non verificato**.
- **Ticket e rilievi:** le sezioni `Classification` coprono 150 id, con 0 discordanze rispetto a `03-problemi.md`. Gli altri 17 non hanno ticket (§2.3).

**Difetti trovati dai revisori e rimasti senza id**

| Difetto | Stato |
|---|---|
| `hizViewParams_`: un solo buffer condiviso, riscritto a ogni frame con `--debug-view hiz` (`contraddittorio-A.md:100`) | **Ancora presente**: `src/platform/metal/mesh_renderer.cpp:135,686`. Nessun ticket. Solo percorso di debug |
| Il reset dell'orologio raggiunge una sola vista (`contraddittorio-B.md:80`) | Assorbito dal ticket 25; test `tests/test_denoise.cpp:341` |

## 2. Rilievi senza ticket integrato o declinato

### 2.1 Aperti (34)

| Rilievo | Gravità | Ticket aperto | Già integrato |
|---|---|---|---|
| L04-01, L04-02, L04-03, L13-01 | S2 | 40 | 05 (solo oracolo) |
| L08-01, L09-04 | S2 | 45a | 45 |
| L11-09 | S3 | 40 | – |
| L01-08 | S3 | 74, 74a | 71, 72 |
| L01-11 | S3 | 74 | – |
| L03-06, L03-08 | S3 | 79 | – |
| L06-01 | S3 | 60b | 60, 60a |
| L06-07 | S3 | 65 | – |
| L06-08 | S3 | 65, 65a | – |
| L06-09 | S3 | 85, 85a | – |
| L08-13 | S3 | 81 | – |
| L09-07, L14-09 | S3 | 94 | – |
| L10-02 | S3 | 46 | – |
| L10-03, L10-10 | S3 | 83 | – |
| L10-04 | S3 | 96b | – |
| L12-04 | S3 | 75b | 03 |
| L12-06 | S3 | 75b | 03, 75 |
| L12-10 | S3 | 98, passo 1 | passo 2 (pulizia, d0310ef8) |
| L14-03 | S3 | 91 | 48 |
| L14-06 | S3 | 91 | – |
| L14-08, L14-10 | S3 | 93 | – |
| L01-13 | S4 | 74 | 74e |
| L03-12 | S4 | 79 | – |
| L06-10 | S4 | 94 | – |
| L06-11 | S4 | 65 | – |
| L10-12 | S4 | 83 | 57 |

- **L12-10:** `tools/test_f15_encoding_check.py` e `tools/test_f15_chess_subsurface_reference.py` esistono, ma `tests/CMakeLists.txt` non li registra.
- **Lavoro scritto e non integrato:**
  - 40 e 40a su `refactor/lane-w6-C` (1916b90d);
  - 83 su `refactor/lane-w8-A` (e62fc874);
  - 79 su `refactor/lane-w10-B` (c96c302c);
  - 91 su `refactor/lane-w12-A` (fe7eea1d, si è mosso durante l'analisi);
  - 87d su `refactor/w5-E` (dae2e27d).
- **40a:** il merge 4062ef66 porta solo i casi di `bench/barrier_spike`. `baseline/gates.md` registra 0 errori su 20 con la barriera di frame e 13–20 su 20 senza. Il pianificatore integrato non la usa ancora.

### 2.2 Declinati (6, per confronto)

L01-04 (44 e 44a, D06), L04-05, L04-06, L04-10 (50, D12), L05-04 (52, D07), L05-07 (51, D09).

### 2.3 «Nessun intervento» (17)

| Gravità | Id |
|---|---|
| S3 | L03-09, L05-08, L08-10, L09-09, L10-07, L10-09, L11-03, L11-10, L12-05 |
| S4 | L05-09, L05-12, L10-13, L10-15, L13-05, L13-07, L13-08, L14-12 |

La motivazione sta in `review/`, ma nessuna riga «Esito» li copre. I tre esiti previsti dal 99 (closed, declined, open) non li descrivono.

### 2.4 Integrati con riserva

- **L08-12 (56, 56a): regressione sulla testa integrata.**
  - Il gate RF56A-2 è fallito: errore di `--gi cache` triplicato, errore a blocchi di ReSTIR GI quasi raddoppiato (messaggio di 290ba094).
  - La correzione 290ba094 è solo su `refactor/fix-56a`.
  - `baseline/gates.md` non registra il fallimento.
  - La parte del rilievo che chiama inutile la chiave direzionale è smentita.
- **Soglie non rispettate alla lettera** (`baseline/gates.md`, «Limiti»):
  - 28: massimo 1,92 contro 1,005 su 8 pixel, identico prima e dopo;
  - 24a: RMSE grezzo;
  - 28a: 2 e 1 pixel contro 0.
- **Riferimenti deboli:** 21 (un campione per pixel) e 23 (64 campioni).

## 3. Invarianti ancora falsi o ignoti, per rischio

Registro: `06-invarianti.md` (34 falsi, 26 provati, 26 empirici, 21 dedotti). F = falso; P = falso in parte; W = falso come formulato; ? = ignoto o non dimostrato.

| # | Id | Stato | Evidenza sul codice attuale | Ticket |
|---:|---|:-:|---|---|
| 1 | L04-I5, L13-I1 | F | `tests/test_graph_hazards.cpp:234-245` fissa le violazioni: 364 grafi su 15.008 e 4.850 su 12.167. Testimoni da :247 | 40 |
| 2 | L04-I3, L04-I4 | F | Stesso oracolo; L04-02 e L04-03 non corretti | 40 |
| 3 | L04-I6 | W | Il pass «Hi-Z view» dichiara Fragment ma ritorna senza disegnare se manca la pipeline (`src/platform/metal/mesh_renderer.cpp:685`). Le prove sulle barriere usano questa ipotesi | nessuno |
| 4 | L11-I8 | ? | Ordine dei pool di particelle dovuto alla fusione delle barriere; nessun test trovato nell'albero | 40 |
| 5 | L08-I7 | ? | Implicito. `tests/test_graph_hazards.cpp:392` copre DI e GI; il controllo con lettura a Vertex mostra l'hazard | 40 |
| 6 | L02-I6 | P | PNG, report e harvest a posto (`tests/test_write_file.cpp:39-62`). Questi scrittori controllano lo stream prima della chiusura, quindi un errore finale può passare: `src/renderer/offline_reference.cpp:123,177`, `src/renderer/fog_export_files.h:74,79`, `src/platform/metal/linear_capture.cpp:241`, `src/platform/metal/direct_lighting_passes.cpp:535,540` | nessuno (33 integrato) |
| 7 | L02-I5 | P | Garantito per 8 controlli (`src/app/self_checks.cpp:311-334`). `--debug-opaque-depth` senza controlli non fallisce (:119-127), eccezione dichiarata dal 42. `--debug-post-curves` non è in elenco | nessuno (42 integrato) |
| 8 | L01-I2, L14-I3 | ? | Violazione nota corretta: un campo omesso è errore di compilazione (`src/app/engine.cpp:1855-1888`). Che ogni condizione letta sia nella chiave resta convenzione | nessuno (70 integrato) |
| 9 | L01-I6 | W | Nei frame di cattura `waitAllFinal()` rende visibili pipeline nuove dopo la chiave del grafo (`src/app/engine.cpp:1907`). Due moduli compensano (`transparency_passes_rt.cpp:34`, `particle_passes.cpp:426`); gli altri non verificati | nessuno |
| 10 | L01-I1, L05-I4 | ? | Il sorgente è coerente (`metal_context.cpp:283-292`, `gpu_memory.cpp:405-430`); nessun test trovato | nessuno |
| 11 | L06-I5 | ? | Margine `CULL_ROUNDING` e test da 10 m a 100 km (`tests/test_cull_math.cpp:333`). Coefficiente empirico; traslazione della camera non coperta | nessuno (20 integrato) |
| 12 | L06-I6 | ? | Solo campionamento (`tests/test_meshlet_cull.cpp:403`); float non dimostrato | nessuno |
| 13 | L11-I9 | P | Nessun tile perso fino a 10 km; a 100 km 86 su 105.232 (dato del registro, non rieseguito) | nessuno |
| 14 | L13-I7 | P | Limite 0 sotto 2⁻⁷⁴ e infinito a 2⁶⁴ (dato del registro); formula in `src/renderer/cull_math.h:112-124` | nessuno |
| 15 | L07-I7 | F | Soglia 0; restano 2 e 1 pixel di un livello (`baseline/gates.md`) | nessuno (28a integrato) |
| 16 | L07-I6 | ? | Uguaglianza su 7 lobi, 9 combinazioni e 1.600 direzioni (`tests/test_bsdf_energy.cpp:169`); non generale | nessuno (28 integrato) |
| 17 | L07-I3, L07-I5 | ? | Reciprocità e pdf VNDF misurate solo da `proofs/`; `shaders/materials/bsdf.h` è cambiato dopo (d9fda81d, acabe409) | nessuno |
| 18 | L03-I4 | ? | Capacità della coda non modellata. Il supero è scartato e contato, mai scritto fuori (`src/renderer/gpu_queue.h`) | nessuno |
| 19 | L03-I1, L03-I8 | ? | Test e fuzz (`tests/test_scene_store.cpp:785`, `tests/test_scene_store_hold_fuzz.cpp:918`). Per i delta trattenuti la verifica è in parte autoreferenziale | 79 (tocca il modulo) |
| 20 | L05-I10 | ? | Empirico su MetalFX 40.9 e 41.1; da ripetere a ogni aggiornamento | nessuno |
| 21 | L10-I3, L10-I4 | ? | Z3 sul modello; `oit_rows.h` è cambiato dopo (a33bc804), prova da rieseguire | nessuno |
| 22 | L11-I1, L11-I2, L11-I3 | ? | Prove sul modello; `particles.metal` è cambiato dopo (b2eec53e), prova da rieseguire | nessuno |
| 23 | L01-I5 | W | Sole, DI, GI, nubi e nebbia aggiornano il registro in codifica, prima di `submitFrame` (per esempio `shadow_passes.cpp:496`). Nessun ritorno fra i due (`engine.cpp:1941-1951`): effetto equivalente salvo eccezioni | nessuno |
| 24 | L09-I5, L12-I3 | ? | Confermati solo leggendo `engine.cpp:1537-1556` e `:1122-1161` | nessuno |
| 25 | L13-I9 | ? | Casi della CLI di qualità non eseguiti qui | nessuno |

**Aperti senza id nel registro:** algebra completa di ReSTIR e matematica veloce in MSL. La semantica della barriera di frame (D03) è ora misurata su M5, non dimostrata in generale.

### 3.1 I 24 «falsi» del registro ora sostenuti da codice o test

| Id | Evidenza |
|---|---|
| L01-I3 | `reflection_passes.cpp:289`; `tests/test_visibility_feature_union.cpp:436` |
| L01-I7 | `capture_set.cpp:168` (solo sorgente) |
| L02-I1, L02-I3 | `tests/test_launch_options.cpp:1065,1104` |
| L02-I4 | Scansione delle 292 righe di `src/options/launch_options.cpp:366`: ogni rifiuto ha un testo |
| L02-I7 | `engine.cpp:918` insieme a L02-I3 |
| L03-I2, L03-I9 | `tests/test_scene_store.cpp:1791-1841` e `:1730` |
| L04-I7 | `tests/test_render_graph.cpp:708` |
| L05-I2 | `gpu_memory.cpp:76` (solo sorgente) |
| L05-I6 | `tests/test_compile_queue.cpp:295`, `tests/test_pipeline_registry.cpp:189` |
| L06-I7, L09-I3 | `tests/test_temporal.cpp:33-77` |
| L07-I1 | `tests/test_scene_store.cpp:2299` |
| L08-I3, L08-I4, L08-I5 | `tests/test_shadows.cpp:199`, `tests/test_gi.cpp:173`, `tests/test_receiver_own_uv.cpp:75` |
| L09-I1, L09-I2 | `tests/test_denoise.cpp:310-341` |
| L10-I7, L11-I7 | `tests/test_atmosphere.cpp:194`, `tests/test_emitter_table.cpp:147` |
| L12-I1 | `tests/test_pending_views.cpp:9-24` |
| L14-I1, L14-I2 | `tests/test_gpu_scene.cpp:109`, `tests/test_scene_extract.cpp:266` |

### 3.2 Gli altri 48 sostenuti

- **Provati (20):** L04-I1, L04-I2, L06-I1, L06-I2, L06-I3, L06-I4, L07-I2, L08-I1, L10-I1, L10-I2, L10-I5, L11-I4, L11-I5, L11-I10, L12-I4, L13-I2, L13-I3, L13-I4, L13-I6, L13-I8. Hanno anche un test nell'albero; i solver non sono stati rieseguiti.
- **Empirici (17):** L01-I4, L03-I3, L03-I5, L03-I6, L03-I7, L05-I1, L05-I3, L05-I5, L05-I7, L07-I4 (limite di glTF, non difetto), L08-I2, L08-I6, L09-I6, L11-I6, L12-I5, L14-I4, L14-I5.
- **Dedotti (11):** L02-I2, L05-I8, L05-I9, L07-I8, L09-I4, L09-I7 (decaduto: denoiser nativo rimosso dal 53), L10-I6, L10-I8, L11-I11, L12-I2, L13-I5.

## 4. Correzione del ticket 99

**Numero corretto: 167**, cioè 150 con ticket e 17 senza.

Passo 1, «Green», in `tickets/99-closure.md`:

> **Green:** 167 lines, one per finding id of `../03-problemi.md` (150 owned by a ticket, 17 marked "nessun intervento"); the two id sets are equal, and no removed symbol is found.

«Done when», seconda parte:

> the hand-off covers the 167 findings of `../03-problemi.md`, compared by id and not by count, and the owner has the list of what is still open.

**Altre correzioni necessarie allo stesso ticket**

1. **Quarto esito nel passo 1:** `not promoted (reason in review/, owner decision id)`. Serve una decisione del proprietario sui 17 id.
2. **`blocked_by` incompleto.** Anche in modo transitivo non raggiunge 13 ticket: 40a, 87, 87b, 87c, 87d, 87e, 90a, 90b, 91, 92, 95c, 96, 96b. Di questi, 90a, 90b, 92 e 95c sono già integrati.
3. **Comando inesistente:** «Done when» usa `tools/phase_plan.py`, assente da questo albero.
4. **Passo 2:** «every invariant listed as false» copre solo i 34 della prima tabella. Vanno aggiunti L01-I5, L01-I6, L04-I6, L11-I9 e L13-I7, falsi ma registrati in altre classi.

**Prima prova mancante:** integrare 290ba094 e ripetere RF56A-2. Poi integrare il ticket 40 e portare a zero i conteggi di `rf.05.exhaustive`.