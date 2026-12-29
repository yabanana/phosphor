# Contraddittorio C · attacco al piano

Revisione letta: `81d38a9ce6b9` (è ancora la punta di `phase/f17`). Oggetto: 06–09, `decisions.md`, `index.md` e i ticket. Il JSON dei 122 ticket è stato analizzato per intero; il testo è stato letto per circa 50 ticket. Nessuna compilazione, nessuna prova GPU, nessuna modifica: le conclusioni vengono da lettura del sorgente, ricerche e riconteggi.

**Esito**: la struttura del piano regge (conteggi, grafo senza cicli, proprietà dei file). Non regge il metodo di confronto: la base congelata diventa vecchia per effetto del piano stesso, e le correzioni di R1 si scontrano con i gate di identità di F17.

## S1 · Da correggere prima di iniziare

### 1. Le correzioni di immagine di R1 rompono i gate di F17
- **Affermazione**: «R0, R1 e le rimozioni isolate possono precedere o affiancare F17, coordinando `engine.cpp`» (08, «Rapporto con F17»; D01).
- **Evidenza**: il ticket 90 di F17 (CHN-4a, 4c, 4d, 4e, 4f) richiede catture identiche a quelle congelate dal ticket 01 di F17 sul merge di F16, e vieta di rigenerare la base. CHN-1 (07b) è lo stesso controllo. In R1 i ticket 10, 18 e 21–28a cambiano le immagini di proposito. Nessun documento della cartella nomina CHN-1 o CHN-4.
- **Conseguenza**: se R1 entra nel ramo di F17, quei gate diventano rossi per una causa voluta, oppure una regressione di F17 si confonde con una correzione. Il conflitto è sulle immagini, non solo su `engine.cpp`.
- **Correzione**: dividere R1. I ticket che non cambiano immagini possono affiancare F17. Gli altri entrano dopo il ticket 90 di F17, oppure restano su un ramo separato. L'alternativa è una decisione esplicita del proprietario: ricongelare il ticket 01 di F17 con l'elenco delle catture cambiate. Va aggiunta a D01.

### 2. Nessuno rinnova la base del ticket 07
- **Affermazione**: la base «is taken again when the base of the plan moves» (07).
- **Evidenza**: non c'è un ticket, un gate o un controllo che lo faccia o che rilevi lo scostamento. Solo 10, 21, 28 e 65a accennano a nuovi riferimenti. Chiedono 0 pixel contro le immagini di 07, anche dopo ticket che le cambiano: RF20-1, RF40-3, RF59-1, RF60-1, RF60a-1, RF65a-3, RF85-1. RF82-1 dipende da 28 e 28a, che cambiano proprio quelle scene. RF41-1 segue 40, che cambia ogni dump del grafo.
- **Conseguenza**: rossi falsi. Chi li vede spesso impara ad accettare le differenze.
- **Correzione**: ogni gate di identità confronta con la **revisione genitore**, come fanno già RF90-1 e RF91-1. Ogni ticket che cambia immagini o dump ricongela la base con un comando e registra sha del genitore ed elenco delle catture cambiate. `compare` rifiuta una base il cui commit non è il genitore dichiarato.

### 3. RF10-2 non può vedere il difetto S1 che accompagna
- **Affermazione**: RF10-2 verifica il termine GI trasmesso con `tools/f15_thin_gi_back_check.py` (10).
- **Evidenza**: lo strumento usa un solo `--capture-linear` (riga 100), che ridichiara il grafo nel frame catturato. Il difetto esiste solo nei frame con grafo in cache. Lo scrivono anche 07 e 10. Resta RF10-1, che chiede soltanto «più di 0 pixel diversi».
- **Conseguenza**: una correzione che riattiva il termine con un valore sbagliato nei frame normali passa entrambi i gate.
- **Correzione**: misurare l'errore di RF10-2 su un frame in cache, con `--capture-linear-sequence` e frame ≥ 1. Il controllo è il binario base, che deve fallire.

## S2 · Garanzie perse o non verificate

### 4. Il ticket 44 perde input e tempo reale senza dichiararlo
- **Affermazione**: l'input è conservato perché è gestito in `run()` (44).
- **Evidenza**: `Engine::run` chiama `input_->resetFrameState()` dopo ogni `frame()`, anche se non presentato (`engine.cpp:710`). La funzione azzera movimento del mouse, rotella e fronti dei tasti (`input.cpp`). Oggi la camera li consuma prima dell'acquisizione (`engine.cpp:1650-1653`). Dopo 44 un giro senza drawable esce prima. Va perso anche il `measuredDt` di quel giro. RF44-1 usa `--fixed-timestep` e non prova l'input.
- **Conseguenza**: a ogni drawable mancato si perdono movimento della camera e tempo di scena, non solo a finestra nascosta.
- **Correzione**: azzerare l'input solo dopo un frame presentato e accumulare il tempo con un limite massimo, con un test CPU su acquisizioni mancate. In alternativa, dichiarare la perdita in D06.

### 5. Il gate GPU di 40 non copre ciò che 40 rimuove
- **Affermazione**: RF40-1 dimostra che la barriera di inizio frame basta (40).
- **Evidenza**: il caso ha un produttore compute, una barriera in un encoder di disegno e un consumatore compute nell'encoder successivo. Il codice rimosso (`barrier_plan.cpp:276-308`) ordina invece il **frame precedente**, cioè un altro commit, anche verso Vertex e Object|Mesh. `CLAUDE.md` riporta per quegli stadi regole misurate e non intuitive. Il ticket 05 esclude dalla propria enumerazione seconda coda, Blit, Tile, Object e Mesh.
- **Conseguenza**: una corsa fra frame può restare invisibile. 0 pixel diversi non esclude una corsa.
- **Correzione**: aggiungere varianti con produttore in un commit precedente e consumatori Vertex, Fragment e Object|Mesh, ciascuna con il controllo senza barriera.

### 6. Tre gate confrontano con una revisione che l'ordine del piano supera
- **Evidenza**: RF85-2 chiede il dump «recorded after ticket 60», ma l'ordine di `direct_lighting_passes.cpp` mette 60a, 61 e 95 prima di 85, e 95 toglie passi. RF95-1 confronta con «the build of ticket 24», ma in `shadow_passes.cpp` 45 precede 95 e cambia le immagini. RF85a-1 usa le immagini «after ticket 18», con 85a quasi in fondo a `engine.cpp`.
- **Conseguenza**: rosso anche con codice corretto.
- **Correzione**: confronto con il genitore, come nell'obiezione 2.

### 7. La base di 07 non contiene i casi che altri gate le chiedono
- **Affermazione**: 07 è il prerequisito dei ticket che conservano il comportamento. 09 promette «per ogni scena» il primo frame e un frame con chiave invariata.
- **Evidenza**: 07 elenca 9 casi in cache, 5 ricompilati e una sequenza. Mancano:
  - overflow forzato dei meshlet (RF60a-1, RF85-1);
  - `--resize-every` e `--debug-async-compute` (RF40-2);
  - la matrice riflessioni × AO × probe (RF59-1);
  - le scene di materiali, trasmissione, terreno e trasparenza (RF82-1);
  - i valori della clip walk (RF18-2) e la varianza delle ombre (RF21-2);
  - il rumore dei tempi (RF60-3), che 07 esclude in modo esplicito;
  - la coppia di frame per scena promessa da 09.
- **Conseguenza**: soglie `open:` senza una fonte e gate che nessuno può eseguire come scritti.
- **Correzione**: ampliare la lista di 07, oppure assegnare a ogni ticket la cattura dei propri casi sul genitore. Allineare 09.

### 8. RF99-1 è quasi vuoto alla chiusura
- **Evidenza**: esclude ogni cattura «listed as an intentional change». Dopo R1 e R2 l'elenco può comprendere gran parte delle scene illuminate.
- **Conseguenza**: la chiusura può essere verde proprio dove il rischio è maggiore.
- **Correzione**: una catena di basi ricongelate. Ogni anello mostra che sono cambiate solo le catture dichiarate; 99 verifica che la catena sia completa.

### 9. RF82-1 non ha una soglia
- **Evidenza**: accetta «a difference explained by float association and accepted by the coordinator», senza limite numerico.
- **Conseguenza**: il gate non può fallire da solo.
- **Correzione**: 0 pixel, oppure un errore massimo per pixel e una quota massima di pixel fissati prima della misura.

## S3 · Pianificazione e coerenza

10. **D01 manca dai metadati** (08: «71 ticket possono partire senza alcuna decisione tecnica»). 76, 77, 78 e 82 hanno `decisions: []`, ma il loro testo li ferma su D01; lo citano anche 79, 94 e 90a. I ticket liberi sono al massimo 67. *Correzione*: mettere D01 nel JSON, rigenerare tabella e numero.
11. **La tabella delle decisioni nasconde l'effetto a valle.** D06 ferma anche 74, 74a–d, 92 e 92a. D15 ferma 72, 73, 73c e la stessa catena. D04 ferma 63 e 56a. Nessun ticket dice che cosa accade se la risposta è no. *Correzione*: colonna «a valle» e ramo di rifiuto, almeno per D06 e D15.
12. **«I gruppi 1–4 possono procedere in parallelo» contraddice `owns`.** Sono contesi `scene_store.cpp` (13, 14, 30), `gltf_loader.cpp` (11, 12, 19), `gpu_scene.cpp` (19, 31), `gpu_memory.cpp` (16, 34), `pipeline_cache.cpp` (17, 34) ed `engine.cpp` (31, 32, 33). *Correzione*: elencare le coppie da mettere in sequenza.
13. **L'ordine di integrazione vive solo in prosa.** Copre 10 file. Restano senza ordine `engine.h` (22 ticket), `tests/test_visibility_feature_union.cpp` (16), `CMakeLists.txt` (13), `cmake/App.cmake` (12), `tests/test_blend_gate.cpp` (11) e `launch_options.h` (10). Con `blocked_by` la catena più lunga è di 10 ticket; con le righe della tabella supera 35. La riga di `engine.cpp` mescola ticket liberi e ticket in attesa di decisione, senza una regola per saltarli. *Correzione*: ordine in un file letto dal lint, con la regola «un ticket fermo si salta e si riallinea».
14. **Dipendenze mancanti da 07.** RF20-1, RF41-1 e RF79-2 usano dati di 07, che non è fra gli antenati di 20, 41 e 79.
15. **45 unisce un passo che segue il default di D04 e uno che ne segue l'alternativa.** Così una correzione S2, 63 e 56a aspettano tutti la decisione. *Correzione*: due ticket.
16. **99 non può chiudersi in tutti gli esiti ammessi.** Accetta ticket «closed as declined», ma gli stati di `tools/phase_plan.py` sono draft, reviewed, cold-read, frozen e merged. Il controllo delle ancore salta solo i merged. *Correzione*: aggiungere lo stato, o definire come si archivia un ticket rifiutato.
17. **«92 ticket richiedono il collaudo GPU» è basso.** 98 hanno gate L2 o L3. A 12, 13, 30, 78 e 79 manca `gpu-window`.
18. **Schema del report senza un proprietario unico.** 44a toglie due chiavi di `scene` e 52 sette campi: il primo non nomina lo schema, il secondo rinvia alla regola generale. 50 e 53d lo alzano; 47 ricorda che il 14 appartiene a F17. *Correzione*: una regola sola in 08, con il numero assegnato all'integrazione.
19. **`shaders/pipelines.mtl4-json` è toccato da 53c, 65a e dal ticket 92 di F17** senza un ordine. Una rigenerazione può cancellare la modifica manuale dell'altro. *Correzione*: un ordine, e rigenerazione dopo ogni integrazione.
20. **90a e 90b rompono due patch della batteria F16** (`34.c.patch`, `34.c-fixture.patch`) e rinviano a 98, che non è fra i loro `blocked_by` e attende D24. *Correzione*: aggiornare le patch nello stesso ticket.
21. **`CLAUDE.md` non è in alcun `owns`.** 50, 51 e 52 lo affidano al coordinatore. 40 cambia la regola sugli import persistenti scritta lì e non lo dice. *Correzione*: voce in «Done when» per 40, 44, 60 e 65a.
22. **08 dichiara superato un contraddittorio ancora in corso**: `10-contraddittorio.md` non esisteva al momento della lettura. *Correzione*: scriverlo dopo aver recepito A, B e C.
23. **Numeri da allineare**: i campi di `Engine` sono 190 in 07-architettura e 05, 191 in 02. La riga D10 di 07-architettura unisce «codice invariato» e 38 byte per pixel in meno, che vengono però da 60a, dove il codice cambia.

## Che cosa ha retto

- **Conteggi**: 122 ticket, 40 senza dipendenze, 37 su `engine.cpp`, 38 su `tests/CMakeLists.txt`, 166 rilievi tutti citati da almeno un ticket, 107 invarianti.
- **Grafo**: nessun ciclo, nemmeno aggiungendo l'ordine della tabella di 08. Le righe della tabella coincidono con `owns` e non violano `blocked_by`. Tutti i ticket sono antenati di 99.
- **40**: `encodeBarriers` è chiamata in tutti e quattro i percorsi degli encoder. Il codice da rimuovere fa ciò che il ticket descrive.
- **44 con 44a**: `frameIndex_` avanza solo in `submitFrame`; i quattro recuperi esistono come descritti; tenerli insieme è motivato.
- **60**: con controlli forzati o fabbisogno oltre la capacità i passi restano dichiarati, quindi la garanzia di non troncare la lista rimane.
- **70**: i sei campi «costanti» della chiave vengono da opzioni o costruzione.
- **90**: il contratto conserva formula, shear e riflessione. Qui è stato letto solo il ticket, non il sorgente.
- **R1, gruppo 5**: 08 prescrive già un'integrazione alla volta con confronto intermedio. Manca solo il ricongelamento.

**Non verificato**: i 12 passi rossi attribuiti alla separazione di 44 e 44a, e ogni comportamento sul dispositivo.
