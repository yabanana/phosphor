# Engine, simulazione e statistiche

> Analisi storica di `59f587d1`. Per la candidata attuale leggi la [review dei quattro interventi](simplification.md).

Review dalla base `44d7ac3a` dopo la [preparazione del frame](frame-preparation.md). L’obiettivo è ridurre il numero di regole che richiedono di aprire Engine. Il chiamante continua a costruire il motore, eseguire `run()` e leggere il codice di uscita.

**Giudizio.** Il cambiamento più utile è che Engine può eseguire uno scenario senza conoscere le sue traiettorie e registrare un frame senza conoscere i vettori dei campioni. Il volume effettivo del codice resta quasi invariato. Il ramo è una candidata per la review. L’obiettivo di 9/10 su ogni asse è ancora aperto.

## Mappa delle responsabilità

| Proprietario | Cosa decide e conserva | Cosa rimane al chiamante |
|---|---|---|
| [BenchRun](../../src/testbench/bench_run.cpp) | Istanza del banco, parametri di costruzione, posa iniziale, selezione fra script e input, orologio della scena, numero dell’aggiornamento, ultimo indice di inquadratura e quota planetaria. | Engine possiede la durata del banco. Distrugge il precedente prima di svuotare ECS e scena GPU, dopo aver drenato gli slot. Le opzioni restano valide per tutta la vita del banco. |
| [Camera](../../src/scene/camera.cpp) | Direzione, rotazione, movimento, orbita e proiezione reverse-Z. | Il banco decide quale modalità usare. Il renderer sceglie vista, offset stereoscopico, jitter e proiezione da pubblicare. |
| [TestBench](../../src/testbench/testbench.h) | Contenuto, modifiche ECS e intenzione della singola scena. | BenchRun costruisce il passo temporale e gli passa le informazioni della sincronizzazione precedente. Il motore gestisce timeout, eventi, disponibilità delle pipeline ed effetti Metal. |
| [BenchmarkRecorder](../../src/diagnostics/benchmark_recorder.cpp) | Finestra di misura, campioni CPU e GPU, conteggio dei cambi strutturali, attribuzione dei costi della pipeline al banco, indice e motivi degli upload integrali. | Engine indica quando sono disponibili timer, contatori e risultati dei moduli. Il recorder non attende la GPU e non interroga il dispositivo. |
| [PassTimings](../../src/diagnostics/pass_timings.cpp) | Classifica le unità RT alla configurazione del piano. Durante l’unico attraversamento dei tempi aggiorna la finestra, i campioni misurati e i contributi RT validi. | Il recorder produce il costo del TLAS soltanto con due parti valide e quello per raggio solo con una misura e un denominatore positivo. |
| [Pannelli](../../src/imgui/ui_panels.cpp) | Presentazione dei dati correnti e dei contatori completati. | Engine passa riferimenti validi per la chiamata. Il pannello distingue il numero corrente di istanze dai contatori GPU di uno slot precedente. |
| [Engine](../../src/app/engine.cpp) | Eventi SDL, cambio banco, ordine simulazione → sync → acquisizione → invio, lettura dello slot, decisione di arresto e diagnostica finale. | Per cambiare la soglia di una traiettoria o l’aggregazione di un campione basta intervenire sul rispettivo proprietario. |

### Cosa si osserva fra due iterazioni

- **Camera.** Lo script globale ha precedenza su quello del banco. Il primo fotogramma del banco stabilisce il punto di partenza. Lo script globale confronta la prima posa con la fase zero. Il banco conserva l’indice dell’ultima posa simulata, evitando di calcolarla due volte. Lo storico per vista continua a riferirsi all’ultimo invio. La distinzione è necessaria quando un taglio avviene senza drawable.
- **Simulazione.** `advance` determina posa, intervallo e numero dell’aggiornamento. `update` legge il numero di edit sospesi, le istanze instradate, l’unione delle feature e il passo delle particelle. Fra le due operazioni resta l’inizio della misura CPU della simulazione. Un frame perso può far avanzare il banco senza incrementare le presentazioni. Un passo con tempo zero può cambiare l’indice dello script. La quota planetaria viene applicata solo dopo l’acquisizione.
- **Cambio banco.** Il primo evento sospeso conserva i costi della pipeline all’inizio dell’iterazione. Una vera sostituzione del banco prevale su un’attivazione. Due perdite di drawable non devono spostare la base dei costi. Solo il primo frame registrato consuma l’evento.
- **Contatori.** La sincronizzazione può avere una modifica strutturale propria anche se non segue una presentazione. Un reinvio forzato può invece avere `structure` vero e `ownStructure` falso. Il report li distingue. Il pannello e il benchmark usano la stessa definizione di record delta, che storicamente esclude i record di estensione.
- **Tempi RT.** Per uno slot completato i raggi sono una variabile locale che raggiunge la risoluzione dei timestamp dello stesso slot. La stessa relazione vale nel drenaggio. Se una ricompilazione scarta i timestamp, il campione non viene attribuito al frame seguente. La finestra dei pannelli include il warmup mentre le statistiche misurate lo escludono.

### Limiti che cambiano il giudizio

La costruzione e la posa iniziale della camera fanno parte del setup del banco. Prima la camera veniva allocata una volta nel costruttore e orientata dopo la raccolta delle risorse. È cambiata l’attribuzione di quel lavoro al campo `setupMs`. Le statistiche calcolate a parità di campioni si possono confrontare. I tempi osservati durante un cambio reale richiedono una nuova misura.

La validità della cache dell’inquadratura dipende dal contratto di `scriptedCamera`, funzione del tempo e dell’indice per lo stesso banco. Distruggendo il banco si perde anche il valore. La nuova interfaccia lascia ancora al chiamante la responsabilità di passare a `update` il passo restituito da `advance`. Un uso differito o una coda di aggiornamenti richiederebbero di riesaminare questa scelta.

## Misure

Confronto rispetto a `44d7ac3a`, primo verde `e40f2a55`. I numeri sono le stime della CLI sui sorgenti C++ prima del preprocessore. Inclusi chiamanti, nuovi metodi e file di destinazione.

| Misura | Base | Primo verde | Risultato |
|---|---:|---:|---:|
| Accoppiamento di Engine | 176 | 161 | 151 |
| Campi di Engine | 99 | 93 | 90 |
| Metodi di Engine | 78 | 76 | 75 |
| Complessità ciclomatica di frame | 145 | 123 | 117 |
| Complessità cognitiva di frame | 172 | 141 | 133 |
| Fan-out di frame | 234 | 206 | 208 |
| Collaboratori di frame | 65 | 55 | 55 |
| Complessità cognitiva di onSceneCounters | 26 | 10 | 10 |
| Complessità cognitiva di onFrameTimes | 21 | 1 | 1 |
| Complessità cognitiva di fillModuleReport | 68 | 68 | 59 |
| Complessità cognitiva di finishBenchmark | 21 | 27 | 27 |
| Complessità cognitiva di step | 27 | 27 | 31 |
| Complessità cognitiva di PassTimings::addFrame | 11 | 15 | 15 |
| Decisioni complessive | 14.875 | 14.872 | 14.854 |
| Complessità cognitiva complessiva | 19.264 | 19.247 | 19.227 |
| Istruzioni complessive | 42.899 | 42.873 | 42.840 |
| Righe fisiche di prodotto | 100.388 | 100.443 | 100.349 |

L’accoppiamento conta nomi di tipi. Il calo include usi di `auto` e inizializzatori che lasciano implicito il tipo. I nove campi in meno e la scomparsa dell’accesso diretto ai vettori sono riscontri più concreti. Rimangono dipendenze semantiche da ImGui, dal dispositivo e dai renderer. Nei file modificati sotto `src`, escludendo righe vuote e commenti a riga intera, il conto passa da 3.843 a 3.842. I test crescono di 330 righe nette. La documentazione è separata dai due conteggi.

## Review sugli otto assi

| Asse | Giudizio dell’autore | Prova o debito |
|---|---|---|
| Riduzione utile | Parziale | 59 istruzioni e 21 decisioni in meno. La dimensione effettiva è stabile. `step`, `finishBenchmark` e il campionamento dei tempi aumentano di complessità. |
| Duplicazione | Migliorata | Una sola regola per l’attivazione, il campione di scena, i delta e l’inquadratura precedente. Rimosso il tipo intermedio `ForwardWork`. |
| Stato minimo | Parziale | Rimossa la copia persistente dei raggi per slot. Aggiunti un indice di inquadratura per banco e la classificazione RT delle unità del piano per evitare calcoli ripetuti. Nessuna prova di minimo assoluto. |
| Leggibilità | Parziale | Ora si distinguono simulazione, invio e completamento. Il report finale e la configurazione dei moduli richiedono ancora molte conoscenze. |
| Architettura e API | Migliorata con riserve | I vettori diventano privati. Il recorder accetta eventi e campioni. L’ordine delle fasi e il momento della lettura restano responsabilità di Engine. |
| Verificabilità | Migliorata | I test del recorder usano i punti di ingresso del prodotto. I 17 casi di route-toggle usano il banco reale. Restano controlli testuali sui collegamenti host. |
| Evidenze | Incompleta | Confronti CPU, test negativi e compilazione protetta. Mancano review indipendenti, dispositivo e verifica delle finestre temporali. |
| Efficienza del lavoro | Parziale | Il percorso GPU evita la scansione dei bucket. I nomi RT si classificano per piano. La prima selezione dei file ha omesso una prova testuale e ha richiesto un secondo ticket e una nuova build. |

L’obiettivo di 9/10 per ogni asse rimane aperto. Il prossimo punto da verificare è `fillModuleReport`, ancora a 91 chiamate distinte secondo la CLI. Per ogni sezione occorre separare il dato prodotto dal modulo dalla decisione di serializzazione. Un oggetto che conservasse tutti i puntatori oggi in Engine riprodurrebbe il problema.

## Prove e ripresa

La suite [BenchRun](../../tests/test_bench_run.cpp) copre i tagli, la precedenza degli script, l’orbita e il passo ECS. I [test del recorder](../../tests/test_benchmark_recorder.cpp) verificano i campioni, le allocazioni, il cambio piano, le attivazioni, i tempi RT e i percorsi indicizzato e CPU. Il primo tentativo `759c10fb` ha fallito un controllo sulla posizione testuale della lettura dei dati del banco. La [prova di instradamento](../../tests/test_visibility_feature_union.cpp) ora verifica i collegamenti aggiornati e percorre la simulazione di produzione.

Il confronto CPU locale con il codice della base ha riprodotto nove modalità di camera per 18.432 passi, 3.366 tentativi senza drawable e 115 tagli. Coincidono posizione, direzione, matrici, tempo e tagli. Per le statistiche, 16 sequenze di 256 frame misurati con tre frame di warmup hanno prodotto JSON e CSV identici su campioni sintetici. Il controllo con denominatore RT alterato diverge. Il confronto non avvia il renderer, non misura FPS e non verifica il rendering.

**Prima prova mancante.** Confrontare base e candidata su dispositivo con due cambi banco, un taglio su frame saltato, un’attivazione concorrente e riuso degli slot. Verificare immagini, pose, contatori, attribuzione delle finestre e drenaggio. Misurare separatamente il costo del setup e del frame. L’accettazione richiede inoltre i due giudizi indipendenti e la chiusura delle dipendenze precedenti.
