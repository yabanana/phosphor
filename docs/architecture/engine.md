# Engine e le responsabilità del frame

> Analisi storica di `121a6351`. Per la candidata attuale leggi la [review dei quattro interventi](simplification.md).

Review del ramo locale a partire da `35b0462f`. Il primo intervento riguarda lo storico per vista e le revisioni condivise. La tabella distingue le responsabilità già separate dalle proposte che restano da verificare.

## Contratto del chiamante

[main](../../src/main.cpp) costruisce il motore, chiama `run()` e ne legge l’esito. Il chiamante può osservare un errore, una sequenza di frame, le catture, il report e l’ordine dei messaggi. Non deve conoscere gli slot Metal, il numero di viste o le condizioni che invalidano un segnale.

[Engine](../../src/app/engine.cpp) deve conoscere la durata degli oggetti e l’ordine degli effetti fra moduli. Una decisione che dipende solo dai dati di un modulo deve essere verificabile anche senza finestra o dispositivo. Un criterio pratico è cambiare una sola regola e contare i punti che il chiamante deve modificare insieme.

| Percorso | Cosa mantiene Engine | Proprietario della decisione | Stato e prova discriminante |
|---|---|---|---|
| Costruzione e arresto | Configurazione, creazione in ordine di dipendenza, drenaggio e risultato finale | `Host` per finestra e vista, `MetalContext` per slot e submission, `GpuMemory` per memoria e rilascio, `PipelineCache` per compilazione | Conservare. Provare inizializzazione parziale e distruzione con lavoro in volo. Il contesto deve sopravvivere ai moduli che lo usano. |
| `run` e `step` | Eventi, tempo dell’iterazione, cambio banco, scelta fra continuare e terminare | `TestBench` produce eventi della simulazione, `Camera` applica la posa, `Input` conserva i comandi | Parziale. La traiettoria di `temporalScript` e il puntamento verso il sole sono ancora in `frame`. Estrarre la scelta della posa solo con prove sui confini di fase, il primo aggiornamento e il tempo fermo. |
| Sincronizzazione della scena | Ordinare i lettori dell’ECS prima di `endFrame`, coordinare la disponibilità dei moduli | `SceneStore` decide quali modifiche applicare. `composeSyncGates` valuta la disponibilità delle varianti. I renderer richiedono le proprie pipeline. | Parziale. [syncScene](../../src/app/engine_f16_oit.cpp) installa due metà del gate separatamente. Una futura operazione unica deve preservare i valori di caricamento e i casi in cui una sola metà è pronta. |
| Drawable mancante | Segnalare l’iterazione mancata ai partecipanti e saltare la submission | `SceneStore` dovrebbe decidere se reinviare la scena. `ParticleStepControl` sa annullare il passo, il recorder conta l’evento. | Aperto. Confrontare scena statica, modifica e due perdite consecutive. La prima non deve causare una copia intera. Le altre devono recuperare ogni delta, senza contare una nuova modifica strutturale fittizia. |
| Storico della vista | Scegliere la vista dopo l’acquisizione e pubblicare dopo la submission | [ViewHistory](../../src/renderer/view_history.cpp) coordina tagli, camera, tempo e matrice Hi-Z. `PostProcessor` mantiene la propria proiezione senza jitter. | Implementato qui. Alternare A, B, A con matrici diverse. Un taglio esplicito deve arrivare una volta a entrambe. Una preparazione da sola non pubblica la posa. |
| Validità delle superfici | Fornire lo stato della scena e le revisioni dei produttori nel punto in cui sono disponibili | [SurfaceEpochs](../../src/renderer/surface_epochs.cpp) decide la progressione. `GiLightingEpoch` confronta luci e ambiente. | Implementato qui. Una modifica del materiale lascia ferma la geometria. Quattro cambi nello stesso frame avanzano il segnale una volta. |
| Preparazione e binding | Ordinare i produttori dei dati e mantenere visibili attese e riallocazioni | `SceneRenderer` dovrebbe possedere il binding finale dei propri argomenti. Mesh, visibilità e illuminazione forniscono gli input. | Priorità successiva. Oggi [SceneRenderer](../../src/platform/metal/scene_renderer.cpp) apre il gate e [MeshRenderer](../../src/platform/metal/mesh_renderer.cpp) lo sostituisce. Provare mesh senza overflow, overflow forzato e secondo ICB trasparente, che deve restare aperto. Le texture disponibili solo in encoding restano nel draw. |
| Illuminazione e ambiente | Collegare i produttori al resolve dopo la preparazione | Atmosfera per i dati dinamici, catalogo per la dichiarazione della scena, renderer per i bit consumati dallo shader | Parziale. GI e revisioni ora leggono lo stesso valore. Restano da separare la composizione dei flag e il contratto dell’export descritto sotto. |
| Grafo | Ordinare i pass, confrontare la chiave e invocare compilazione o riuso | Ciascun pass dichiara gli accessi e le proprie versioni. `RenderGraph` calcola dipendenze e durate. `MetalGraphExecutor` esegue. | Conservare l’ordine esplicito. Variare una risorsa a parità di estensione, poi il solo slot. Solo la variazione strutturale deve richiedere la ricompilazione. |
| Osservazione | Notificare i punti di misura e raccogliere gli esiti | `BenchmarkRecorder` per campioni e aggregazione, `SelfChecks` per i controlli, `CaptureSet` per catture e letture differite | Parziale. L’app scrive ancora nei vettori del recorder. Spostare l’inserimento dei campioni dietro un’operazione del recorder, verificando warmup, frame perso e cambio banco con la stessa traccia. |

## Cosa protegge la separazione

La simulazione e la sincronizzazione precedono l’acquisizione. È la decisione [D06](../../.scratch/refactoring/decisions.md#d06--acquisire-il-drawable-prima-di-simulare). Se il drawable manca, il tempo della scena e gli aggiornamenti del banco possono avanzare. Il contatore dei frame presentati resta fermo. Il taglio viene richiesto durante la simulazione e consumato da `begin` solo dopo un’acquisizione riuscita. Il percorso corrente non ritenta un errore fatale dopo l’acquisizione. Introdurre quel retry richiederebbe di riesaminare il consumo del taglio.

La distanza e la direzione si confrontano con la camera pubblicata per la stessa vista prima di un eventuale reset della risoluzione. La soglia è stretta, oltre 4 metri oppure prodotto scalare sotto 0,9063. Un taglio esplicito prevale sul movimento. Le nuvole leggono il solo taglio esplicito, la nebbia considera anche il movimento della camera. Se il tempo precedente è zero si conserva il passo del chiamante. Il reset del post invalida Hi-Z solo se ancora valido. La pubblicazione registra insieme la camera e la proiezione con jitter. Una proiezione unica con il post cambierebbe la storia osservata dai meshlet.

Le revisioni della superficie avanzano nel blocco di preparazione delle ombre, come sulla base. Geometria, materiali e segnale partono da 1. Sulla prima chiamata anche una lista di luci vuota produce la prima tupla di illuminazione. Ogni contatore locale cambia al massimo una volta per aggiornamento. Quindi per riconoscere una differenza della tupla precedente bastano i due predicati locali, il confronto della revisione luce prima e dopo e i tre valori esterni precedenti. Si eliminano le copie persistenti di tre contatori a 64 bit. L’indice di vista diventa locale al frame. Le repliche GPU in volo restano invariate.

Il movimento procedurale può proseguire senza nuovi delta. Una copia intera forzata può aggiornare i dati riletti anche senza una modifica strutturale propria. Per questo la sola struttura o il solo numero di delta non bastano. Le revisioni usate da ombre, GI e sonde hanno domini diversi. Una loro unificazione richiederebbe casi indipendenti sulla storia di ogni segnale.

## Valutazione sugli otto assi

Soglia di review [9/10 per asse](../REFACTOR_HANDOFF.md#next-review). Le osservazioni seguenti sono verificabili dal diff. I giudizi indipendenti restano aperti.

| Asse | Risultato | Limite o prossimo controllo |
|---|---|---|
| Riduzione utile | In `frame` scendono decisioni, complessità cognitiva, chiamate e collaboratori. Sul totale della CLI resta una decisione in meno. | Il costo in istruzioni cresce. La separazione serve soprattutto a togliere stato e rendere verificabili due regole. |
| Duplicazione | Un solo confronto per la camera. GI e revisioni condividono l’ambiente. La composizione dei flag interroga una volta la disponibilità dei riflessi. | Non estendere il riuso oltre una preparazione o un’attesa che possa cambiare le pipeline servite. |
| Stato minimo | Nove campi di Engine confluiscono in due proprietari. Spariscono un indice persistente e tre copie di contatori. | Riduzione dimostrata sul dominio corrente. Nessuna pretesa di minimo assoluto. |
| Leggibilità | Soglie e precedenza dei tagli sono leggibili in un solo metodo. Gli effetti del blocco luci sono separati. | Un secondo lettore deve poter prevedere i casi di reset. Rimangono righe dense nel report e nella preparazione. |
| Architettura e API | L’API pubblica di Engine resta invariata. I due proprietari sono portabili e non includono Metal. | Restano i setter incrociati e il protocollo di recupero. Le funzioni `requestCut` e `get` limitano l’accesso alla maschera e al registro in sola lettura. |
| Verificabilità | I [test per vista](../../tests/test_view_history.cpp) e [per scena](../../tests/test_scene_store.cpp) chiamano il codice di produzione. Il secondo percorso usa ECS e SceneStore reali. | I test CPU isolati non eseguono il ciclo dell’app. |
| Evidenze | Controlli negativi per soglia, pubblicazione, viste, materiale, moto e doppio incremento. Verifica delle 2.048 combinazioni dei flag con disponibilità fissata. | Servono immagini e contatori del dispositivo sulla stessa scena e revisione. |
| Efficienza del lavoro | Le regole dello storico si provano con il target portabile. Nessun aggiornamento di immagini di riferimento o test testuali. | Non sono stati misurati tempi di rendering o risparmi complessivi di sviluppo. |

### Confronto riproducibile

Dal ramo della modifica eseguire `./phosphor quality diff --base 35b0462f --head HEAD` e confrontare anche il primo verde `88b5aa17`. La CLI stima il C++ prima del preprocessore. Gli aggregati includono i nuovi proprietari e i chiamanti.

| Misura | Base | Primo verde | Risultato |
|---|---:|---:|---:|
| Ciclomatica di frame | 226 | 211 | 206 |
| Cognitiva di frame | 269 | 254 | 252 |
| Fan-out di frame | 288 | 279 | 279 |
| Collaboratori di frame | 72 | 67 | 67 |
| Istruzioni di frame | 487 | 475 | 492 |
| Decisioni totali | 14.888 | 14.892 | 14.887 |
| Cognitiva totale | 19.306 | 19.303 | 19.301 |
| Istruzioni totali | 42.845 | 42.861 | 42.878 |

Per la prova su dispositivo confrontare con la base le viste alternate, il salto del drawable con taglio, il cambio di risoluzione e di banco, il reset esplicito e i cambi simultanei di materiale e luce. Confrontare frame presentati, vista, proiezioni, motivi e conteggi di reset, revisioni di cattura e immagini. Il controllo negativo più diretto è omettere la pubblicazione Hi-Z in una copia separata.

### Differenza di comportamento da trattare separatamente

Per `specular-environment` senza atmosfera, scenario materiale o corpus, il percorso dei riflessi pronti riceve il cielo (0,03, 0,035, 0,045). Il predicato `declaresEnvironment` dell’export esclude questa fixture. [CaptureSet](../../src/app/capture_set.cpp) riceve quindi un cielo nero, inoltrato a [ReferenceSnapshot](../../src/platform/metal/reference_snapshot.cpp). Il refactoring conserva tale differenza. Per correggerla, confrontare il campo `sky` del file esportato con la radianza della fixture e affiancare un caso senza ambiente dichiarato. Il confronto sul file reale è ancora aperto.
