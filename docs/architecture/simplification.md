# Engine dopo quattro refactoring

> Per la conclusione della serie vedi [Engine e costo complessivo del frame](engine-frame.md).

**Giudizio.** Terrei le decisioni che hanno un solo proprietario e i controlli che distinguono casi reali. Ho ritirato diverse API di configurazione, le copie dei dati necessari solo durante la preparazione e le funzioni di Engine che ripetevano un controllo del modulo. Il risultato riduce il lavoro distribuito fra i chiamanti. L'accoppiamento resta il punto debole. Il solo `Engine::frame` ha ancora 105 di complessità ciclomatica e 54 collaboratori.

Questa è la lettura corrente del codice di `9a8f1e1d`. Le quattro note precedenti documentano le versioni intermedie. La candidata è locale. Sono aperti il collaudo Metal e i due giudizi indipendenti.

## Percorso dal chiamante

[main](../../src/main.cpp) costruisce [Engine](../../src/app/engine.cpp), esegue il ciclo e legge l'esito. Engine governa durata e ordine degli effetti. Ad ogni iterazione elabora gli eventi, sceglie il banco, simula e sincronizza. Se manca il drawable, conserva il taglio, ripristina la sincronizzazione delle particelle e richiede il reinvio dei dati GPU necessari. Solo con il drawable legge lo slot, prepara la vista e i moduli, compila se serve, esegue e pubblica. Il contatore delle presentazioni avanza dopo l'invio.

### 1. Responsabilità di Engine

[ViewHistory](../../src/renderer/view_history.cpp) conserva la camera e la proiezione Hi-Z dell'ultimo invio per vista. La vista letta da Engine resta un riferimento allo stesso elemento del registro. Vede anche l'invalidazione del post e la pubblicazione precedente al controllo meshlet. Un taglio esplicito deve raggiungere tutte le viste, anche se fra due presentazioni manca un drawable. La proiezione con jitter e quella senza jitter restano distinte.

[SurfaceEpochs](../../src/renderer/surface_epochs.cpp) mantiene separati geometria, materiali e segnale. GI riusa la stessa revisione delle luci. [GiLightingEpoch](../../src/renderer/gi_lighting_epoch.cpp) confronta la sequenza ordinata e sostituisce la copia solo se cambia. Un edit del padding è irrilevante, un cambio di segno dello zero è osservabile. La lunghezza distingue l'elenco vuoto. La copia stabile costa ora 64 byte per luce anziché 56 byte di dati utili. Il confronto precedente ricostruiva anche un vettore temporaneo ad ogni chiamata. La prova di allocazione copre la capacità già raggiunta su questa libreria standard.

### 2. Dipendenze fra renderer

| Proprietario | Responsabilità ed eliminazioni |
| --- | --- |
| [SceneRenderer](../../src/platform/metal/scene_renderer.cpp) | Sceglie una volta la variante forward, anche se forzata. Completa le costanti nello stesso record usato per l'upload. La visibilità decide già alla costruzione se il forward sarà eseguito. Il renderer conserva solo slot, area e modalità del draw oltre ai dati GPU necessari. |
| [MeshRenderer](../../src/platform/metal/mesh_renderer.cpp) | Costruisce i parametri meshlet dalla proiezione corrente, dai piani della scena e dalla storia della vista. Il controllo negativo del piano agisce sulla copia indicizzata. Un resize della piramide prevale sulla validità precedente. Eliminati due globali, il secondo controllo della variante, la copia della proiezione precedente e il secondo flag dell'elenco trasparente. |
| [VisibilityRenderer](../../src/platform/metal/visibility_renderer.cpp) | Legge dal mesh renderer la maschera realmente eseguita, dopo la scelta delle pipeline. Il controllo overflow opaque la azzera solo nell'upload della visibilità. Le scelte di diagnostica si fissano alla costruzione. Espone il proprio contributo al report. |
| [PostProcessor](../../src/platform/metal/post_processor.cpp) | Possiede la storia senza jitter e l'adattamento per MetalFX. Condivide fra i due percorsi i segni del jitter e il reset diagnostico. Il reset forzato dello scaler non cambia la validità della storia né il conteggio dei reset reali. Conserva jitter e mip bias al posto del record temporale intero. |
| [ForwardFrameInputs](../../src/renderer/forward_frame_inputs.h) | Conservato. Prima di scrivere la prima tabella verifica tutti gli indirizzi dei produttori attivi. Sostituirlo con setter indipendenti consentirebbe un mezzo aggiornamento se manca il secondo indirizzo. Gli indirizzi validi di un frame vecchio restano indistinguibili dai soli valori. |
| [DirectLightingPasses](../../src/platform/metal/direct_lighting_passes.cpp), GI e riflessi | Il primo pubblica guida e revisione. GI consuma la revisione e le riflessioni scelgono le risorse pronte. Una cattura può attendere compilazioni fra la scelta dello sfondo e quella del composito. Un solo campionamento anticipato della disponibilità cambierebbe l'esito. |

**Costo della scelta.** Le opzioni di mesh e post duplicavano rispettivamente la configurazione effettiva del motore e quella di avvio. Ho eliminato le due strutture intermedie. Mesh e post prendono in prestito le opzioni immutabili di Engine, che devono sopravvivere ai moduli. Scena e visibilità ne copiano i pochi valori necessari alla costruzione. Questa scelta espone più configurazione ai renderer. Due metodi `fillReport` sostituiscono le letture puntuali di Engine e collegano i produttori allo schema diagnostico. È il limite principale di questa versione.

### 3. Preparazione del frame

[RenderSize](../../src/renderer/render_size.h) rappresenta drawable e area renderizzata, con il massimo per asse come dimensione di allocazione. La coppia identifica il grafo. Con output 1280×720, passare da 1280×720 a 640×360 cambia la storia anche con allocazione invariata. Prima del primo grafo le decal usano la finestra e la scala di riferimento. Dopo una perdita riusano l'ultimo grafo. Rimossi i due campi di Engine che duplicavano il massimo.

[ParticlePasses](../../src/platform/metal/particle_passes.cpp) riceve i dati con una chiamata. Durante la preparazione legge la vista, la proiezione con jitter e lo span delle luci già estratte. Spariscono tre setter, la copia delle due matrici e il vettore temporaneo delle luci. La vista per il near culling ha una sola definizione, con slice e flag aggiunti solo in ordine di profondità. [AccelerationStructures](../../src/platform/metal/acceleration_structures.cpp) conserva slot, indice e dimensioni, prende le costanti per la sola preparazione.

Il collegamento dei moduli al grafo resta in ordine esplicito. Particelle e decal controllano già la propria presenza. La trasparenza riceve lo slot anche a pass assente, perché deve azzerare il flag di conteggio. La funzione locale generica per il binding riduce le condizioni nel sorgente, le istanze compilate verificano ancora i puntatori.

### 4. Camere, simulazione e misure

[BenchRun](../../src/testbench/bench_run.cpp) traduce il tempo misurato nel passo effettivo, incluso il passo fisso e il congelamento dei campioni di riferimento. Un primo campione perso può avanzare due volte il tempo allo stesso indice presentato. Un campione intermedio avanza il numero di aggiornamento a tempo fermo. Restano distinti `advance` e `update` perché la misura della simulazione inizia dopo l'aggiornamento della camera. Rimane possibile consegnare a `update` un passo estraneo. La quota planetaria si applica solo dopo l'acquisizione. Come nella quarta candidata, il puntamento iniziale ricade nel tempo di setup del cambio banco, diversamente da main.

[BenchmarkRecorder](../../src/diagnostics/benchmark_recorder.cpp) raccoglie tre serie di righe al posto di 24 vettori paralleli. I campioni di submission, scena e meshlet hanno cardinalità indipendenti. A parità di conteggi restano 96 byte di valori per la terna di righe. Le colonne sono estratte alla chiusura. I tre vettori dei tempi RT restano separati. Un aggiornamento TLAS valido può accompagnarsi a zero raggi. Il pannello vede anche il warmup, i campioni misurati rispettano lo slot completato.

## Verifica sugli otto parametri

| Parametro | Evidenza e giudizio |
| --- | --- |
| Riduzione utile | 32 decisioni e 178 istruzioni in meno rispetto alla quarta candidata. Togliendo per ogni misura i due file con il maggior risparmio restano 10 decisioni, 19 punti di cognitiva e 58 istruzioni in meno. |
| Duplicazione | Un calcolo per dimensioni, indice di variante, riga della vista particellare e trasformazione del jitter. I gruppi di cloni rilevati passano da 65 a 64. |
| Stato minimo | Il cambio del solo padding, il primo campione ripetuto e l'area ridotta ad allocazione costante mettono alla prova le distinzioni conservate. La minimalità globale resta aperta. |
| Leggibilità | Ordine di esecuzione visibile, parametri del frame nominati e meno salti fra wrapper. Restano i collegamenti temporali di Engine. Un secondo lettore deve prevedere l'esito di perdita, resize e taglio simultanei. |
| Architettura e API | Scendono metodi e campi di Engine. La misura di accoppiamento risale di uno rispetto alla quarta candidata. Nessun ciclo di include. Il rischio di dipendenze larghe rimane concreto. |
| Verificabilità | I test CPU esercitano tempo, revisioni, dimensioni, parametri particellari e statistiche. Le prove che cercano testo nei file Metal verificano il cablaggio e risentono delle rinomine. |
| Evidenze | 2.541 casi CPU con sweep attivo. I confronti differenziali e i mutanti riportati sotto sono campionamenti. Nessuna prova visiva o di prestazione su dispositivo. |
| Efficienza del lavoro | Un checkout isolato, cache offline e due build protette. Tre correzioni di controlli sul sorgente e una correzione per il parser. Le prove su righe di codice hanno un costo di manutenzione misurabile. |

### Confronto riproducibile

| Misura | main `35b0462f` | Quarta `59f587d1` | Primo verde `9066c88f` | Codice `9a8f1e1d` |
| --- | ---: | ---: | ---: | ---: |
| Righe di produzione | 100053 | 100349 | 100261 | 100070 |
| Decisioni | 14888 | 14854 | 14848 | 14822 |
| Cognitiva totale | 19306 | 19227 | 19219 | 19185 |
| Istruzioni | 42845 | 42840 | 42767 | 42662 |
| Funzioni | 4182 | 4212 | 4203 | 4172 |
| Relazioni di include | 1948 | 1971 | 1975 | 1984 |
| Engine, campi / metodi / accoppiamento | 105 / 81 / 177 | 90 / 75 / 151 | 90 / 75 / 151 | 88 / 66 / 152 |
| frame, ciclomatica / cognitiva | 226 / 269 | 117 / 133 | 117 / 133 | 105 / 121 |
| frame, annidamento / fan-out / collaboratori | 4 / 288 / 72 | 3 / 208 / 55 | 3 / 208 / 55 | 3 / 195 / 54 |
| frame, istruzioni | 487 | 349 | 349 | 303 |
| frame e quattro prepareFrame, decisioni / cognitiva / istruzioni | 418 / 545 / 995 | 297 / 379 / 803 | 296 / 377 / 803 | 285 / 366 / 760 |
| Stessi 39 file modificati, decisioni / cognitiva / istruzioni | 2506 / 3306 / 7965 | 2416 / 3168 / 7856 | 2410 / 3160 / 7783 | 2384 / 3126 / 7678 |

I quattro `prepareFrame` appartengono a scena, mesh, visibilità e post. Dal quarto intervento la ciclomatica passa rispettivamente da 36 a 35, 58 a 55, 80 a 81 e 11 a 14. `BenchRun::advance` passa da 10 a 13. Il fan-out di `fillModuleReport` scende da 91 a 74. `onSceneCounters` sale da 9 a 10 di ciclomatica per il consumo diretto della trasparenza. Il conteggio delle dipendenze di classe riguarda nomi di tipi riconosciuti, quello delle istruzioni è sintattico. Il parser segnala ancora 295 funzioni parziali globali. Tra i file toccati compare `PostProcessor::configure` su tutte e quattro le revisioni.

Sulla quarta candidata il saldo è di 279 righe di produzione in meno, incluse le annotazioni storiche rimosse. Nei test il saldo è di 63 righe in più. Sull'intera serie rispetto a main restano **17 righe di produzione e 928 righe di test in più**. La riduzione più solida riguarda istruzioni e lavoro ripetuto.

| Dimensioni arm64 in byte, senza heap | main | Quarta | Primo verde | Codice |
| --- | ---: | ---: | ---: | ---: |
| Engine, recorder incluso | 5808 | 8784 | 8280 | 8296 |
| BenchmarkRecorder | 1456 | 3936 | 3432 | 3432 |
| Parametri scena / mesh / RT | 160 / 400 / 232 | 160 / 400 / 232 | 160 / 400 / 232 | 40 / 64 / 32 |
| Oggetti scena / mesh / visibilità / post | 1656 / 1864 / 5408 / 1464 | 1648 / 1864 / 5384 / 1464 | 1648 / 1832 / 5384 / 1432 | 1504 / 1448 / 5392 / 1248 |

I valori provengono da `sizeof` emesso dal compilatore senza avviare l'app. Il recorder ora include la finestra dei tempi che main allocava a parte. Non sommare Engine al suo recorder. Le dimensioni dei parametri misurano il tipo, non il traffico effettivo del codice ottimizzato.

### Prove e limiti

- I test [sulle viste](../../tests/test_view_history.cpp), [sui binding](../../tests/test_forward_frame_inputs.cpp), [sulle dimensioni](../../tests/test_frame_preparation.cpp), [sulla simulazione](../../tests/test_bench_run.cpp), [sulle luci](../../tests/test_gi_lighting_epoch.cpp) e [sul recorder](../../tests/test_benchmark_recorder.cpp) coprono anche i controesempi. Nessun caso esistente ritirato.
- I confronti locali con le revisioni precedenti hanno dato gli stessi esiti su 18.432 passi della camera, inclusi 3.366 tentativi persi e 115 tagli, 53.690 acquisizioni e prenotazioni, 163.840 transizioni di grafo e 65.536 passi su chiave delle luci, parametri camera dei meshlet e particelle. Le prove usano estratti delle implementazioni e dati sintetici. I 637.980 byte JSON e CSV coincidono per 16 modalità di report. I costi temporali reali restano da misurare.
- Rilevati 30 mutanti compilati nelle suite CPU. I confronti separati distinguono versione GI errata, resize del solo backing, esecutore invalido, conteggio raggi errato, proiezione o near errati. Nel primo giro uno script cercava il nome del campo interno nel messaggio sul report. Il secondo giro verifica l'asserzione pubblica.
- I controlli sul sorgente sono stati riallineati alle firme e alle sedi attuali. Fra i fallimenti intermedi c'erano la vecchia espressione delle dimensioni della piramide, una guardia cercata globalmente invece che nel metodo e il default dell'ordine trasparente. Il default è stato ripristinato. Il parser accetta `TestBenchParams{}` esplicito.
- Per ripetere le misure usare `./phosphor quality architecture --head SHA` sulle quattro revisioni e `./phosphor quality review --base 59f587d1 --head HEAD --formal`. Per la suite usare la build portabile writer e `PHOSPHOR_DECAL_SWEEP_SEEDS=8 ./phosphor quality run properties --case '*' --build-dir build/quality-writer-portable --execute`.

**Prima prova mancante.** Il coordinatore deve confrontare sul dispositivo la base e la candidata con viste alternate, taglio su drawable perso e resize, overflow con e senza trasparenza, particelle illuminate e collisioni, reset MetalFX nativo e isolato. Confrontare validazione, immagini, contatori e costi per frame. La soglia di 9/10 su ogni asse richiede ancora review indipendente di comportamento e progetto.
