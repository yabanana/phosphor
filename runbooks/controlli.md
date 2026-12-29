# Dal mandato alla consegna

Per una lettura, un piano o un ritocco meccanico segui il [percorso breve](qualita.md#percorso-breve). Usa questo flusso per un nuovo ticket sostanziale autorizzato. Rispetta il protocollo della fase, comprese le revoche. Non convertire gli slot in corso, configurare le loro build o riscrivere il loro tracker.

Ogni esempio parte dalla radice del worktree indicato. `q` abbrevia `./phosphor quality`. I comandi con `--execute` richiedono il permesso per la prova specifica. Senza quel flag `run`, `mutation` e le operazioni di build di `writer` mostrano un piano. I comandi del registro, incluso `review --ticket`, registrano subito la decisione richiesta.

## Contratto

Il coordinatore assegna un worktree CPU pulito sulla base concordata, separato dal ramo d’integrazione. Scrive il contratto fuori dai sorgenti, ad esempio in `.cache/quality/contract.json`. Esempio per una modifica al solo strumento di analisi.

```json
{
  "owner": "writer-a",
  "goal": "Recognize a defaulted comparison in a local aggregate",
  "invariant": "A write on an unrelated type remains visible",
  "scope": ["tools/quality/architecture.py", "tools/quality/tests/test_architecture.py"],
  "cpu": ["self-test"],
  "controls_na": "No isolated mutant in this example. Use the paired regression fixture.",
  "gpu_na": "Only the offline parser changes",
  "depends_on": []
}
```

```sh
q() { ./phosphor quality "$@"; }
id=lint-key
base=$(git rev-parse HEAD)
q start --ticket "$id" --base "$base" --contract .cache/quality/contract.json
q audit --ticket "$id" --json
```

- Il nome è locale e univoco, in minuscolo, con cifre, trattini o underscore. `scope` contiene percorsi esatti o directory terminate da `/`. Rinominare coinvolge entrambi i percorsi. `depends_on` elenca ticket già registrati. Per integrare devono essere accettati e inclusi nella base.
- `start` congela contratto, SHA, misure e impronte di istruzioni, runbook e quattro skill. Passa allo slot il brief, i documenti e i vincoli specifici del mandato. Il writer legge i documenti e spiega quale esempio distingue le alternative. `--ack` è una dichiarazione di presa visione.
- `cpu` accetta `ctest`, `graph`, `properties`, `asan`, `tsan`, `coverage`, `self-test`. Per un filtro esplicito usa ad esempio `graph=RF 28a*` e lo stesso `--case 'RF 28a*'`. Il motore richiede una suite CPU propria. Confronta i nomi e i casi attesi con quelli realmente selezionati.
- `controls` elenca i marcatori esatti di `mutation --expect`. Esegui le mutazioni sul file modificato, con `--ticket` e `--execute`. Ogni mutante deve fallire sull’asserzione prevista dopo un originale verde. Motiva un’eventuale inapplicabilità in `controls_na`. Per un mutante esterno usa anche i criteri numerici.
- `gpu` elenca le ricette di dispositivo pertinenti, ad esempio `["validation","capture"]`. In alternativa motiva `gpu_na`. Una cattura riuscita attesta l’acquisizione. Per parità o prestazioni esigi anche la misura e il controllo negativo del piano.
- `max_delta` permette limiti superiori interi sulle differenze globali delle metriche definite in [policy.py](../tools/quality/policy.py). Esempio `{"decisions":0}` se previsto dal mandato. Per definire il costo locale usa i [chiamanti](misure.md). Nessuna soglia generale sulle righe.

## Writer solo CPU

L’assegnazione con `start` identifica lo slot fino a chiusura o abbandono. Anche fuori ticket esporta `PHOSPHOR_ROLE=writer` per l’intera sessione del writer. Anche `PHOSPHOR_NO_GPU_RUN=1` blocca le ricette GPU della CLI. Per proteggere il binario serve `-DPHOSPHOR_NO_GPU_RUN=ON` nella configurazione CMake dell’app.

```sh
export PHOSPHOR_ROLE=writer
q writer configure --portable
q writer build --portable
q writer check --build-dir build/quality-writer-portable
```

`check` legge una build esistente. Per crearla, se autorizzato, aggiungi `--execute` a `build`, che include la configurazione. Ometti `--portable` per la build app protetta in `build/quality-writer`. I due percorsi sono riservati, con dipendenze offline e lock obbligatorio. Se la fase prescrive un wrapper usa quello e ispeziona la sua build locale con `check`. Fermati se mancano preset, dipendenze o protezioni. Conserva gli alberi incoerenti per la diagnosi.

Il controllo legge cache, target GPU dichiarati, oggetti di compilazione e input diretti di link in Ninja. Verifica l’impronta approvata di `no_gpu_run_guard.cpp` e il marcatore nei Mach-O arm64 presenti. Una build app solo configurata ha `binaries_checked=0`. Una build portabile preesistente può avere la guardia spenta se app, target e binari GPU sono assenti. Queste prove statiche non dimostrano l’uscita 97. Restano fuori dalla CLI i comandi diretti e le build esterne. Non avviare il renderer per provare il blocco.

## Primo verde e risultato finale

Crea commit locali nel ramo assegnato secondo il mandato. Se la fase vieta commit o strumenti allo slot, coordina i passaggi con il responsabile prima di adottare il flusso. Il registro richiede commit puliti. Usa il primo verde reale e conserva la sua discendenza.

```sh
q run self-test --ticket "$id" --execute
q checkpoint --ticket "$id" --ack "$brief_sha256" --witness "$caso_e_controcaso"
q ready --ticket "$id" --note "$costo_chiamante_e_alternativa"
head=$(git rev-parse HEAD)
q review --base "$base" --head "$head" --formal
```

`brief_sha256` è il valore `brief.sha256` del JSON iniziale. `checkpoint` conserva una sola volta `diff` e misure. Se la candidata cambia ripeti tutte le suite e le mutazioni dovute sullo SHA finale prima di `ready`. `ready` esegue la review statica inclusi i contratti sorgente pertinenti. Aggiungi `--replacement` per modifiche a prove, modelli, ABI e guardia. Descrivi garanzia ritirata, motivo, presidio sostitutivo e testimone. Controlla gli avvisi anche a totali invariati. [Limiti dell’analisi](qualita.md).

Per le suite native su build esistente passa `--build-dir`. Il `run --ticket --execute` di CTest, doctest e dispositivo aggiorna prima i target con lock e rileva l’impronta dei binari prima e dopo l’esecuzione. Il piano mostra anche questa compilazione. Le altre ricette mantengono il proprio protocollo. Log mancanti, esecuzioni parziali e tentativi pendenti lasciano la prova aperta. Un secondo verde da solo non cancella un fallimento. Per un guasto infrastrutturale documentato vedi [recupero](#recupero-e-migrazione). Per una regressione isola la causa e verifica la correzione su una nuova revisione. Conserva le prove fino all’accettazione.

## Piano e soglie

Quando la base contiene una scheda `json plan-ticket` di `.scratch/refactoring/tickets/` con lo stesso ID, `start` ne importa il contratto. Per un nuovo tentativo usa un ID libero e indica l’ID originale in `plan_ticket`. In `depends_on` cita il tentativo accettato, ad esempio `07-b` per la scheda `07`. La CLI confronta test, gate e dipendenze congelati. Includi ogni ID di test o gate in `criteria`. Per schede in prosa chiarisci prima il brief con il coordinatore. Per requisiti senza scheda puoi usare direttamente `criteria`.

## Misure riproducibili

I risultati grezzi della candidata e del controllo devono essere prodotti per lo SHA indicato. I riferimenti di confronto possono essere precedenti. Conserva gli originali dopo la misura. La CLI ne ricontrolla le impronte e rifiuta output anteriori al commit, riutilizzi dello stesso file per un altro SHA e metadati in conflitto. Per immagini, file e prove finali su dispositivo allega accanto all’output `record.json`, `log.txt.status.json` o `<nome>.status.json` del produttore con `commit`, `binary_sha256` e `artifacts`. Mantieni l’impronta dell’output in `output_sha256` quando disponibile. Le date del filesystem da sole non provano la provenienza.

`pixels` confronta anche PFM lineari mono e RGB con dimensioni, scala e ordine dei byte uguali, direttamente sui campioni float32 finiti. Ogni pixel diverso conta una volta. Per le prove non confrontabili o incomplete non sostituire i canali lineari con una conversione a 8 bit.

Nei nuovi ticket `measure` sostituisce le coppie numeriche inserite a mano. Definisci in `criteria` una regola per ogni test e gate, con la lista completa degli ID attesi. `stage` vale `ready` per una condizione della candidata, `close` per una prova sul commit integrato. Per le misure essenziali di una wave che devono precedere l’integrazione scegli `ready`. Esempio del contenuto di `criteria`.

```json
{
  "geometry": {"stage": "ready", "unit": "pixels", "op": "==", "threshold": 0, "kind": "pixels", "cases": ["front", "rear"]},
  "timing": {"stage": "close", "unit": "ms", "op": "<=", "threshold": 4, "kind": "max", "field": "gpu.p95", "cases": ["bench5"]}
}
```

Il produttore scrive due manifest distinti in directory nuove, uno per `actual` e uno per `control`. Niente campi aggregati, ID mancanti, extra, duplicati o file condivisi come risultato. Per il controllo conserva lo stesso SHA del confronto in esame e specifica comando e base effettiva usata per generare il controesempio. Esempio per la candidata.

```json
{
  "commit": "<full SHA>", "criterion": "geometry", "role": "actual",
  "command": "<producer with exact arguments and reference>",
  "cases": {
    "front": {"expected": "base/front.png", "observed": "new/front.png"},
    "rear": {"expected": "base/rear.png", "observed": "new/rear.png"}
  }
}
```

```sh
q measure --ticket "$id" --head "$head" --criterion geometry \
  --actual "$run/actual.json" --control "$negative/control.json"
```

- `files` confronta byte per byte e conta i file diversi. `pixels` somma i pixel che cambiano in almeno un canale di immagini singole L, RGB o RGBA a 8 bit. Per formati diversi usa un adattatore adatto al formato e congela la sua metrica. Il totale dei grafi e il totale delle immagini sono misure diverse.
- `min`, `max` e `sum` leggono da ciascun report JSON grezzo il campo numerico congelato in `field`, ad esempio `gpu.p95`. Nella mappa `cases` ogni valore è il percorso del report del caso, relativo al manifest. Stessa regola per `mutants` con i log di esecuzione. Il contratto dei mutanti include `"assertions":{"case-a":"expected assertion marker"}` con tutti gli ID. Il log deve avere un solo marcatore finale `EXIT 0` o `EXIT 1` del runner. L’asserzione attesa deve comparire solo in caso di fallimento. Doctest può mantenere il formato nativo. Il lettore condiviso `mutation.survivor(output, assertion)` restituisce 0 per il difetto rilevato, 1 per il superstite e solleva `ValueError` per una prova invalida. Evita filtri locali duplicati. Ogni no-op sopravvissuto conta nel controllo negativo. Se la compilazione fallisce o intervengono crash e timeout, registra il problema separatamente.
- `min_cases` nel contratto fissa il numero minimo di casi per suite, ad esempio `{"graph=*":2200}` se previsto dal mandato. Controlla anche gli ID e le omissioni. Valori finiti, operatore e unità si congelano con la soglia prima dell’esecuzione. I produttori e i log restano fonti da revisionare. Il registro conserva le impronte e i risultati per caso. Le prove esterne non sono firmate.
- Una modifica di una prova già sottoposta a giudizio revoca i verdetti sulla candidata. Un esito negativo sullo stesso SHA rimane bloccante. Riprova dopo la correzione, conservando il caso che l’ha resa necessaria. Una prova incompleta può essere ripetuta. Il registro controlla di nuovo le impronte alla lettura anche sui ticket già accettati.

## Stato e chiamanti

Se cambia `src/` o `shaders/`, passa a `ready` anche `--design file.json`. Indica `commit`, `observer`, `domain`, `invariant`, `alternative`, `cost`, `proof` e `callers`, una lista di percorsi Git reali. Confronta i costi per i clienti nelle tre versioni, comprese le copie fisiche richieste. Se non c’è stato nuovo o trasformato spiega il perché in `no_state`. Altrimenti fornisci `retained` con una voce per distinzione.

```json
{"name":"pending cut","left":"cut, drawable missing","right":"cut, delivered","suffix":"render same view","out_a":"reset","out_b":"reuse"}
```

La distinzione richiede un controesempio verificabile. Se il contratto fissa `state_model`, il file JSON deve esistere allo stesso percorso nelle due revisioni. `ready` controlla equivalenza osservabile e minimalità del modello finale. Una prova di raggiungibilità del prodotto rimane separata. Nomina in `--replacement` anche i test eliminati o rinominati, con la loro corrispondenza e il mutante che continua a essere scoperto.

## Prima divergenza

Usa `q equivalence --ticket "$id" --head "$head" --before "$before" --after "$after"` sulle coppie di cui è promessa la parità. Per un risultato inatteso esterno usa subito `q incident --ticket "$id" --head "$head" --reason "$why" --artifact "$log" --artifact "$before_frame" --artifact "$after_frame"`. Aggiungi i metadati con altri `--artifact`. Non usare la modalità incidente per i controlli negativi intenzionali. L’insuccesso del comando è intenzionale e il registro revoca il via libera.

Le copie locali si trovano sotto `phosphor-quality/v1/artifacts` nella directory Git comune. La CLI conserva i manifest e la prima coppia discriminante di ciascun lato. Conserva gli altri originali nella directory della prova. Per singola copia cumulativa il limite prudenziale è 256 MiB. Se lo spazio manca, ferma il produttore e preserva la directory. Per problemi intermittenti congela subito prima di rilanciare. Per ogni incidente su un antenato dichiara `repairs` come mappa dall’ID al criterio `ready` dedicato sulla nuova revisione. L’esito avverso prevale sui giudizi precedenti.

Il file `.scratch/refactoring/evidence/holds.json` conserva anche le smentite note alla pausa del 25 dicembre per `lighting-3` e `wave15`. La matrice dei materiali è fissata dai nomi della prima colonna del file `matrix-final/rt.tsv` indicato nell’handoff, ordinati e separati da LF senza terminatore. Un nuovo SHA da solo non sana un incidente.

## Recupero e migrazione

Il lock passa al processo figlio e la CLI controlla il suo gruppo prima di consentire un recupero. Non viene inviato alcun segnale di arresto. Se cambia la revisione o il contenuto dell’analizzatore dopo `ready`, ripeti la candidatura e i due giudizi con lo stesso checkout degli strumenti. La segnalazione su un albero Git resta valida anche se il contenuto viene ricommittato sotto un altro SHA. Nel preflight della wave contano anche le corsie aperte con commit ma ancora senza prove registrate.

Per un controllo fermo consulta `audit`, verifica processi, eventuali figli e log senza interrompere un’altra corsia. Dal checkout separato del coordinatore, con `PHOSPHOR_ROLE=coordinator`, usa `q recover --ticket "$id" --head "$sha" --check 'graph=*' --reason "$why"`. Il lock del processo blocca la procedura finché il titolare è vivo. Per le vecchie prenotazioni prive del lock serve anche `--legacy-confirm-stopped` dopo verifica esplicita. Il tentativo originale resta documentato. È necessario eseguire di nuovo il controllo.

Per un singolo `fail` con diagnosi `infrastructure` nella ricevuta, il coordinatore usa `q recover --infrastructure --ticket "$id" --head "$sha" --check "$check" --reason "$causa_e_rimedio"`. Sono riconosciuti l’esaurimento di spazio o descrittori segnalato dal runner e la ricompilazione terminata dopo la cattura del watcher. Dopo la registrazione serve un nuovo esito positivo sullo stesso SHA con lo stesso controllo, strumenti e binari. Conserva i log originali. Restano bloccanti i difetti funzionali, le recidive e le cause non dimostrate. I ticket archiviati rimangono invariati.

Per un ticket precedente aperto conserva lo SHA corrente e le condizioni del contratto. Nel worktree del writer usa `q upgrade --ticket "$id" --head "$sha" --contract "$new_contract" --reason "$why"`. Aggiungi inventari, componenti e prove richieste senza alterare requisiti o soglie. Conserva la storia precedente. Il nuovo `ready` richiede `--ack` con il digest aggiornato e due nuovi giudizi. Le vecchie approvazioni non si importano. Un ticket abbandonato dopo il merge resta `INTEGRATED_UNACCEPTED`. Un controllo perso richiede nuova prova su un ticket distinto.

## Wave

Se `members` e `gpu` sono presenti serve una misura `ready` di tipo `pixels` o `files` prima del via libera, sullo SHA della candidata. Il coordinatore raccoglie i dati su una build separata consentita dal mandato. Per i materiali riproduci anche la matrice di scenari, oltre alla lista d’identità. Le prove sul dispositivo dopo l’integrazione restano dovute. Se la finestra è sospesa il ticket aspetta.

Prima del lavoro congela in `members` la mappa dagli ID locali dei componenti ai rispettivi SHA completi da integrare. Per un componente usato e già accettato nella base usa `depends_on`. Dichiara ogni genitore laterale. Le dipendenze devono essere accettate e presenti nella base. I componenti devono essere revisionati sulla versione inclusa, disponibili nei propri worktree, senza incidenti o prove pendenti. Per una wave che esiste già congela un nuovo confronto verificabile, senza attribuirle un primo verde retroattivo. I controlli della wave devono coprire anche le interazioni e le modifiche apportate dopo i merge. Mantieni i componenti disponibili fino a `close` della wave.

## Giudizi e integrazione

Ogni revisore riceve diff, chiamante e prove, verifica il risultato e registra il proprio giudizio sulle due revisioni complete. `review` senza ticket rimane il comando statico. Per respingere usa `changes`. Un nuovo verdetto conserva quello precedente e revoca il via libera.

```sh
q review --ticket "$id" --base "$base" --head "$head" --axis behavior --reviewer "$r1" --verdict approve --note "$prova"
q review --ticket "$id" --base "$base" --head "$head" --axis design --reviewer "$r2" --verdict approve --note "$alternativa"
```

Nel worktree del coordinatore, con `q` e variabili ridefinite, verifica il ramo di arrivo ancora sulla base concordata. `gate` controlla i due giudizi, le dipendenze e la candidata nello slot. Mantieni disponibile lo slot fino alla registrazione. Il coordinatore esegue separatamente la fusione autorizzata. Registra il fast-forward esatto o un merge dei due SHA con albero identico alla candidata.

```sh
q gate --ticket "$id" --base "$base" --head "$head"
# After the authorized integration
q gate --ticket "$id" --base "$base" --head "$head" --integrated HEAD
```

Solo ora il coordinatore esegue i `run` GPU prescritti con `--ticket`, `--build-dir` e `--execute`, uno alla volta. Segui [collaudo](collaudo.md). Per le prove con `run_checked` la CLI confronta commit, patch vuota e binario registrato. Per i driver storici controlla il marcatore del wrapper. Conserva report e immagini per la verifica offline.

```sh
q close --ticket "$id" --handoff "$risultato_e_limiti" --residual none
q audit --ticket "$id" --output .cache/quality/accepted.json
```

Per un residuo autorizzato indica il testo al posto di `none` e aggiungi `--exception file.json` con `commit`, `residual` identico, `by` diverso dall’autore, `reference` e `reason`. `close --abandon` con handoff e residuo archivia senza accettare. La CLI non autentica identità e autorizzazioni. Il coordinatore ne controlla la fonte.

## Ripresa e prove storiche

Il riepilogo di `audit` distingue ticket attivi, accettati, archiviati senza integrazione, integrati senza accettazione e prove perdute. Il risultato globale resta prudente. Se la CLI differisce da quella usata per `ready`, controlla lo SHA indicato e l’impronta del contenuto. Usa la versione verificata prevista per quel ticket, oppure ripeti candidatura e review.

Per ASan, TSan e coverage la ricevuta delle nuove esecuzioni riuscite conserva SHA-256 di eseguibile e cache CMake, verificati prima e dopo CTest. `tests` conta i test CTest. Quando è disponibile il riepilogo interno, `doctest` riporta i casi e i salti separatamente. Conserva anche `build/Testing/Temporary/LastTest.log`, la cui impronta fa parte della prova. Non attribuire a una prova storica impronte ricostruite dopo l’esecuzione.

`audit` elenca i ticket locali. `audit --ticket ID --json` mostra i dati di un ticket. Gli stati derivano dalle prove fino alla chiusura. `PLANNED`, `IMPLEMENTED`, `CPU_VERIFIED`, `REVIEWED` e `INTEGRATED` precedono `GPU_VERIFIED` quando il dispositivo è richiesto. Solo `ACCEPTED` chiude positivamente. Il registro sotto `$(git rev-parse --git-common-dir)/phosphor-quality/v1` è condiviso fra worktree locali. Non è firmato né trasportato da Git. Conserva l’export e i riferimenti secondo il [mandato](memoria.md). Rimuovi percorsi privati prima di eventuali condivisioni autorizzate.

```sh
q audit --plan-rev 965c269e
q identity --manifest-rev 965c269e --commit e144ca35 --parent 9e0ba809
```

Gli esempi richiedono gli oggetti Git indicati. Entrambi restituiscono `incomplete`. Il primo confronta schede e sezione `Limiti` del registro di fase, elenca le dipendenze dirette coinvolte e segnala le schede in prosa. Il secondo verifica la catena del ticket 07 e l’inventario atteso della revisione storica. Lo SHA che registra il manifest può differire dall’ultimo eseguito.

Per verificare l’ultima coppia aggiungi `--before DIR --after DIR --before-binary FILE --after-binary FILE` con i binari archiviati e la rispettiva `shaders/phosphor.metallib` adiacente. Ogni differenza ammessa richiede un `--changed NOME` esplicito. Restano da verificare la provenienza della compilazione, le catture intermedie e l’identità dei singoli processi figli F16. Per un nuovo catalogo aggiorna prima l’inventario indipendente e il suo controesempio.
