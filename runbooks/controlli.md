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

Per le suite native su build esistente passa `--build-dir`. Il `run --ticket --execute` di CTest, doctest e dispositivo aggiorna prima i target con lock e rileva l’impronta dei binari prima e dopo l’esecuzione. Il piano mostra anche questa compilazione. Le altre ricette mantengono il proprio protocollo. Log mancanti, esecuzioni parziali e tentativi pendenti lasciano la prova aperta. Un fallimento seguito da un successo sullo stesso SHA resta bloccante. Isola la causa e verifica una nuova revisione. Conserva le prove fino all’accettazione.

## Piano e soglie

Quando la base contiene una scheda `json plan-ticket` di `.scratch/refactoring/tickets/` con lo stesso ID, `start` ne importa il contratto. Per un nuovo tentativo usa un ID libero e indica l’ID originale in `plan_ticket`. In `depends_on` cita il tentativo accettato, ad esempio `07-b` per la scheda `07`. La CLI confronta test, gate e dipendenze congelati. Includi ogni ID di test o gate in `criteria`. Per schede in prosa chiarisci prima il brief con il coordinatore. Per requisiti senza scheda puoi usare direttamente `criteria`.

```json
{
  "rf.case": {"stage": "ready", "unit": "errors", "op": "==", "threshold": 0},
  "RF-1": {"stage": "close", "unit": "pixels", "op": "==", "threshold": 0}
}
```

Le chiavi qui sopra sono il contenuto di `criteria`. Usa `ready` per i test e `close` per i gate. Operatori ammessi `==`, `<=` e `>=`. Il coordinatore verifica la traduzione delle soglie in prosa, le unità, le condizioni, le coppie e il dominio. La CLI riconosce le soglie letterali a zero. Se occorrono più misure aggiungi una chiave per ciascuna e conserva quella della scheda.

Passa `--evidence file.json` al comando della tappa. Fornisci esattamente le sue chiavi. Ogni misura riporta il commit della candidata a `ready` o quello integrato a `close`, l’unità, l’esito e il valore del controesempio che deve violare la soglia.

```json
{
  "rf.case": {
    "commit": "<full SHA>", "unit": "errors", "actual": 0, "control": 1,
    "command": "<exact command and case>", "log": "/absolute/path/to/log", "sha256": "<log digest>"
  }
}
```

Valori e comando sono dichiarati. La CLI confronta numeri finiti, soglia e impronta del log. Il revisore riconcilia la dichiarazione con i dati grezzi. Una deroga sul residuo non sblocca un controllo mancante.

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

`audit` elenca i ticket locali. `audit --ticket ID --json` mostra i dati di un ticket. Gli stati derivano dalle prove fino alla chiusura. `PLANNED`, `IMPLEMENTED`, `CPU_VERIFIED`, `REVIEWED` e `INTEGRATED` precedono `GPU_VERIFIED` quando il dispositivo è richiesto. Solo `ACCEPTED` chiude positivamente. Il registro sotto `$(git rev-parse --git-common-dir)/phosphor-quality/v1` è condiviso fra worktree locali. Non è firmato né trasportato da Git. Conserva l’export e i riferimenti secondo il [mandato](memoria.md). Rimuovi percorsi privati prima di eventuali condivisioni autorizzate.

```sh
q audit --plan-rev 965c269e
q identity --manifest-rev 965c269e --commit e144ca35 --parent 9e0ba809
```

Gli esempi richiedono gli oggetti Git indicati. Entrambi restituiscono `incomplete`. Il primo confronta schede e sezione `Limiti` del registro di fase, elenca le dipendenze dirette coinvolte e segnala le schede in prosa. Il secondo verifica la catena del ticket 07 e l’inventario atteso della revisione storica. Lo SHA che registra il manifest può differire dall’ultimo eseguito.

Per verificare l’ultima coppia aggiungi `--before DIR --after DIR --before-binary FILE --after-binary FILE` con i binari archiviati e la rispettiva `shaders/phosphor.metallib` adiacente. Ogni differenza ammessa richiede un `--changed NOME` esplicito. Restano da verificare la provenienza della compilazione, le catture intermedie e l’identità dei singoli processi figli F16. Per un nuovo catalogo aggiorna prima l’inventario indipendente e il suo controesempio.
