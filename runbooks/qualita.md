# CLI di qualità

Dalla radice del worktree usa `./phosphor quality`. Lo script seleziona la CLI locale. L’app Metal è il binario compilato nella directory di build. Per i ruoli con brief vincolante usa solo i comandi consentiti. Se il writer non può eseguire la CLI il coordinatore la applica sullo stesso diff.

Con `uv` le dipendenze fissate in [requirements.txt](../tools/quality/requirements.txt) vengono risolte in un ambiente separato. Per un ambiente senza rete imposta `UV_OFFLINE=1` dopo aver popolato la cache. In assenza di uv usa Python 3.10+ in un ambiente isolato con quelle dipendenze. I driver opzionali cercano LLVM in `PHOSPHOR_LLVM_BIN`, Homebrew o PATH, PMD in `PHOSPHOR_PMD`, `.cache/quality-tools/pmd/bin/pmd` o PATH. Per PMD indica il percorso dell’eseguibile.

## Percorso breve

Per usare gli strumenti nuovi sui rami in pausa senza modificarne i sorgenti, parti dal checkout degli strumenti e usa `./phosphor quality --at /percorso/assoluto/del/worktree audit --ticket ID`. L’opzione precede il sottocomando. Vale soltanto entro lo stesso repository, dal coordinamento esterno agli slot writer. Le opzioni di percorso dopo il sottocomando si riferiscono al worktree scelto. L’analizzatore è quello del checkout degli strumenti, i sorgenti e i driver specifici del motore sono quelli della destinazione. Registra entrambi gli SHA. Il consulto resta nel worktree di coordinamento.

`consult` permette agli agenti Claude un [parere mirato in sola lettura](orchestrazione.md). Con `worker` solo il coordinatore può assegnare un ticket CPU a Sol. Entrambi pianificano senza `--execute`. Per il [registro](controlli.md) usa `measure` sui dati grezzi, `incident` per congelare un controesempio, `recover` per un tentativo interrotto e `upgrade` per i contratti storici aperti. Questi ultimi quattro comandi scrivono. In sola lettura usa `audit`.

Per una review in sola lettura bastano i comandi statici. Per un nuovo intervento sostanziale apri il [ticket e le prove](controlli.md) prima di scrivere. `start`, `checkpoint` e `ready` includono rispettivamente `inspect`, `diff` e `review`. `audit` legge lo stato e `gate` verifica l’integrazione. I comandi per registrare verdetti ed esiti scrivono nel registro locale.

```sh
./phosphor quality doctor
./phosphor quality inspect --head HEAD --output .cache/quality/base.json
./phosphor quality hotspots --sort cognitive --limit 8
./phosphor quality diff --base HEAD --output .cache/quality/primo-verde.json
./phosphor quality review --base HEAD --formal --output .cache/quality/finale.json
```

Prima del primo intervento fissa lo SHA della base con `git rev-parse HEAD`. Negli esempi `HEAD` va bene finché non avanza. Dopo un commit passa lo SHA originale a `--base`. Per una PR confronta la base concordata e la testa esatta con `--base <sha> --head <sha>`. Se il checkout di partenza è già modificato isola prima la modifica o conserva anche `inspect --head WORKTREE`. Un confronto di HEAD con se stesso è solo un controllo del metodo.

`WORKTREE` è il valore predefinito di `--head` e include modifiche locali e file nuovi non ignorati. Le revisioni vengono lette come oggetti Git, senza cambiare checkout. L’impronta è sui testi selezionati, inclusi test e strumenti. L’analisi quantitativa principale riguarda `src/` e `shaders/`, escluse le tabelle marcate come generate. Per il perimetro esatto vedi [snapshot.py](../tools/quality/snapshot.py).

- `--json` produce il risultato completo. `--limit` limita solo gli esempi a schermo. `--output` richiede un nome nuovo. Conserva nel ticket l’identità della base, la versione dell’analizzatore e il riferimento all’evidenza. Se cambia il profilo ricalcola entrambe le versioni.
- `diff` misura delta totali, aumenti e riduzioni distinti, coppie per percorso e firma, dipendenze dirette, diagnostica introdotta e risolta. Un trasferimento fra file appare come rimozione e aggiunta. Le firme ambigue restano esplicite. Controlla il diff del codice anche a metriche identiche.
- `review` aggiunge suggerimenti di collaudo dai percorsi modificati. Il criterio statico riguarda gli errori nuovi. Un avviso richiede giudizio sul caso reale. Un risultato statico favorevole lascia da verificare comportamento e prestazioni. Per il debito esistente usa `inspect`.
- Esiti della CLI: `0` per controllo superato nel suo perimetro o piano `PLANNED`, `1` per errore o divergenza, `2` per comando invalido o prova incompleta. Nelle automazioni verifica anche `status`, gli SHA e le prove prodotte. Per i driver `run` leggi gli esiti dei singoli strumenti nei log. Un analyzer può segnalare warning con exit zero.

## Scegli la domanda

Per `dead-code` e `review` leggi i segnali come ipotesi. La CLI riconosce le inizializzazioni designate consumate da un confronto diretto successivo nel blocco con `operator==` predefinito. Alias, overload e omonimie richiedono ispezione. Nei test confronta le singole asserzioni su stringhe del sorgente anche quando il totale resta uguale. La ricerca è lessicale e non segue il flusso dei valori. Per `review` leggi anche `protected_changes` e verifica la copertura di ciò che scompare.

| Comando dopo `./phosphor quality` | Cosa verificare |
|---|---|
| `prove` | [Contratti Z3](dimostrazioni.md), ipotesi ammissibili, ricerca di un controesempio e controllo negativo. `review` esegue le prove legate ai sorgenti modificati, `review --formal` tutte le prove Z3 integrate |
| `states` | [Minimo osservabile](dimostrazioni.md) per una macchina finita, stati vietati, tracce discriminanti e confronto con una candidata |
| `hotspots --sort fan_out` | Funzioni che coordinano molti chiamanti a valle. Disponibili anche `cyclomatic`, `cognitive`, `nesting`, `statements`, `parameters`, `fan_in` e `collaborators` |
| `architecture` | Cicli di include, dipendenze dal backend Apple nelle aree portabili, coppie di metodi che condividono campi e tipi accoppiati. Ricontrolla include condizionali e dispatch |
| `duplication --min-tokens 100` | Finestre di istruzioni con rinomina coerente degli identificatori. Verifica che le regole cambino insieme. Per duplicati letterali usa anche `run cpd` |
| `dead-code` | Parametri ignorati, wrapper, storage mutabile, getter ripetuti o costosi, possibili campi solo scritti, righe dense e test che cercano testo. Verifica anche ABI, macro, consumer esterni e letture indirette prima di rimuovere |
| `shaders` | Layout scalari e assert riconoscibili, binding per funzione e confronto host del composite trasparente, dipendenze CMake e reload, archivio forward, chiavi dello storico. Controlla sempre cosa è stato contato |

Le metriche di struttura stimano il codice C++ non preprocessato con Tree-sitter. Le lambda confluiscono nella funzione esterna. Il grafo di chiamata collega solo nomi risolvibili senza ambiguità nel modello. `coverage` nel JSON indica recuperi sintattici, omissioni e limiti. Se compare un nuovo file con recuperi, il confronto è incompleto. Verifica i simboli con Clang e il database di compilazione giusto. Per gli shader il controllo testuale può perdere macro e percorsi nuovi. La sparizione di un warning dopo una rinomina richiede una controprova.

## Strumenti nativi

`run` mostra il comando previsto. **Solo `--execute` lo esegue.** I controlli usano file del worktree attuale. Se pertinenti passa `--build-dir` della stessa radice e `--file` ripetibile, relativo alla radice. I log completi e i prodotti delle ricette eseguite sono sotto `.cache/quality/`. Mantieni i log grezzi privati. Il percorso a video indica il risultato di quella esecuzione.

```sh
./phosphor quality run self-test --execute
./phosphor quality run lizard --file src/app/engine.cpp --execute
./phosphor quality run tidy --build-dir build/release --file src/renderer/scene_store.cpp
./phosphor quality run traps --base HEAD
./phosphor quality run graph --build-dir build/portable
./phosphor quality run air --build-dir build/release --file shaders/subsurface_accumulate.metal
```

| Ricette | Quando usarle |
|---|---|
| `self-test` | Suite della CLI con repository temporanei, immagini sintetiche e un piccolo test C++ standalone |
| `lizard`, `cpd`, `format` | Ciclomatica CSV, PMD CPD C++ a 100 token e controllo Clang-Format in sola lettura sui file scelti. Limita la pulizia alle righe del mandato |
| `tidy`, `analyzer`, `clangd`, `query`, `includes` | Configurazione reale con `compile_commands.json`. Analizza una unità che include l’header modificato. Per `query` puoi fornire `--matcher`. Il profilo di leggibilità è consultivo |
| `traps`, `tidy-diff` | Driver Semgrep e Clang-Tidy della fase F16 sulle righe aggiunte. Passa `--base` esplicito, per tidy anche `--build-dir`. Il gate del brief resta vincolante |
| `ctest`, `graph`, `properties` | Suite della build, casi doctest del grafo e casi randomizzati esistenti. `--case` sostituisce il filtro di graph o properties. Controlla il conteggio e gli skip |
| `asan`, `tsan`, `coverage` | Build CPU dedicate con ASan + UBSan, TSan separato o profili LLVM dei test. Richiedono dipendenze CMake, risorse e accessi adeguati. Evita durante le misure |
| `syntax`, `air` | Controllo host in modalità strict sul ramo supportato e conteggio AIR statico per modulo Metal compilabile. Una sorgente inclusa può richiedere il modulo che la incorpora |
| `validation`, `capture`, `gputrace`, `trace` | Dispositivo. API e shader validation, sequenza PNG, documento Metal per Shader Cost Graph e heat map, oppure Metal System Trace. `--bench` sceglie la scena |
| `visual`, `archive`, `variants`, `reload`, `hitch` | Dispositivo. Per i primi due usa `--reference` con immagini già verificate. Per reload serve la build Debug con la libreria di prova |
| `timing`, `perf` | Timing di un carico sotto lock e finestra quieta, oppure lettura offline dello storico con `--base` e `--head` registrati. Per decidere servono le [repliche](misure.md#prestazioni) |

Le ricette dipendono dai driver del ramo. `doctor` rileva la disponibilità, poi ogni comando verifica i propri prerequisiti. Per la GPU usa il [protocollo del coordinatore](collaudo.md#ruoli-e-risorse-della-macchina). Il runner di fase può imporre fixture, flag e gate più specifici.

## Confronti e controlli negativi

```sh
./phosphor quality equivalence --before .cache/base --after .cache/candidate --pixel-tolerance 0
./phosphor quality equivalence --before .cache/base/report.json --after .cache/candidate/report.json --field meshlets.drawn_a.p50
./phosphor quality mutation --file tools/quality/equivalence.py --old 'peak.histogram()[tolerance + 1:]' --new 'peak.histogram()[tolerance:]' --test tools/quality/tests/test_equivalence.py::Equivalence::test_png_difference_in_middle_frame --expect 'outside tolerance 2, max delta 2' --execute
```

`equivalence` confronta file distinti o cartelle con `report.json`, PNG RGB/RGBA a 8 bit e, quando presenti, `record.json`, `log.txt` e metadati dei frame. Per la prova più forte usa due cartelle di `run capture` e conserva anche le impronte degli asset. Distingui input incompatibile ed errore osservato. Un report isolato copre contesto e controlli riconosciuti più gli scalari richiesti con `--field percorso[=tolleranza_assoluta]`. Per un segnale HDR, un effetto stocastico o la qualità temporale usa anche la reference indipendente del piano. Tempi e soglie visive richiedono giudizi separati.

`mutation` richiede un frammento unico. Copia modulo, test ed eventuali `--include` in due directory temporanee. Esegue soltanto con `--execute` su codice fidato. Per Python seleziona `test.py::Classe::metodo`. Per C++ usa un header e una prova `.cpp` indipendente, con uscita 0 sulla base e 1 più marcatore `--expect` sul difetto. Errori di compilazione, test saltati e timeout lasciano la prova incompleta. Per i difetti GPU usa i controlli negativi già previsti dalla fase.
