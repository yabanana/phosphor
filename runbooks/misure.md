# Misurare codice e prestazioni

Scegli la misura che può decidere fra due soluzioni allo stesso problema. Conserva valori e limiti separati. La riduzione delle righe, la media globale o un calo di complessità in un solo metodo possono nascondere lavoro trasferito altrove.

## Confronto mirato

Per un intervento sostanziale fotografa la base, la prima versione che supera la prova pertinente e il diff finale dopo la review. Identifica ciascuna con SHA e modifiche locali, file nuovi inclusi. Se un punto manca, dichiaralo. Per nuova funzionalità confronta anche la soluzione minima funzionante con quella finale. Per una review di una sola versione riporta il perimetro assoluto.

| Domanda | Misura da conservare |
|---|---|
| Quanta logica cambia? | Picchi per funzione di ciclomatica e cognitiva, somma delle decisioni `Σ(CC − 1)` e della cognitiva sui file, istruzioni e annidamento. Distingui aggiunte e rimozioni. Leggi anche inizializzatori e macro |
| Quanto deve sapere il chiamante? | Scelte ripetute, stati non validi, campi sincronizzati, argomenti scambiabili, tipi e API pubbliche, collaboratori distinti, moduli da cambiare per una sola regola |
| Quale lavoro si evita? | Per frame, vista e scena conta attraversamenti, record, byte, allocazioni, copie, richieste pipeline, encoder, dispatch, barriere, attese e readback. Indica costo tipico e peggiore |
| Cosa dimostra la prova? | Difetti realistici scoperti o sfuggiti, controlli negativi distinti, dipendenze simulate, test da riscrivere a contratto invariato |

Usa lo stesso insieme di file sulle revisioni, includendo sorgente, destinazione e chiamanti. Se si allarga il campione ricalcola la base. Distingui codice host, MSL, test, strumenti, file prodotti dai generatori e dati. Confronta la superficie pubblica effettiva e il lavoro di chi usa l’API. Una soglia di uno strumento orienta la lettura. I limiti di accettazione vengono dal contratto della fase.

## Strumenti sul checkout

Esempio per un coordinatore con strumenti disponibili, dalla radice di ciascuna revisione. Imposta `BASE_SHA` alla base concordata, `BUILD_DIR` alla build corrispondente con `compile_commands.json` e `EVIDENCE_DIR` a una directory nuova dedicata alla revisione. Sostituisci i file d’esempio con quelli reali. Rispetta le restrizioni del brief. I controlli statici non richiedono l’avvio dell’app.

```sh
git diff --numstat "$BASE_SHA" -- src shaders tests tools
git ls-files --others --exclude-standard
lizard --version
lizard -l cpp --csv src/app/engine.cpp src/renderer/scene_store.cpp > "$EVIDENCE_DIR/cyclo.csv"
clang-tidy --version
clang-tidy -p "$BUILD_DIR" --config='{Checks: "-*,readability-function-cognitive-complexity,readability-function-size", CheckOptions: {readability-function-cognitive-complexity.Threshold: "0", readability-function-cognitive-complexity.DescribeBasicIncrements: "false", readability-function-size.StatementThreshold: "0"}}' src/app/engine.cpp src/renderer/scene_store.cpp > "$EVIDENCE_DIR/clang.log" 2>&1
```

- Registra versioni, opzioni, commit, flag, elenco dei sorgenti e risultato dei comandi. Per metodi in header configura `--header-filter` sul progetto e analizza le unità che li includono. Deduplica per file, posizione e firma. Confronta funzioni accoppiabili, segnala overload ambigui e metodi senza corrispondenza. Le funzioni con cognitiva zero non producono una segnalazione con soglia zero.
- Verifica sul sorgente che l’analizzatore abbia raggiunto anche il fondo dei file e i simboli decisivi. Per esempio verifica `SceneStore::Impl::sync` e `verify`. Un parser che li omette rende il confronto incompleto. Distingui gli statement di Clang da NCSS. Per NPath riporta solo una misura disponibile con semantica dichiarata. In alternativa descrivi le combinazioni effettivamente raggiungibili.
- Per duplicazioni, se disponibile, `pmd cpd -l cpp --minimum-tokens 100 --file-list "$EVIDENCE_DIR/files.txt" --format xml --report-file "$EVIDENCE_DIR/cpd.xml"` su una lista di `.cpp` e `.h` del perimetro, un percorso per riga. Escludi tabelle generate, dipendenze e build. Distingui gruppi interni e tra file, poi verifica quali decisioni sono veramente duplicate. Per gli shader controlla a parte include, varianti e moduli.
- Quando presenti e consentiti, `tools/f16_tidy_diff.sh --base "$BASE_SHA" --build-dir "$BUILD_DIR"` e `tools/f16_trap_lint.sh --base "$BASE_SHA"` controllano le righe aggiunte. Il primo usa il profilo del ramo. Controlla warning, errori dello strumento, esclusioni e deroghe. Questi comandi confrontano il checkout con la base specificata.

## Prestazioni

Segui [METHOD](../docs/plans/METHOD.md), i vincoli O1–O12 della [roadmap](../docs/ROADMAP.md) e il runner della fase. Prima di ottimizzare formula la causa, misura il limite nel frame reale e confronta l’alternativa semplice. Se basta contare operazioni, dichiara il conteggio e le sue condizioni. Dimostra separatamente un eventuale risparmio di tempo.

1. Congela dati, hash, preset, percorso effettivo, SDK, binari, shader, dispositivo, alimentazione, stato termico, risoluzioni, frame in volo, warmup e metodo. Stesso contratto visivo e carico. Distingui avvio, attivazione, regime stabile, stress e durata prolungata.
2. Usa la finestra quieta e il lock del [collaudo](collaudo.md). Per tempi confrontabili applica A/B/A o ordine ruotato, almeno tre repliche secondo METHOD e l’eventuale protocollo più specifico. Separa esecuzioni con cattura, validazione e profiling. Per la comparazione seriale dei pass usa `--no-vsync --gpu-timing-serial`. Verifica anche il frame nel regime di prodotto.
3. Conserva campioni, variabilità e code p50/p95/p99 quando supportate. Separa tempo CPU, GPU, attesa, tempo di frame, memoria di picco, allocazioni, banda ed energia disponibili. Per pass sovrapposti usa le unità temporizzate del grafo. Evita doppie somme. Distingui valori misurati e stime.
4. Adotta l’ottimizzazione solo se il vantaggio si ripete oltre il rumore, mantenendo la qualità e i limiti concordati. Per infrastruttura generale applica i criteri di METHOD. Un pass più veloce può lasciare il frame più lento. Conserva anche gli esperimenti scartati e il percorso di ripristino.

Nel dossier esistente basta una riga per confronto con caso, revisioni, metrica e unità, valori, variabilità, controprova, decisione e limite. Se una misura non è autorizzata o ripetibile, lasciala aperta.
