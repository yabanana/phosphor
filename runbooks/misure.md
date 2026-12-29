# Misurare codice e prestazioni

Scegli la misura che può decidere fra due soluzioni allo stesso problema. Conserva valori e limiti separati. La riduzione delle righe, la media globale o un calo di complessità in un solo metodo possono nascondere lavoro trasferito altrove.

## Confronto mirato

Conserva una serie per caso e separa riferimento, candidata e controllo negativo. Distingui righe rimosse per ritiro di funzionalità, trasformazioni tabellari e riduzioni a parità di comportamento. Prima di attribuire il guadagno al modulo, ricalcola il totale senza le due modifiche maggiori e includi i costi introdotti sui chiamanti.

Nei [ticket](controlli.md) conserva il primo commit verde nella storia della candidata. Confronta `baseline`, `first.report` e `candidate.report`, inclusi `impacted` e gli aumenti locali. Fissa prima unità e soglia dei costi che contano. Un totale stabile può nascondere la crescita della funzione che il client deve capire.

Per un intervento sostanziale fotografa la base, la prima versione che supera la prova pertinente e il diff finale dopo la review. Identifica ciascuna con SHA e modifiche locali, file nuovi inclusi. Se un punto manca, dichiaralo. Per nuova funzionalità confronta anche la soluzione minima funzionante con quella finale. Per una review di una sola versione riporta il perimetro assoluto.

| Domanda | Misura da conservare |
|---|---|
| Quale memoria è indispensabile? | A osservatore e dominio fissi confronta stati dichiarati, raggiungibili e distinguibili, bit logici minimi dimostrati, copie fisiche e loro motivo. Per ipotesi parziali riporta il limite dimostrato e un testimone |
| Quanta logica cambia? | Picchi per funzione di ciclomatica e cognitiva, somma delle decisioni `Σ(CC − 1)` e della cognitiva sui file, istruzioni e annidamento. Distingui aggiunte e rimozioni. Leggi anche inizializzatori e macro |
| Quanto deve sapere il chiamante? | Scelte ripetute, stati non validi, campi sincronizzati, argomenti scambiabili, tipi e API pubbliche, collaboratori distinti, moduli da cambiare per una sola regola |
| Quale lavoro si evita? | Per frame, vista e scena conta attraversamenti, record, byte, allocazioni, copie, richieste pipeline, encoder, dispatch, barriere, attese e readback. Indica costo tipico e peggiore |
| Cosa dimostra la prova? | Difetti realistici scoperti o sfuggiti, controlli negativi distinti, dipendenze simulate, test da riscrivere a contratto invariato |

Usa lo stesso insieme di file sulle revisioni, includendo sorgente, destinazione e chiamanti. Se si allarga il campione ricalcola la base. Distingui codice host, MSL, test, strumenti, file prodotti dai generatori e dati. Confronta la superficie pubblica effettiva e il lavoro di chi usa l’API. Una soglia di uno strumento orienta la lettura. I limiti di accettazione vengono dal contratto della fase.

## Strumenti sul checkout

In `diff` e `review`, `touched_peaks` mostra per ogni lato un massimo di complessità ciclomatica e uno di cognitiva sui file host aggiunti, modificati o rimossi. Include le funzioni rimaste uguali nei file modificati. Confronta le firme, perché i massimi possono appartenere a funzioni diverse. Dove mancano definizioni il lato è vuoto. `partial` segnala stime da verificare sul sorgente. Anche `checkpoint` e `ready` conservano questi dati nei rispettivi report. Il dato orienta la review senza introdurre soglie né sostituire il confronto dei chiamanti e degli shader.

Usa la [CLI unica](qualita.md) nel worktree autorizzato. Parti da `./phosphor quality inspect --head HEAD`, poi confronta con `./phosphor quality diff --base <sha>` e sul risultato finale con `./phosphor quality review --base <sha>`. Il profilo sintattico riguarda tutte le funzioni del perimetro. I controlli nativi sugli header richiedono le unità che li includono.

Registra profilo, versioni, opzioni e perimetro. Verifica che il parser raggiunga anche la fine dei file, ad esempio `SceneStore::Impl::sync` e `verify`. Un recupero sintattico richiede un controllo locale sul simbolo decisivo. Per le misure native confronta lo stesso compilatore e le stesse opzioni su entrambe le versioni. Non scambiare le stime della CLI con i valori di Clang, Lizard o NCSS. Per NPath riporta solo una misura con semantica dichiarata. In alternativa descrivi le combinazioni effettivamente raggiungibili.

Usa `run tidy` per l’intera funzione, `run tidy-diff` per il gate sulle righe aggiunte e `run cpd` per duplicazione esatta. Verifica separatamente copie della stessa decisione con grafie diverse. Per ogni aumento motivato indica la garanzia che sarebbe persa con la soluzione più corta.

## Prestazioni

Segui [METHOD](../docs/plans/METHOD.md), i vincoli O1–O12 della [roadmap](../docs/ROADMAP.md) e il runner della fase. Prima di ottimizzare formula la causa, misura il limite nel frame reale e confronta l’alternativa semplice. Se basta contare operazioni, dichiara il conteggio e le sue condizioni. Dimostra separatamente un eventuale risparmio di tempo.

1. Congela dati, hash, preset, percorso effettivo, SDK, binari, shader, dispositivo, alimentazione, stato termico, risoluzioni, frame in volo, warmup e metodo. Stesso contratto visivo e carico. Distingui avvio, attivazione, regime stabile, stress e durata prolungata.
2. Usa la finestra quieta e il lock del [collaudo](collaudo.md). Per tempi confrontabili applica A/B/A o ordine ruotato, almeno tre repliche secondo METHOD e l’eventuale protocollo più specifico. Separa esecuzioni con cattura, validazione e profiling. Per la comparazione seriale dei pass usa `--no-vsync --gpu-timing-serial`. Verifica anche il frame nel regime di prodotto.
3. Conserva campioni, variabilità e code p50/p95/p99 quando supportate. Separa tempo CPU, GPU, attesa, tempo di frame, memoria di picco, allocazioni, banda ed energia disponibili. Per pass sovrapposti usa le unità temporizzate del grafo. Evita doppie somme. Distingui valori misurati e stime.
4. Adotta l’ottimizzazione solo se il vantaggio si ripete oltre il rumore, mantenendo la qualità e i limiti concordati. Per infrastruttura generale applica i criteri di METHOD. Un pass più veloce può lasciare il frame più lento. Conserva anche gli esperimenti scartati e il percorso di ripristino.

Nel dossier esistente basta una riga per confronto con caso, revisioni, metrica e unità, valori, variabilità, controprova, decisione e limite. Se una misura non è autorizzata o ripetibile, lasciala aperta.
