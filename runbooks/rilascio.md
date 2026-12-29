# Consegna e integrazione

## Mandato

Distingui analisi, modifica locale, prove CPU, esecuzione su dispositivo, pubblicazione, merge e avanzamento di fase. Applica la richiesta corrente e le autorizzazioni già valide per l’attività. Una consegna locale non richiede una pubblicazione. Prima di push, PR, messaggi, mirror GitHub, merge o azioni distruttive verifica mandato, destinazione e conseguenze. Chiedi solo la decisione mancante e porta avanti il lavoro indipendente. Per un’azione interrotta verifica lo stato effettivo prima di riprovare.

Usa strumenti senza privilegi e percorsi reversibili. Proteggi file locali, processi, hardware condiviso e lavoro dei consumatori. Lascia fuori dal diff credenziali, dati privati, impostazioni personali e artefatti pesanti non richiesti. Rispetta licenze, provenienza e avvisi delle dipendenze. La gestione di sistema e gli interventi sui progetti consumatori richiedono un incarico distinto.

## Prima della consegna

Per i [ticket](controlli.md) verifica `gate` sul ramo di arrivo ancora alla base concordata, poi registra l’integrazione reale. Allega l’export di `audit` e i riferimenti alle prove secondo il mandato. Una soglia mancata o un esito intermittente rimangono aperti. Il coordinatore registra separatamente i residui autorizzati e aggiorna la mappa dopo `close`. La CLI non concede permessi di pubblicazione.

1. Verifica `git status --short`, diff completo, indice, nuovi file, link e `git diff --check`. Controlla l’effetto delle esclusioni locali. Per i soli link delle skill in `.claude/skills/` eventualmente ignorati aggiungi esplicitamente il singolo percorso previsto. Mantieni i testi originali delle skill vendorizzate e la loro licenza.
2. Confronta richiesta, base e risultato. Ricontrolla tutte le configurazioni e gli artefatti accoppiati. Distingui scritto, verificato su CPU, verificato su dispositivo, integrato e accettato. Usa i nomi di stato del tracker effettivo. Una build verde copre solo i target eseguiti.
3. Raccogli il [collaudo](collaudo.md), i limiti e i due esiti della [review](sviluppo.md#review-indipendente) dove dovuti. Nel ticket o dossier indica base, candidata, eventuale patch, revisore, comportamento, progetto, rilievi ed evidenza di chiusura. Riesamina delta e interazioni dopo ogni correzione o cambio di base.
4. Per un writer rispetta esattamente il formato del brief e segnala i gate ancora da eseguire. Per un cambiamento locale riporta l’effetto dal punto di vista del chiamante, verifiche e residui. Se il lavoro cambia una decisione indica anche il confronto prima/dopo e l’alternativa scartata.

## Quando il mandato include la pubblicazione

Controlla repository, ramo, diff e ID del task se applicabile. Segui [CONTRIBUTING](../CONTRIBUTING.md) e la procedura di fase. Per una PR segui la CI sullo SHA effettivo e ispeziona job, esclusioni e artefatti. La compilazione macOS in CI e il controllo host Linux hanno coperture diverse dalla prova su dispositivo. Prima di un merge autorizzato ricontrolla destinazione, autorizzazione, review, regressioni e strategia di ripristino. Dopo il merge verifica SHA integrato e prove applicabili, comprese le interazioni con cambi concorrenti.

## Chiusura della fase

Riconcilia i commit effettivamente inclusi, i ticket confluiti in altri e gli stati `INTEGRATED_UNACCEPTED`, `PENDING`, `BLOCKED` ed `EVIDENCE_LOST`. Conserva gli originali e collega l’eventuale rettifica senza riscrivere il verdetto precedente. Riporta separatamente le decisioni ancora necessarie al proprietario e i controlli inapplicabili con la motivazione.

Rileggi ogni riga del task F o OPT nella [roadmap](../docs/ROADMAP.md), piano, decisioni, criteri di uscita, registro dei residui e rinvii in codice e documenti. Associa a ciascun punto prova, dispositivo, esito e limite. Tieni aperti i punti parziali e i fallimenti intermittenti senza spiegazione. Verifica i gate pertinenti nel risultato integrato, inclusi assenza, fallback e costi. Per una deroga già concordata riporta l’ambito preciso.

Applica [HARDWARE_VALIDATION](../docs/plans/HARDWARE_VALIDATION.md). Per `DEVELOPMENT_ACCEPTED` dichiara il dispositivo realmente verificato. L’override Apple9 sul dispositivo disponibile documenta il percorso esercitato. La certificazione fisica mancante resta `EXTERNAL_VALIDATION_PENDING`. Un difetto sul dispositivo disponibile va risolto o segnalato aperto.

Aggiorna le [fonti di progetto](memoria.md) nel mandato. Fornisci in chat e nella PR di fase, se prevista, un handoff per ID con lavoro, SHA, comandi, dati, risultati, difetti, deviazioni, rischi, punti aperti e passi successivi esatti. Mantieni selezionabili i candidati OPT rinviati. L’avvio di una fase ulteriore segue l’incarico corrente.
