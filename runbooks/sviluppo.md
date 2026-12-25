# Sviluppo e review

## Fissa la base

Identifica worktree, ruolo, commit, ramo di destinazione e confini della modifica. Leggi i file istruzioni del checkout assegnato. Per un ticket usa il suo SHA di base. Per una review conferma l’intera differenza che arriverebbe al destinatario, comprese le modifiche locali se richieste.

```sh
git rev-parse --show-toplevel
git status --short --branch
git rev-parse HEAD
git worktree list
git diff --stat
git diff --cached --stat
```

Controlla i file nuovi e quelli ignorati necessari al lavoro. In un checkout con modifiche altrui preserva il diff e usa un worktree isolato quando serve. Nessun reset, pulizia, stash o riallineamento automatico del lavoro condiviso. Per lavoro su un ramo remoto verifica la base effettiva. Se l’accesso è limitato indica quale revisione locale hai usato.

## Scegli la soluzione

Prima di scrivere logica critica esplicita [contratto, stato sufficiente e prova](dimostrazioni.md). Se cambia un invariante collega anche la prova al diff. Il caso che lo viola deve fallire per il motivo previsto. Per una trasformazione algebrica conserva tipo, intervallo, arrotondamento e condizioni che rendono la riscrittura valida.

1. Scrivi l’esempio d’uso e il caso che smentirebbe la soluzione più ovvia. Risali da quel chiamante alle decisioni effettive, comprese opzioni, varianti e codice generato. Verifica CMake, registrazione dei test e header inclusi. Cerca con `rg` o `git grep` in percorsi mirati.
2. Applica [lo stile](../engineering-style.md) e le skill [C++](../.agents/skills/phosphor-cpp/SKILL.md) e [Metal](../.agents/skills/phosphor-metal/SKILL.md) secondo il percorso. Per stato, API, algoritmi o costi rilevanti confronta il cambiamento minimo con un’alternativa che elimini una decisione o un passaggio. Per scegliere bastano chiamate, dati, effetti e una prova. Implementa solo la variante scelta.
3. Prima di modificare registra la [misura pertinente](misure.md). Per una nuova funzione o correzione verifica prima il fallimento atteso al confine osservabile. In un [refactoring](../.agents/skills/refactor-phosphor/SKILL.md) parti dal comportamento corrente coperto. Se un gate è protetto dalla fase mantieni il suo protocollo.
4. Procedi con il più piccolo passo verificabile. Prova il percorso attivo e un vicino valido. Al primo verde confronta costi e garanzie. Togli la complessità che non ha guadagnato il proprio posto. Ripeti i controlli coinvolti sul risultato finale. Verifica anche gli altri chiamanti dopo uno spostamento.
5. Concludi secondo [collaudo](collaudo.md) e [consegna](rilascio.md). In sola analisi descrivi la prova che discriminerebbe le ipotesi e ciò che puoi già dedurre dal sorgente.

## Ruoli e delega

Applica la [politica di orchestrazione](orchestrazione.md). Solo il coordinatore ha il canale verso Codex. Riporta nel brief il divieto di delega transitiva e la condizione di arresto. Prima di pianificare una wave assegna proprietari disgiunti, elenca tutti i componenti e fissa l’ordine delle verifiche. La preparazione di una wave non ne autorizza l’integrazione.

Per un nuovo intervento sostanziale usa il [flusso del ticket](controlli.md). Passa allo slot il contratto congelato, le istruzioni e le skill con la loro impronta. Chiedi al writer di esplicitare la garanzia che potrebbe perdere. Un’impronta conferma la versione dichiarata dei documenti. La comprensione si verifica sul controesempio e sul diff.

Il brief della fase definisce file e sezioni consentiti, base, strumenti, soglie, permessi, prove e report. Per F16 consulta `.scratch/f16/writer-protocol.md` e l’override `b0-spec.md`. Per F17, sul ramo che li contiene, usa ticket, convenzioni, `writer-rules.md` e brief generato. Verifica anche i nomi dei test prescritti nel ticket. Segnala al coordinatore divergenze o ancore ambigue. Evita modifiche autonome a brief, riferimenti, soglie o strumenti protetti.

Quando il lavoro è indipendente e il risparmio è concreto, assegna un solo autore per file o sezione. Passa domanda, revisione, ruolo, vincoli e prova attesa. Il writer CPU usa esclusivamente le operazioni consentite nel suo slot. Il coordinatore integra, ricontrolla i punti di contatto, governa i lock e gestisce le verifiche GPU autorizzate. Una revoca si propaga subito agli incarichi coinvolti.

## Review indipendente

Registra ciascun giudizio sul confronto esatto già misurato da `ready`. Al cambio di base riparti dal nuovo contratto. Al cambio di candidata ripeti controlli e giudizi. Le prove GPU rimandate al coordinatore restano aperte anche dopo la fusione.

Consegna anche l’esito di [`quality review`](qualita.md), con base e testa esatte. Verifica gli errori nuovi, le omissioni del parser e i casi suggeriti. La review include il diff completo anche quando il rapporto indica zero variazioni. Per un ritocco meccanico senza impatto sull’eseguibile bastano le verifiche pertinenti.

Per contratti condivisi, cambi di stato temporale, sincronizzazione, layout CPU/GPU, lifetime, cambi trasversali, chiusura di fase o dubbi sostanziali, fai esaminare il risultato finale da un revisore indipendente. Se attraversa componenti, assegna in parallelo i due giudizi a revisori distinti quando disponibili. Per un ritocco meccanico locale controlla diff, riferimenti e assenza di effetti osservabili.

- **Comportamento.** Dai requisito, base, candidata e chiamante. Il revisore propone il caso minimo che fallirebbe, l’atteso indipendente, il punto decisivo e la prova. Lascia aperta la diagnosi.
- **Progetto.** Il revisore cambia mentalmente una regola. Quali moduli deve aprire, quali dati deve sincronizzare, quale lavoro paga il client? Chiedi un’alternativa e il caso in cui perderebbe una garanzia.

Per una prova formale il primo revisore cerca un ingresso reale escluso dalle ipotesi o un modello rimasto indietro rispetto al sorgente. Il secondo prova a fondere due stati e chiede la sequenza che li distingue. Includi il risultato nella review esistente.

Riconferma o confuta ogni rilievo con fonte ed effetto. Riesamina le correzioni e le interazioni se cambia la base o il diff. Indica separatamente i due giudizi, i revisori, il perimetro e le lacune. Se l’indipendenza richiesta manca, segnala la review pendente e prosegui le verifiche possibili. Per skill di review esterne conserva anche le regole specifiche del progetto.
