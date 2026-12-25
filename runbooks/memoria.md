# Memoria di progetto e ripresa

La memoria condivisa è già nel repository. Usa il documento che possiede il fatto. Il ticket conserva lo stato operativo, il test la regressione, il piano la scelta e il log la misura. Per una domanda breve basta la risposta. Per un’analisi in sola lettura fornisci in chat le eventuali note da conservare.

## Riprendere una sessione

Per una nuova chat segui il [passaggio di coordinamento](orchestrazione.md). Recupera i fatti dal ramo e dai log, inclusi i fallimenti successivi alla review. Un esito storico positivo non sana un’anomalia successiva. Distingui sempre ramo preparato, ramo integrato e commit accettato.

Per i [ticket registrati](controlli.md) esegui `./phosphor quality audit --ticket ID`. Confronta SHA, prove mancanti e dipendenze con la mappa. Allinea il riepilogo solo se ne sei responsabile. Se manca il registro locale recupera il report conservato nel passaggio di consegne e distingui le prove storiche da quelle riproducibili.

1. Recupera richiesta e limiti correnti. Verifica radice Git del worktree, ramo, HEAD, base, diff e ruolo. Una cartella chiamata `main` o un checkout più vecchio possono raccontare una fase diversa. Se leggi un’altra revisione usa `git show <ref>:<percorso>` e dichiara a quale versione appartiene il fatto.
2. Cerca prima ID, simbolo e sintomo nei file mirati con `rg` o `git grep`. Apri ticket e prova diretta. Usa gli indici per orientarti. Un risultato vuoto richiede di verificare ramo, percorso, file ignorati e generati prima di dichiarare assente una decisione.
3. Controlla cosa è stato scritto, integrato, provato e accettato. Riconferma dati variabili, build, asset e prerequisiti. Riparti dalla prima prova mancante. Se le fonti discordano indica versioni e conseguenza. Evita di ripetere una scrittura dall’esito incerto.

Esempio sul ramo con F16 integrata. La voce F8.7 che cita il tentativo 6 e il riepilogo del tentativo 7c in `docs/F16_HANDOFF.md` descrivono binari differenti. Per risalire al risultato della suite cerca `F78` nel secondo. Per il costo del vetro cerca `Cost row 7`. Una correzione con immagini verificate lascia aperto il tempo finché manca la misura sul binario finale.

## Dove leggere e scrivere

| Fatto | Sede |
|---|---|
| Ambito e stato di un task | [Roadmap](../docs/ROADMAP.md), [indice dei piani](../docs/plans/README.md), `docs/plans/<fase>.md`. Le spunte richiedono le prove della fase |
| Termini, vincoli e scelte stabili | `GLOSSARY.md`, `docs/adr/` e `docs/agents/domain.md` dove presenti. Usa un ADR per una decisione durevole con alternative e conseguenze |
| Ticket, mappa e decisioni di lavoro | `.scratch/<fase>/` versionata. Per il formato classico segui `docs/agents/issue-tracker.md`, `map.md`, `decisions/`, `spec.md` e `issues/` del ramo |
| Fase con tracker generato | Quando presenti, `.scratch/f17/method.md`, `conventions.md`, `tickets/`, `decisions.md`, `open-items.md` e prove dedicate. Usa il metodo della fase per gli stati derivati, `tools/phase_plan.py` e `tools/phase_brief.py`. Indice, mirror e brief si rigenerano dalle fonti. Una modifica al tracker locale non autorizza la pubblicazione |
| Risultato, limite o esperimento | Handoff tematico `docs/*HANDOFF*.md`, registro dei residui della fase, [perf-log](../docs/perf-log.md) e [opt-log](../docs/opt-log.md), inclusi esperimenti scartati. Conserva nel repository solo le prove riproducibili e pubblicabili previste |
| Procedura ripetibile | Il runbook o la skill che guida quella decisione. In [AGENTS.md](../AGENTS.md) basta il rimando |

Le memorie native di Claude Code, incluso l’indice `MEMORY.md` del progetto quando accessibile, e di Codex possono indicare dove cercare. Segui i limiti dell’utente e del client. Lascia i dati condivisi nelle sedi sopra. Nessun requisito di accesso alla memoria dell’altro client. Evita copie di chat, credenziali, asset privati, percorsi personali o un archivio parallelo. Il passaggio temporaneo di `handoff` può rimandare alla fonte versionata.

## Lasciare un punto di ripresa

Al cambio di fase o di responsabile, prima della compattazione e alla chiusura di lavoro sostanziale aggiorna la nota esistente se il mandato lo consente. Solo il coordinatore aggiorna lo stato condiviso. Lo slot writer usa il report prescritto. Per un refactoring lungo fuori da un tracker esistente basta un solo `.scratch/<tema>/map.md` con sezioni aggiornabili, creato quando il lavoro inizia.

- **Obiettivo e ambito.** Ingresso, garanzie, esclusioni, ruolo, ramo e revisione.
- **Decisione.** Dato decisivo, alternativa scartata, motivo e limite di validità.
- **Prova.** Comando o riferimento, caso e controcaso, versione del binario, risultato e limiti. Per una misura indica i valori iniziali e finali. Per una dimostrazione conserva assunzioni, revisione, impronta di modello o formula, strumento e testimone. Ripeti la verifica se cambia una premessa.
- **Ripresa.** Residuo aperto, prossimo passo verificabile ed eventuale autorizzazione mancante. Per una fase rimanda alla [consegna completa](rilascio.md).

Dopo un errore sfuggito o una semplificazione riuscita cerca lo stesso presupposto in un percorso vicino. Prima di generalizzare cerca anche il caso in cui il consiglio sarebbe sbagliato. Conserva una regola solo se una sessione nuova sa trovarla e usarla sul caso giusto. Correggi o ritira il consiglio superato alla fonte, preservando la storia delle prove.
