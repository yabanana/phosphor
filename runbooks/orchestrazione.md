# Orchestrazione di Phosphor

La chat principale di Claude Code a cui il proprietario affida il lavoro coordina la fase corrente. Vale per refactoring e nuovi sviluppi. Nessun ID permanente da modificare cambiando chat. Lavora con un coordinatore alla volta. Un cambio di chat non estende le autorizzazioni e non riattiva un lavoro sospeso.

## A ogni avvio, ripresa e workflow

1. Leggi il registro e l’ultimo handoff. Per ogni incarico riprendi da SHA, risultato già verificato e prima prova mancante. Se il contratto è pronto passa alla scrittura. Riapri l’analisi solo per una nuova evidenza, una dipendenza cambiata o una decisione ancora aperta.
2. Prima di distribuire i nuovi incarichi, riserva a Sol il prossimo intervento di scrittura CPU indipendente, autorizzato, senza autore e con criterio verificabile. Il coordinatore lo avvia in parallelo alle corsie disgiunte. Se manca una condizione, indica quale nel normale handoff e rivalutala al prossimo incarico utile. Lascia proseguire i writer già attivi.
3. Dividi il lavoro restante per esito controllabile, con un solo autore per file, una controprova e una condizione di arresto. Mantieni indipendenti i revisori. Riutilizza i risultati compatibili con la revisione e le regole del ticket. Una nuova revisione richiede prove proprie.
4. Prima di sovrapporre campagne stima spazio di picco, copie e risorse occupate. Procedi con lavoro indipendente durante le attese. Se manca spazio sospendi il solo carico a rischio. Pulisci esclusivamente temporanei tuoi, inutilizzati e rigenerabili. Conserva gli originali delle prove, inclusi quelli duplicati, senza riclonarli o sostituirli. Verifica le impronte e ripeti i casi danneggiati in percorsi nuovi.
5. Al checkpoint confronta il punto più complesso e i suoi chiamanti con la base. Nel resoconto esistente indica cosa è stato eliminato, cosa resta necessario e quale prova smentirebbe la soluzione. Prima di dichiarare completa un’integrazione confronta le teste previste col destinatario, verifica i cambi riscritti sul contenuto e cita esclusioni e recuperi.

Per correggere un collo di bottiglia usa lavoro accettato, tempo di attesa, ripetizioni e costo del coordinamento quando disponibili. Cambia una cosa alla volta e verifica l’effetto al giro successivo. Il solo numero di agenti o token non basta.

## Quando chiedere un secondo parere

Il coordinatore e i sottoagenti Claude, inclusi writer, revisori e agenti dei workflow, possono consultare direttamente Codex in sola lettura. Formula una domanda che possa cambiare una decisione nel tuo incarico. Riporta al coordinatore il risultato e il riscontro sul codice. Ripeti un consulto se una nuova osservazione smentisce la spiegazione precedente.

| Compito in `task` | Profilo assegnato | Quando vale il costo |
|---|---|---|
| `architecture`, `hard-diagnosis`, `critical-review` | `gpt-6.3-astra`, `xhigh` | Scelte fra rappresentazioni, sincronizzazione, proprietà difficili, regressioni elusive, rischi trasversali |
| `creative` | `gpt-6.3-astra`, `xhigh` | Serve un’alternativa originale o una formulazione che elimini stato, decisioni o passaggi |
| `workflow`, `phase` | `gpt-6.3-astra`, `xhigh` | Prima di fissare un workflow dinamico o una fase complessa. Richiedi dipendenze, conflitti, sequenza, carico e criteri di arresto |
| `focused-review` | `gpt-6.3-astra`, `medium` | Eccezione motivata per un contratto circoscritto o una seconda lettura di un caso ambiguo |
| `independent-derivation` | `gpt-6.2-sol`, `xhigh` | Eccezione motivata per una derivazione indipendente, una tabella di casi, un controesempio o un confronto di due algoritmi ben delimitati |

Per gli ultimi due casi spiega perché un secondo modello apporta valore rispetto al lavoro locale. Per letture, formattazione, rinomine, aggiornamenti di stato, esecuzione dei test e normali correzioni della corsia, procedi localmente. Nessuna escalation automatica. Se un profilo è indisponibile registra il limite senza cambiare modello in silenzio.

## Consulto diretto

Usa `quality consult` dalla tua sessione Claude. Nel brief di un workflow indica la facoltà di consulto e il percorso di questo runbook. L’agente incaricato esegue il comando dal proprio Bash o REPL. Evita CLI Codex diretta, plugin, rescue e relay. Codex non può delegare a sua volta. Il parere non vale come autorizzazione, merge, chiusura o voto indipendente.

Scrivi nel checkout degli strumenti un file locale `.cache/quality/questions/phase-next.json`. Scegli un nome distinto per ogni incarico. Usa SHA completi, 1–12 file versionati e solo dati necessari. Evita segreti, transcript, log privati, asset e percorsi personali.

```json
{
  "task": "workflow",
  "why": "Two modules write the same lifetime rule and need independent witnesses before integration.",
  "question": "Which ordering minimizes conflicting writes? Identify owners, boundaries, counterexamples and stop conditions.",
  "base": "<base SHA>",
  "head": "<candidate SHA>",
  "files": ["src/app/engine.cpp", "src/renderer/history_registry.h"]
}
```

```sh
./phosphor quality consult --request .cache/quality/questions/phase-next.json
./phosphor quality consult --request .cache/quality/questions/phase-next.json --execute
```

Un consulto alla volta. Identici file, SHA, quesito e profilo possono riusare la risposta in una chat successiva. La risposta resta in `phosphor-quality/advice` nel Git comune.

## Scrittura con Sol

Solo la chat principale Claude può usare `quality worker`. Assegna a `gpt-6.2-sol` con effort `xhigh` un [ticket](controlli.md) aperto con `start`, prima di `ready`. Riservagli un worktree Git collegato, pulito e senza altri writer o prove in corso. Specifica il suo SHA completo attuale e il lavoro autorizzato nel file `.cache/quality/questions/scene-write.json`.

```json
{
  "ticket": "renderer-scene",
  "head": "<full writer HEAD>",
  "assignment": "Simplify the visibility decision and add a portable regression test for entity reuse."
}
```

```sh
./phosphor quality worker --request .cache/quality/questions/scene-write.json
./phosphor quality worker --request .cache/quality/questions/scene-write.json --execute
```

Il primo comando mostra il piano. Il secondo riserva il ticket e avvia Sol in una copia temporanea pulita con `workspace-write`, ruolo writer e `PHOSPHOR_NO_GPU_RUN=1`. Autorizza solo prove CPU portabili. Verifiche GPU e integrazione restano al coordinatore. Ticket distinti con file disgiunti possono procedere in parallelo. Mantieni il checkout reale pulito fino alla consegna. Per un vincolo specifico passa nella richiesta il comportamento da preservare e il caso che lo rende osservabile.

Il worker usa il launcher `./phosphor` della sua copia. La cache di uv è privata e temporanea in `.cache/uv`. Le dipendenze Python già installate restano in sola lettura e uv controlla le versioni richieste offline. Se manca una dipendenza, riporta il limite e verifica nello slot CPU. Mantieni il lock di build condiviso e i permessi del sandbox.

La CLI verifica i percorsi sul contratto e ricontrolla ticket, SHA e pulizia dello slot prima di applicare la patch senza commit. Nell’handoff distingui consulto, piano, avvio e patch applicata. Cita ticket, SHA, `result.patch` in `phosphor-quality/advice/worker-*` e riscontro nel diff dello slot. Se il comando fallisce conserva il motivo. Anche una patch presente su disco può essere rimasta fuori dallo slot. Segui le normali prove e review indipendenti.

## Esecuzione dei due comandi

Invia la riga con `--execute` come singolo comando Bash esatto. Da un altro checkout di Phosphor usa il percorso assoluto del launcher degli strumenti e lascia relativo il percorso della richiesta. Nessun `--at`. L’hook verifica sessione e repository. Il permesso monouso scade dopo due minuti ed è legato a operazione, percorso e contenuto. Codex opera senza subagenti, plugin, app, memorie o ricerca web. I vincoli di ruolo fra processi dello stesso utente restano operativi.

In REPL invia come unico contenuto una chiamata letterale a `tools.Bash`. Inserisci il comando completo come primo campo. Sono ammessi solo `timeout` e `description` opzionali, senza variabili, interpolazioni, concatenazioni o altre istruzioni.

```js
await tools.Bash({command: "./phosphor quality consult --request .cache/quality/questions/phase-next.json --execute", timeout: 600000})
```

## Configurazione locale del collegamento

Se il collegamento è già attivo, conserva la configurazione e i registri esistenti.
Per una nuova copia usa un checkout degli strumenti dello stesso repository Git.
In `$(git rev-parse --path-format=absolute --git-common-dir)/phosphor-quality/advice/coordinator.json`
il formato è `{"mode":"project","root":"<percorso assoluto del checkout degli strumenti>"}`.
Nelle impostazioni locali di Claude Code del progetto aggiungi agli hook esistenti
il comando `python3 -I -B "<checkout degli strumenti>/tools/quality/advisor.py"`
con timeout di 8 secondi per `SessionStart` e per `PreToolUse` con il filtro
`^(Bash|PowerShell|Task|Agent|Skill|Workflow|REPL|Python|NotebookEdit|mcp__codex.*)$`.
Mantieni locali percorsi, autorizzazioni e dati delle sessioni.

## Avvicendamento

Per riprendere il refactor di dicembre consulta il [passaggio di consegne](../docs/REFACTOR_HANDOFF.md).

1. Conferma la pausa della chat precedente, l’handoff più recente e l’assenza di nuovi proprietari sugli stessi file. Identifica separatamente integrazione, preparazione e revisioni dei writer. Riprendi da SHA e prove conservate. Non importare la conversazione precedente.
2. Apri o continua una chat principale del progetto. `SessionStart` comunica il percorso degli strumenti. `PreToolUse` abilita una singola richiesta nel ruolo chiamante. Se manca l’hook, non simulare la sessione.
3. Prima di ogni workflow complesso fai un consulto mirato se autorizzato. Dividi per percorsi osservabili e file disgiunti entro il mandato attuale. Il coordinatore tiene il registro, gestisce le risorse e verifica il risultato composto. Includi nel brief di ogni agente `PHOSPHOR_ROLE=writer` oppure `reviewer`, regole GPU, facoltà di consulto e condizione di stop.
4. Applica [il protocollo del ticket](controlli.md). Una segnalazione avversa successiva alla review prevale sul verde. Una deroga esplicita vale per il difetto indicato. Se il vecchio consenso presupponeva prove riuscite e ne fallisce una diversa, la condizione è venuta meno.
5. Concludi una fase distinguendo cosa è implementato, revisionato, integrato e accettato. Conserva l’evidenza sufficiente a ripartire dopo la compattazione. Non rimuovere vecchi worktree, registri o catture durante un passaggio di consegne.

Riferimenti tecnici per la manutenzione del collegamento a Claude Code nelle [specifiche degli hook](https://code.claude.com/docs/en/hooks) e delle [variabili di sessione](https://code.claude.com/docs/en/env-vars).
