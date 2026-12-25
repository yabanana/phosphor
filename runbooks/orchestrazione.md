# Orchestrazione di Phosphor

Una sola chat Claude coordina il lavoro. Alla sostituzione l’orchestratore precedente rimane fermo. Nessuna delega può estendere il mandato. Se la sessione è in pausa prepara soltanto la ripresa. Non lanciare controlli, build, renderer, wave, consulti o pubblicazioni senza il relativo mandato.

## Quando chiedere un secondo parere

Solo l’orchestratore principale può interrogare Codex. Considera un consulto quando prima di congelare una scelta serve un’idea indipendente, una decisione architetturale, il piano di una fase complessa o la struttura di un workflow dinamico. Ripetilo su un problema difficile se una nuova osservazione smentisce il modello precedente. Formula una singola domanda che possa cambiare la decisione. Evita richieste di conferma generiche, interrogazioni a ogni commit e consulti paralleli sulla stessa domanda.

| Compito in `task` | Profilo assegnato | Quando vale il costo |
|---|---|---|
| `architecture`, `hard-diagnosis`, `critical-review` | `gpt-6.3-astra`, `xhigh` | Scelte fra rappresentazioni, sincronizzazione, proprietà difficili, regressioni elusive, rischi trasversali |
| `creative` | `gpt-6.3-astra`, `xhigh` | Serve un’alternativa originale o una formulazione che elimini stato, decisioni o passaggi |
| `workflow`, `phase` | `gpt-6.3-astra`, `xhigh` | Prima di fissare un workflow dinamico o una fase complessa. Richiedi dipendenze, conflitti, sequenza, carico e criteri di arresto |
| `focused-review` | `gpt-6.3-astra`, `medium` | Eccezione motivata per un contratto circoscritto o una seconda lettura di un caso ambiguo |
| `independent-derivation` | `gpt-6.2-sol`, `xhigh` | Eccezione motivata per una derivazione indipendente, una tabella di casi, un controesempio o un confronto di due algoritmi ben delimitati |

Per gli ultimi due casi spiega perché un secondo modello apporta valore rispetto al lavoro locale. Per letture, formattazione, rinomine, aggiornamenti di stato, esecuzione dei test e normali correzioni della corsia, procedi localmente. Nessuna escalation automatica. Se un profilo è indisponibile registra il limite senza cambiare modello in silenzio.

## Canale unico

La sessione del coordinatore usa `quality consult`, che invoca la CLI Codex direttamente. Il comando rescue del plugin locale passa da un subagente. Evita quel percorso e qualsiasi relay, compresi MCP, skill o workflow annidati. I writer e i revisori inviano all’orchestratore soltanto domanda, SHA, prove e motivo del dubbio. Il revisore Codex non può chiamare altri agenti. Il suo parere non vale come autorizzazione, merge, chiusura o doppio voto.

Scrivi nel worktree di coordinamento un file locale `.cache/quality/questions/phase-next.json`. Usa SHA completi, 1–12 file versionati e solo dati necessari. Evita segreti, transcript, log privati, asset e percorsi personali.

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

La seconda riga va inviata come singolo comando Bash esatto senza concatenazioni o alias. Il piano non invia nulla. Il relativo hook `PreToolUse` verifica la sessione e l’assenza di identità da subagente, crea un permesso a consumo singolo valido due minuti e lascia invariati i controlli di Claude. La CLI richiede anche il ruolo `coordinator`, lo stesso worktree e la stessa richiesta. Le domande identiche nella sessione riusano la risposta. Il processo Codex è effimero, con sandbox di sola lettura, memoria e ricerca web disattivate. Il risultato locale è sotto `phosphor-quality/advice` nel Git comune. Il coordinatore confronta il parere col codice e registra nel ticket decisione, motivazione e lacune. Il meccanismo evita deleghe accidentali, non costituisce isolamento tra processi dello stesso utente.

## Avvicendamento

1. Conferma la pausa della chat precedente, l’handoff più recente e l’assenza di nuovi proprietari sugli stessi file. Identifica separatamente integrazione, preparazione e revisioni dei writer. Riprendi da SHA e prove conservate. Non importare la conversazione precedente.
2. Usa la sessione di coordinamento designata. Il suo hook e il legame con la directory sono locali. In caso di nuova sostituzione serve una nuova designazione esplicita. Una sessione priva dell’hook non ha accesso al consulto. Non impostare variabili di sessione a mano per imitarlo.
3. Prima di ogni workflow complesso fai un consulto mirato se autorizzato. Dividi per percorsi osservabili e file disgiunti, prevedi al massimo tre corsie nel mandato attuale. Il coordinatore tiene il registro, gestisce le risorse e verifica il risultato composto. Includi nel brief di ogni agente `PHOSPHOR_ROLE=writer` oppure `reviewer`, regole GPU, divieto di invocare Codex e condizione di stop.
4. Applica [il protocollo del ticket](controlli.md). Una segnalazione avversa successiva alla review prevale sul verde. Una deroga esplicita vale per il difetto indicato. Se il vecchio consenso presupponeva prove riuscite e ne fallisce una diversa, la condizione è venuta meno.
5. Concludi una fase distinguendo cosa è implementato, revisionato, integrato e accettato. Conserva l’evidenza sufficiente a ripartire dopo la compattazione. Non rimuovere vecchi worktree, registri o catture durante un passaggio di consegne.

Riferimenti tecnici per la manutenzione del collegamento a Claude Code nelle [specifiche degli hook](https://code.claude.com/docs/en/hooks) e delle [variabili di sessione](https://code.claude.com/docs/en/env-vars).
