# Phosphor · Codex e Claude Code

Rispondi in italiano. Scrivi codice, commenti e commit in inglese. Phosphor è un renderer Metal 4 autonomo per Apple silicon. Lavora nel checkout assegnato. I progetti che lo usano restano fuori ambito.

## All’inizio e alla ripresa

1. Rileggi questo file nel worktree effettivo, anche se hai ereditato il contesto. Verifica mandato, limiti, ruolo, ramo, SHA, modifiche locali e base di confronto. Rispetta il brief attivo e i suoi file consentiti. Un incarico di analisi statica si ferma alla diagnosi e alla proposta di prova. Per sole regole o documentazione verifica i documenti.
2. Segui [la ripresa](runbooks/memoria.md). Per una fase leggi la voce in [roadmap](docs/ROADMAP.md), il piano approvato e il ticket pertinente. Confronta le note datate con il codice del ramo. Una fase pianificata o un vecchio consenso non avviano lavoro nuovo.
3. Applica le sezioni **Non-negotiable working rules**, **Available hardware and acceptance** e **Conventions** di [CLAUDE.md](CLAUDE.md). Per il sottosistema interessato leggi anche **Architecture rules** e **Build / verify**. Se sei arrivato da Claude hai già quel testo. I rimandi tra i due file si percorrono una volta.

## Prima di progettare, modificare o rivedere codice

Leggi [come scriviamo codice](engineering-style.md) e segui [sviluppo e review](runbooks/sviluppo.md). Parti dalla chiamata. Quale dato distingue i due casi? Chi può decidere una volta sola? Quale errore rileverebbe la prova? Prima di aggiungere stato o dipendenze cerca un’alternativa che elimini il costo anche per il chiamante.

| Incarico | Procedura da leggere quando pertinente |
|---|---|
| Requisito, piano, decisione o ticket | [Analisi](runbooks/analisi.md) |
| Difetto o regressione | [Bugfix](runbooks/bugfix.md) |
| C++20, ECS, API, logica host | [phosphor-cpp](.agents/skills/phosphor-cpp/SKILL.md) |
| Metal 4, MSL, grafi, risorse o storico GPU | [phosphor-metal](.agents/skills/phosphor-metal/SKILL.md) |
| Semplificazione o ottimizzazione | [refactor-phosphor](.agents/skills/refactor-phosphor/SKILL.md) |
| Parità, proprietà critiche o sequenze di stati | [phosphor-equivalence](.agents/skills/phosphor-equivalence/SKILL.md) |

Combina le skill pertinenti. Apri direttamente il `SKILL.md` se il client non lo elenca. Codex e Claude usano gli stessi testi. Le skill esterne già incluse nel ramo sono complementari. I vincoli di progetto e il ruolo assegnato prevalgono sui loro esempi generici.

## Verifica e consegna

- Misura il costo **prima**, al primo verde utile e sul risultato finale secondo [misure](runbooks/misure.md). Per una modifica meccanica basta controllare diff, riferimenti ed effetti. Per le decisioni sostanziali indica cosa si elimina, l’alternativa scartata e la garanzia che la esclude.
- Scegli il [collaudo](runbooks/collaudo.md) dal rischio. Una sola attività GPU per volta. Chi scrive in uno slot CPU segue il protocollo di fase e consegna le prove su dispositivo al coordinatore. La verifica su Mac, il fallback Apple9 e la certificazione fisica hanno esiti distinti.
- Per modifiche trasversali o critiche richiedi [review indipendente](runbooks/sviluppo.md#review-indipendente) sul risultato finale. Prima della chiusura segui [consegna e integrazione](runbooks/rilascio.md). Conserva il minimo per riprendere nel ticket o handoff pertinente. Riporta anche anomalie, casi saltati e verifiche pendenti.
- Mantieni il mandato fino alla verifica autorizzata. Proteggi modifiche altrui e risorse condivise. Solo il coordinatore gestisce pubblicazioni e scritture esterne autorizzate. Nessuna modifica di sistema per lavorare sul renderer.
