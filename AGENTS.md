# Phosphor · Codex e Claude Code

Rispondi in italiano. Codice, commenti e commit in inglese. Phosphor è un renderer Metal 4 autonomo per Apple silicon.

## Inizia dal caso reale

- Anche alla ripresa o in delega, verifica [mandato, worktree, ruolo e stato](runbooks/memoria.md). Proteggi il lavoro altrui. Piani e vecchie autorizzazioni valgono per il loro ambito. In sola analisi consegna diagnosi e prove proposte.
- Applica le regole del proprietario, di piattaforma e di architettura in [CLAUDE.md](CLAUDE.md) e il brief del ramo. Leggi i rimandi una volta. Segui [analisi](runbooks/analisi.md) o [bugfix](runbooks/bugfix.md) quando pertinenti.
- Prima di progettare, scrivere o rivedere codice leggi [stile](engineering-style.md) e [sviluppo](runbooks/sviluppo.md). Parti dal chiamante. Quale dato distingue gli esiti? Quale decisione si può eliminare? Quale prova rivelerebbe un errore?

## Scegli le skill pertinenti

- [C++20 e API](.agents/skills/phosphor-cpp/SKILL.md) · [Metal e MSL](.agents/skills/phosphor-metal/SKILL.md)
- [Refactoring e prestazioni](.agents/skills/refactor-phosphor/SKILL.md) · [Parità e invarianti](.agents/skills/phosphor-equivalence/SKILL.md)

Apri il testo anche se il client non lo elenca. Usa [`./phosphor quality`](runbooks/qualita.md) entro i permessi del ruolo. Per modifiche sostanziali [misura](runbooks/misure.md) base, primo verde e risultato finale includendo i chiamanti.

## Concludi con le prove

Scegli il [collaudo](runbooks/collaudo.md) dal rischio. Un solo processo GPU per volta, gestito dal coordinatore. Per cambi critici o trasversali segui la [review indipendente](runbooks/sviluppo.md#review-indipendente). Alla [consegna](runbooks/rilascio.md) indica garanzie, costi, limiti e prima prova mancante. Solo il coordinatore gestisce pubblicazioni autorizzate.
